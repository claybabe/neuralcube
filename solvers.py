# 2026 - copyright - all rights reserved - clayton thomas baber

from __future__ import annotations

import heapq
import math
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from cube_ops import (
    CANONICAL_MOVES_NP,
    NON_BT_MOVES_NP,
    OPPOSITE_FACE,
    TargetFrame,
    apply_action,
    apply_word,
    as_state_u8,
    expand_neighbors,
    invert_word,
    simplify_word,
)
from evaluators import CubeEvaluator, EvalOutput


# ==============================================================================
# 1. SOLVER OUTPUT & TELEMETRY CONTRACTS (BENCHMARK + VISUALIZER + RL READY)
# ==============================================================================

@dataclass
class Trajectory:
  """Full trajectory + optional AlphaZero/RL targets when record_training_data=True."""

  start_state: np.ndarray                     # (54,) uint8
  target_state: np.ndarray                    # (54,) uint8
  states: np.ndarray                          # (T + 1, 54) uint8
  actions: np.ndarray                         # (T,) uint8
  solved: bool

  search_policies: np.ndarray | None = None   # (T, 18) float32 — visit dist or softmin scores
  search_values: np.ndarray | None = None     # (T,) float32 — backed-up cost_to_go (>= 0)
  stall_mask: np.ndarray | None = None        # (T,) bool — revisited / local-minimum traps

  solver_name: str = ""
  evaluator_id: str = ""
  nodes_expanded: int = 0


@dataclass
class StepSnapshot:
  """Single-step observability snapshot emitted by BaseSolver.iter_steps()."""

  step: int
  active_state: np.ndarray                    # (54,) uint8 — current or best frontier state
  target_state: np.ndarray                    # (54,) uint8
  eval_out: EvalOutput | None = None          # EvalOutput (with view stacks when emit_internals=True)
  neighbor_costs: np.ndarray | None = None    # (18,) float32 — post-move cost_to_go (lower = better)
  move_prefs: np.ndarray | None = None        # (18,) float32 — normalized move preference (higher = better)
  chosen_action: int | None = None
  path_so_far: list[int] = field(default_factory=list)
  done: bool = False
  solved: bool = False
  status: str = "running"                     # "running" | "solved" | "budget_hit" | "stalled"
  metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class SolveResult:
  solved: bool
  actions: list[int]
  num_moves: int
  status: str                                 # "solved" | "budget_hit" | "stalled"
  nodes_expanded: int
  states_evaluated: int
  elapsed_ms: float
  start_state: np.ndarray
  target_state: np.ndarray
  final_state: np.ndarray
  solver_name: str
  evaluator_id: str
  trajectory: Trajectory | None = None
  metrics: dict[str, float] = field(default_factory=dict)

  def verify(self) -> bool:
    return bool(np.array_equal(apply_word(self.start_state, self.actions), self.target_state))


# ==============================================================================
# 2. HELPERS
# ==============================================================================

def _resolve_frame(
    start: np.ndarray | Sequence[int],
    target: TargetFrame | np.ndarray | Sequence[int] | None,
) -> tuple[np.ndarray, TargetFrame]:
  s = as_state_u8(start)
  frame = target.aligned_to(s) if isinstance(target, TargetFrame) else TargetFrame.from_state(target, align_to=s)
  return s, frame


def _extract_heuristic(out: EvalOutput, heuristic: str = "ev", quantile_q: float = 0.25) -> np.ndarray:
  if heuristic == "ev":
    vals = out.cost_to_go
  elif heuristic == "quantile":
    vals = out.quantile(quantile_q)
  elif heuristic == "mode":
    vals = out.mode.to(dtype=torch.float32)
  else:
    raise ValueError(f"Unknown heuristic '{heuristic}'. Use 'ev', 'quantile', or 'mode'.")
  return vals.detach().to(device="cpu", dtype=torch.float32).numpy()


def _softmin_prefs(costs: np.ndarray, temp: float = 0.25) -> np.ndarray:
  scaled = np.clip(-(costs - np.min(costs)) / max(1e-4, float(temp)), -50.0, 0.0)
  ex = np.exp(scaled)
  s = float(ex.sum())
  return (ex / s).astype(np.float32) if s > 0.0 else np.full(len(costs), 1.0 / len(costs), dtype=np.float32)


def _one_hot_policy(actions: Sequence[int]) -> np.ndarray:
  pol = np.zeros((len(actions), 18), dtype=np.float32)
  for i, a in enumerate(actions):
    pol[i, int(a)] = 1.0
  return pol


_BFS_SHELL_CACHE: OrderedDict[
    tuple[bytes, int],
    tuple[dict[bytes, tuple[bytes | None, int, int]], list[np.ndarray], list[bytes], list[int]],
] = OrderedDict()
_BFS_SHELL_CACHE_MAX = 4


def _get_bfs_shell(
    root: np.ndarray,
    max_depth: int,
) -> tuple[dict[bytes, tuple[bytes | None, int, int]], list[np.ndarray], list[bytes], list[int]]:
  """Builds or fetches an exact canonical BFS sphere around `root` up to `max_depth` (0 GPU evals)."""
  depth = max(0, int(max_depth))
  root_arr = as_state_u8(root)
  root_key = root_arr.tobytes()
  cache_key = (root_key, depth)
  cached = _BFS_SHELL_CACHE.get(cache_key)
  if cached is not None:
    _BFS_SHELL_CACHE.move_to_end(cache_key)
    return cached

  visited: dict[bytes, tuple[bytes | None, int, int]] = {root_key: (None, -1, 0)}
  frontier_states: list[np.ndarray] = [root_arr.copy()]
  frontier_keys: list[bytes] = [root_key]
  frontier_faces: list[int] = [-1]

  for d in range(1, depth + 1):
    nbrs_all = expand_neighbors(np.stack(frontier_states, axis=0))
    nxt_states: list[np.ndarray] = []
    nxt_keys: list[bytes] = []
    nxt_faces: list[int] = []
    for i, (pk, pf) in enumerate(zip(frontier_keys, frontier_faces)):
      acts = CANONICAL_MOVES_NP[pf] if pf >= 0 else range(18)
      for a_raw in acts:
        a = int(a_raw)
        ns = nbrs_all[i, a]
        nk = ns.tobytes()
        if nk not in visited:
          visited[nk] = (pk, a, d)
          nxt_states.append(ns)
          nxt_keys.append(nk)
          nxt_faces.append(a // 3)
    frontier_states, frontier_keys, frontier_faces = nxt_states, nxt_keys, nxt_faces

  result = (visited, frontier_states, frontier_keys, frontier_faces)
  _BFS_SHELL_CACHE[cache_key] = result
  if len(_BFS_SHELL_CACHE) > _BFS_SHELL_CACHE_MAX:
    _BFS_SHELL_CACHE.popitem(last=False)
  return result


def _reconstruct_path(visited: dict[bytes, tuple[bytes | None, int, int]], end_key: bytes) -> list[int]:
  actions: list[int] = []
  cur = end_key
  while True:
    parent, act, _ = visited[cur]
    if parent is None:
      break
    actions.append(act)
    cur = parent
  actions.reverse()
  return actions


def _build_trajectory_from_path(
    start: np.ndarray,
    target: np.ndarray,
    actions: list[int],
    solved: bool,
    solver_name: str,
    evaluator_id: str,
    nodes_expanded: int,
    search_policies: np.ndarray | None = None,
    search_values: np.ndarray | None = None,
    stall_mask: np.ndarray | None = None,
) -> Trajectory:
  states = np.empty((len(actions) + 1, 54), dtype=np.uint8)
  states[0] = start
  cur = start
  for i, a in enumerate(actions):
    cur = apply_action(cur, a)
    states[i + 1] = cur
  if search_values is None and solved and actions:
    search_values = np.arange(len(actions), 0, -1, dtype=np.float32)
  if search_policies is None and actions:
    search_policies = _one_hot_policy(actions)
  return Trajectory(
      start_state=start.copy(),
      target_state=target.copy(),
      states=states,
      actions=np.asarray(actions, dtype=np.uint8),
      solved=solved,
      search_policies=search_policies,
      search_values=search_values,
      stall_mask=stall_mask,
      solver_name=solver_name,
      evaluator_id=evaluator_id,
      nodes_expanded=nodes_expanded,
  )


# ==============================================================================
# 3. BASE SOLVER & REGISTRY
# ==============================================================================

class BaseSolver(ABC):
  """Common steppable solver interface for benchmarks, visualizer, and self-play."""

  name: str = "base"

  @abstractmethod
  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 250,
      max_nodes: int = 100_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    raise NotImplementedError

  def solve(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 250,
      max_nodes: int = 100_000,
      record_training_data: bool = False,
  ) -> SolveResult:
    s, frame = _resolve_frame(start, target)
    t0 = time.perf_counter()
    last_snap: StepSnapshot | None = None
    self._last_trajectory: Trajectory | None = None
    for snap in self.iter_steps(
        s, frame, evaluator,
        max_steps=max_steps, max_nodes=max_nodes,
        emit_internals=False, record_training_data=record_training_data,
    ):
      last_snap = snap
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if last_snap is None:
      actions: list[int] = []
      solved = bool(frame.matches(s))
      status = "solved" if solved else "stalled"
      final_state = s.copy()
      metrics: dict[str, float] = {}
    else:
      actions = list(last_snap.path_so_far)
      solved = bool(last_snap.solved)
      status = last_snap.status
      final_state = last_snap.active_state.copy()
      metrics = dict(last_snap.metrics)

    if solved and actions:
      raw_len = len(actions)
      actions = simplify_word(actions)
      if len(actions) < raw_len:
        metrics["raw_num_moves"] = float(raw_len)
        metrics["moves_simplified"] = float(raw_len - len(actions))

    nodes_expanded = int(metrics.get("nodes_expanded", 0))
    states_evaluated = int(metrics.get("states_evaluated", 0))

    traj = self._last_trajectory
    if record_training_data and traj is None:
      traj = _build_trajectory_from_path(
          s, frame.target, actions, solved, self.name, evaluator.evaluator_id, nodes_expanded
      )

    return SolveResult(
        solved=solved,
        actions=actions,
        num_moves=len(actions),
        status=status,
        nodes_expanded=nodes_expanded,
        states_evaluated=states_evaluated,
        elapsed_ms=elapsed_ms,
        start_state=s.copy(),
        target_state=frame.target.copy(),
        final_state=final_state,
        solver_name=self.name,
        evaluator_id=evaluator.evaluator_id,
        trajectory=traj,
        metrics=metrics,
    )


SOLVER_REGISTRY: dict[str, type[BaseSolver]] = {}


def register_solver(name: str):
  def _wrap(cls: type[BaseSolver]) -> type[BaseSolver]:
    cls.name = name
    SOLVER_REGISTRY[name] = cls
    return cls
  return _wrap


# ==============================================================================
# 4. 1-STEP TRAJECTORY GREEDY SOLVERS (EV, POLICY, BLENDED)
# ==============================================================================

class _TrajectoryGreedyBase(BaseSolver):
  """Shared 1-step trajectory loop with visit-count cycle escape and RL logging."""

  def __init__(self, *, sym_views: int | None = 48, avoid_same_face_first_visit: bool = True):
    self.sym_views = sym_views
    self.avoid_same_face_first_visit = bool(avoid_same_face_first_visit)

  @abstractmethod
  def _rank_step(
      self,
      cur: np.ndarray,
      nbrs: np.ndarray,
      frame: TargetFrame,
      evaluator: CubeEvaluator,
      visit_idx: int,
      last_face: int,
      emit_internals: bool,
  ) -> tuple[int, EvalOutput | None, np.ndarray | None, np.ndarray, float, int]:
    """Returns (action, cur_eval, neighbor_costs, move_prefs, est_val, n_evals)."""

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 250,
      max_nodes: int = 100_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, frame = _resolve_frame(start, target)
    t0 = time.perf_counter()
    if frame.matches(s):
      cur_eval = evaluator.evaluate(s, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    cur = s.copy()
    path: list[int] = []
    history: dict[bytes, int] = defaultdict(int)
    last_face = -1
    nodes_expanded = 0
    states_evaluated = 0

    rec_states: list[np.ndarray] = [s.copy()]
    rec_policies: list[np.ndarray] = []
    rec_values: list[float] = []
    rec_stalls: list[bool] = []

    def _finalize_traj(solved_flag: bool) -> None:
      if not record_training_data:
        return
      vals = np.arange(len(path), 0, -1, dtype=np.float32) if (solved_flag and path) else (
          np.asarray(rec_values, dtype=np.float32) if rec_values else None
      )
      self._last_trajectory = Trajectory(
          start_state=s.copy(), target_state=frame.target.copy(),
          states=np.stack(rec_states, axis=0), actions=np.asarray(path, dtype=np.uint8),
          solved=solved_flag,
          search_policies=np.stack(rec_policies, axis=0) if rec_policies else None,
          search_values=vals,
          stall_mask=np.asarray(rec_stalls, dtype=bool) if rec_stalls else None,
          solver_name=self.name, evaluator_id=evaluator.evaluator_id, nodes_expanded=nodes_expanded,
      )

    for step in range(1, int(max_steps) + 1):
      cur_key = cur.tobytes()
      visit_idx = history[cur_key]
      if visit_idx >= 18 or nodes_expanded >= max_nodes:
        status = "stalled" if visit_idx >= 18 else "budget_hit"
        _finalize_traj(False)
        yield StepSnapshot(
            step=step - 1, active_state=cur.copy(), target_state=frame.target.copy(),
            path_so_far=list(path), done=True, solved=False, status=status,
            metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

      nbrs = expand_neighbors(cur)[0]  # (18, 54)
      action, cur_eval, nbr_costs, prefs, est_val, n_ev = self._rank_step(
          cur, nbrs, frame, evaluator, visit_idx, last_face, emit_internals
      )
      states_evaluated += n_ev

      if record_training_data:
        rec_policies.append(prefs)
        rec_values.append(est_val)
        rec_stalls.append(visit_idx > 0)

      history[cur_key] = visit_idx + 1
      cur = nbrs[action].copy()
      path.append(action)
      last_face = action // 3
      nodes_expanded += 1
      if record_training_data:
        rec_states.append(cur.copy())

      solved = bool(frame.matches(cur))
      done = solved or (step == int(max_steps)) or (nodes_expanded >= max_nodes)
      status = "solved" if solved else ("budget_hit" if done else "running")
      if done:
        _finalize_traj(solved)

      yield StepSnapshot(
          step=step,
          active_state=cur.copy(),
          target_state=frame.target.copy(),
          eval_out=cur_eval if emit_internals else None,
          neighbor_costs=nbr_costs,
          move_prefs=prefs,
          chosen_action=action,
          path_so_far=list(path),
          done=done,
          solved=solved,
          status=status,
          metrics={
              "nodes_expanded": nodes_expanded,
              "states_evaluated": states_evaluated,
              "best_ev": float(nbr_costs[action]) if nbr_costs is not None else est_val,
              "revisit_count": float(visit_idx),
              "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
          },
      )
      if done:
        return


@register_solver("greedy_ev")
class GreedyEVSolver(_TrajectoryGreedyBase):
  """1-step greedy distance descent (uses 1-pass q_values automatically if provided)."""

  def __init__(
      self,
      *,
      sym_views: int | None = 48,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      avoid_same_face_first_visit: bool = True,
  ):
    super().__init__(sym_views=sym_views, avoid_same_face_first_visit=avoid_same_face_first_visit)
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)

  def _rank_step(self, cur, nbrs, frame, evaluator, visit_idx, last_face, emit_internals):
    n_evals = 0
    cur_eval = None
    if emit_internals:
      cur_eval = evaluator.evaluate(cur, target=frame, sym_views=self.sym_views, return_policy=True, return_diagnostics=True)
      n_evals += 1

    goal_hits = frame.matches(nbrs)
    if np.any(goal_hits):
      action = int(np.argmax(goal_hits))
      nbr_costs = np.ones(18, dtype=np.float32)
      nbr_costs[action] = 0.0
    elif cur_eval is not None and cur_eval.q_values is not None:
      nbr_costs = cur_eval.q_values[0].detach().cpu().numpy().astype(np.float32)
      scores = nbr_costs.copy()
      if self.avoid_same_face_first_visit and visit_idx == 0 and last_face >= 0:
        scores[3 * last_face : 3 * last_face + 3] += 1e3
      action = int(np.argsort(scores)[visit_idx])
    else:
      n_out = evaluator.evaluate(nbrs, target=frame, sym_views=self.sym_views, return_policy=False)
      n_evals += 18
      nbr_costs = _extract_heuristic(n_out, self.heuristic, self.quantile_q)
      scores = nbr_costs.copy()
      if self.avoid_same_face_first_visit and visit_idx == 0 and last_face >= 0:
        scores[3 * last_face : 3 * last_face + 3] += 1e3
      action = int(np.argsort(scores)[visit_idx])

    prefs = _softmin_prefs(nbr_costs, temp=0.25)
    return action, cur_eval, nbr_costs, prefs, float(1.0 + np.min(nbr_costs)), n_evals


@register_solver("policy_greedy")
class PolicyGreedySolver(_TrajectoryGreedyBase):
  """1-pass-per-step greedy solver driven purely by the equivariant policy head."""

  def _rank_step(self, cur, nbrs, frame, evaluator, visit_idx, last_face, emit_internals):
    cur_eval = evaluator.evaluate(cur, target=frame, sym_views=self.sym_views, return_policy=True, return_diagnostics=emit_internals)
    if cur_eval.policy_probs is None:
      raise ValueError(f"PolicyGreedySolver requires policy_probs (got None from {evaluator.evaluator_id}).")
    pol = cur_eval.policy_probs[0].detach().cpu().numpy().astype(np.float32)
    cur_ev = float(cur_eval.cost_to_go[0].item())

    goal_hits = frame.matches(nbrs)
    if np.any(goal_hits):
      action = int(np.argmax(goal_hits))
    else:
      scores = pol.copy()
      if self.avoid_same_face_first_visit and visit_idx == 0 and last_face >= 0:
        scores[3 * last_face : 3 * last_face + 3] = -1.0
      action = int(np.argsort(-scores)[visit_idx])
    return action, cur_eval, None, pol, cur_ev, 1


@register_solver("blended_greedy")
class BlendedGreedySolver(_TrajectoryGreedyBase):
  """1-step greedy blending neighbor EV and policy prior: EV(s o a) - w * log pi(a | s)."""

  def __init__(
      self,
      *,
      sym_views: int | None = 48,
      policy_weight: float = 0.5,
      top_k: int = 18,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      avoid_same_face_first_visit: bool = True,
  ):
    super().__init__(sym_views=sym_views, avoid_same_face_first_visit=avoid_same_face_first_visit)
    self.policy_weight = float(policy_weight)
    self.top_k = max(1, min(18, int(top_k)))
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)

  def _rank_step(self, cur, nbrs, frame, evaluator, visit_idx, last_face, emit_internals):
    cur_eval = evaluator.evaluate(cur, target=frame, sym_views=self.sym_views, return_policy=True, return_diagnostics=emit_internals)
    n_evals = 1
    pol = (
        cur_eval.policy_probs[0].detach().cpu().numpy().astype(np.float32)
        if cur_eval.policy_probs is not None
        else np.full(18, 1.0 / 18.0, dtype=np.float32)
    )

    goal_hits = frame.matches(nbrs)
    if np.any(goal_hits):
      action = int(np.argmax(goal_hits))
      nbr_costs = np.ones(18, dtype=np.float32)
      nbr_costs[action] = 0.0
      blended = nbr_costs.copy()
    else:
      if self.top_k < 18 and visit_idx == 0:
        cand_idx = np.argsort(-pol)[: self.top_k]
        n_out = evaluator.evaluate(nbrs[cand_idx], target=frame, sym_views=self.sym_views, return_policy=False)
        n_evals += len(cand_idx)
        nbr_costs = np.full(18, 25.0, dtype=np.float32)
        nbr_costs[cand_idx] = _extract_heuristic(n_out, self.heuristic, self.quantile_q)
      else:
        n_out = evaluator.evaluate(nbrs, target=frame, sym_views=self.sym_views, return_policy=False)
        n_evals += 18
        nbr_costs = _extract_heuristic(n_out, self.heuristic, self.quantile_q)

      blended = nbr_costs - self.policy_weight * np.log(np.clip(pol, 1e-6, 1.0))
      scores = blended.copy()
      if self.avoid_same_face_first_visit and visit_idx == 0 and last_face >= 0:
        scores[3 * last_face : 3 * last_face + 3] += 1e3
      action = int(np.argsort(scores)[visit_idx])

    prefs = _softmin_prefs(blended, temp=0.25)
    return action, cur_eval, nbr_costs, prefs, float(1.0 + np.min(nbr_costs)), n_evals


# ==============================================================================
# 5. BATCHED TREE & BIDIRECTIONAL SEARCH SOLVERS
# ==============================================================================

@register_solver("beam")
class BeamSearchSolver(BaseSolver):
  """Batched GPU Beam Search with canonical pruning, deduplication, optional policy blending, and optional BFS target shell."""

  def __init__(
      self,
      *,
      beam_width: int = 512,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      policy_weight: float = 0.0,
      top_k_policy: int | None = None,
      target_shell_depth: int = 0,
      canonical_pruning: bool = True,
  ):
    self.beam_width = max(1, int(beam_width))
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)
    self.policy_weight = float(policy_weight)
    self.top_k_policy = None if top_k_policy is None else max(1, min(18, int(top_k_policy)))
    self.target_shell_depth = max(0, int(target_shell_depth))
    self.canonical_pruning = bool(canonical_pruning)

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 35,
      max_nodes: int = 200_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, frame = _resolve_frame(start, target)
    t0 = time.perf_counter()
    s_key = s.tobytes()

    if frame.matches(s):
      cur_eval = evaluator.evaluate(s, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    shell_visited: dict[bytes, tuple[bytes | None, int, int]] | None = None
    if self.target_shell_depth > 0:
      shell_visited, _, _, _ = _get_bfs_shell(frame.target, self.target_shell_depth)
      if s_key in shell_visited:
        sol_path = simplify_word(invert_word(_reconstruct_path(shell_visited, s_key)))
        cur_eval = evaluator.evaluate(frame.target, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=0, active_state=frame.target.copy(), target_state=frame.target.copy(),
            eval_out=cur_eval, path_so_far=sol_path, done=True, solved=True, status="solved",
            metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

    move_table = CANONICAL_MOVES_NP if self.canonical_pruning else NON_BT_MOVES_NP
    visited: dict[bytes, tuple[bytes | None, int, int]] = {s_key: (None, -1, 0)}
    frontier_states, frontier_keys, frontier_faces = [s], [s_key], [-1]
    frontier_pols: np.ndarray | None = None
    need_policy = (self.policy_weight > 0.0) or (self.top_k_policy is not None)
    nodes_expanded, states_evaluated = 0, 0
    best_state, best_key, best_ev = s, s_key, 20.0

    if need_policy:
      root_out = evaluator.evaluate(s, target=frame, sym_views=self.sym_views, return_policy=True)
      states_evaluated += 1
      if root_out.policy_probs is not None:
        frontier_pols = root_out.policy_probs.detach().cpu().numpy().astype(np.float32)

    for depth in range(1, int(max_steps) + 1):
      if not frontier_states or nodes_expanded >= max_nodes:
        break
      nbrs_all = expand_neighbors(np.stack(frontier_states, axis=0))
      nodes_expanded += len(frontier_states)

      cand_states, cand_keys, cand_faces, cand_log_pols = [], [], [], []
      best_sol_path: list[int] | None = None

      for i, (p_key, p_face) in enumerate(zip(frontier_keys, frontier_faces)):
        if self.top_k_policy is not None and frontier_pols is not None:
          row_p = frontier_pols[i].copy()
          if p_face >= 0:
            row_p[3 * p_face : 3 * p_face + 3] = -1.0
            if self.canonical_pruning and p_face > OPPOSITE_FACE[p_face]:
              opp_f = OPPOSITE_FACE[p_face]
              row_p[3 * opp_f : 3 * opp_f + 3] = -1.0
          valid_acts = [int(a) for a in np.argsort(-row_p)[: self.top_k_policy] if row_p[int(a)] >= 0.0]
        elif p_face >= 0:
          valid_acts = move_table[p_face]
        else:
          valid_acts = range(18)

        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          if nk in visited:
            continue
          visited[nk] = (p_key, a, depth)
          if shell_visited is not None:
            if nk in shell_visited:
              cand_sol = simplify_word(_reconstruct_path(visited, nk) + invert_word(_reconstruct_path(shell_visited, nk)))
              if best_sol_path is None or len(cand_sol) < len(best_sol_path):
                best_sol_path = cand_sol
          elif nk == frame.target_key:
            cand_sol = simplify_word(_reconstruct_path(visited, nk))
            if best_sol_path is None or len(cand_sol) < len(best_sol_path):
              best_sol_path = cand_sol
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_faces.append(a // 3)
          cand_log_pols.append(math.log(max(float(frontier_pols[i, a]), 1e-6)) if (self.policy_weight > 0.0 and frontier_pols is not None) else 0.0)

      if best_sol_path is not None:
        cur_eval = evaluator.evaluate(frame.target, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=depth, active_state=frame.target.copy(), target_state=frame.target.copy(),
            eval_out=cur_eval, chosen_action=best_sol_path[-1] if best_sol_path else None, path_so_far=best_sol_path,
            done=True, solved=True, status="solved",
            metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "frontier_size": len(frontier_states), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

      if not cand_states:
        break

      c_out = evaluator.evaluate(np.stack(cand_states, axis=0), target=frame, sym_views=self.sym_views, return_policy=need_policy)
      states_evaluated += len(cand_states)
      evs = _extract_heuristic(c_out, self.heuristic, self.quantile_q)
      scores = evs - self.policy_weight * np.asarray(cand_log_pols, dtype=np.float32)

      k_keep = min(self.beam_width, len(cand_states))
      top_idx = np.argpartition(scores, k_keep - 1)[:k_keep] if k_keep < len(cand_states) else np.arange(len(cand_states))
      top_idx = top_idx[np.argsort(scores[top_idx])]

      frontier_states = [cand_states[int(j)] for j in top_idx]
      frontier_keys = [cand_keys[int(j)] for j in top_idx]
      frontier_faces = [cand_faces[int(j)] for j in top_idx]
      frontier_pols = c_out.policy_probs.detach().cpu().numpy().astype(np.float32)[top_idx] if (need_policy and c_out.policy_probs is not None) else None

      best_idx = int(top_idx[0])
      best_state, best_key, best_ev = cand_states[best_idx], cand_keys[best_idx], float(evs[best_idx])

      done = (depth == int(max_steps)) or (nodes_expanded >= max_nodes)
      cur_eval = evaluator.evaluate(best_state, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=depth, active_state=best_state.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, path_so_far=_reconstruct_path(visited, best_key),
          done=done, solved=False, status="budget_hit" if done else "running",
          metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "frontier_size": len(frontier_states), "best_ev": best_ev, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
      )
      if done:
        return

    yield StepSnapshot(
        step=len(_reconstruct_path(visited, best_key)), active_state=best_state.copy(),
        target_state=frame.target.copy(), path_so_far=_reconstruct_path(visited, best_key),
        done=True, solved=False, status="stalled",
        metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "best_ev": best_ev, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
    )


@register_solver("bi_beam")
class BidirectionalBeamSolver(BaseSolver):
  """
  Asymmetric Meet-in-the-Middle Bidirectional Beam Search with canonical pruning & seam simplification:
    1. Builds (or fetches cached) exact canonical BFS target sphere around T up to `target_shell_depth`.
    2. Optionally expands `bwd_beam_steps` guided backward layers from the shell toward S using TargetFrame(S).
    3. Runs a full-budget forward beam from S aiming at TargetFrame(T) until colliding with the backward set.
  """

  def __init__(
      self,
      *,
      beam_width: int = 512,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      target_shell_depth: int = 3,
      bwd_beam_steps: int = 2,
      policy_weight: float = 0.0,
      canonical_pruning: bool = True,
  ):
    self.beam_width = max(1, int(beam_width))
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)
    self.target_shell_depth = max(0, int(target_shell_depth))
    self.bwd_beam_steps = max(0, int(bwd_beam_steps))
    self.policy_weight = float(policy_weight)
    self.canonical_pruning = bool(canonical_pruning)

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 32,
      max_nodes: int = 200_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, fwd_frame = _resolve_frame(start, target)
    t = fwd_frame.target
    bwd_frame = TargetFrame.from_state(s)
    t0 = time.perf_counter()
    s_key, t_key = s.tobytes(), t.tobytes()

    if s_key == t_key:
      cur_eval = evaluator.evaluate(s, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=t.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    move_table = CANONICAL_MOVES_NP if self.canonical_pruning else NON_BT_MOVES_NP
    nodes_expanded, states_evaluated = 0, 0

    # Phase 1: Exact canonical BFS target sphere around T (cached across solves sharing target T)
    shell_vis, bwd_states, bwd_keys, bwd_faces = _get_bfs_shell(t, self.target_shell_depth)
    bwd_depth = self.target_shell_depth
    if s_key in shell_vis:
      full_path = simplify_word(invert_word(_reconstruct_path(shell_vis, s_key)))
      cur_eval = evaluator.evaluate(t, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=t.copy(), target_state=t.copy(),
          eval_out=cur_eval, path_so_far=full_path, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "bwd_depth": float(bwd_depth), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
      )
      return

    bwd_visited = dict(shell_vis) if self.bwd_beam_steps > 0 else shell_vis
    bwd_best_ev = 20.0

    # Phase 2: Optional guided backward beam layers from T's shell toward S
    if self.bwd_beam_steps > 0 and bwd_states:
      if len(bwd_states) > self.beam_width:
        b0_out = evaluator.evaluate(np.stack(bwd_states, axis=0), target=bwd_frame, sym_views=self.sym_views, return_policy=False)
        states_evaluated += len(bwd_states)
        b0_evs = _extract_heuristic(b0_out, self.heuristic, self.quantile_q)
        top0 = np.argpartition(b0_evs, self.beam_width - 1)[: self.beam_width]
        top0 = top0[np.argsort(b0_evs[top0])]
        bwd_states = [bwd_states[int(j)] for j in top0]
        bwd_keys = [bwd_keys[int(j)] for j in top0]
        bwd_faces = [bwd_faces[int(j)] for j in top0]
        bwd_best_ev = float(b0_evs[int(top0[0])])

      for _bstep in range(self.bwd_beam_steps):
        if not bwd_states or nodes_expanded >= max_nodes:
          break
        bwd_depth += 1
        nbrs_b = expand_neighbors(np.stack(bwd_states, axis=0))
        nodes_expanded += len(bwd_states)
        c_states, c_keys, c_faces = [], [], []
        for i, (pk, pf) in enumerate(zip(bwd_keys, bwd_faces)):
          acts = move_table[pf] if pf >= 0 else range(18)
          for a_raw in acts:
            a = int(a_raw)
            ns = nbrs_b[i, a]
            nk = ns.tobytes()
            if nk in bwd_visited:
              continue
            bwd_visited[nk] = (pk, a, bwd_depth)
            if nk == s_key:
              full_path = simplify_word(invert_word(_reconstruct_path(bwd_visited, s_key)))
              cur_eval = evaluator.evaluate(t, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
              yield StepSnapshot(
                  step=0, active_state=t.copy(), target_state=t.copy(),
                  eval_out=cur_eval, path_so_far=full_path, done=True, solved=True, status="solved",
                  metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "bwd_depth": float(bwd_depth), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
              )
              return
            c_states.append(ns)
            c_keys.append(nk)
            c_faces.append(a // 3)

        if not c_states:
          break
        if _bstep + 1 < self.bwd_beam_steps:
          b_out = evaluator.evaluate(np.stack(c_states, axis=0), target=bwd_frame, sym_views=self.sym_views, return_policy=False)
          states_evaluated += len(c_states)
          b_evs = _extract_heuristic(b_out, self.heuristic, self.quantile_q)
          k_keep = min(self.beam_width, len(c_states))
          top_b = np.argpartition(b_evs, k_keep - 1)[:k_keep] if k_keep < len(c_states) else np.arange(len(c_states))
          top_b = top_b[np.argsort(b_evs[top_b])]
          bwd_states = [c_states[int(j)] for j in top_b]
          bwd_keys = [c_keys[int(j)] for j in top_b]
          bwd_faces = [c_faces[int(j)] for j in top_b]
          bwd_best_ev = float(b_evs[int(top_b[0])])

    # Phase 3: Full-budget forward beam from S into bwd_visited (shell + guided backward funnel)
    fwd_visited: dict[bytes, tuple[bytes | None, int, int]] = {s_key: (None, -1, 0)}
    fwd_states, fwd_keys, fwd_faces = [s], [s_key], [-1]
    fwd_pols: np.ndarray | None = None
    need_policy = self.policy_weight > 0.0
    if need_policy:
      r_out = evaluator.evaluate(s, target=fwd_frame, sym_views=self.sym_views, return_policy=True)
      states_evaluated += 1
      if r_out.policy_probs is not None:
        fwd_pols = r_out.policy_probs.detach().cpu().numpy().astype(np.float32)

    best_fwd_state, best_fwd_key, fwd_best_ev = s, s_key, 20.0
    fwd_depth = 0

    for step in range(1, int(max_steps) + 1):
      if not fwd_states or nodes_expanded >= max_nodes:
        break
      fwd_depth = step
      nbrs_all = expand_neighbors(np.stack(fwd_states, axis=0))
      nodes_expanded += len(fwd_states)

      cand_states, cand_keys, cand_faces, cand_log_pols = [], [], [], []
      best_meet_key: bytes | None = None
      best_full_path: list[int] | None = None

      for i, (p_key, p_face) in enumerate(zip(fwd_keys, fwd_faces)):
        valid_acts = move_table[p_face] if p_face >= 0 else range(18)
        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          if nk in fwd_visited:
            continue
          fwd_visited[nk] = (p_key, a, fwd_depth)
          if nk in bwd_visited:
            cand_full = simplify_word(_reconstruct_path(fwd_visited, nk) + invert_word(_reconstruct_path(bwd_visited, nk)))
            if best_full_path is None or len(cand_full) < len(best_full_path):
              best_full_path, best_meet_key = cand_full, nk
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_faces.append(a // 3)
          cand_log_pols.append(math.log(max(float(fwd_pols[i, a]), 1e-6)) if (need_policy and fwd_pols is not None) else 0.0)

      if best_full_path is not None and best_meet_key is not None:
        cur_eval = evaluator.evaluate(t, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=step, active_state=t.copy(), target_state=t.copy(),
            eval_out=cur_eval, chosen_action=best_full_path[-1] if best_full_path else None, path_so_far=best_full_path,
            done=True, solved=True, status="solved",
            metrics={
                "nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated,
                "fwd_depth": float(fwd_depth), "bwd_depth": float(bwd_visited[best_meet_key][2]),
                "bwd_visited": float(len(bwd_visited)), "best_ev": 0.0,
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            },
        )
        return

      if not cand_states:
        break

      c_out = evaluator.evaluate(np.stack(cand_states, axis=0), target=fwd_frame, sym_views=self.sym_views, return_policy=need_policy)
      states_evaluated += len(cand_states)
      evs = _extract_heuristic(c_out, self.heuristic, self.quantile_q)
      scores = evs - self.policy_weight * np.asarray(cand_log_pols, dtype=np.float32)

      k_keep = min(self.beam_width, len(cand_states))
      top_idx = np.argpartition(scores, k_keep - 1)[:k_keep] if k_keep < len(cand_states) else np.arange(len(cand_states))
      top_idx = top_idx[np.argsort(scores[top_idx])]

      fwd_states = [cand_states[int(j)] for j in top_idx]
      fwd_keys = [cand_keys[int(j)] for j in top_idx]
      fwd_faces = [cand_faces[int(j)] for j in top_idx]
      fwd_pols = c_out.policy_probs.detach().cpu().numpy().astype(np.float32)[top_idx] if (need_policy and c_out.policy_probs is not None) else None

      best_idx = int(top_idx[0])
      best_fwd_state, best_fwd_key, fwd_best_ev = cand_states[best_idx], cand_keys[best_idx], float(evs[best_idx])

      done = (step == int(max_steps)) or (nodes_expanded >= max_nodes)
      cur_eval = evaluator.evaluate(best_fwd_state, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=step, active_state=best_fwd_state.copy(), target_state=t.copy(),
          eval_out=cur_eval, path_so_far=_reconstruct_path(fwd_visited, best_fwd_key),
          done=done, solved=False, status="budget_hit" if done else "running",
          metrics={
              "nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated,
              "fwd_depth": float(fwd_depth), "bwd_depth": float(bwd_depth),
              "bwd_visited": float(len(bwd_visited)), "fwd_best_ev": fwd_best_ev,
              "bwd_best_ev": bwd_best_ev, "best_ev": fwd_best_ev,
              "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
          },
      )
      if done:
        return

    yield StepSnapshot(
        step=fwd_depth, active_state=best_fwd_state.copy(), target_state=t.copy(),
        path_so_far=_reconstruct_path(fwd_visited, best_fwd_key),
        done=True, solved=False, status="stalled",
        metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
    )


@register_solver("astar")
class BatchWeightedAStarSolver(BaseSolver):
  """DeepCubeA-style Batch Weighted A* minimizing f(s) = g(s) + heuristic_weight * h(s) with canonical pruning."""

  def __init__(
      self,
      *,
      batch_size: int = 512,
      heuristic_weight: float = 3.0,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      target_shell_depth: int = 0,
      canonical_pruning: bool = True,
  ):
    self.batch_size = max(1, int(batch_size))
    self.heuristic_weight = float(heuristic_weight)
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)
    self.target_shell_depth = max(0, int(target_shell_depth))
    self.canonical_pruning = bool(canonical_pruning)

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 500,
      max_nodes: int = 200_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, frame = _resolve_frame(start, target)
    t0 = time.perf_counter()
    s_key = s.tobytes()

    if frame.matches(s):
      cur_eval = evaluator.evaluate(s, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    shell_visited: dict[bytes, tuple[bytes | None, int, int]] | None = None
    if self.target_shell_depth > 0:
      shell_visited, _, _, _ = _get_bfs_shell(frame.target, self.target_shell_depth)
      if s_key in shell_visited:
        sol_path = simplify_word(invert_word(_reconstruct_path(shell_visited, s_key)))
        cur_eval = evaluator.evaluate(frame.target, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=0, active_state=frame.target.copy(), target_state=frame.target.copy(),
            eval_out=cur_eval, path_so_far=sol_path, done=True, solved=True, status="solved",
            metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

    move_table = CANONICAL_MOVES_NP if self.canonical_pruning else NON_BT_MOVES_NP
    root_h = float(_extract_heuristic(evaluator.evaluate(s, target=frame, sym_views=self.sym_views, return_policy=False), self.heuristic, self.quantile_q)[0])
    visited: dict[bytes, tuple[bytes | None, int, int]] = {s_key: (None, -1, 0)}
    tie = 0
    heap: list[tuple[float, float, int, int, int, bytes, np.ndarray]] = [(self.heuristic_weight * root_h, root_h, tie, 0, -1, s_key, s)]
    nodes_expanded, states_evaluated = 0, 1
    best_state, best_key, best_h = s, s_key, root_h

    for it in range(1, int(max_steps) + 1):
      if not heap or nodes_expanded >= max_nodes:
        break

      pop_states, pop_keys, pop_gs, pop_faces = [], [], [], []
      while heap and len(pop_states) < self.batch_size:
        _, h_val, _, g_val, l_face, key, st = heapq.heappop(heap)
        if visited[key][2] < g_val:
          continue
        pop_states.append(st)
        pop_keys.append(key)
        pop_gs.append(g_val)
        pop_faces.append(l_face)
        if h_val < best_h:
          best_h, best_state, best_key = h_val, st, key

      if not pop_states:
        break

      nbrs_all = expand_neighbors(np.stack(pop_states, axis=0))
      nodes_expanded += len(pop_states)
      cand_states, cand_keys, cand_gs, cand_faces = [], [], [], []
      best_sol_path: list[int] | None = None

      for i, (p_key, p_g, p_face) in enumerate(zip(pop_keys, pop_gs, pop_faces)):
        ng = p_g + 1
        valid_acts = move_table[p_face] if p_face >= 0 else range(18)
        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          prev = visited.get(nk)
          if prev is not None and prev[2] <= ng:
            continue
          visited[nk] = (p_key, a, ng)
          if shell_visited is not None:
            if nk in shell_visited:
              cand_sol = simplify_word(_reconstruct_path(visited, nk) + invert_word(_reconstruct_path(shell_visited, nk)))
              if best_sol_path is None or len(cand_sol) < len(best_sol_path):
                best_sol_path = cand_sol
          elif nk == frame.target_key:
            cand_sol = simplify_word(_reconstruct_path(visited, nk))
            if best_sol_path is None or len(cand_sol) < len(best_sol_path):
              best_sol_path = cand_sol
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_gs.append(ng)
          cand_faces.append(a // 3)

      if best_sol_path is not None:
        cur_eval = evaluator.evaluate(frame.target, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=it, active_state=frame.target.copy(), target_state=frame.target.copy(),
            eval_out=cur_eval, chosen_action=best_sol_path[-1] if best_sol_path else None, path_so_far=best_sol_path,
            done=True, solved=True, status="solved",
            metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "open_size": float(len(heap)), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

      if cand_states:
        c_out = evaluator.evaluate(np.stack(cand_states, axis=0), target=frame, sym_views=self.sym_views, return_policy=False)
        states_evaluated += len(cand_states)
        hs = _extract_heuristic(c_out, self.heuristic, self.quantile_q)
        for ns, nk, ng, nf, h_val in zip(cand_states, cand_keys, cand_gs, cand_faces, hs):
          h_f = float(h_val)
          tie += 1
          heapq.heappush(heap, (ng + self.heuristic_weight * h_f, h_f, tie, ng, nf, nk, ns))
          if h_f < best_h:
            best_h, best_state, best_key = h_f, ns, nk

      done = (it == int(max_steps)) or (nodes_expanded >= max_nodes) or (not heap)
      cur_eval = evaluator.evaluate(best_state, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=it, active_state=best_state.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, path_so_far=_reconstruct_path(visited, best_key),
          done=done, solved=False, status="budget_hit" if done else "running",
          metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "open_size": float(len(heap)), "best_ev": best_h, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
      )
      if done:
        return


# ==============================================================================
# 6. ALPHAZERO-STYLE PUCT MCTS SOLVER (STEPPABLE + SELF-PLAY TARGETS)
# ==============================================================================

class _MCTSNode:
  __slots__ = ("state", "state_key", "parent", "action_from_parent", "last_face",
               "v_init", "priors", "N", "W", "M", "inflight", "children", "expanded")

  def __init__(self, state: np.ndarray, parent: "_MCTSNode | None" = None, action_from_parent: int = -1):
    self.state = state
    self.state_key = state.tobytes()
    self.parent = parent
    self.action_from_parent = action_from_parent
    self.last_face = -1 if action_from_parent < 0 else (action_from_parent // 3)
    self.v_init: float = 0.0
    self.priors: np.ndarray = np.full(18, 1.0 / 18.0, dtype=np.float32)
    self.N: np.ndarray = np.zeros(18, dtype=np.int32)
    self.W: np.ndarray = np.zeros(18, dtype=np.float64)
    self.M: np.ndarray = np.full(18, -1e9, dtype=np.float64)
    self.inflight: np.ndarray = np.zeros(18, dtype=np.int32)
    self.children: dict[int, _MCTSNode] = {}
    self.expanded: bool = False


@register_solver("mcts")
class MCTSSolver(BaseSolver):
  """
  Single-player AlphaZero PUCT MCTS with:
    - Deterministic max-value (or mix/mean) backups so dead-end exploration never ruins a winning branch
    - Clean in-flight virtual-loss counters (never corrupts W or M)
    - Cached winning-suffix playback once any simulation discovers the target (or optional BFS shell)
    - Root loop protection to prevent 2-cycles on deep outer-shell states
  """

  def __init__(
      self,
      *,
      sims_per_move: int = 128,
      batch_leaves: int = 32,
      c_puct: float = 1.5,
      virtual_loss: float = 1.0,
      backup_mode: str = "max",
      sym_views: int | None = 4,
      root_sym_views: int | None = 12,
      target_shell_depth: int = 2,
      temperature: float = 0.0,
      dirichlet_alpha: float = 0.0,
      dirichlet_eps: float = 0.25,
      max_rollout_depth: int = 24,
      seed: int | None = None,
  ):
    if backup_mode not in ("max", "mix", "mean"):
      raise ValueError(f"Unknown backup_mode '{backup_mode}'. Use 'max', 'mix', or 'mean'.")
    self.sims_per_move = max(1, int(sims_per_move))
    self.batch_leaves = max(1, int(batch_leaves))
    self.c_puct = float(c_puct)
    self.virtual_loss = float(virtual_loss)
    self.backup_mode = backup_mode
    self.sym_views = sym_views
    self.root_sym_views = root_sym_views
    self.target_shell_depth = max(0, int(target_shell_depth))
    self.temperature = float(temperature)
    self.dirichlet_alpha = float(dirichlet_alpha)
    self.dirichlet_eps = float(dirichlet_eps)
    self.max_rollout_depth = max(1, int(max_rollout_depth))
    self._rng = np.random.default_rng(seed)

  def _expand_node(self, node: _MCTSNode, ev: float, policy: np.ndarray | None) -> None:
    node.v_init = -float(ev)
    p = np.full(18, 1.0 / 18.0, dtype=np.float32) if policy is None else policy.astype(np.float32).copy()
    if node.last_face >= 0:
      p[3 * node.last_face : 3 * node.last_face + 3] = 0.0
    s = float(p.sum())
    node.priors = (p / s) if s > 1e-8 else np.full(18, 1.0 / 18.0, dtype=np.float32)
    node.expanded = True

  def _action_q(self, node: _MCTSNode) -> np.ndarray:
    has_n = node.N > 0
    mean_q = np.where(has_n, node.W / np.maximum(node.N, 1), node.v_init - 1.0)
    if self.backup_mode == "mean":
      return mean_q
    max_q = np.where(has_n, node.M, node.v_init - 1.0)
    if self.backup_mode == "max":
      return max_q
    return 0.5 * max_q + 0.5 * mean_q

  def _select_action(self, node: _MCTSNode) -> int:
    n_eff = node.N + node.inflight
    sqrt_n = math.sqrt(float(n_eff.sum()) + 1.0)
    q_vals = self._action_q(node)
    scores = (
        (q_vals - node.v_init)
        + self.c_puct * node.priors * (sqrt_n / (1.0 + n_eff))
        - self.virtual_loss * node.inflight
    )
    if node.last_face >= 0:
      scores[3 * node.last_face : 3 * node.last_face + 3] = -1e9
    return int(np.argmax(scores))

  def _backup_trace(self, trace: list[tuple[_MCTSNode, int]], leaf_v: float) -> None:
    v = float(leaf_v)
    for nd, act in reversed(trace):
      v -= 1.0
      nd.inflight[act] -= 1
      nd.N[act] += 1
      nd.W[act] += v
      if v > nd.M[act]:
        nd.M[act] = v

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 60,
      max_nodes: int = 100_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, frame = _resolve_frame(start, target)
    t0 = time.perf_counter()
    s_key = s.tobytes()

    if frame.matches(s):
      cur_eval = evaluator.evaluate(s, target=frame, sym_views=self.root_sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    shell_visited: dict[bytes, tuple[bytes | None, int, int]] | None = None
    planned_suffix: list[int] | None = None
    if self.target_shell_depth > 0:
      shell_visited, _, _, _ = _get_bfs_shell(frame.target, self.target_shell_depth)
      if s_key in shell_visited:
        planned_suffix = invert_word(_reconstruct_path(shell_visited, s_key))

    root = _MCTSNode(s.copy())
    root_eval = evaluator.evaluate(root.state, target=frame, sym_views=self.root_sym_views, return_policy=True, return_diagnostics=emit_internals)
    states_evaluated, nodes_expanded = 1, 0
    self._expand_node(root, float(root_eval.cost_to_go[0].item()), None if root_eval.policy_probs is None else root_eval.policy_probs[0].detach().cpu().numpy())

    path: list[int] = []
    rec_states: list[np.ndarray] = [s.copy()]
    rec_policies: list[np.ndarray] = []
    rec_values: list[float] = []
    rec_stalls: list[bool] = []
    visited_root_keys: dict[bytes, int] = {s_key: 1}

    for step in range(1, int(max_steps) + 1):
      if nodes_expanded >= max_nodes and not planned_suffix:
        break

      # Free 1-step goal check
      root_nbrs = expand_neighbors(root.state)[0]
      goal_hits = frame.matches(root_nbrs)
      if np.any(goal_hits):
        act = int(np.argmax(goal_hits))
        path.append(act)
        cur_state = root_nbrs[act].copy()
        pol_1h = np.zeros(18, dtype=np.float32)
        pol_1h[act] = 1.0
        if record_training_data:
          rec_policies.append(pol_1h)
          rec_values.append(1.0)
          rec_stalls.append(False)
          rec_states.append(cur_state.copy())
          self._last_trajectory = Trajectory(
              start_state=s.copy(), target_state=frame.target.copy(),
              states=np.stack(rec_states, axis=0), actions=np.asarray(path, dtype=np.uint8),
              solved=True, search_policies=np.stack(rec_policies, axis=0),
              search_values=np.arange(len(path), 0, -1, dtype=np.float32),
              stall_mask=np.asarray(rec_stalls, dtype=bool),
              solver_name=self.name, evaluator_id=evaluator.evaluator_id, nodes_expanded=nodes_expanded,
          )
        yield StepSnapshot(
            step=step, active_state=cur_state, target_state=frame.target.copy(),
            eval_out=root_eval if emit_internals else None, move_prefs=pol_1h,
            chosen_action=act, path_so_far=list(path), done=True, solved=True, status="solved",
            metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

      sims_done = 0
      if planned_suffix:
        action = planned_suffix.pop(0)
        visit_pol = np.zeros(18, dtype=np.float32)
        visit_pol[action] = 1.0
        root_backed_v = -float(len(planned_suffix) + 1)
      else:
        if self.dirichlet_alpha > 0.0:
          valid = root.priors > 0
          noise = np.zeros(18, dtype=np.float32)
          noise[valid] = self._rng.dirichlet(np.full(int(valid.sum()), self.dirichlet_alpha)).astype(np.float32)
          root.priors = (1.0 - self.dirichlet_eps) * root.priors + self.dirichlet_eps * noise

        best_discovered: list[int] | None = None
        while sims_done < self.sims_per_move and nodes_expanded < max_nodes:
          batch_n = min(self.batch_leaves, self.sims_per_move - sims_done)
          pending_leaves: list[tuple[list[tuple[_MCTSNode, int]], _MCTSNode]] = []
          terminal_trajs: list[tuple[list[tuple[_MCTSNode, int]], float]] = []

          for _ in range(batch_n):
            node = root
            trace: list[tuple[_MCTSNode, int]] = []
            seen_rollout: set[bytes] = {root.state_key}
            for _d in range(self.max_rollout_depth):
              act = self._select_action(node)
              node.inflight[act] += 1
              trace.append((node, act))

              child = node.children.get(act)
              if child is None:
                child = _MCTSNode(apply_action(node.state, act), parent=node, action_from_parent=act)
                node.children[act] = child

              if shell_visited is not None and child.state_key in shell_visited:
                rem = shell_visited[child.state_key][2]
                cand_sol = [a for _, a in trace] + invert_word(_reconstruct_path(shell_visited, child.state_key))
                if best_discovered is None or len(cand_sol) < len(best_discovered):
                  best_discovered = cand_sol
                terminal_trajs.append((trace, -float(rem)))
                break
              if child.state_key == frame.target_key:
                cand_sol = [a for _, a in trace]
                if best_discovered is None or len(cand_sol) < len(best_discovered):
                  best_discovered = cand_sol
                terminal_trajs.append((trace, 0.0))
                break
              if child.state_key in seen_rollout:
                terminal_trajs.append((trace, -25.0))
                break
              seen_rollout.add(child.state_key)
              if not child.expanded:
                pending_leaves.append((trace, child))
                break
              node = child
            else:
              terminal_trajs.append((trace, node.v_init))

          for trace, leaf_v in terminal_trajs:
            self._backup_trace(trace, leaf_v)

          if pending_leaves:
            l_out = evaluator.evaluate(np.stack([leaf.state for _, leaf in pending_leaves], axis=0), target=frame, sym_views=self.sym_views, return_policy=True)
            states_evaluated += len(pending_leaves)
            nodes_expanded += len(pending_leaves)
            l_evs = l_out.cost_to_go.detach().cpu().numpy()
            l_pols = None if l_out.policy_probs is None else l_out.policy_probs.detach().cpu().numpy()
            for idx_l, (trace, leaf) in enumerate(pending_leaves):
              ev_val = float(l_evs[idx_l])
              if not leaf.expanded:
                self._expand_node(leaf, ev_val, None if l_pols is None else l_pols[idx_l])
              self._backup_trace(trace, -ev_val)

          sims_done += batch_n
          if best_discovered is not None:
            break

        visits = root.N.astype(np.float32)
        v_sum = float(visits.sum())
        visit_pol = (visits / v_sum) if v_sum > 0 else root.priors.copy()
        q_root = self._action_q(root)
        root_backed_v = float(np.max(q_root[root.N > 0])) if np.any(root.N > 0) else root.v_init

        if best_discovered is not None:
          action = best_discovered[0]
          planned_suffix = best_discovered[1:]
        elif self.temperature > 1e-4 and v_sum > 0:
          lv = np.log(np.clip(visits, 1e-12, None)) / self.temperature
          pv = np.exp(lv - np.max(lv))
          action = int(self._rng.choice(18, p=pv / pv.sum()))
        else:
          nbr_keys = [root_nbrs[a].tobytes() for a in range(18)]
          revisit_pen = np.array([visited_root_keys.get(k, 0) for k in nbr_keys], dtype=np.float64)
          if self.backup_mode in ("max", "mix") and np.any(root.N > 0):
            base_score = np.where(root.N > 0, q_root + 1e-4 * visits, -1e6)
          else:
            base_score = visits.astype(np.float64) if v_sum > 0 else root.priors.astype(np.float64)
          if root.last_face >= 0:
            base_score[3 * root.last_face : 3 * root.last_face + 3] -= 50.0
          base_score = base_score - 100.0 * revisit_pen
          action = int(np.argmax(base_score))

      next_root = root.children.get(action) or _MCTSNode(apply_action(root.state, action), action_from_parent=action)
      next_root.parent = None
      root = next_root
      path.append(action)

      is_revisit = root.state_key in visited_root_keys
      visited_root_keys[root.state_key] = visited_root_keys.get(root.state_key, 0) + 1
      if record_training_data:
        rec_policies.append(visit_pol)
        rec_values.append(max(0.0, -root_backed_v))
        rec_stalls.append(is_revisit)
        rec_states.append(root.state.copy())

      solved = bool(frame.matches(root.state))
      done = solved or (step == int(max_steps)) or (nodes_expanded >= max_nodes and not planned_suffix)
      status = "solved" if solved else ("budget_hit" if done else "running")

      if (not done and not planned_suffix and (not root.expanded or emit_internals)) or (done and emit_internals):
        root_eval = evaluator.evaluate(root.state, target=frame, sym_views=self.root_sym_views, return_policy=True, return_diagnostics=emit_internals)
        states_evaluated += 1
        if not root.expanded:
          self._expand_node(root, float(root_eval.cost_to_go[0].item()), None if root_eval.policy_probs is None else root_eval.policy_probs[0].detach().cpu().numpy())

      if done and record_training_data:
        vals = np.arange(len(path), 0, -1, dtype=np.float32) if solved else np.asarray(rec_values, dtype=np.float32)
        self._last_trajectory = Trajectory(
            start_state=s.copy(), target_state=frame.target.copy(),
            states=np.stack(rec_states, axis=0), actions=np.asarray(path, dtype=np.uint8),
            solved=solved, search_policies=np.stack(rec_policies, axis=0),
            search_values=vals, stall_mask=np.asarray(rec_stalls, dtype=bool),
            solver_name=self.name, evaluator_id=evaluator.evaluator_id, nodes_expanded=nodes_expanded,
        )

      yield StepSnapshot(
          step=step, active_state=root.state.copy(), target_state=frame.target.copy(),
          eval_out=root_eval if emit_internals else None, move_prefs=visit_pol,
          chosen_action=action, path_so_far=list(path), done=done, solved=solved, status=status,
          metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "best_ev": max(0.0, -root_backed_v), "root_sims": float(sims_done), "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
      )
      if done:
        return


# ==============================================================================
# 7. GENERIC REVERSE SOLVER WRAPPER & BUILDER
# ==============================================================================

class ReverseSolver(BaseSolver):
  """Runs any BaseSolver backwards from Target -> Start and returns the simplified inverted solution."""

  def __init__(self, inner: BaseSolver):
    self.inner = inner
    self.name = f"reverse({inner.name})"

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 250,
      max_nodes: int = 100_000,
      emit_internals: bool = False,
      record_training_data: bool = False,
  ) -> Iterator[StepSnapshot]:
    s, frame = _resolve_frame(start, target)
    rev_target = TargetFrame.from_state(s)
    for snap in self.inner.iter_steps(
        frame.target, rev_target, evaluator,
        max_steps=max_steps, max_nodes=max_nodes,
        emit_internals=emit_internals, record_training_data=False,
    ):
      fwd_path = simplify_word(invert_word(snap.path_so_far)) if snap.solved else list(snap.path_so_far)
      yield StepSnapshot(
          step=snap.step,
          active_state=frame.target.copy() if snap.solved else snap.active_state.copy(),
          target_state=frame.target.copy(),
          eval_out=snap.eval_out,
          neighbor_costs=snap.neighbor_costs,
          move_prefs=snap.move_prefs,
          chosen_action=snap.chosen_action,
          path_so_far=fwd_path,
          done=snap.done,
          solved=snap.solved,
          status=snap.status,
          metrics=snap.metrics,
      )


def build_solver(name: str, **kwargs: Any) -> BaseSolver:
  """Constructs a registered solver by name (supports 'reverse:<name>' prefix)."""
  if name.startswith("reverse:"):
    return ReverseSolver(build_solver(name[len("reverse:"):], **kwargs))
  if name not in SOLVER_REGISTRY:
    raise ValueError(f"Unknown solver '{name}'. Available: {sorted(SOLVER_REGISTRY)}")
  return SOLVER_REGISTRY[name](**kwargs)
