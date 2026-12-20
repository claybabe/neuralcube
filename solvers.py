# 2026 - copyright - all rights reserved - clayton thomas baber

from __future__ import annotations

import heapq
import math
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

import numpy as np
import torch

from cube_ops import (
    NON_BT_MOVES_NP,
    TargetFrame,
    apply_action,
    apply_word,
    as_state_u8,
    expand_neighbors,
    invert_word,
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
  """Batched GPU Beam Search with deduplication and optional policy blending."""

  def __init__(
      self,
      *,
      beam_width: int = 512,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
      policy_weight: float = 0.0,
      top_k_policy: int | None = None,
  ):
    self.beam_width = max(1, int(beam_width))
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)
    self.policy_weight = float(policy_weight)
    self.top_k_policy = None if top_k_policy is None else max(1, min(18, int(top_k_policy)))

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
      for i, (p_key, p_face) in enumerate(zip(frontier_keys, frontier_faces)):
        if self.top_k_policy is not None and frontier_pols is not None:
          row_p = frontier_pols[i].copy()
          if p_face >= 0:
            row_p[3 * p_face : 3 * p_face + 3] = -1.0
          valid_acts = np.argsort(-row_p)[: self.top_k_policy]
        elif p_face >= 0:
          valid_acts = NON_BT_MOVES_NP[p_face]
        else:
          valid_acts = range(18)

        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          if nk in visited:
            continue
          visited[nk] = (p_key, a, depth)
          if nk == frame.target_key:
            sol_path = _reconstruct_path(visited, nk)
            cur_eval = evaluator.evaluate(ns, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
            yield StepSnapshot(
                step=depth, active_state=ns.copy(), target_state=frame.target.copy(),
                eval_out=cur_eval, chosen_action=a, path_so_far=sol_path,
                done=True, solved=True, status="solved",
                metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "frontier_size": len(frontier_states), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
            )
            return
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_faces.append(a // 3)
          cand_log_pols.append(math.log(max(float(frontier_pols[i, a]), 1e-6)) if (self.policy_weight > 0.0 and frontier_pols is not None) else 0.0)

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
  Meet-in-the-middle Bidirectional Beam Search using dual TargetFrames:
    Forward frontier:  S -> TargetFrame(T)
    Backward frontier: T -> TargetFrame(S)
  """

  def __init__(
      self,
      *,
      beam_width: int = 512,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
  ):
    self.beam_width = max(1, int(beam_width))
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)

  def iter_steps(
      self,
      start: np.ndarray | Sequence[int],
      target: TargetFrame | np.ndarray | Sequence[int] | None,
      evaluator: CubeEvaluator,
      *,
      max_steps: int = 30,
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

    fwd_visited: dict[bytes, tuple[bytes | None, int, int]] = {s_key: (None, -1, 0)}
    bwd_visited: dict[bytes, tuple[bytes | None, int, int]] = {t_key: (None, -1, 0)}
    fwd_states, fwd_keys, fwd_faces = [s], [s_key], [-1]
    bwd_states, bwd_keys, bwd_faces = [t], [t_key], [-1]
    fwd_depth, bwd_depth = 0, 0
    fwd_best_ev, bwd_best_ev = 20.0, 20.0
    best_fwd_state, best_fwd_key = s, s_key
    nodes_expanded, states_evaluated = 0, 0

    for step in range(1, int(max_steps) + 1):
      if nodes_expanded >= max_nodes or (not fwd_states and not bwd_states):
        break

      expand_fwd = (step % 2 == 1 and bool(fwd_states)) or (not bwd_states)
      if expand_fwd:
        fwd_depth += 1
        cur_states, cur_keys, cur_faces = fwd_states, fwd_keys, fwd_faces
        own_visited, other_visited, cur_frame, cur_depth = fwd_visited, bwd_visited, fwd_frame, fwd_depth
      else:
        bwd_depth += 1
        cur_states, cur_keys, cur_faces = bwd_states, bwd_keys, bwd_faces
        own_visited, other_visited, cur_frame, cur_depth = bwd_visited, fwd_visited, bwd_frame, bwd_depth

      nbrs_all = expand_neighbors(np.stack(cur_states, axis=0))
      nodes_expanded += len(cur_states)

      cand_states, cand_keys, cand_faces = [], [], []
      best_meet_key: bytes | None = None
      best_meet_len = 10**9

      for i, (p_key, p_face) in enumerate(zip(cur_keys, cur_faces)):
        valid_acts = NON_BT_MOVES_NP[p_face] if p_face >= 0 else range(18)
        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          if nk in own_visited:
            continue
          own_visited[nk] = (p_key, a, cur_depth)
          if nk in other_visited:
            total_len = cur_depth + other_visited[nk][2]
            if total_len < best_meet_len:
              best_meet_len, best_meet_key = total_len, nk
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_faces.append(a // 3)

      if best_meet_key is not None:
        full_path = _reconstruct_path(fwd_visited, best_meet_key) + invert_word(_reconstruct_path(bwd_visited, best_meet_key))
        cur_eval = evaluator.evaluate(t, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
        yield StepSnapshot(
            step=step, active_state=t.copy(), target_state=t.copy(),
            eval_out=cur_eval, path_so_far=full_path, done=True, solved=True, status="solved",
            metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "fwd_depth": float(fwd_depth), "bwd_depth": float(bwd_depth), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
        )
        return

      if cand_states:
        c_out = evaluator.evaluate(np.stack(cand_states, axis=0), target=cur_frame, sym_views=self.sym_views, return_policy=False)
        states_evaluated += len(cand_states)
        evs = _extract_heuristic(c_out, self.heuristic, self.quantile_q)
        k_keep = min(self.beam_width, len(cand_states))
        top_idx = np.argpartition(evs, k_keep - 1)[:k_keep] if k_keep < len(cand_states) else np.arange(len(cand_states))
        top_idx = top_idx[np.argsort(evs[top_idx])]
        next_states = [cand_states[int(j)] for j in top_idx]
        next_keys = [cand_keys[int(j)] for j in top_idx]
        next_faces = [cand_faces[int(j)] for j in top_idx]
        side_best_ev = float(evs[int(top_idx[0])])
      else:
        next_states, next_keys, next_faces, side_best_ev = [], [], [], 20.0

      if expand_fwd:
        fwd_states, fwd_keys, fwd_faces, fwd_best_ev = next_states, next_keys, next_faces, side_best_ev
        if fwd_states:
          best_fwd_state, best_fwd_key = fwd_states[0], fwd_keys[0]
      else:
        bwd_states, bwd_keys, bwd_faces, bwd_best_ev = next_states, next_keys, next_faces, side_best_ev

      done = (step == int(max_steps)) or (nodes_expanded >= max_nodes)
      cur_eval = evaluator.evaluate(best_fwd_state, target=fwd_frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=step, active_state=best_fwd_state.copy(), target_state=t.copy(),
          eval_out=cur_eval, path_so_far=_reconstruct_path(fwd_visited, best_fwd_key),
          done=done, solved=False, status="budget_hit" if done else "running",
          metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "fwd_depth": float(fwd_depth), "bwd_depth": float(bwd_depth), "fwd_best_ev": fwd_best_ev, "bwd_best_ev": bwd_best_ev, "best_ev": min(fwd_best_ev, bwd_best_ev), "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
      )
      if done:
        return

    yield StepSnapshot(
        step=fwd_depth + bwd_depth, active_state=best_fwd_state.copy(), target_state=t.copy(),
        path_so_far=_reconstruct_path(fwd_visited, best_fwd_key),
        done=True, solved=False, status="stalled",
        metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
    )


@register_solver("astar")
class BatchWeightedAStarSolver(BaseSolver):
  """DeepCubeA-style Batch Weighted A* minimizing f(s) = g(s) + heuristic_weight * h(s)."""

  def __init__(
      self,
      *,
      batch_size: int = 256,
      heuristic_weight: float = 1.25,
      sym_views: int | None = 4,
      heuristic: str = "ev",
      quantile_q: float = 0.25,
  ):
    self.batch_size = max(1, int(batch_size))
    self.heuristic_weight = float(heuristic_weight)
    self.sym_views = sym_views
    self.heuristic = heuristic
    self.quantile_q = float(quantile_q)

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

      for i, (p_key, p_g, p_face) in enumerate(zip(pop_keys, pop_gs, pop_faces)):
        ng = p_g + 1
        valid_acts = NON_BT_MOVES_NP[p_face] if p_face >= 0 else range(18)
        for a_raw in valid_acts:
          a = int(a_raw)
          ns = nbrs_all[i, a]
          nk = ns.tobytes()
          prev = visited.get(nk)
          if prev is not None and prev[2] <= ng:
            continue
          visited[nk] = (p_key, a, ng)
          if nk == frame.target_key:
            sol_path = _reconstruct_path(visited, nk)
            cur_eval = evaluator.evaluate(ns, target=frame, sym_views=self.sym_views, return_diagnostics=emit_internals) if emit_internals else None
            yield StepSnapshot(
                step=it, active_state=ns.copy(), target_state=frame.target.copy(),
                eval_out=cur_eval, chosen_action=a, path_so_far=sol_path,
                done=True, solved=True, status="solved",
                metrics={"nodes_expanded": nodes_expanded, "states_evaluated": states_evaluated, "open_size": float(len(heap)), "best_ev": 0.0, "elapsed_ms": (time.perf_counter() - t0) * 1000.0},
            )
            return
          cand_states.append(ns)
          cand_keys.append(nk)
          cand_gs.append(ng)
          cand_faces.append(a // 3)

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
               "v_init", "priors", "N", "W", "children", "expanded")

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
    self.children: dict[int, _MCTSNode] = {}
    self.expanded: bool = False


@register_solver("mcts")
class MCTSSolver(BaseSolver):
  """AlphaZero-style PUCT MCTS with virtual-loss batched leaf eval and subtree reuse."""

  def __init__(
      self,
      *,
      sims_per_move: int = 128,
      batch_leaves: int = 16,
      c_puct: float = 1.5,
      virtual_loss: float = 1.0,
      sym_views: int | None = 4,
      root_sym_views: int | None = 12,
      temperature: float = 0.0,
      dirichlet_alpha: float = 0.0,
      dirichlet_eps: float = 0.25,
      max_rollout_depth: int = 24,
      seed: int | None = None,
  ):
    self.sims_per_move = max(1, int(sims_per_move))
    self.batch_leaves = max(1, int(batch_leaves))
    self.c_puct = float(c_puct)
    self.virtual_loss = float(virtual_loss)
    self.sym_views = sym_views
    self.root_sym_views = root_sym_views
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

  def _select_action(self, node: _MCTSNode) -> int:
    sqrt_n = math.sqrt(float(node.N.sum()) + 1.0)
    q_vals = np.where(node.N > 0, node.W / np.maximum(node.N, 1), node.v_init - 1.0)
    scores = (q_vals - node.v_init) + self.c_puct * node.priors * (sqrt_n / (1.0 + node.N))
    if node.last_face >= 0:
      scores[3 * node.last_face : 3 * node.last_face + 3] = -1e9
    return int(np.argmax(scores))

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

    if frame.matches(s):
      cur_eval = evaluator.evaluate(s, target=frame, sym_views=self.root_sym_views, return_diagnostics=emit_internals) if emit_internals else None
      yield StepSnapshot(
          step=0, active_state=s.copy(), target_state=frame.target.copy(),
          eval_out=cur_eval, done=True, solved=True, status="solved",
          metrics={"nodes_expanded": 0, "states_evaluated": 1 if emit_internals else 0, "elapsed_ms": 0.0},
      )
      return

    root = _MCTSNode(s.copy())
    root_eval = evaluator.evaluate(root.state, target=frame, sym_views=self.root_sym_views, return_policy=True, return_diagnostics=emit_internals)
    states_evaluated, nodes_expanded = 1, 0
    self._expand_node(root, float(root_eval.cost_to_go[0].item()), None if root_eval.policy_probs is None else root_eval.policy_probs[0].detach().cpu().numpy())

    path: list[int] = []
    rec_states: list[np.ndarray] = [s.copy()]
    rec_policies: list[np.ndarray] = []
    rec_values: list[float] = []
    rec_stalls: list[bool] = []
    visited_root_keys: set[bytes] = {s.tobytes()}

    for step in range(1, int(max_steps) + 1):
      if nodes_expanded >= max_nodes:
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

      if self.dirichlet_alpha > 0.0:
        valid = root.priors > 0
        noise = np.zeros(18, dtype=np.float32)
        noise[valid] = self._rng.dirichlet(np.full(int(valid.sum()), self.dirichlet_alpha)).astype(np.float32)
        root.priors = (1.0 - self.dirichlet_eps) * root.priors + self.dirichlet_eps * noise

      sims_done = 0
      discovered_solution: list[int] | None = None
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
            node.N[act] += 1
            node.W[act] -= self.virtual_loss
            trace.append((node, act))

            child = node.children.get(act)
            if child is None:
              child = _MCTSNode(apply_action(node.state, act), parent=node, action_from_parent=act)
              node.children[act] = child

            if child.state_key == frame.target_key:
              discovered_solution = [a for _, a in trace]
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
          v = leaf_v
          for nd, act in reversed(trace):
            v -= 1.0
            nd.W[act] += self.virtual_loss + v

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
            v = -ev_val
            for nd, act in reversed(trace):
              v -= 1.0
              nd.W[act] += self.virtual_loss + v

        sims_done += batch_n
        if discovered_solution is not None:
          break

      visits = root.N.astype(np.float32)
      v_sum = float(visits.sum())
      visit_pol = (visits / v_sum) if v_sum > 0 else root.priors.copy()
      root_backed_v = float(np.sum(root.W) / max(v_sum, 1.0))

      if discovered_solution is not None:
        action = discovered_solution[0]
      elif self.temperature > 1e-4 and v_sum > 0:
        lv = np.log(np.clip(visits, 1e-12, None)) / self.temperature
        pv = np.exp(lv - np.max(lv))
        action = int(self._rng.choice(18, p=pv / pv.sum()))
      else:
        action = int(np.argmax(visits)) if v_sum > 0 else int(np.argmax(root.priors))

      next_root = root.children.get(action) or _MCTSNode(apply_action(root.state, action), action_from_parent=action)
      next_root.parent = None
      root = next_root
      path.append(action)

      is_revisit = root.state_key in visited_root_keys
      visited_root_keys.add(root.state_key)
      if record_training_data:
        rec_policies.append(visit_pol)
        rec_values.append(max(0.0, -root_backed_v))
        rec_stalls.append(is_revisit)
        rec_states.append(root.state.copy())

      solved = bool(frame.matches(root.state))
      done = solved or (step == int(max_steps)) or (nodes_expanded >= max_nodes)
      status = "solved" if solved else ("budget_hit" if done else "running")

      if (not done and (not root.expanded or emit_internals)) or (done and emit_internals):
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
  """Runs any BaseSolver backwards from Target -> Start and inverts the solution."""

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
      fwd_path = invert_word(snap.path_so_far) if snap.solved else list(snap.path_so_far)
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