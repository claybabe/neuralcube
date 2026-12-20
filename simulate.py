# 2026 - copyright - all rights reserved - clayton thomas baber

"""GEODE // Neural Cube Telemetry Console (ModernGL 3.3 Core + Pygame)."""
from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import pygame
import torch

try:
  import moderngl
except ImportError as exc:
  raise SystemExit("ModernGL is required. Install it with:  pip install moderngl") from exc

from cube_ops import (
    ACTION_NAMES,
    ACTIONS_NP,
    ANTI_ACTIONS_NP,
    ROTATIONS_NP,
    SOLVED_STATE,
    TargetFrame,
    apply_action,
    as_state_u8,
    expand_neighbors,
    random_scrambles_batch,
)
from evaluate import load_endpoints_file
from evaluators import CubeEvaluator, EnsembleEvaluator, EvalOutput, GeodeModelEvaluator
from gl_renderer import LOGICAL_H, LOGICAL_W, ModernGLCanvas
from solvers import StepSnapshot, build_solver


# ==============================================================================
# 1. EXACT 9x12 STAIRCASE NET GEOMETRY & PALETTE (MATCHES assets/neuralcube.png)
# ==============================================================================

FACE_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (0, 3), (3, 3), (3, 6), (6, 6), (6, 9))
FACE_LABELS: tuple[str, ...] = ("U · 0", "F · 1", "R · 2", "D · 3", "B · 4", "L · 5")
STICKER_GRID: tuple[tuple[int, int], ...] = tuple(
    (FACE_OFFSETS[s // 9][0] + ((s % 9) % 3), FACE_OFFSETS[s // 9][1] + ((s % 9) // 3))
    for s in range(54)
)


def _rgba(hex_str: str, a: float = 1.0) -> tuple[float, float, float, float]:
  h = hex_str.lstrip("#")
  return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0, float(a))


def _rgb255(hex_str: str) -> tuple[int, int, int]:
  h = hex_str.lstrip("#")
  return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


C_BG = _rgba("#070b11", 1.0)
C_PANEL = _rgba("#0c121c", 0.96)
C_PANEL_DARK = _rgba("#070c14", 0.96)
C_PANEL_HI = _rgba("#081924", 0.96)
C_EDGE = _rgba("#1c2a3e", 1.0)
C_GRID = _rgba("#111927", 1.0)
C_SUBGRID = _rgba("#162133", 0.9)
C_CYAN = _rgba("#22d3ee", 1.0)
C_CYAN_DIM = _rgba("#0e7490", 1.0)
C_VIOLET = _rgba("#a78bfa", 1.0)
C_MAGENTA = _rgba("#e879f9", 1.0)
C_EMERALD = _rgba("#34d399", 1.0)
C_AMBER = _rgba("#f59e0b", 1.0)
C_CORAL = _rgba("#fb7185", 1.0)
C_DIM = _rgba("#475569", 1.0)

T_HI = _rgb255("#eef4fb")
T_MID = _rgb255("#94a3b8")
T_DIM = _rgb255("#52637a")
T_CYAN = _rgb255("#22d3ee")
T_VIOLET = _rgb255("#a78bfa")
T_MAGENTA = _rgb255("#e879f9")
T_EMERALD = _rgb255("#34d399")
T_AMBER = _rgb255("#f59e0b")
T_CORAL = _rgb255("#fb7185")

STICKER_FILLS: tuple[tuple[float, float, float, float], ...] = (
    _rgba("#eef2f7", 1.0),  # 0: Up (White)
    _rgba("#ef4444", 1.0),  # 1: Front (Red)
    _rgba("#2563eb", 1.0),  # 2: Right (Blue)
    _rgba("#facc15", 1.0),  # 3: Down (Yellow)
    _rgba("#f97316", 1.0),  # 4: Back (Orange)
    _rgba("#22c55e", 1.0),  # 5: Left (Green)
)
STICKER_BORDERS: tuple[tuple[float, float, float, float], ...] = (
    _rgba("#ffffff", 0.95),
    _rgba("#fca5a5", 0.95),
    _rgba("#93c5fd", 0.95),
    _rgba("#fef08a", 0.95),
    _rgba("#fdba74", 0.95),
    _rgba("#86efac", 0.95),
)

SOLVER_CYCLE: tuple[str, ...] = ("bi_beam", "beam", "astar", "blended_greedy", "greedy_ev", "policy_greedy", "mcts")
TREE_SOLVERS: frozenset[str] = frozenset({"bi_beam", "beam", "astar"})
VIEW_CYCLE: tuple[int, ...] = (48, 24, 12, 8, 4, 1)
WATERFALL_MODES: tuple[str, ...] = ("OH_DIST", "OH_POLICY", "ENS_DIST", "ENS_POLICY")

# Exact original simulate.py twist & rotation bindings preserved
KEY_TO_ACTION: dict[int, int] = {
    pygame.K_q: 0,  pygame.K_a: 1,  pygame.K_z: 2,
    pygame.K_w: 3,  pygame.K_s: 4,  pygame.K_x: 5,
    pygame.K_e: 6,  pygame.K_d: 7,  pygame.K_c: 8,
    pygame.K_r: 9,  pygame.K_f: 10, pygame.K_v: 11,
    pygame.K_t: 12, pygame.K_g: 13, pygame.K_b: 14,
    pygame.K_y: 15, pygame.K_h: 16, pygame.K_n: 17,
}
KEY_TO_ROTATION: dict[int, int] = {
    pygame.K_u: 1, pygame.K_j: 3,
    pygame.K_i: 4, pygame.K_k: 6,
    pygame.K_o: 7, pygame.K_l: 9,
}

# Fixed 1920x1080 logical layout (top-left origin)
HEADER_RECT = (18.0, 14.0, 1884.0, 44.0)
FOOTER_RECT = (18.0, 1018.0, 1884.0, 46.0)
L1_CARDS = (18.0, 74.0, 514.0, 232.0)
L2_PMF = (18.0, 320.0, 514.0, 286.0)
L3_WFALL = (18.0, 620.0, 514.0, 384.0)
C_ARENA = (548.0, 74.0, 824.0, 930.0)
R1_MOVES = (1388.0, 74.0, 514.0, 600.0)
R2_SPARK = (1388.0, 688.0, 514.0, 196.0)
R3_TAPE = (1388.0, 898.0, 514.0, 106.0)

MAIN_CELL = 65.0
MAIN_X0 = C_ARENA[0] + (C_ARENA[2] - 9.0 * MAIN_CELL) * 0.5
MAIN_Y0 = C_ARENA[1] + 58.0 + (C_ARENA[3] - 74.0 - 12.0 * MAIN_CELL) * 0.5

MINI_CELL = 20.5
MINI_BOX_W = 9.0 * MINI_CELL + 36.0
MINI_BOX_H = 12.0 * MINI_CELL + 62.0
DST_BOX = (C_ARENA[0] + 22.0, C_ARENA[1] + C_ARENA[3] - 20.0 - MINI_BOX_H, MINI_BOX_W, MINI_BOX_H)
ORG_BOX = (C_ARENA[0] + C_ARENA[2] - 22.0 - MINI_BOX_W, C_ARENA[1] + 48.0, MINI_BOX_W, MINI_BOX_H)


# ==============================================================================
# 2. LIVE TELEMETRY & ASYNC INFERENCE / SOLVER WORKER
# ==============================================================================

@dataclass
class LiveTelemetry:
  state_key: bytes = b""
  target_key: bytes = b""
  ev: float = 0.0
  mode: int = 0
  mode_prob: float = 1.0
  q25: int = 0
  q75: int = 0
  entropy: float = 0.0
  certainty_pct: float = 100.0
  sym_std: float = 0.0
  member_std: float | None = None
  eval_ms: float = 0.0
  dist_pmf: np.ndarray = field(default_factory=lambda: np.eye(1, 21, dtype=np.float32)[0])
  policy_probs: np.ndarray = field(default_factory=lambda: np.full(18, 1.0 / 18.0, dtype=np.float32))
  neighbor_delta_ev: np.ndarray = field(default_factory=lambda: np.zeros(18, dtype=np.float32))
  dist_views: np.ndarray | None = None
  policy_views: np.ndarray | None = None
  member_dist: np.ndarray | None = None
  member_policy: np.ndarray | None = None


def compute_live_telemetry(
    state: np.ndarray,
    frame: TargetFrame,
    evaluator: CubeEvaluator,
    sym_views: int,
) -> LiveTelemetry:
  t0 = time.perf_counter()
  out: EvalOutput = evaluator.evaluate(
      state, target=frame, sym_views=sym_views,
      return_policy=True, return_diagnostics=True,
  )
  ev_val = float(out.cost_to_go[0].item())

  nbr_views = min(int(sym_views), 12)
  nbrs = expand_neighbors(state)[0]
  n_out = evaluator.evaluate(nbrs, target=frame, sym_views=nbr_views, return_policy=False)
  n_evs = n_out.cost_to_go.detach().cpu().numpy().astype(np.float32)
  hits = frame.matches(nbrs)
  if np.any(hits):
    n_evs[hits] = 0.0
  delta_ev = n_evs - ev_val
  dt_ms = (time.perf_counter() - t0) * 1000.0

  if out.dist_probs is not None:
    pmf = out.dist_probs[0].detach().cpu().numpy().astype(np.float32)
  else:
    pmf = np.zeros(21, dtype=np.float32)
    pmf[min(20, max(0, int(round(ev_val))))] = 1.0

  mode = int(np.argmax(pmf))
  cdf = np.cumsum(pmf)
  p_pos = pmf[pmf > 1e-12]
  ent = float(-(p_pos * np.log(p_pos)).sum())
  cert = max(0.0, min(100.0, (1.0 - ent / math.log(len(pmf))) * 100.0))

  return LiveTelemetry(
      state_key=state.tobytes(),
      target_key=frame.target_key,
      ev=ev_val,
      mode=mode,
      mode_prob=float(pmf[mode]),
      q25=int(np.argmax(cdf >= 0.25)),
      q75=int(np.argmax(cdf >= 0.75)),
      entropy=ent,
      certainty_pct=cert,
      sym_std=float(out.sym_ev_std[0].item()) if out.sym_ev_std is not None else 0.0,
      member_std=float(out.member_ev_std[0].item()) if out.member_ev_std is not None else None,
      eval_ms=dt_ms,
      dist_pmf=pmf,
      policy_probs=out.policy_probs[0].detach().cpu().numpy().astype(np.float32) if out.policy_probs is not None else np.full(18, 1.0 / 18.0, dtype=np.float32),
      neighbor_delta_ev=delta_ev,
      dist_views=None if out.dist_probs_views is None else out.dist_probs_views[0].detach().cpu().numpy().astype(np.float32),
      policy_views=None if out.policy_probs_views is None else out.policy_probs_views[0].detach().cpu().numpy().astype(np.float32),
      member_dist=None if out.member_dist_probs is None else out.member_dist_probs[:, 0, :].detach().cpu().numpy().astype(np.float32),
      member_policy=None if out.member_policy_probs is None else out.member_policy_probs[:, 0, :].detach().cpu().numpy().astype(np.float32),
  )


class AsyncConsoleWorker:
  """Background worker keeping GPU inference & tree searches off the 120 FPS render thread."""

  def __init__(self, evaluator: CubeEvaluator):
    self.evaluator = evaluator
    self._lock = threading.Lock()
    self._wakeup = threading.Event()
    self._stop = threading.Event()

    self._eval_gen = 0
    self._pending_eval: tuple[int, np.ndarray, TargetFrame, int] | None = None
    self._search_gen = 0
    self._pending_search: tuple[int, str, np.ndarray, TargetFrame, dict[str, Any]] | None = None
    self._active_iter_gen = 0
    self._active_iter: Iterator[StepSnapshot] | None = None
    self._pending_step_gen: int | None = None

    self.results: queue.Queue[tuple[str, int, Any]] = queue.Queue()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def request_eval(self, state: np.ndarray, frame: TargetFrame, sym_views: int) -> int:
    with self._lock:
      self._eval_gen += 1
      gen = self._eval_gen
      self._pending_eval = (gen, state.copy(), frame, int(sym_views))
    self._wakeup.set()
    return gen

  def cancel_search(self) -> None:
    with self._lock:
      self._search_gen += 1
      self._pending_search = None
      self._active_iter = None
      self._pending_step_gen = None

  def has_active_iter(self, gen: int) -> bool:
    with self._lock:
      return self._active_iter is not None and self._active_iter_gen == gen

  def start_tree_search(
      self, solver_name: str, start: np.ndarray, frame: TargetFrame, solver_kwargs: dict[str, Any]
  ) -> int:
    with self._lock:
      self._search_gen += 1
      gen = self._search_gen
      self._active_iter = None
      self._pending_step_gen = None
      self._pending_search = (gen, solver_name, start.copy(), frame, dict(solver_kwargs))
    self._wakeup.set()
    return gen

  def start_trajectory_solver(
      self, solver_name: str, start: np.ndarray, frame: TargetFrame, solver_kwargs: dict[str, Any]
  ) -> int:
    solver = build_solver(solver_name, **solver_kwargs)
    it = solver.iter_steps(start.copy(), frame, self.evaluator, max_steps=400, emit_internals=False)
    with self._lock:
      self._search_gen += 1
      gen = self._search_gen
      self._pending_search = None
      self._active_iter_gen = gen
      self._active_iter = it
      self._pending_step_gen = gen
    self._wakeup.set()
    return gen

  def request_next_trajectory_step(self, gen: int) -> None:
    with self._lock:
      if self._active_iter is not None and self._active_iter_gen == gen:
        self._pending_step_gen = gen
    self._wakeup.set()

  def shutdown(self) -> None:
    self._stop.set()
    self._wakeup.set()
    self._thread.join(timeout=1.5)

  def _run(self) -> None:
    while not self._stop.is_set():
      self._wakeup.wait(timeout=0.05)
      self._wakeup.clear()

      while not self._stop.is_set():
        with self._lock:
          ev_job = self._pending_eval
          self._pending_eval = None
        if ev_job is not None:
          gen, st, fr, sv = ev_job
          try:
            self.results.put(("eval", gen, compute_live_telemetry(st, fr, self.evaluator, sv)))
          except Exception as exc:
            self.results.put(("error", gen, str(exc)))
          continue

        with self._lock:
          sr_job = self._pending_search
          self._pending_search = None
        if sr_job is not None:
          gen, s_name, st, fr, kw = sr_job
          try:
            solver = build_solver(s_name, **kw)
            max_st = 32 if s_name in ("beam", "bi_beam") else 500
            last_snap: StepSnapshot | None = None
            for snap in solver.iter_steps(st, fr, self.evaluator, max_steps=max_st, max_nodes=150_000, emit_internals=False):
              last_snap = snap
              with self._lock:
                if self._search_gen != gen or self._stop.is_set():
                  last_snap = None
                  break
              if not snap.done:
                self.results.put(("search_progress", gen, snap.metrics))
            if last_snap is not None:
              self.results.put(("search_done", gen, last_snap))
          except Exception as exc:
            self.results.put(("error", gen, str(exc)))
          continue

        with self._lock:
          step_gen = self._pending_step_gen
          it = self._active_iter if (step_gen is not None and step_gen == self._active_iter_gen) else None
          self._pending_step_gen = None
        if it is not None and step_gen is not None:
          try:
            snap = next(it)
            self.results.put(("traj_step", step_gen, snap))
            if snap.done:
              with self._lock:
                if self._active_iter_gen == step_gen:
                  self._active_iter = None
          except StopIteration:
            with self._lock:
              if self._active_iter_gen == step_gen:
                self._active_iter = None
          except Exception as exc:
            self.results.put(("error", step_gen, str(exc)))
          continue

        break


# ==============================================================================
# 3. INTERACTIVE TELEMETRY CONSOLE APP
# ==============================================================================

class GeodeConsoleApp:
  def __init__(
      self,
      evaluator: CubeEvaluator,
      endpoints: np.ndarray,
      endpoint_source: str,
      *,
      model_label: str,
      arch_label: str,
      initial_solver: str = "bi_beam",
      initial_views: int = 48,
      beam_width: int = 512,
      glide_enabled: bool = True,
      glide_duration: float = 0.14,
      fullscreen: bool = False,
      window_size: tuple[int, int] | None = None,
  ):
    self.evaluator = evaluator
    self.endpoints = endpoints
    self.endpoint_source = endpoint_source
    self.endpoint_idx = 0
    self.model_label = model_label
    self.arch_label = arch_label
    self.beam_width = int(beam_width)

    self.solver_idx = SOLVER_CYCLE.index(initial_solver) if initial_solver in SOLVER_CYCLE else 0
    self.view_idx = VIEW_CYCLE.index(initial_views) if initial_views in VIEW_CYCLE else 0
    self.waterfall_idx = 0
    self.glide_enabled = bool(glide_enabled)
    self.glide_duration = float(glide_duration)
    self.start_fullscreen = bool(fullscreen)
    self.window_size = window_size

    self.origin_state = endpoints[0].copy()
    self.curr_state = endpoints[0].copy()
    self.target_state = SOLVED_STATE.copy()
    self.target_frame = TargetFrame.solved()

    self.executed_actions: list[int] = []
    self.undo_stack: list[tuple[np.ndarray, int]] = []
    self.planned_actions: list[int] = []
    self.plan_cursor = 0
    self.last_move_label = "—"

    self.anim_active = False
    self.anim_start_t = 0.0
    self.anim_prev_state = self.curr_state.copy()
    self.anim_perm: np.ndarray | None = None

    self.mode_status = "IDLE"
    self.search_nodes = 0
    self.search_ms = 0.0
    self.search_st_per_sec = 0.0
    self.active_search_gen = 0
    self.active_traj_gen = 0
    self.traj_step_in_flight = False
    self.traj_single_step_only = False
    self.pending_auto_play = False

    self.telemetry = LiveTelemetry()
    self.ev_history: list[tuple[float, float]] = []
    self.eval_gen_latest = 0

    self.text_dirty = True
    self.fps_display = 60.0
    self._last_fps_refresh = 0.0
    self.worker = AsyncConsoleWorker(evaluator)

  @property
  def solver_name(self) -> str:
    return SOLVER_CYCLE[self.solver_idx]

  @property
  def sym_views(self) -> int:
    return VIEW_CYCLE[self.view_idx]

  @property
  def waterfall_mode(self) -> str:
    return WATERFALL_MODES[self.waterfall_idx]

  def _trigger_eval(self) -> None:
    self.eval_gen_latest = self.worker.request_eval(self.curr_state, self.target_frame, self.sym_views)

  def _stop_solver(self, new_status: str = "IDLE") -> None:
    self.worker.cancel_search()
    self.traj_step_in_flight = False
    self.traj_single_step_only = False
    self.pending_auto_play = False
    self.mode_status = "SOLVED" if self.target_frame.matches(self.curr_state) else new_status
    self.text_dirty = True

  def _load_start_state(self, state: np.ndarray, label: str = "—") -> None:
    self._stop_solver("IDLE")
    self.origin_state = as_state_u8(state).copy()
    self.curr_state = self.origin_state.copy()
    self.target_frame = TargetFrame.from_state(self.target_state, align_to=self.curr_state)
    self.target_state = self.target_frame.target.copy()
    self.executed_actions.clear()
    self.undo_stack.clear()
    self.planned_actions.clear()
    self.plan_cursor = 0
    self.ev_history.clear()
    self.anim_active = False
    self.last_move_label = label
    self.search_nodes = 0
    self.search_ms = 0.0
    self.mode_status = "SOLVED" if self.target_frame.matches(self.curr_state) else "IDLE"
    self._trigger_eval()
    self.text_dirty = True

  def _apply_move(self, action: int, *, record_undo: bool = True, clear_plan: bool = True) -> None:
    prev = self.curr_state.copy()
    if record_undo:
      self.undo_stack.append((prev, int(action)))
    self.curr_state = apply_action(prev, action)
    self.executed_actions.append(int(action))
    self.last_move_label = ACTION_NAMES[int(action)]
    if clear_plan:
      self.planned_actions.clear()
      self.plan_cursor = 0

    if self.glide_enabled:
      self.anim_prev_state = prev
      self.anim_perm = ACTIONS_NP[int(action)]
      self.anim_start_t = time.perf_counter()
      self.anim_active = True
    else:
      self.anim_active = False

    if self.target_frame.matches(self.curr_state):
      self.mode_status = "SOLVED"
      self.pending_auto_play = False
      self.worker.cancel_search()
    self._trigger_eval()
    self.text_dirty = True

  def _apply_rotation(self, rot_idx: int) -> None:
    self._stop_solver("IDLE")
    prev = self.curr_state.copy()
    perm = ROTATIONS_NP[int(rot_idx)]
    self.curr_state = np.ascontiguousarray(self.curr_state[perm], dtype=np.uint8)
    self.origin_state = np.ascontiguousarray(self.origin_state[perm], dtype=np.uint8)
    self.target_state = np.ascontiguousarray(self.target_state[perm], dtype=np.uint8)
    self.target_frame = TargetFrame.from_state(self.target_state)
    self.planned_actions.clear()
    self.plan_cursor = 0
    self.undo_stack.clear()
    self.last_move_label = f"ROT {rot_idx}"
    if self.glide_enabled:
      self.anim_prev_state = prev
      self.anim_perm = perm
      self.anim_start_t = time.perf_counter()
      self.anim_active = True
    self._trigger_eval()
    self.text_dirty = True

  def _undo_move(self) -> None:
    if not self.undo_stack:
      return
    self._stop_solver("PAUSED" if self.planned_actions else "IDLE")
    prev_state, last_act = self.undo_stack.pop()
    cur_before = self.curr_state.copy()
    self.curr_state = prev_state
    if self.executed_actions:
      self.executed_actions.pop()
    if self.planned_actions and self.plan_cursor > 0:
      self.plan_cursor -= 1
    if len(self.ev_history) > 1:
      self.ev_history.pop()
    inv_act = int(ANTI_ACTIONS_NP[last_act])
    self.last_move_label = f"UNDO ({ACTION_NAMES[inv_act]})"
    if self.glide_enabled:
      self.anim_prev_state = cur_before
      self.anim_perm = ACTIONS_NP[inv_act]
      self.anim_start_t = time.perf_counter()
      self.anim_active = True
    self._trigger_eval()
    self.text_dirty = True

  def _solver_kwargs(self) -> dict[str, Any]:
    name = self.solver_name
    if name in ("bi_beam", "beam"):
      kw: dict[str, Any] = {"beam_width": self.beam_width, "sym_views": min(self.sym_views, 4)}
      if name == "bi_beam":
        kw["target_shell_depth"] = 3
        kw["bwd_beam_steps"] = 2
      return kw
    if name == "astar":
      return {"batch_size": 512, "heuristic_weight": 3.0, "sym_views": min(self.sym_views, 4), "target_shell_depth": 3}
    if name == "mcts":
      return {"sims_per_move": 128, "batch_leaves": 32, "backup_mode": "max", "sym_views": min(self.sym_views, 4), "root_sym_views": min(self.sym_views, 12)}
    if name == "blended_greedy":
      return {"sym_views": self.sym_views, "policy_weight": 0.5}
    return {"sym_views": self.sym_views}

  def _start_or_resume_solve(self, single_step: bool = False) -> None:
    if self.target_frame.matches(self.curr_state):
      self.mode_status = "SOLVED"
      self.text_dirty = True
      return

    if self.planned_actions and self.plan_cursor < len(self.planned_actions):
      if single_step:
        self.pending_auto_play = False
        self.mode_status = "PAUSED"
        act = self.planned_actions[self.plan_cursor]
        self.plan_cursor += 1
        self._apply_move(act, clear_plan=False)
      else:
        self.pending_auto_play = True
        self.mode_status = "PLAYING"
        self.text_dirty = True
      return

    if self.solver_name in TREE_SOLVERS:
      self.planned_actions.clear()
      self.plan_cursor = 0
      self.search_nodes = 0
      self.search_ms = 0.0
      self.mode_status = "SEARCHING"
      self.pending_auto_play = not single_step
      self.active_search_gen = self.worker.start_tree_search(
          self.solver_name, self.curr_state, self.target_frame, self._solver_kwargs()
      )
      self.text_dirty = True
      return

    # Trajectory solvers: reuse live iterator if paused so visit-count cycle escape persists
    self.traj_single_step_only = single_step
    self.pending_auto_play = not single_step
    self.mode_status = "PLAYING" if not single_step else "PAUSED"
    if not self.traj_step_in_flight:
      self.traj_step_in_flight = True
      if self.worker.has_active_iter(self.active_traj_gen):
        self.worker.request_next_trajectory_step(self.active_traj_gen)
      else:
        self.active_traj_gen = self.worker.start_trajectory_solver(
            self.solver_name, self.curr_state, self.target_frame, self._solver_kwargs()
        )
    self.text_dirty = True

  def _poll_worker(self) -> None:
    while True:
      try:
        kind, gen, payload = self.worker.results.get_nowait()
      except queue.Empty:
        break

      if kind == "eval":
        if gen == self.eval_gen_latest:
          self.telemetry = payload
          if len(self.ev_history) == len(self.executed_actions):
            self.ev_history.append((payload.ev, payload.sym_std))
          elif self.ev_history:
            self.ev_history[-1] = (payload.ev, payload.sym_std)
          else:
            self.ev_history.append((payload.ev, payload.sym_std))
          self.text_dirty = True

      elif kind == "search_progress":
        if gen == self.active_search_gen and self.mode_status == "SEARCHING":
          self.search_nodes = int(payload.get("nodes_expanded", self.search_nodes))
          self.search_ms = float(payload.get("elapsed_ms", self.search_ms))
          evals = float(payload.get("states_evaluated", 0.0))
          if self.search_ms > 0.1:
            self.search_st_per_sec = evals / (self.search_ms / 1000.0)
          self.text_dirty = True

      elif kind == "search_done":
        if gen == self.active_search_gen:
          snap: StepSnapshot = payload
          self.search_nodes = int(snap.metrics.get("nodes_expanded", self.search_nodes))
          self.search_ms = float(snap.metrics.get("elapsed_ms", self.search_ms))
          evals = float(snap.metrics.get("states_evaluated", 0.0))
          if self.search_ms > 0.1:
            self.search_st_per_sec = evals / (self.search_ms / 1000.0)
          if snap.solved and snap.path_so_far:
            self.planned_actions = list(snap.path_so_far)
            self.plan_cursor = 0
            if self.pending_auto_play:
              self.mode_status = "PLAYING"
            else:
              self.mode_status = "PAUSED"
              act = self.planned_actions[self.plan_cursor]
              self.plan_cursor += 1
              self._apply_move(act, clear_plan=False)
          else:
            self.mode_status = "STALLED"
            self.pending_auto_play = False
          self.text_dirty = True

      elif kind == "traj_step":
        if gen == self.active_traj_gen:
          snap = payload
          self.traj_step_in_flight = False
          self.search_nodes = int(snap.metrics.get("nodes_expanded", self.search_nodes))
          self.search_ms = float(snap.metrics.get("elapsed_ms", self.search_ms))
          if snap.chosen_action is not None:
            self._apply_move(snap.chosen_action, clear_plan=True)
          if snap.done:
            self.mode_status = "SOLVED" if snap.solved else "STALLED"
            self.pending_auto_play = False
          self.text_dirty = True

      elif kind == "error":
        print(f"[Simulate Worker Error] {payload}", file=sys.stderr)
        self.mode_status = "STALLED"
        self.pending_auto_play = False
        self.traj_step_in_flight = False
        self.text_dirty = True

  def _update(self, now: float) -> float:
    self._poll_worker()
    glide_t = 1.0
    if self.anim_active:
      glide_t = min(1.0, (now - self.anim_start_t) / max(0.02, self.glide_duration))
      if glide_t >= 1.0:
        self.anim_active = False

    if not self.anim_active and self.mode_status == "PLAYING":
      if self.planned_actions and self.plan_cursor < len(self.planned_actions):
        act = self.planned_actions[self.plan_cursor]
        self.plan_cursor += 1
        self._apply_move(act, clear_plan=False)
        if self.plan_cursor >= len(self.planned_actions) and not self.target_frame.matches(self.curr_state):
          self.mode_status = "IDLE"
          self.pending_auto_play = False
      elif self.solver_name not in TREE_SOLVERS and not self.traj_step_in_flight and not self.traj_single_step_only:
        self.traj_step_in_flight = True
        self.worker.request_next_trajectory_step(self.active_traj_gen)
    return glide_t

  def _handle_key(self, event: pygame.event.Event) -> bool:
    key = event.key
    shift = bool(event.mod & pygame.KMOD_SHIFT)
    if key == pygame.K_ESCAPE:
      return False
    if key in KEY_TO_ACTION:
      self._stop_solver("IDLE")
      self._apply_move(KEY_TO_ACTION[key], clear_plan=True)
      return True
    if key in KEY_TO_ROTATION:
      self._apply_rotation(KEY_TO_ROTATION[key])
      return True
    if key == pygame.K_1:
      self._stop_solver("IDLE")
      self._apply_move(int(np.argmax(self.telemetry.neighbor_delta_ev)), clear_plan=True)
      return True
    if key == pygame.K_2:
      self._load_start_state(self.endpoints[self.endpoint_idx], label=f"EP #{self.endpoint_idx}")
      return True
    if key == pygame.K_3:
      self.endpoint_idx = (self.endpoint_idx + 1) % len(self.endpoints)
      self._load_start_state(self.endpoints[self.endpoint_idx], label=f"EP #{self.endpoint_idx}")
      return True
    if key == pygame.K_4:
      self.endpoint_idx = (self.endpoint_idx - 1) % len(self.endpoints)
      self._load_start_state(self.endpoints[self.endpoint_idx], label=f"EP #{self.endpoint_idx}")
      return True
    if key == pygame.K_5:
      st, _ = random_scrambles_batch(1, 20)
      self._load_start_state(st[0], label="RND d=20")
      return True
    if key == pygame.K_6:
      self.view_idx = (self.view_idx + 1) % len(VIEW_CYCLE)
      self._trigger_eval()
      self.text_dirty = True
      return True
    if key == pygame.K_7:
      self.waterfall_idx = (self.waterfall_idx + 1) % len(WATERFALL_MODES)
      self.text_dirty = True
      return True
    if key == pygame.K_8:
      self.glide_enabled = not self.glide_enabled
      if not self.glide_enabled:
        self.anim_active = False
      self.text_dirty = True
      return True
    if key == pygame.K_9:
      self._stop_solver("IDLE")
      self.target_state = SOLVED_STATE.copy() if shift else self.curr_state.copy()
      self.target_frame = TargetFrame.from_state(self.target_state, align_to=self.curr_state)
      self.target_state = self.target_frame.target.copy()
      self.planned_actions.clear()
      self.plan_cursor = 0
      self.ev_history.clear()
      self.last_move_label = "T = SOLVED" if shift else "T = CURRENT"
      self.mode_status = "SOLVED" if self.target_frame.matches(self.curr_state) else "IDLE"
      self._trigger_eval()
      self.text_dirty = True
      return True
    if key == pygame.K_0:
      self._stop_solver("IDLE")
      old_origin, old_target = self.origin_state.copy(), self.target_state.copy()
      self.target_state = old_origin
      self.target_frame = TargetFrame.from_state(self.target_state, align_to=old_target)
      self.target_state = self.target_frame.target.copy()
      self._load_start_state(old_target, label="SWAP S<->T")
      return True
    if key == pygame.K_TAB:
      self._stop_solver("IDLE")
      self.solver_idx = (self.solver_idx + (-1 if shift else 1)) % len(SOLVER_CYCLE)
      self.planned_actions.clear()
      self.plan_cursor = 0
      self.text_dirty = True
      return True
    if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
      self._start_or_resume_solve(single_step=False)
      return True
    if key == pygame.K_PERIOD:
      self._start_or_resume_solve(single_step=True)
      return True
    if key == pygame.K_COMMA:
      self._undo_move()
      return True
    if key == pygame.K_SPACE:
      if self.mode_status in ("PLAYING", "SEARCHING"):
        self._stop_solver("PAUSED")
      elif self.mode_status == "PAUSED":
        self._start_or_resume_solve(single_step=False)
      return True
    if key == pygame.K_LEFTBRACKET:
      self.glide_duration = min(0.45, self.glide_duration + 0.03)
      self.text_dirty = True
      return True
    if key == pygame.K_RIGHTBRACKET:
      self.glide_duration = max(0.03, self.glide_duration - 0.03)
      self.text_dirty = True
      return True
    if key == pygame.K_HOME:
      self.target_state = SOLVED_STATE.copy()
      self.target_frame = TargetFrame.solved()
      self._load_start_state(SOLVED_STATE, label="SOLVED")
      return True
    if key == pygame.K_END:
      self._stop_solver("IDLE")
      self.planned_actions.clear()
      self.plan_cursor = 0
      self.text_dirty = True
      return True
    return True

  # ---- GPU Scene Drawing ----

  def _draw_panel(self, gl: ModernGLCanvas, rect, accent, has_header: bool = True) -> None:
    x, y, w, h = rect
    gl.add_rect(x, y, w, h, C_PANEL, C_EDGE, radius=8.0, border_w=1.3)
    if has_header:
      gl.add_line(x + 10.0, y + 34.0, x + w - 10.0, y + 34.0, C_EDGE)
    tl, tc = 12.0, (accent[0], accent[1], accent[2], 0.85)
    for cx, cy, dx, dy in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
      gl.add_thick_line(cx, cy, cx + dx * tl, cy, 1.8, tc)
      gl.add_thick_line(cx, cy, cx, cy + dy * tl, 1.8, tc)

  def _draw_staircase_net(
      self, gl: ModernGLCanvas, x0: float, y0: float, cell: float, state: np.ndarray, *,
      gap: float, radius: float, plate_border, prev_state: np.ndarray | None = None,
      glide_perm: np.ndarray | None = None, glide_t: float = 1.0, sheen: float = 1.0,
  ) -> None:
    pad = gap * 0.65
    for fc, fr in FACE_OFFSETS:
      gl.add_rect(
          x0 + fc * cell - pad, y0 + fr * cell - pad,
          3.0 * cell + 2.0 * pad, 3.0 * cell + 2.0 * pad,
          _rgba("#05080d", 0.96), plate_border, radius=radius * 1.25, border_w=1.1,
      )

    moving_dsts = {
        dst for dst in range(54) if int(glide_perm[dst]) != dst
    } if (prev_state is not None and glide_perm is not None and 0.0 < glide_t < 1.0) else set()

    sz, half_gap = cell - gap, gap * 0.5
    bw = 1.0 if cell > 28.0 else 0.55
    for s in range(54):
      col, row = STICKER_GRID[s]
      sx, sy = x0 + col * cell + half_gap, y0 + row * cell + half_gap
      if s in moving_dsts:
        gl.add_rect(sx, sy, sz, sz, _rgba("#0a101a", 0.85), _rgba("#263b59", 0.9), radius=radius, border_w=-1.1)
        continue
      cid = int(state[s]) // 9
      gl.add_rect(sx, sy, sz, sz, STICKER_FILLS[cid], STICKER_BORDERS[cid], radius=radius, border_w=bw, sheen=sheen)

    if moving_dsts:
      gl.flush_rects()
      eased = 1.0 - (1.0 - glide_t) ** 3
      for dst in moving_dsts:
        src = int(glide_perm[dst])
        sc, sr = STICKER_GRID[src]
        dc, dr = STICKER_GRID[dst]
        sx, sy = x0 + (sc + 0.5) * cell, y0 + (sr + 0.5) * cell
        gx = sx + ((x0 + (dc + 0.5) * cell) - sx) * eased
        gy = sy + ((y0 + (dr + 0.5) * cell) - sy) * eased
        fc = STICKER_FILLS[int(prev_state[src]) // 9]
        gl.add_thick_line(sx, sy, gx, gy, 3.0, (fc[0], fc[1], fc[2], 0.12), (fc[0], fc[1], fc[2], 0.55))
        gl.add_thick_line(sx, sy, gx, gy, 1.0, (1.0, 1.0, 1.0, 0.10), (1.0, 1.0, 1.0, 0.55))
      gl.flush_tris()

      gsz = sz * 1.05
      for dst in moving_dsts:
        src = int(glide_perm[dst])
        sc, sr = STICKER_GRID[src]
        dc, dr = STICKER_GRID[dst]
        sx, sy = x0 + (sc + 0.5) * cell, y0 + (sr + 0.5) * cell
        gx = sx + ((x0 + (dc + 0.5) * cell) - sx) * eased - gsz * 0.5
        gy = sy + ((y0 + (dr + 0.5) * cell) - sy) * eased - gsz * 0.5
        gl.add_rect(gx, gy, gsz, gsz, STICKER_FILLS[int(prev_state[src]) // 9], C_CYAN, radius=radius, border_w=1.5, sheen=sheen, glow=0.9)

  def _draw_waterfall(self, gl: ModernGLCanvas) -> None:
    x, y, w, h = L3_WFALL
    px, py, pw, ph = x + 22.0, y + 48.0, w - 38.0, h - 78.0
    gl.add_rect(px, py, pw, ph, _rgba("#060a10", 0.96), _rgba("#162133", 0.9), radius=4.0, border_w=1.0)
    gl.flush_rects()

    mode, tel = self.waterfall_mode, self.telemetry
    if mode == "OH_DIST" and tel.dist_views is not None:
      slices, is_oh = tel.dist_views, True
    elif mode == "OH_POLICY" and tel.policy_views is not None:
      slices, is_oh = tel.policy_views, True
    elif mode == "ENS_DIST" and tel.member_dist is not None:
      slices, is_oh = tel.member_dist, False
    elif mode == "ENS_POLICY" and tel.member_policy is not None:
      slices, is_oh = tel.member_policy, False
    else:
      slices, is_oh = tel.dist_pmf[None, :], False

    n_slices, n_bins = slices.shape
    max_val = max(0.18, float(slices.max()))
    pad_l, pad_r, pad_b, pad_t = 18.0, 24.0, 14.0, 24.0
    avail_w, avail_h = pw - pad_l - pad_r, ph - pad_b - pad_t
    depth_dx, depth_dy = min(44.0, avail_w * 0.14), avail_h * 0.72
    curve_w, peak_h = avail_w - depth_dx, avail_h * 0.38

    for bi in range(0, n_bins, 4 if n_bins == 21 else 3):
      tx = px + pad_l + (bi / max(1, n_bins - 1)) * curve_w
      gl.add_line(tx, py + ph - pad_b, tx, py + ph - pad_b + 5.0, C_EDGE)
    gl.flush_lines()

    palette_ens = (C_CYAN, C_AMBER, C_EMERALD, C_MAGENTA, C_VIOLET, C_CORAL)
    for idx in range(n_slices - 1, -1, -1):
      frac = idx / max(1, n_slices - 1) if n_slices > 1 else 0.0
      ox = px + pad_l + frac * depth_dx
      base_y = py + ph - pad_b - frac * depth_dy
      if is_oh:
        is_mirror = (n_slices >= 48 and idx >= 24)
        edge_base = C_MAGENTA if is_mirror else C_CYAN
        fill_col = _rgba("#160a1e", 0.90) if is_mirror else _rgba("#071824", 0.90)
        e_alpha = 0.85 if (idx in (0, 23, 24, n_slices - 1)) else (0.58 if idx % 2 == 0 else 0.30)
        lw = 1.6 if idx in (0, 24) else 1.0
      else:
        edge_base = palette_ens[idx % len(palette_ens)]
        fill_col = (edge_base[0] * 0.15, edge_base[1] * 0.15, edge_base[2] * 0.15, 0.88)
        e_alpha, lw = 0.92, 1.9

      edge_col = (edge_base[0], edge_base[1], edge_base[2], e_alpha)
      row = slices[idx]
      pts_x = [ox + (b / max(1, n_bins - 1)) * curve_w for b in range(n_bins)]
      pts_y = [base_y - (float(row[b]) / max_val) * peak_h for b in range(n_bins)]
      for b in range(n_bins - 1):
        gl.add_quad_tris(pts_x[b], base_y, pts_x[b + 1], base_y, pts_x[b + 1], pts_y[b + 1], pts_x[b], pts_y[b], fill_col)
      gl.flush_tris()
      for b in range(n_bins - 1):
        gl.add_thick_line(pts_x[b], pts_y[b], pts_x[b + 1], pts_y[b + 1], lw, edge_col)
      gl.flush_tris()

  def _render_gl(self, gl: ModernGLCanvas, win_w: int, win_h: int, glide_t: float) -> None:
    gl.begin_frame(win_w, win_h)
    for gx in range(0, int(LOGICAL_W) + 1, 40):
      gl.add_line(float(gx), 0.0, float(gx), LOGICAL_H, C_GRID)
    for gy in range(0, int(LOGICAL_H) + 1, 40):
      gl.add_line(0.0, float(gy), LOGICAL_W, float(gy), C_GRID)
    gl.flush_lines()

    self._draw_panel(gl, HEADER_RECT, C_CYAN, has_header=False)
    self._draw_panel(gl, FOOTER_RECT, C_CYAN_DIM, has_header=False)
    for rect, acc in ((L1_CARDS, C_CYAN), (L2_PMF, C_CYAN), (L3_WFALL, C_MAGENTA), (C_ARENA, C_CYAN),
                      (R1_MOVES, C_VIOLET), (R2_SPARK, C_EMERALD), (R3_TAPE, C_AMBER)):
      self._draw_panel(gl, rect, acc)

    # Telemetry cards
    lx, ly, lw, _ = L1_CARDS
    cw, ch = (lw - 36.0) / 3.0, 82.0
    for i in range(6):
      r, c = divmod(i, 3)
      gl.add_rect(lx + 12.0 + c * (cw + 6.0), ly + 46.0 + r * (ch + 8.0), cw, ch,
                  C_PANEL_HI if i == 0 else C_PANEL_DARK, C_CYAN if i == 0 else _rgba("#1b283b", 1.0),
                  radius=5.0, border_w=1.3 if i == 0 else 0.9)

    # Distance PMF histogram
    px, py, pw, ph = L2_PMF[0] + 42.0, L2_PMF[1] + 48.0, L2_PMF[2] - 58.0, L2_PMF[3] - 82.0
    gl.add_rect(px, py, pw, ph, C_PANEL_DARK, _rgba("#1a273b", 1.0), radius=4.0, border_w=1.0)
    tel = self.telemetry
    pmf = tel.dist_pmf
    max_p, slot_w = max(0.15, float(pmf.max()) * 1.18), pw / 21.0
    gl.add_rect(px + tel.q25 * slot_w, py + 2.0, (tel.q75 - tel.q25 + 1) * slot_w, ph - 4.0, _rgba("#a78bfa", 0.14))
    for i in range(21):
      bh = (float(pmf[i]) / max_p) * (ph - 10.0)
      if bh >= 1.0:
        bcol = C_EMERALD if i == tel.mode else (C_CYAN if tel.q25 <= i <= tel.q75 else _rgba("#1e4b63", 0.95))
        gl.add_rect(px + i * slot_w + 2.5, py + ph - bh - 2.0, slot_w - 5.0, bh, bcol, _rgba("#38bdf8", 0.5), radius=2.0, border_w=0.6)

    # 18-Move Policy & Neighbor delta-EV matrix
    rx, ry, rw, rh = R1_MOVES
    pol_x, pol_w = rx + 56.0, rw * 0.37
    dev_x, dev_w = pol_x + pol_w + 24.0, rw * 0.41
    mat_y, mat_h = ry + 48.0, rh - 82.0
    row_h, dev_mid = mat_h / 18.0, dev_x + dev_w * 0.5
    gl.add_rect(pol_x, mat_y, pol_w, mat_h, C_PANEL_DARK, _rgba("#1a273b", 1.0), radius=4.0, border_w=0.9)
    gl.add_rect(dev_x, mat_y, dev_w, mat_h, C_PANEL_DARK, _rgba("#1a273b", 1.0), radius=4.0, border_w=0.9)

    best_act = int(np.argmin(tel.neighbor_delta_ev)) if not self.target_frame.matches(self.curr_state) else -1
    prev_face = (self.executed_actions[-1] // 3) if self.executed_actions else -1
    max_pol = max(0.35, float(tel.policy_probs.max()) * 1.15)
    max_dev = max(1.1, float(np.abs(tel.neighbor_delta_ev).max()) * 1.15)
    for a in range(18):
      ry_top = mat_y + a * row_h
      is_best, is_bt = (a == best_act), (a // 3 == prev_face)
      if is_best:
        gl.add_rect(pol_x + 1.0, ry_top + 1.0, pol_w - 2.0, row_h - 2.0, _rgba("#22d3ee", 0.13))
        gl.add_rect(dev_x + 1.0, ry_top + 1.0, dev_w - 2.0, row_h - 2.0, _rgba("#22d3ee", 0.13))
      bw_p = max(1.5, (float(tel.policy_probs[a]) / max_pol) * (pol_w - 44.0))
      gl.add_rect(pol_x + 3.0, ry_top + row_h * 0.20, bw_p, row_h * 0.60, C_CYAN if is_best else (C_DIM if is_bt else C_VIOLET), radius=2.0)
      dv = float(tel.neighbor_delta_ev[a])
      bw_d = min(dev_w * 0.44, (abs(dv) / max_dev) * (dev_w * 0.44))
      d_col = C_EMERALD if dv < 0.0 else (C_DIM if is_bt else C_CORAL)
      gl.add_rect(dev_mid - bw_d if dv < 0.0 else dev_mid, ry_top + row_h * 0.20, max(1.5, bw_d), row_h * 0.60, d_col, radius=2.0)

    # Sparkline box, Move Tape pills, Footer chips, Nestled T & S frames
    sx, sy, sw, sh = R2_SPARK[0] + 42.0, R2_SPARK[1] + 46.0, R2_SPARK[2] - 58.0, R2_SPARK[3] - 74.0
    gl.add_rect(sx, sy, sw, sh, C_PANEL_DARK, _rgba("#1a273b", 1.0), radius=4.0, border_w=0.9)

    tape_x, tape_y = R3_TAPE[0] + 16.0, R3_TAPE[1] + 54.0
    for _, m_state in self._get_tape_items():
      if tape_x + 35.0 > R3_TAPE[0] + R3_TAPE[2] - 14.0:
        break
      p_bg = _rgba("#0d2938", 1.0) if m_state == "cur" else (_rgba("#111c2b", 1.0) if m_state == "done" else _rgba("#090d14", 1.0))
      p_ec = C_CYAN if m_state == "cur" else (_rgba("#334155", 1.0) if m_state == "done" else _rgba("#1c2636", 1.0))
      gl.add_rect(tape_x, tape_y, 35.0, 30.0, p_bg, p_ec, radius=4.0, border_w=1.3 if m_state == "cur" else 0.8)
      tape_x += 40.0

    for kx, kw, _, _ in self._footer_chips():
      gl.add_rect(kx, FOOTER_RECT[1] + 10.0, kw, 26.0, _rgba("#132032", 1.0), C_CYAN_DIM, radius=4.0, border_w=0.9)

    gl.add_rect(*DST_BOX, _rgba("#08101a", 0.94), C_CYAN_DIM, radius=7.0, border_w=1.3)
    gl.add_rect(*ORG_BOX, _rgba("#100d09", 0.94), _rgba("#92400e", 1.0), radius=7.0, border_w=1.3)
    gl.flush_rects()

    # Guides, connectors & sparkline
    ev_px = px + (max(0.0, min(20.0, tel.ev)) + 0.5) * slot_w
    gl.add_dashed_line(ev_px, py + 4.0, ev_px, py + ph - 2.0, C_AMBER, dash=6.0, gap=4.0, width=1.6)
    gl.add_line(dev_mid, mat_y, dev_mid, mat_y + mat_h, _rgba("#475569", 0.9))
    for f in range(1, 6):
      fy = mat_y + f * 3.0 * row_h
      gl.add_line(pol_x, fy, pol_x + pol_w, fy, _rgba("#192436", 0.9))
      gl.add_line(dev_x, fy, dev_x + dev_w, fy, _rgba("#192436", 0.9))

    gl.add_dashed_line(DST_BOX[0] + DST_BOX[2], DST_BOX[1] + DST_BOX[3] * 0.48, MAIN_X0 + 3.0 * MAIN_CELL - 10.0, MAIN_Y0 + 8.2 * MAIN_CELL, _rgba("#22d3ee", 0.42), dash=7.0, gap=5.0, width=1.1)
    gl.add_dashed_line(ORG_BOX[0], ORG_BOX[1] + ORG_BOX[3] * 0.52, MAIN_X0 + 6.0 * MAIN_CELL + 10.0, MAIN_Y0 + 3.8 * MAIN_CELL, _rgba("#f59e0b", 0.42), dash=7.0, gap=5.0, width=1.1)

    n_exec, n_rem = len(self.ev_history), max(0, len(self.planned_actions) - self.plan_cursor)
    total_x = max(20, n_exec + n_rem)
    for gy_val in (5, 10, 15, 20):
      yy = sy + sh - (gy_val / 21.0) * sh
      gl.add_line(sx, yy, sx + sw, yy, C_SUBGRID)
    gl.flush_lines()

    if n_exec >= 2:
      for i in range(n_exec - 1):
        x0, x1 = sx + (i / total_x) * sw, sx + ((i + 1) / total_x) * sw
        e0, s0 = self.ev_history[i]
        e1, s1 = self.ev_history[i + 1]
        gl.add_quad_tris(
            x0, sy + sh - (max(0.0, e0 - 3.0 * s0) / 21.0) * sh,
            x1, sy + sh - (max(0.0, e1 - 3.0 * s1) / 21.0) * sh,
            x1, sy + sh - (min(21.0, e1 + 3.0 * s1) / 21.0) * sh,
            x0, sy + sh - (min(21.0, e0 + 3.0 * s0) / 21.0) * sh,
            _rgba("#22d3ee", 0.22),
        )
      for i in range(n_exec - 1):
        x0, x1 = sx + (i / total_x) * sw, sx + ((i + 1) / total_x) * sw
        gl.add_thick_line(x0, sy + sh - (min(21.0, self.ev_history[i][0]) / 21.0) * sh,
                          x1, sy + sh - (min(21.0, self.ev_history[i + 1][0]) / 21.0) * sh, 2.4, C_CYAN)
    if n_rem > 0 and n_exec >= 1:
      gl.add_dashed_line(
          sx + ((n_exec - 1) / total_x) * sw, sy + sh - (min(21.0, self.ev_history[-1][0]) / 21.0) * sh,
          sx + ((n_exec - 1 + n_rem) / total_x) * sw, sy + sh, C_EMERALD, dash=7.0, gap=5.0, width=1.6,
      )
    gl.flush_tris()

    # 3D Waterfall + Nestled Target/Origin Nets + Main Staircase Net + Text Overlay
    self._draw_waterfall(gl)
    self._draw_staircase_net(gl, DST_BOX[0] + 18.0, DST_BOX[1] + 46.0, MINI_CELL, self.target_state, gap=2.2, radius=2.2, plate_border=_rgba("#164e63", 1.0), sheen=0.45)
    self._draw_staircase_net(gl, ORG_BOX[0] + 18.0, ORG_BOX[1] + 46.0, MINI_CELL, self.origin_state, gap=2.2, radius=2.2, plate_border=_rgba("#78350f", 1.0), sheen=0.45)
    self._draw_staircase_net(
        gl, MAIN_X0, MAIN_Y0, MAIN_CELL, self.curr_state,
        gap=6.0, radius=6.0, plate_border=_rgba("#2a3d5a", 1.0),
        prev_state=self.anim_prev_state if self.anim_active else None,
        glide_perm=self.anim_perm if self.anim_active else None,
        glide_t=glide_t, sheen=1.0,
    )
    gl.flush_rects()
    gl.draw_text_overlay()

  # ---- Cached HUD Text Overlay ----

  def _get_tape_items(self) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    exec_tail = self.executed_actions[-6:]
    for i, a in enumerate(exec_tail):
      items.append((ACTION_NAMES[a], "cur" if i == len(exec_tail) - 1 else "done"))
    for a in self.planned_actions[self.plan_cursor : self.plan_cursor + 7]:
      items.append((ACTION_NAMES[a], "plan"))
    if len(self.planned_actions) - self.plan_cursor > 7:
      items.append(("...", "plan"))
    return items

  def _footer_chips(self) -> list[tuple[float, float, str, str]]:
    entries = [
        ("Q..N", "Twist"), ("U..L", "Rot"), ("ENTER", "Solve"), (".", "Step"),
        (",", "Undo"), ("SPACE", "Pause"), ("TAB", "Solver"), ("2/3/4", "Ep"),
        ("5", "Scram"), ("6", f"V:{self.sym_views}"), ("7", "Wfall"),
        ("8", f"Glide:{'ON' if self.glide_enabled else 'OFF'}"), ("9", "Set T"),
        ("0", "Swap"), ("[/]", "Spd"), ("HOME", "Rst"), ("F11", "4K Full"),
    ]
    out: list[tuple[float, float, str, str]] = []
    kx = 30.0
    for cap, desc in entries:
      kw = max(24.0, len(cap) * 8.2 + 12.0)
      out.append((kx, kw, cap, desc))
      kx += kw + len(desc) * 7.2 + 19.0
    return out

  def _rebuild_text_surface(self, surf: pygame.Surface, fonts: dict[str, pygame.font.Font]) -> None:
    surf.fill((0, 0, 0, 0))
    f_title, f_hdr, f_big, f_med, f_sm, f_xs = fonts["title"], fonts["hdr"], fonts["big"], fonts["med"], fonts["sm"], fonts["xs"]

    def put(font, txt: str, x: float, y: float, col: tuple[int, int, int], align: str = "left") -> None:
      s = font.render(txt, True, col)
      r = s.get_rect()
      if align == "right":
        r.topright = (int(x), int(y))
      elif align == "center":
        r.midtop = (int(x), int(y))
      else:
        r.topleft = (int(x), int(y))
      surf.blit(s, r)

    put(f_title, "GEODE // NEURAL CUBE TELEMETRY CONSOLE", 36, 24, T_HI)
    put(f_sm, f"MODEL: {self.model_label}   |   ARCH: {self.arch_label}   |   ModernGL 3.3", 505, 29, T_MID)
    status_col = T_EMERALD if self.mode_status == "SOLVED" else (T_AMBER if self.mode_status == "SEARCHING" else T_CYAN)
    step_str = f"MOVES {len(self.executed_actions)}"
    if self.planned_actions:
      step_str += f"/{len(self.executed_actions) + max(0, len(self.planned_actions) - self.plan_cursor)}"
    put(f_hdr, f"SOLVER: {self.solver_name} (V={self.sym_views})  |  {self.mode_status}  |  {step_str}  |  {self.fps_display:4.0f} FPS", 1884, 27, status_col, align="right")

    def panel_hdr(rect, title, sub, col):
      put(f_hdr, title, rect[0] + 14, rect[1] + 9, col)
      put(f_xs, sub, rect[0] + rect[2] - 14, rect[1] + 11, T_MID, align="right")

    tel = self.telemetry
    panel_hdr(L1_CARDS, "DISTANCE & CERTAINTY TELEMETRY", f"EVAL: {tel.eval_ms:4.1f} ms  |  T^-1 o S", T_CYAN)
    panel_hdr(L2_PMF, "DISTANCE PMF DISTRIBUTION // P(d | s)", "21 CLASSES (0..20 HTM)", T_CYAN)
    wf_tag = {"OH_DIST": "48 O_h DIST", "OH_POLICY": "48 O_h POLICY", "ENS_DIST": "ENSEMBLE DIST", "ENS_POLICY": "ENSEMBLE POLICY"}[self.waterfall_mode]
    panel_hdr(L3_WFALL, f"3D WATERFALL // {wf_tag}", "[7] CYCLE MODE", T_MAGENTA)
    panel_hdr(C_ARENA, "LIVE MANIFOLD STATE // 2D STAIRCASE NET", f"{f'GLIDE {int(self.glide_duration * 1000)}ms' if self.glide_enabled else 'INSTANT'}   |   LAST: {self.last_move_label}", T_CYAN)
    best_a = int(np.argmin(tel.neighbor_delta_ev))
    panel_hdr(R1_MOVES, "18-MOVE POLICY pi(a|s)  &  NEIGHBOR dEV", f"BEST dEV: {ACTION_NAMES[best_a]}", T_VIOLET)
    panel_hdr(R2_SPARK, "EV DESCENT TRAJECTORY // +-3s RIBBON", f"POINTS: {len(self.ev_history)}", T_EMERALD)
    panel_hdr(R3_TAPE, "MOVE SEQUENCE TAPE", f"EXEC {len(self.executed_actions)}  ·  QUEUED {max(0, len(self.planned_actions) - self.plan_cursor)}", T_AMBER)

    lx, ly, lw, _ = L1_CARDS
    cw, ch = (lw - 36.0) / 3.0, 82.0
    std_lbl, std_val, std_sub = (
        ("ENSEMBLE STD (s)", f"{tel.member_std:.3f} mv", f"O_h std {tel.sym_std:.3f}")
        if tel.member_std is not None
        else ("O_h SYM STD (s)", f"{tel.sym_std:.3f} mv", f"{self.sym_views}-view consensus")
    )
    sr_val = f"{self.search_nodes:,}" if self.search_nodes > 0 else "READY"
    sr_sub = (f"{self.search_ms:.0f} ms · {self.search_st_per_sec / 1000.0:.1f}k/s" if self.search_st_per_sec > 0 else f"{self.search_ms:.0f} ms") if self.search_nodes > 0 else f"{self.solver_name} (W={self.beam_width})"
    cards = [
        ("EXPECTED DIST (EV)", f"{tel.ev:5.2f}", "moves to target", T_CYAN, True),
        ("MAP / MODE", f"d = {tel.mode:2d}", f"peak P = {tel.mode_prob * 100.0:4.1f}%", T_EMERALD, False),
        ("QUANTILE BAND", f"{tel.q25:2d} - {tel.q75:2d}", "IQR [Q25 .. Q75]", T_VIOLET, False),
        ("SHANNON ENTROPY", f"{tel.entropy:4.2f} nats", f"certainty {tel.certainty_pct:4.1f}%", T_AMBER, False),
        (std_lbl, std_val, std_sub, T_CYAN, False),
        ("SEARCH TELEMETRY", sr_val, sr_sub, T_HI, False),
    ]
    for i, (lbl, big, sub, col, is_hi) in enumerate(cards):
      r, c = divmod(i, 3)
      kx, ky = lx + 12.0 + c * (cw + 6.0), ly + 46.0 + r * (ch + 8.0)
      put(f_xs, lbl, kx + 9, ky + 8, T_MID)
      put(f_big if is_hi else f_med, big, kx + 9, ky + 27, col)
      put(f_xs, sub, kx + 9, ky + 61, T_DIM)

    px, py, pw, ph = L2_PMF[0] + 42.0, L2_PMF[1] + 48.0, L2_PMF[2] - 58.0, L2_PMF[3] - 82.0
    slot_w = pw / 21.0
    for i in range(0, 21, 2):
      put(f_xs, str(i), px + (i + 0.5) * slot_w, py + ph + 5, T_MID, align="center")
    ev_px = px + (max(0.0, min(20.0, tel.ev)) + 0.5) * slot_w
    put(f_xs, f"EV {tel.ev:.2f}", min(px + pw - 58, max(px + 4, ev_px + 6)), py + 6, T_AMBER)

    wx, wy, ww, wh = L3_WFALL[0] + 22.0, L3_WFALL[1] + 48.0, L3_WFALL[2] - 38.0, L3_WFALL[3] - 78.0
    if self.waterfall_mode in ("OH_DIST", "OH_POLICY"):
      put(f_xs, "BACK 24: MIRRORS (O_h \\ SO(3))", wx + 12, wy + 8, T_MAGENTA)
      put(f_xs, "FRONT 24: PROPER ROTATIONS (SO(3))", wx + 12, wy + 24, T_CYAN)
    else:
      n_m = 1 if tel.member_dist is None else tel.member_dist.shape[0]
      put(f_xs, f"STACKED ENSEMBLE MEMBERS (M={n_m})", wx + 12, wy + 8, T_AMBER)
    n_b = 21 if "DIST" in self.waterfall_mode else 18
    curve_w = (ww - 42.0) - min(44.0, (ww - 42.0) * 0.14)
    for bi in range(0, n_b, 4 if n_b == 21 else 3):
      put(f_xs, str(bi) if n_b == 21 else ACTION_NAMES[bi], wx + 18.0 + (bi / max(1, n_b - 1)) * curve_w, wy + wh - 11, T_MID, align="center")

    for lbl, (fx, fy, al) in zip(FACE_LABELS, [
        (MAIN_X0 - 10, MAIN_Y0 + 1.5 * MAIN_CELL - 6, "right"),
        (MAIN_X0 - 10, MAIN_Y0 + 4.5 * MAIN_CELL - 6, "right"),
        (MAIN_X0 + 6.0 * MAIN_CELL + 12, MAIN_Y0 + 4.5 * MAIN_CELL - 6, "left"),
        (MAIN_X0 + 3.0 * MAIN_CELL - 10, MAIN_Y0 + 7.5 * MAIN_CELL - 6, "right"),
        (MAIN_X0 + 9.0 * MAIN_CELL + 12, MAIN_Y0 + 7.5 * MAIN_CELL - 6, "left"),
        (MAIN_X0 + 9.0 * MAIN_CELL + 12, MAIN_Y0 + 10.5 * MAIN_CELL - 6, "left"),
    ]):
      put(f_xs, lbl, fx, fy, T_DIM, align=al)

    put(f_sm, "DESTINATION // TARGET (T)", DST_BOX[0] + 12, DST_BOX[1] + 9, T_CYAN)
    put(f_xs, "SOLVED  [9: SET ARBITRARY]" if self.target_frame.is_solved_target else "ARBITRARY  [SHIFT+9: SOLVED]", DST_BOX[0] + 12, DST_BOX[1] + 26, T_MID)
    put(f_sm, "ORIGIN // ENDPOINT (S)", ORG_BOX[0] + 12, ORG_BOX[1] + 9, T_AMBER)
    put(f_xs, f"{self.endpoint_source} #{self.endpoint_idx:04d}", ORG_BOX[0] + 12, ORG_BOX[1] + 26, T_MID)

    rx, ry, rw, rh = R1_MOVES
    pol_x, pol_w = rx + 56.0, rw * 0.37
    dev_x, dev_w = pol_x + pol_w + 24.0, rw * 0.41
    mat_y, mat_h = ry + 48.0, rh - 82.0
    row_h = mat_h / 18.0
    prev_face = (self.executed_actions[-1] // 3) if self.executed_actions else -1
    for a in range(18):
      ry_txt = mat_y + a * row_h + (row_h - 14.0) * 0.5
      is_best = (a == best_a) and not self.target_frame.matches(self.curr_state)
      is_bt = (a // 3 == prev_face)
      put(f_sm, f"{ACTION_NAMES[a]}{'*' if is_best else ' '}", rx + 14, ry_txt, T_CYAN if is_best else (T_DIM if is_bt else T_HI))
      put(f_xs, f"{tel.policy_probs[a] * 100.0:4.1f}%", pol_x + pol_w - 4, ry_txt + 1, T_HI if is_best else T_MID, align="right")
      dv = float(tel.neighbor_delta_ev[a])
      put(f_xs, f"{dv:+.2f}", dev_x + dev_w - 4 if dv >= 0 else dev_x + 4, ry_txt + 1, T_EMERALD if dv < 0 else (T_DIM if is_bt else T_CORAL), align="right" if dv >= 0 else "left")
    put(f_xs, "Policy pi(a|s) %", pol_x + pol_w * 0.5, mat_y + mat_h + 7, T_VIOLET, align="center")
    put(f_xs, "Neighbor dEV (<- down | up ->)", dev_x + dev_w * 0.5, mat_y + mat_h + 7, T_EMERALD, align="center")

    sx, sy, sw, sh = R2_SPARK[0] + 42.0, R2_SPARK[1] + 46.0, R2_SPARK[2] - 58.0, R2_SPARK[3] - 74.0
    for gy_val in (0, 10, 20):
      put(f_xs, f"{gy_val:2d}", sx - 6, sy + sh - (gy_val / 21.0) * sh - 6, T_MID, align="right")

    tape_x, tape_y = R3_TAPE[0] + 16.0, R3_TAPE[1] + 61.0
    for m_str, m_state in self._get_tape_items():
      if tape_x + 35.0 > R3_TAPE[0] + R3_TAPE[2] - 14.0:
        break
      put(f_sm, m_str, tape_x + 17.5, tape_y, T_CYAN if m_state == "cur" else (T_HI if m_state == "done" else T_DIM), align="center")
      tape_x += 40.0

    for kx, kw, cap, desc in self._footer_chips():
      put(f_xs, cap, kx + kw * 0.5, FOOTER_RECT[1] + 16.0, T_CYAN, align="center")
      put(f_xs, desc, kx + kw + 5.0, FOOTER_RECT[1] + 16.0, T_MID)

  def run(self) -> None:
    pygame.init()
    info = pygame.display.Info()
    desk_w, desk_h = int(info.current_w), int(info.current_h)
    if self.window_size is not None:
      win_w, win_h = self.window_size
    else:
      win_w = max(1280, min(1920, int(desk_w * 0.85)))
      win_h = int(round(win_w * 9.0 / 16.0))
      if win_h > int(desk_h * 0.88):
        win_h = int(desk_h * 0.88)
        win_w = int(round(win_h * 16.0 / 9.0))

    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, 1)

    is_fullscreen = self.start_fullscreen
    def _set_mode(fs: bool, w: int, h: int) -> None:
      flags = pygame.OPENGL | pygame.DOUBLEBUF | (pygame.FULLSCREEN if fs else pygame.RESIZABLE)
      try:
        pygame.display.set_mode((0, 0) if fs else (w, h), flags)
      except pygame.error:
        pygame.display.set_mode((desk_w, desk_h) if fs else (w, h), flags)

    _set_mode(is_fullscreen, win_w, win_h)
    pygame.display.set_caption("GEODE // Neural Cube Telemetry Console")

    gl = ModernGLCanvas(moderngl.create_context(), C_BG)
    mono = pygame.font.match_font("cascadiamono,consolas,dejavusansmono,liberationmono,monospace")
    fonts = {
        "title": pygame.font.Font(mono, 20), "hdr": pygame.font.Font(mono, 15),
        "big": pygame.font.Font(mono, 26), "med": pygame.font.Font(mono, 21),
        "sm": pygame.font.Font(mono, 14), "xs": pygame.font.Font(mono, 12),
    }
    for k in ("title", "hdr", "big", "med"):
      fonts[k].set_bold(True)
    text_surf = pygame.Surface((int(LOGICAL_W), int(LOGICAL_H)), pygame.SRCALPHA)

    self._trigger_eval()
    clock = pygame.time.Clock()
    running = True
    try:
      while running:
        now = time.perf_counter()
        for event in pygame.event.get():
          if event.type == pygame.QUIT:
            running = False
          elif event.type == pygame.VIDEORESIZE and not is_fullscreen:
            win_w, win_h = max(640, event.w), max(360, event.h)
          elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_F11:
              is_fullscreen = not is_fullscreen
              _set_mode(is_fullscreen, win_w, win_h)
              self.text_dirty = True
            elif not self._handle_key(event):
              running = False

        glide_t = self._update(now)
        cur_fps = clock.get_fps()
        if cur_fps > 0.0:
          self.fps_display = 0.85 * self.fps_display + 0.15 * cur_fps
        if now - self._last_fps_refresh >= 0.40 and not self.anim_active:
          self._last_fps_refresh = now
          self.text_dirty = True

        if self.text_dirty:
          self._rebuild_text_surface(text_surf, fonts)
          gl.upload_text_surface(text_surf)
          self.text_dirty = False

        cur_w, cur_h = pygame.display.get_window_size()
        self._render_gl(gl, cur_w, cur_h, glide_t)
        pygame.display.flip()
        clock.tick(120)
    finally:
      self.worker.shutdown()
      pygame.quit()


# ==============================================================================
# 4. CLI & OPTIONAL TKINTER CHECKPOINT PICKER
# ==============================================================================

def _pick_checkpoints_gui() -> list[str]:
  from tkinter import Tk, filedialog

  root = Tk()
  root.withdraw()
  root.attributes("-topmost", True)
  paths = filedialog.askopenfilenames(
      initialdir="checkpoints" if os.path.isdir("checkpoints") else ".",
      title="Select One or More GEODE Models (.ckpt or .pt)",
      filetypes=[
          ("GEODE Models (*.ckpt, *.pt)", "*.ckpt *.pt"),
          ("Lightning Checkpoints (*.ckpt)", "*.ckpt"),
          ("Shrunk Models (*.pt)", "*.pt"),
          ("All Files", "*.*"),
      ],
  )
  root.destroy()
  return list(paths)


def _auto_load_endpoints(
    endpoints_file: str | None, ckpt_paths: list[str], indices: list[str] | None, count: int, seed: int
) -> tuple[np.ndarray, str]:
  if endpoints_file is not None:
    arr, _, _, resolved = load_endpoints_file(endpoints_file, indices=indices, num_cases=None if indices else count, seed=seed)
    return arr, os.path.splitext(os.path.basename(resolved))[0][:14]
  candidates = [
      os.path.join("data", "master_archive_data", "master_endpoints.dat"),
      os.path.join("data", "master_archive_data", "master_paths.dat"),
  ] + [os.path.join(os.path.dirname(p), "train_endpoints.dat") for p in ckpt_paths]
  for cand in candidates:
    if os.path.exists(cand):
      arr, _, _, resolved = load_endpoints_file(cand, num_cases=count, seed=seed)
      return arr, os.path.splitext(os.path.basename(resolved))[0][:14]
  arr, _ = random_scrambles_batch(count, 20, rng=np.random.default_rng(seed))
  return arr, "rnd_d20"


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="GEODE // ModernGL Neural Cube Telemetry Console.")
  p.add_argument("--ckpt", type=str, nargs="+", default=None, help="One or more GEODE .ckpt paths (opens picker if omitted).")
  p.add_argument("--ensemble-mode", type=str, default="linear", choices=["linear", "log_pool"])
  p.add_argument("--device", type=str, default=None)
  p.add_argument("--no-amp", action="store_true")
  p.add_argument("--endpoints-file", type=str, default=None)
  p.add_argument("--endpoint-indices", type=str, nargs="+", default=None)
  p.add_argument("--num-endpoints", type=int, default=128)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--solver", type=str, default="bi_beam", choices=list(SOLVER_CYCLE))
  p.add_argument("--sym-views", type=int, default=48, choices=list(VIEW_CYCLE))
  p.add_argument("--beam-width", type=int, default=512)
  p.add_argument("--no-glide", action="store_true")
  p.add_argument("--glide-ms", type=int, default=140)
  p.add_argument("--fullscreen", action="store_true")
  p.add_argument("--width", type=int, default=None)
  p.add_argument("--height", type=int, default=None)
  return p.parse_args()


def main() -> None:
  args = parse_args()
  ckpt_paths = list(args.ckpt) if args.ckpt else _pick_checkpoints_gui()
  if not ckpt_paths:
    raise SystemExit("No GEODE checkpoint selected. Exiting.")

  device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
  members = [GeodeModelEvaluator(p, device=device, use_amp=not args.no_amp) for p in ckpt_paths]
  if len(members) == 1:
    evaluator: CubeEvaluator = members[0]
    cfg = getattr(members[0].model, "cfg", None)
    run_name = getattr(cfg, "run_name", "") or os.path.basename(os.path.dirname(ckpt_paths[0])) or os.path.basename(ckpt_paths[0])
    model_label, arch_label = run_name[:34], getattr(cfg, "arch", "mlp_v1")
  else:
    evaluator = EnsembleEvaluator(members, mode=args.ensemble_mode)
    model_label, arch_label = f"ENSEMBLE ({len(members)}x {args.ensemble_mode})", "multi"

  endpoints, ep_src = _auto_load_endpoints(args.endpoints_file, ckpt_paths, args.endpoint_indices, args.num_endpoints, args.seed)
  print(f"[Simulate] Loaded {model_label} on {device} | Endpoints: {len(endpoints)} from '{ep_src}'")

  app = GeodeConsoleApp(
      evaluator=evaluator,
      endpoints=endpoints,
      endpoint_source=ep_src,
      model_label=model_label,
      arch_label=arch_label,
      initial_solver=args.solver,
      initial_views=args.sym_views,
      beam_width=args.beam_width,
      glide_enabled=not args.no_glide,
      glide_duration=max(0.03, args.glide_ms / 1000.0),
      fullscreen=args.fullscreen,
      window_size=(args.width, args.height) if (args.width and args.height) else None,
  )
  app.run()


if __name__ == "__main__":
  main()