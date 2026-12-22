# 2026 - copyright - all rights reserved - clayton thomas baber

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import torch

from cube import Cube


# ==============================================================================
# 1. CANONICAL GROUP TABLES & SYMMETRY VIEW SUBGROUPS
# ==============================================================================

SOLVED_STATE: np.ndarray = np.arange(54, dtype=np.uint8)
CENTERS: tuple[int, ...] = (4, 13, 22, 31, 40, 49)

ACTIONS_NP: np.ndarray = np.array(Cube.actions, dtype=np.int64)                      # (18, 54)
ANTI_ACTIONS_NP: np.ndarray = np.array(Cube.anti_actions, dtype=np.int64)            # (18,)
ROTATIONS_NP: np.ndarray = np.array(Cube.rotations, dtype=np.int64)                  # (24, 54)
ANTI_ROTATIONS_NP: np.ndarray = np.array(Cube.anti_rotations, dtype=np.int64)        # (24,)
ACTION_TRANSFORMS_NP: np.ndarray = np.array(Cube.action_transforms, dtype=np.int64)  # (48, 18)
NON_BT_MOVES_NP: np.ndarray = np.array(
    [[a for a in range(18) if (a // 3) != f] for f in range(6)],
    dtype=np.int64,
)  # (6, 15)

def _derive_face_tables() -> tuple[tuple[int, ...], tuple[int, ...], tuple[tuple[int, ...], ...]]:
  """Derives opposite commuting faces, axis IDs, and canonical next-move lists directly from Cube.actions."""
  opp = [-1] * 6
  for f1 in range(6):
    a1 = ACTIONS_NP[3 * f1]
    for f2 in range(6):
      if f1 == f2:
        continue
      a2 = ACTIONS_NP[3 * f2]
      if np.array_equal(a1[a2], a2[a1]):
        opp[f1] = f2
        break
    if opp[f1] < 0:
      raise RuntimeError(f"Could not identify commuting opposite face for face {f1} from Cube.actions.")
  opp_t = tuple(opp)
  axis_t = tuple(min(f, opp_t[f]) for f in range(6))
  canon = []
  for f in range(6):
    forbidden = {f}
    if f > opp_t[f]:
      forbidden.add(opp_t[f])
    canon.append(tuple(a for a in range(18) if (a // 3) not in forbidden))
  return opp_t, axis_t, tuple(canon)


OPPOSITE_FACE, FACE_AXIS, CANONICAL_MOVES = _derive_face_tables()
CANONICAL_MOVES_NP: tuple[np.ndarray, ...] = tuple(
    np.array(moves, dtype=np.int64) for moves in CANONICAL_MOVES
)  # 15 moves after L/U/F (faces 0..2), 12 moves after R/D/B (faces 3..5)

# Action index -> notation string ("L1" .. "B1")
ACTION_NAMES: tuple[str, ...] = tuple(
    name for name, _ in sorted(Cube.notation.items(), key=lambda kv: kv[1])
)

# Center-tuple -> rotation index (0..23) lookup for O(1) center-frame alignment
_CENTER_TO_ROT: dict[tuple[int, ...], int] = {
    tuple(int(ROTATIONS_NP[r, c]) for c in CENTERS): r for r in range(24)
}

# Exact geometric subgroups of SO(3) / O_h for deterministic inference subsampling:
#   1  -> Identity
#   2  -> Identity + L<->R mirror (when 48-sym available)
#   4  -> Klein 4-group V_4 (180-deg rotations around all 3 axes)
#   6  -> 6-face cover (each face on U once)
#   8  -> V_4 x Z_2 (Klein 4-group + mirror)
#   12 -> Chiral tetrahedral subgroup A_4
#   24 -> Full proper rotation group SO(3)
#   48 -> Full octahedral group O_h
_SUBGROUP_V4: tuple[int, ...] = (0, 2, 5, 8)
_SUBGROUP_FACE6: tuple[int, ...] = (0, 4, 1, 2, 6, 3)
_SUBGROUP_A4: tuple[int, ...] = (0, 2, 5, 8, 10, 11, 17, 18, 19, 20, 21, 22)


def get_sym_view_indices(sym_views: int | None, num_symmetries: int = 48) -> tuple[int, ...]:
  """Returns deterministic O_h view indices for fast or full symmetry consensus."""
  total = int(num_symmetries)
  if sym_views is None or sym_views >= total:
    return tuple(range(total))
  k = max(1, int(sym_views))
  if k == 1:
    return (0,)
  if k == 2:
    return (0, 24) if total >= 48 else (0, 2)
  if k == 4:
    return _SUBGROUP_V4
  if k == 6:
    return _SUBGROUP_FACE6
  if k == 8:
    return _SUBGROUP_V4 + tuple(i + 24 for i in _SUBGROUP_V4) if total >= 48 else tuple(range(0, 24, 3))
  if k == 12:
    return _SUBGROUP_A4
  if k == 24:
    return tuple(range(24))
  idx = np.linspace(0, total - 1, num=k, dtype=np.int64)
  out = sorted({int(i) for i in idx} | {0})
  if len(out) < k:
    for c in range(total):
      if c not in out:
        out.append(c)
        if len(out) == k:
          break
  return tuple(out[:k])


# ==============================================================================
# 2. STATE CONVERSION, GROUP OPS & CENTER-FRAME ALIGNMENT
# ==============================================================================

def as_state_u8(state: Cube | np.ndarray | torch.Tensor | Sequence[int]) -> np.ndarray:
  """Normalizes any single cube state representation to a contiguous (54,) uint8 array."""
  if isinstance(state, Cube):
    arr = np.asarray(state.state, dtype=np.uint8)
  elif isinstance(state, torch.Tensor):
    arr = state.detach().to(device="cpu", dtype=torch.uint8).numpy()
  else:
    arr = np.asarray(state, dtype=np.uint8)
  if arr.shape != (54,):
    raise ValueError(f"Expected single state of shape (54,), got {arr.shape}")
  return np.ascontiguousarray(arr, dtype=np.uint8)


def as_batch_u8(states: Cube | np.ndarray | torch.Tensor | Sequence) -> np.ndarray:
  """Normalizes one or more cube states to a contiguous (B, 54) uint8 numpy array."""
  if isinstance(states, Cube):
    return as_state_u8(states)[None, :]
  if isinstance(states, torch.Tensor):
    arr = states.detach().to(device="cpu", dtype=torch.uint8).numpy()
  else:
    arr = np.asarray(states, dtype=np.uint8)
  if arr.ndim == 1:
    if arr.shape != (54,):
      raise ValueError(f"Expected state of shape (54,), got {arr.shape}")
    arr = arr[None, :]
  elif arr.ndim != 2 or arr.shape[1] != 54:
    raise ValueError(f"Expected batch of shape (B, 54), got {arr.shape}")
  return np.ascontiguousarray(arr, dtype=np.uint8)


def state_key(state: np.ndarray | torch.Tensor | Sequence[int]) -> bytes:
  """Compact 54-byte hashable key for visited sets, caches, and bidirectional search."""
  return as_state_u8(state).tobytes()


def invert_state(state: np.ndarray | Sequence[int]) -> np.ndarray:
  """Computes exact group inverse T^{-1} such that T^{-1}[T[i]] == i."""
  s = as_state_u8(state)
  return np.argsort(s).astype(np.uint8)


def apply_action(state: np.ndarray, action: int) -> np.ndarray:
  """Applies a single right-acting HTM turn: S_next = S o a."""
  return np.ascontiguousarray(state[ACTIONS_NP[int(action)]], dtype=np.uint8)


def apply_actions_batch(states: np.ndarray, actions: np.ndarray) -> np.ndarray:
  """Applies per-row right-acting HTM turns to (B, 54) uint8 states."""
  idx = ACTIONS_NP[np.asarray(actions, dtype=np.int64)]  # (B, 54)
  return np.take_along_axis(states, idx, axis=1)


def expand_neighbors(states: np.ndarray) -> np.ndarray:
  """Expands all 18 right-acting Cayley neighbors: (B, 54) -> (B, 18, 54) uint8."""
  batch = as_batch_u8(states)
  return np.ascontiguousarray(batch[:, ACTIONS_NP], dtype=np.uint8)


def apply_word(state: np.ndarray | Sequence[int], word: Iterable[int]) -> np.ndarray:
  """Applies a sequence of HTM actions left-to-right."""
  cur = as_state_u8(state).copy()
  for a in word:
    cur = cur[ACTIONS_NP[int(a)]]
  return np.ascontiguousarray(cur, dtype=np.uint8)


def invert_word(word: Sequence[int]) -> list[int]:
  """Returns the exact inverse move sequence M^{-1}."""
  return [int(ANTI_ACTIONS_NP[int(a)]) for a in reversed(word)]


def simplify_word(word: Sequence[int]) -> list[int]:
  """
  Algebraically reduces an HTM action sequence to canonical normal form in O(n):
    - Merges same-face quarter-turns mod 4 (e.g. U1 U1 -> U2, U1 U3 -> cancel)
    - Commutes opposite-face pairs into canonical order (L before R, U before D, F before B)
    - Collapses cascading cancellations across emptied axis blocks (e.g. U1 R2 R2 U1 -> U2)
  """
  stack: list[list[int]] = []  # [axis_face_lo, q_lo (0..3), q_hi (0..3)]
  for a_raw in word:
    a = int(a_raw)
    f = a // 3
    q = (a % 3) + 1
    ax = FACE_AXIS[f]
    is_hi = (f != ax)
    if stack and stack[-1][0] == ax:
      if is_hi:
        stack[-1][2] = (stack[-1][2] + q) & 3
      else:
        stack[-1][1] = (stack[-1][1] + q) & 3
      if stack[-1][1] == 0 and stack[-1][2] == 0:
        stack.pop()
    else:
      stack.append([ax, 0, q] if is_hi else [ax, q, 0])

  out: list[int] = []
  for ax, q_lo, q_hi in stack:
    if q_lo:
      out.append(3 * ax + (q_lo - 1))
    if q_hi:
      out.append(3 * OPPOSITE_FACE[ax] + (q_hi - 1))
  return out


def find_rotation_index(state: np.ndarray | Sequence[int]) -> int:
  """Finds the unique rotation index (0..23) matching the state's 6 center stickers."""
  s = as_state_u8(state)
  center_tuple = tuple(int(s[c]) for c in CENTERS)
  if center_tuple not in _CENTER_TO_ROT:
    raise ValueError(
        f"State center tuple {center_tuple} does not match any valid whole-cube rotation."
    )
  return _CENTER_TO_ROT[center_tuple]


def canonicalize_orientation(state: np.ndarray | Sequence[int]) -> tuple[np.ndarray, int]:
  """Unrotates a state back to the solved center frame. Returns (canonical_state, rot_idx)."""
  s = as_state_u8(state)
  r = find_rotation_index(s)
  if r == 0:
    return s.copy(), 0
  return np.ascontiguousarray(s[ROTATIONS_NP[ANTI_ROTATIONS_NP[r]]], dtype=np.uint8), r


def align_target_to_state(
    target: np.ndarray | Sequence[int],
    state: np.ndarray | Sequence[int],
) -> np.ndarray:
  """
  Rotates `target` by a whole-cube rotation so its 6 centers match `state`'s centers.
  Guarantees T_aligned^{-1} o S lies in the fixed-center group trained by GEODE.
  """
  t = as_state_u8(target)
  r_s = find_rotation_index(state)
  r_t = find_rotation_index(t)
  if r_s == r_t:
    return t.copy()
  t_canon = t[ROTATIONS_NP[ANTI_ROTATIONS_NP[r_t]]]
  return np.ascontiguousarray(t_canon[ROTATIONS_NP[r_s]], dtype=np.uint8)


def random_scramble(
    depth: int,
    rng: np.random.Generator | None = None,
    start: np.ndarray | None = None,
) -> tuple[np.ndarray, list[int]]:
  """Generates a non-backtracking random scramble of length `depth`."""
  if rng is None:
    rng = np.random.default_rng()
  cur = SOLVED_STATE.copy() if start is None else as_state_u8(start).copy()
  word: list[int] = []
  prev_face = -1
  for _ in range(int(depth)):
    if prev_face < 0:
      a = int(rng.integers(0, 18))
    else:
      a = int(NON_BT_MOVES_NP[prev_face, int(rng.integers(0, 15))])
    prev_face = a // 3
    cur = cur[ACTIONS_NP[a]]
    word.append(a)
  return np.ascontiguousarray(cur, dtype=np.uint8), word


def random_scrambles_batch(
    count: int,
    depth: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
  """Vectorized batch of `count` non-backtracking random scrambles of length `depth`."""
  if rng is None:
    rng = np.random.default_rng()
  count = int(count)
  depth = int(depth)
  states = np.broadcast_to(SOLVED_STATE, (count, 54)).copy()
  words = np.empty((count, depth), dtype=np.uint8)
  prev_face: np.ndarray | None = None
  for step in range(depth):
    if prev_face is None:
      acts = rng.integers(0, 18, size=count, dtype=np.int64)
    else:
      r15 = rng.integers(0, 15, size=count, dtype=np.int64)
      acts = NON_BT_MOVES_NP[prev_face, r15]
    prev_face = acts // 3
    states = apply_actions_batch(states, acts)
    words[:, step] = acts.astype(np.uint8)
  return states, words


# ==============================================================================
# 3. TARGET FRAME (UNIVERSAL ARBITRARY-DESTINATION REMAPPING)
# ==============================================================================

@dataclass
class TargetFrame:
  """
  Represents an arbitrary destination cube state T and caches T^{-1} for exact
  group-equivariant remapping:
      R = T^{-1} o S  <=>  R[i] = T_inv[S[i]]
  Because left-multiplication commutes with right-acting moves (S o a), both the
  exact HTM distance to T and GEODE's descent policy head transfer with zero loss.
  """

  target: np.ndarray
  target_inv: np.ndarray = field(init=False)
  target_key: bytes = field(init=False)
  is_solved_target: bool = field(init=False)
  rotation_index: int = field(init=False)
  _gpu_inv_cache: dict[str, torch.Tensor] = field(default_factory=dict, init=False, repr=False)

  def __post_init__(self) -> None:
    self.target = as_state_u8(self.target).copy()
    self.target.setflags(write=False)
    self.target_inv = invert_state(self.target)
    self.target_inv.setflags(write=False)
    self.target_key = self.target.tobytes()
    self.is_solved_target = bool(np.array_equal(self.target, SOLVED_STATE))
    self.rotation_index = find_rotation_index(self.target)

  @classmethod
  def solved(cls) -> "TargetFrame":
    return _SOLVED_TARGET_FRAME

  @classmethod
  def from_state(
      cls,
      target: Cube | np.ndarray | torch.Tensor | Sequence[int] | None,
      align_to: Cube | np.ndarray | torch.Tensor | Sequence[int] | None = None,
  ) -> "TargetFrame":
    t = SOLVED_STATE.copy() if target is None else as_state_u8(target)
    if align_to is not None:
      t = align_target_to_state(t, align_to)
    if np.array_equal(t, SOLVED_STATE):
      return _SOLVED_TARGET_FRAME
    return cls(t)

  def aligned_to(self, state: Cube | np.ndarray | torch.Tensor | Sequence[int]) -> "TargetFrame":
    """Returns a TargetFrame whose 6 centers match `state`'s orientation."""
    if find_rotation_index(state) == self.rotation_index:
      return self
    return TargetFrame(align_target_to_state(self.target, state))

  def remap_np(self, states_u8: np.ndarray) -> np.ndarray:
    """Remaps (54,) or (B, 54) uint8 states to canonical back-to-solved coordinates."""
    if self.is_solved_target:
      return np.ascontiguousarray(states_u8, dtype=np.uint8)
    return np.ascontiguousarray(self.target_inv[states_u8], dtype=np.uint8)

  def remap_torch(self, states_u8: torch.Tensor) -> torch.Tensor:
    """Zero-copy fast path on solved; single GPU gather T_inv[S] for arbitrary targets."""
    if self.is_solved_target:
      return states_u8.to(dtype=torch.uint8)
    dev_key = str(states_u8.device)
    inv_t = self._gpu_inv_cache.get(dev_key)
    if inv_t is None:
      inv_t = torch.from_numpy(self.target_inv.copy()).to(device=states_u8.device, dtype=torch.uint8)
      self._gpu_inv_cache[dev_key] = inv_t
    return inv_t[states_u8.long()]

  def matches(self, states_u8: np.ndarray) -> bool | np.ndarray:
    """Checks exact equality against this target for (54,) or (B, 54) arrays."""
    arr = np.asarray(states_u8, dtype=np.uint8)
    if arr.ndim == 1:
      return bool(np.array_equal(arr, self.target))
    return np.all(arr == self.target[None, :], axis=1)


_SOLVED_TARGET_FRAME = TargetFrame(SOLVED_STATE)


# ==============================================================================
# 4. VECTORIZED GOAL-CONDITIONED ENVIRONMENT (RL / SELF-PLAY READY)
# ==============================================================================

class BatchCubeEnv:
  """
  Vectorized CPU/GPU Rubik's Cube environment supporting arbitrary per-env goals.
  Shares exact group physics between solvers, benchmarks, and future RL / self-play.
  """

  def __init__(self, device: str | torch.device = "cpu"):
    self.device = torch.device(device)
    self._action_perms = torch.tensor(Cube.actions, dtype=torch.long, device=self.device)
    self._solved = torch.arange(54, dtype=torch.uint8, device=self.device)
    self._rew_step = torch.tensor(-1.0, dtype=torch.float32, device=self.device)
    self._rew_done = torch.tensor(0.0, dtype=torch.float32, device=self.device)

    self.states: torch.Tensor | None = None          # (B, 54) uint8
    self.targets: torch.Tensor | None = None         # (B, 54) uint8
    self.targets_inv: torch.Tensor | None = None     # (B, 54) uint8
    self.dones: torch.Tensor | None = None           # (B,) bool
    self.step_counts: torch.Tensor | None = None     # (B,) long
    self.last_faces: torch.Tensor | None = None      # (B,) long (-1 initially)

  @property
  def batch_size(self) -> int:
    return 0 if self.states is None else int(self.states.size(0))

  def reset(
      self,
      starts: np.ndarray | torch.Tensor | None = None,
      targets: TargetFrame | np.ndarray | torch.Tensor | None = None,
      *,
      batch_size: int | None = None,
      scramble_depth: int = 0,
      rng: np.random.Generator | None = None,
  ) -> torch.Tensor:
    if starts is None:
      b = 1 if batch_size is None else int(batch_size)
      if scramble_depth > 0:
        s_np, _ = random_scrambles_batch(b, scramble_depth, rng=rng)
        s_t = torch.from_numpy(s_np).to(device=self.device, dtype=torch.uint8)
      else:
        s_t = self._solved.unsqueeze(0).expand(b, -1).clone()
    elif isinstance(starts, torch.Tensor):
      s_t = starts.to(device=self.device, dtype=torch.uint8)
      if s_t.dim() == 1:
        s_t = s_t.unsqueeze(0)
      s_t = s_t.clone()
    else:
      s_t = torch.from_numpy(as_batch_u8(starts)).to(device=self.device, dtype=torch.uint8).clone()

    b = int(s_t.size(0))
    if targets is None:
      t_t = self._solved.unsqueeze(0).expand(b, -1).clone()
      t_inv = t_t.clone()
    elif isinstance(targets, TargetFrame):
      t_single = torch.from_numpy(targets.target.copy()).to(device=self.device, dtype=torch.uint8)
      ti_single = torch.from_numpy(targets.target_inv.copy()).to(device=self.device, dtype=torch.uint8)
      t_t = t_single.unsqueeze(0).expand(b, -1).clone()
      t_inv = ti_single.unsqueeze(0).expand(b, -1).clone()
    else:
      t_np = as_batch_u8(targets)
      if t_np.shape[0] == 1 and b > 1:
        t_np = np.broadcast_to(t_np, (b, 54)).copy()
      if t_np.shape[0] != b:
        raise ValueError(f"Batch size mismatch: starts={b}, targets={t_np.shape[0]}")
      t_t = torch.from_numpy(t_np).to(device=self.device, dtype=torch.uint8).clone()
      t_inv = torch.argsort(t_t.long(), dim=-1).to(dtype=torch.uint8)

    self.states = s_t
    self.targets = t_t
    self.targets_inv = t_inv
    self.dones = (self.states == self.targets).all(dim=-1)
    self.step_counts = torch.zeros(b, dtype=torch.long, device=self.device)
    self.last_faces = torch.full((b,), -1, dtype=torch.long, device=self.device)
    return self.states.clone()

  def canonical_obs(self) -> torch.Tensor:
    """Returns canonical back-to-solved states (T_i^{-1} o S_i) of shape (B, 54) uint8."""
    assert self.states is not None and self.targets_inv is not None, "Call reset() first."
    return torch.gather(self.targets_inv, 1, self.states.long())

  def legal_action_mask(self, avoid_same_face: bool = True) -> torch.Tensor:
    """Returns (B, 18) bool mask; optionally masks immediate same-face turns."""
    assert self.last_faces is not None, "Call reset() first."
    b = self.batch_size
    mask = torch.ones((b, 18), dtype=torch.bool, device=self.device)
    if not avoid_same_face:
      return mask
    faces = torch.arange(18, device=self.device).unsqueeze(0) // 3
    has_prev = self.last_faces >= 0
    same_face = has_prev.unsqueeze(1) & (faces == self.last_faces.unsqueeze(1))
    return mask & (~same_face)

  def step(
      self,
      actions: torch.Tensor | np.ndarray | Sequence[int],
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """
    Steps active (non-done) environments by one right-acting HTM turn.
    Already-done environments stay frozen with reward 0.0; active steps get -1.0.
    """
    assert self.states is not None and self.targets is not None and self.dones is not None
    if isinstance(actions, torch.Tensor):
      acts = actions.to(device=self.device, dtype=torch.long).reshape(-1)
    else:
      acts = torch.as_tensor(actions, dtype=torch.long, device=self.device).reshape(-1)
    if acts.numel() != self.batch_size:
      raise ValueError(f"Expected {self.batch_size} actions, got {acts.numel()}")

    was_done = self.dones
    active = ~was_done
    next_states = torch.gather(self.states, 1, self._action_perms[acts])
    self.states = torch.where(active.unsqueeze(1), next_states, self.states)

    now_solved = (self.states == self.targets).all(dim=-1)
    self.dones = was_done | now_solved
    self.step_counts = self.step_counts + active.long()
    self.last_faces = torch.where(active, acts // 3, self.last_faces)

    rewards = torch.where(active, self._rew_step, self._rew_done)
    info = {
        "solved": now_solved,
        "steps": self.step_counts.clone(),
        "canonical_obs": self.canonical_obs(),
    }
    return self.states.clone(), rewards, self.dones.clone(), info