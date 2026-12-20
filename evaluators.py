# 2026 - copyright - all rights reserved - clayton thomas baber

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from cube_ops import TargetFrame, as_batch_u8


# ==============================================================================
# 1. CANONICAL MODEL-AGNOSTIC EVALUATION OUTPUT (GEODE + FUTURE RL READY)
# ==============================================================================

@dataclass
class EvalOutput:
  """
  Model-agnostic evaluation output shared by GEODE predictors, ensembles,
  hybrid cascades, and future standalone RL models (Actor-Critic, DQN/Q-nets).

  Sign convention:
    cost_to_go >= 0.0 (0.0 at target, strictly lower = closer to target).
  """

  cost_to_go: torch.Tensor                        # (B,) float32 — canonical scalar heuristic
  policy_probs: torch.Tensor | None = None        # (B, 18) float32 — move prior pi(a | s)
  q_values: torch.Tensor | None = None            # (B, 18) float32 — optional 1-pass post-move cost_to_go
  dist_probs: torch.Tensor | None = None          # (B, C) float32 — full distance PMF (GEODE / dist RL)

  # Optional diagnostic stacks (populated when return_diagnostics=True, e.g. simulate.py)
  dist_probs_views: torch.Tensor | None = None    # (B, S, C) per-O_h view PMFs
  policy_probs_views: torch.Tensor | None = None  # (B, S, 18) per-O_h aligned policies
  member_dist_probs: torch.Tensor | None = None   # (M, B, C) per-ensemble-member PMFs
  member_policy_probs: torch.Tensor | None = None # (M, B, 18) per-ensemble-member policies
  uncertainty: torch.Tensor | None = None         # (B,) float32 — sym std, member std, or entropy

  @property
  def batch_size(self) -> int:
    return int(self.cost_to_go.size(0))

  @property
  def ev(self) -> torch.Tensor:
    return self.cost_to_go

  @property
  def mode(self) -> torch.Tensor:
    if self.dist_probs is not None:
      return torch.argmax(self.dist_probs, dim=-1)
    return torch.round(self.cost_to_go).long()

  @property
  def entropy(self) -> torch.Tensor | None:
    if self.dist_probs is None:
      return None
    p = self.dist_probs.clamp(min=1e-12)
    return -(p * torch.log(p)).sum(dim=-1)

  @property
  def sym_ev_std(self) -> torch.Tensor | None:
    if self.dist_probs_views is None:
      return None
    c = self.dist_probs_views.size(-1)
    bins = torch.arange(c, device=self.dist_probs_views.device, dtype=torch.float32)
    view_evs = (self.dist_probs_views * bins).sum(dim=-1)  # (B, S)
    if view_evs.size(1) <= 1:
      return torch.zeros(view_evs.size(0), device=view_evs.device, dtype=torch.float32)
    return view_evs.std(dim=-1, unbiased=False)

  @property
  def member_ev_std(self) -> torch.Tensor | None:
    if self.member_dist_probs is None:
      return None
    c = self.member_dist_probs.size(-1)
    bins = torch.arange(c, device=self.member_dist_probs.device, dtype=torch.float32)
    mem_evs = (self.member_dist_probs * bins).sum(dim=-1)  # (M, B)
    if mem_evs.size(0) <= 1:
      return torch.zeros(mem_evs.size(1), device=mem_evs.device, dtype=torch.float32)
    return mem_evs.std(dim=0, unbiased=False)

  def quantile(self, q: float) -> torch.Tensor:
    """Returns q-quantile (0..1) of dist_probs (e.g. q=0.25 optimistic A* heuristic)."""
    if self.dist_probs is None:
      return self.cost_to_go
    q_val = min(max(float(q), 0.0), 1.0)
    cdf = torch.cumsum(self.dist_probs, dim=-1)
    idx = (cdf >= q_val).to(torch.int64).argmax(dim=-1)
    return idx.to(dtype=torch.float32)

  def to(self, device: str | torch.device) -> "EvalOutput":
    def _mv(t: torch.Tensor | None) -> torch.Tensor | None:
      return None if t is None else t.to(device)
    return EvalOutput(
        cost_to_go=self.cost_to_go.to(device),
        policy_probs=_mv(self.policy_probs),
        q_values=_mv(self.q_values),
        dist_probs=_mv(self.dist_probs),
        dist_probs_views=_mv(self.dist_probs_views),
        policy_probs_views=_mv(self.policy_probs_views),
        member_dist_probs=_mv(self.member_dist_probs),
        member_policy_probs=_mv(self.member_policy_probs),
        uncertainty=_mv(self.uncertainty),
    )

  def slice_batch(self, idx: torch.Tensor | slice | int) -> "EvalOutput":
    if isinstance(idx, int):
      idx = slice(idx, idx + 1)
    def _sl(t: torch.Tensor | None, dim0_is_batch: bool = True) -> torch.Tensor | None:
      if t is None:
        return None
      return t[idx] if dim0_is_batch else t[:, idx]
    return EvalOutput(
        cost_to_go=self.cost_to_go[idx],
        policy_probs=_sl(self.policy_probs),
        q_values=_sl(self.q_values),
        dist_probs=_sl(self.dist_probs),
        dist_probs_views=_sl(self.dist_probs_views),
        policy_probs_views=_sl(self.policy_probs_views),
        member_dist_probs=_sl(self.member_dist_probs, dim0_is_batch=False),
        member_policy_probs=_sl(self.member_policy_probs, dim0_is_batch=False),
        uncertainty=_sl(self.uncertainty),
    )


def _dist_to_ev(dist_probs: torch.Tensor) -> torch.Tensor:
  bins = torch.arange(dist_probs.size(-1), device=dist_probs.device, dtype=torch.float32)
  return (dist_probs * bins).sum(dim=-1)


def _blend_probs(
    tensors: list[torch.Tensor],
    weights: list[float],
    mode: str,
) -> torch.Tensor:
  w_sum = sum(weights)
  norm_w = [w / w_sum for w in weights]
  if mode == "linear":
    acc = tensors[0] * norm_w[0]
    for t, w in zip(tensors[1:], norm_w[1:]):
      acc = acc + t * w
    return acc / acc.sum(dim=-1, keepdim=True).clamp(min=1e-12)
  if mode == "log_pool":
    log_acc = torch.log(tensors[0].clamp(min=1e-12)) * norm_w[0]
    for t, w in zip(tensors[1:], norm_w[1:]):
      log_acc = log_acc + torch.log(t.clamp(min=1e-12)) * w
    return torch.softmax(log_acc, dim=-1)
  raise ValueError(f"Unsupported ensemble blend mode '{mode}'. Use 'linear' or 'log_pool'.")


# ==============================================================================
# 2. BASE EVALUATOR CONTRACT
# ==============================================================================

class CubeEvaluator(ABC):
  """Universal contract for single models, ensembles, hybrids, caches, and RL agents."""

  evaluator_id: str = "evaluator"

  @abstractmethod
  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    """Evaluates (54,) or (B, 54) uint8 states relative to `target` (defaults to solved)."""
    raise NotImplementedError


# ==============================================================================
# 3. GEODE MODEL EVALUATOR
# ==============================================================================

class GeodeModelEvaluator(CubeEvaluator):
  """Wraps a single GeodePredictor checkpoint with TargetFrame remapping + AMP inference."""

  def __init__(
      self,
      model_or_ckpt: Any,
      device: str | torch.device | None = None,
      *,
      use_amp: bool = True,
      max_expanded_batch: int = 8192,
      evaluator_id: str | None = None,
  ):
    if device is None:
      device = "cuda" if torch.cuda.is_available() else "cpu"
    self.device = torch.device(device)
    self.use_amp = bool(use_amp and self.device.type == "cuda")
    self.max_expanded_batch = int(max_expanded_batch)

    if isinstance(model_or_ckpt, (str, os.PathLike)):
      from geode import load_geode_model
      ckpt_str = os.fspath(model_or_ckpt)
      self.model = load_geode_model(ckpt_str, device=str(self.device))
      self.evaluator_id = evaluator_id or f"geode:{os.path.basename(ckpt_str)}"
    else:
      self.model = model_or_ckpt.to(self.device)
      self.model.eval()
      run_name = getattr(getattr(self.model, "cfg", None), "run_name", "") or "model"
      self.evaluator_id = evaluator_id or f"geode:{run_name}"

  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    if isinstance(states_u8, torch.Tensor):
      x = states_u8.to(device=self.device, dtype=torch.uint8)
      if x.dim() == 1:
        x = x.unsqueeze(0)
    else:
      x = torch.from_numpy(as_batch_u8(states_u8)).to(device=self.device, dtype=torch.uint8)

    if target is not None and not target.is_solved_target:
      x = target.remap_torch(x)

    dist_probs, pol_probs, dist_views, pol_views = self.model.predict_geode(
        x,
        sym_views=sym_views,
        return_policy=return_policy,
        return_views=return_diagnostics,
        max_expanded_batch=self.max_expanded_batch,
        use_amp=self.use_amp,
    )
    cost = _dist_to_ev(dist_probs)

    if return_diagnostics and dist_views is not None and dist_views.size(1) > 1:
      bins = torch.arange(dist_views.size(-1), device=dist_views.device, dtype=torch.float32)
      unc = (dist_views * bins).sum(dim=-1).std(dim=-1, unbiased=False)
    else:
      p_safe = dist_probs.clamp(min=1e-12)
      unc = -(p_safe * torch.log(p_safe)).sum(dim=-1)

    return EvalOutput(
        cost_to_go=cost,
        policy_probs=pol_probs,
        dist_probs=dist_probs,
        dist_probs_views=dist_views,
        policy_probs_views=pol_views,
        uncertainty=unc,
    )


# ==============================================================================
# 4. COMPOSABLE ENSEMBLE, SPLIT-HEAD, CASCADE & CACHE WRAPPERS
# ==============================================================================

class EnsembleEvaluator(CubeEvaluator):
  """
  Blends N CubeEvaluators via weighted linear averaging or geometric log-pooling.
  Populates member_dist_probs / member_policy_probs when return_diagnostics=True.
  """

  def __init__(
      self,
      members: Sequence[CubeEvaluator],
      weights: Sequence[float] | None = None,
      mode: str = "linear",
      evaluator_id: str | None = None,
  ):
    if not members:
      raise ValueError("EnsembleEvaluator requires at least one member evaluator.")
    if mode not in ("linear", "log_pool"):
      raise ValueError(f"Unknown ensemble mode '{mode}'. Expected 'linear' or 'log_pool'.")
    self.members = list(members)
    if weights is None:
      self.weights = [1.0] * len(self.members)
    else:
      if len(weights) != len(self.members):
        raise ValueError("weights length must match members length.")
      self.weights = [float(w) for w in weights]
    self.mode = mode
    self.evaluator_id = evaluator_id or f"ensemble({mode},n={len(self.members)})"

  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    outs = [
        m.evaluate(
            states_u8,
            target=target,
            sym_views=sym_views,
            return_policy=return_policy,
            return_diagnostics=return_diagnostics,
        )
        for m in self.members
    ]
    ref_dev = outs[0].cost_to_go.device
    outs = [o if o.cost_to_go.device == ref_dev else o.to(ref_dev) for o in outs]

    dist_list = [o.dist_probs for o in outs]
    same_dist = (
        all(d is not None for d in dist_list)
        and len({int(d.size(-1)) for d in dist_list}) == 1
    )
    if same_dist:
      dist_probs = _blend_probs(dist_list, self.weights, self.mode)
      cost = _dist_to_ev(dist_probs)
      member_dist = torch.stack(dist_list, dim=0) if return_diagnostics else None
    else:
      w_sum = sum(self.weights)
      cost = sum(o.cost_to_go * (w / w_sum) for o, w in zip(outs, self.weights))
      dist_probs = None
      member_dist = None

    pol_pairs = [(o.policy_probs, w) for o, w in zip(outs, self.weights) if o.policy_probs is not None]
    if return_policy and pol_pairs:
      pol_tensors, pol_weights = zip(*pol_pairs)
      policy_probs = _blend_probs(list(pol_tensors), list(pol_weights), self.mode)
      member_pol = torch.stack(list(pol_tensors), dim=0) if return_diagnostics else None
    else:
      policy_probs = None
      member_pol = None

    q_list = [o.q_values for o in outs]
    if all(q is not None for q in q_list):
      w_sum = sum(self.weights)
      q_values = sum(q * (w / w_sum) for q, w in zip(q_list, self.weights))
    else:
      q_values = None

    member_costs = torch.stack([o.cost_to_go for o in outs], dim=0)  # (M, B)
    unc = (
        member_costs.std(dim=0, unbiased=False)
        if member_costs.size(0) > 1
        else outs[0].uncertainty
    )

    dv_list = [o.dist_probs_views for o in outs]
    dist_views = (
        _blend_probs(dv_list, self.weights, self.mode)
        if (return_diagnostics and all(v is not None for v in dv_list) and len({v.shape for v in dv_list}) == 1)
        else None
    )
    pv_list = [o.policy_probs_views for o in outs]
    pol_views = (
        _blend_probs(pv_list, self.weights, self.mode)
        if (return_diagnostics and all(v is not None for v in pv_list) and len({v.shape for v in pv_list}) == 1)
        else None
    )

    return EvalOutput(
        cost_to_go=cost,
        policy_probs=policy_probs,
        q_values=q_values,
        dist_probs=dist_probs,
        dist_probs_views=dist_views,
        policy_probs_views=pol_views,
        member_dist_probs=member_dist,
        member_policy_probs=member_pol,
        uncertainty=unc,
    )


class SplitHeadEvaluator(CubeEvaluator):
  """Pairs distance/value predictions from `value_evaluator` with policy priors from `policy_evaluator`."""

  def __init__(
      self,
      value_evaluator: CubeEvaluator,
      policy_evaluator: CubeEvaluator,
      evaluator_id: str | None = None,
  ):
    self.value_evaluator = value_evaluator
    self.policy_evaluator = policy_evaluator
    self.evaluator_id = evaluator_id or f"split({value_evaluator.evaluator_id}|{policy_evaluator.evaluator_id})"

  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    v_out = self.value_evaluator.evaluate(
        states_u8,
        target=target,
        sym_views=sym_views,
        return_policy=False,
        return_diagnostics=return_diagnostics,
    )
    if not return_policy:
      return v_out

    p_out = self.policy_evaluator.evaluate(
        states_u8,
        target=target,
        sym_views=sym_views,
        return_policy=True,
        return_diagnostics=return_diagnostics,
    )
    dev = v_out.cost_to_go.device
    return EvalOutput(
        cost_to_go=v_out.cost_to_go,
        policy_probs=None if p_out.policy_probs is None else p_out.policy_probs.to(dev),
        q_values=v_out.q_values,
        dist_probs=v_out.dist_probs,
        dist_probs_views=v_out.dist_probs_views,
        policy_probs_views=None if p_out.policy_probs_views is None else p_out.policy_probs_views.to(dev),
        member_dist_probs=v_out.member_dist_probs,
        member_policy_probs=None if p_out.member_policy_probs is None else p_out.member_policy_probs.to(dev),
        uncertainty=v_out.uncertainty,
    )


class CascadeEvaluator(CubeEvaluator):
  """
  Two-stage evaluator: runs `fast_evaluator` (e.g. sym_views=1) on the full batch,
  then selectively refines states near the goal or with high uncertainty using
  `heavy_evaluator` (e.g. sym_views=48 or an ensemble).
  """

  def __init__(
      self,
      fast_evaluator: CubeEvaluator,
      heavy_evaluator: CubeEvaluator,
      *,
      fast_sym_views: int = 1,
      heavy_sym_views: int | None = None,
      refine_ev_threshold: float | None = 11.0,
      refine_uncertainty_threshold: float | None = None,
      evaluator_id: str | None = None,
  ):
    self.fast_evaluator = fast_evaluator
    self.heavy_evaluator = heavy_evaluator
    self.fast_sym_views = int(fast_sym_views)
    self.heavy_sym_views = heavy_sym_views
    self.refine_ev_threshold = refine_ev_threshold
    self.refine_uncertainty_threshold = refine_uncertainty_threshold
    self.evaluator_id = evaluator_id or f"cascade({fast_evaluator.evaluator_id}->{heavy_evaluator.evaluator_id})"

  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    heavy_views = sym_views if self.heavy_sym_views is None else self.heavy_sym_views
    if return_diagnostics:
      return self.heavy_evaluator.evaluate(
          states_u8,
          target=target,
          sym_views=heavy_views,
          return_policy=return_policy,
          return_diagnostics=True,
      )

    batch_np = as_batch_u8(states_u8)
    fast_out = self.fast_evaluator.evaluate(
        batch_np,
        target=target,
        sym_views=self.fast_sym_views,
        return_policy=return_policy,
        return_diagnostics=False,
    )

    mask = torch.zeros(fast_out.batch_size, dtype=torch.bool, device=fast_out.cost_to_go.device)
    if self.refine_ev_threshold is not None:
      mask = mask | (fast_out.cost_to_go <= float(self.refine_ev_threshold))
    if self.refine_uncertainty_threshold is not None and fast_out.uncertainty is not None:
      mask = mask | (fast_out.uncertainty >= float(self.refine_uncertainty_threshold))

    if not mask.any():
      return fast_out
    if mask.all():
      return self.heavy_evaluator.evaluate(
          batch_np,
          target=target,
          sym_views=heavy_views,
          return_policy=return_policy,
          return_diagnostics=False,
      )

    idx_t = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    idx_np = idx_t.detach().cpu().numpy()
    heavy_out = self.heavy_evaluator.evaluate(
        batch_np[idx_np],
        target=target,
        sym_views=heavy_views,
        return_policy=return_policy,
        return_diagnostics=False,
    ).to(fast_out.cost_to_go.device)

    cost = fast_out.cost_to_go.clone()
    cost[idx_t] = heavy_out.cost_to_go

    def _merge(a: torch.Tensor | None, b: torch.Tensor | None) -> torch.Tensor | None:
      if a is None or b is None or a.shape[1:] != b.shape[1:]:
        return a
      merged = a.clone()
      merged[idx_t] = b
      return merged

    return EvalOutput(
        cost_to_go=cost,
        policy_probs=_merge(fast_out.policy_probs, heavy_out.policy_probs),
        q_values=_merge(fast_out.q_values, heavy_out.q_values),
        dist_probs=_merge(fast_out.dist_probs, heavy_out.dist_probs),
        uncertainty=_merge(fast_out.uncertainty, heavy_out.uncertainty),
    )


class CachedEvaluator(CubeEvaluator):
  """
  LRU transposition table keyed by (target_key, state_bytes, sym_views, return_policy).
  Batches only cache misses through the wrapped evaluator; bypasses cleanly when
  return_diagnostics=True so per-view 3D stacks are always preserved.
  """

  def __init__(self, inner: CubeEvaluator, max_entries: int = 200_000):
    self.inner = inner
    self.max_entries = max(1, int(max_entries))
    self._cache: OrderedDict[
        tuple[bytes, bytes, int | None, bool],
        tuple[float, np.ndarray | None, np.ndarray | None, np.ndarray | None, float | None],
    ] = OrderedDict()
    self._device = torch.device(getattr(inner, "device", "cpu"))
    self.hits: int = 0
    self.misses: int = 0
    self.evaluator_id = f"cached({inner.evaluator_id})"

  @property
  def hit_rate(self) -> float:
    total = self.hits + self.misses
    return 0.0 if total == 0 else self.hits / total

  def clear(self) -> None:
    self._cache.clear()
    self.hits = 0
    self.misses = 0

  def evaluate(
      self,
      states_u8: np.ndarray | torch.Tensor,
      target: TargetFrame | None = None,
      *,
      sym_views: int | None = 48,
      return_policy: bool = True,
      return_diagnostics: bool = False,
  ) -> EvalOutput:
    if return_diagnostics:
      return self.inner.evaluate(
          states_u8,
          target=target,
          sym_views=sym_views,
          return_policy=return_policy,
          return_diagnostics=True,
      )

    batch_np = as_batch_u8(states_u8)
    b = batch_np.shape[0]
    t_key = TargetFrame.solved().target_key if target is None else target.target_key

    keys = [(t_key, batch_np[i].tobytes(), sym_views, bool(return_policy)) for i in range(b)]
    results: list[Any] = [None] * b
    miss_positions: list[int] = []
    miss_unique_keys: dict[tuple[bytes, bytes, int | None, bool], int] = {}
    miss_rows: list[np.ndarray] = []

    for i, k in enumerate(keys):
      entry = self._cache.get(k)
      if entry is not None:
        self._cache.move_to_end(k)
        results[i] = entry
        self.hits += 1
      else:
        self.misses += 1
        miss_positions.append(i)
        if k not in miss_unique_keys:
          miss_unique_keys[k] = len(miss_rows)
          miss_rows.append(batch_np[i])

    if miss_rows:
      miss_batch = np.stack(miss_rows, axis=0)
      miss_out = self.inner.evaluate(
          miss_batch,
          target=target,
          sym_views=sym_views,
          return_policy=return_policy,
          return_diagnostics=False,
      )
      self._device = miss_out.cost_to_go.device
      miss_cpu = miss_out.to("cpu")

      costs_np = miss_cpu.cost_to_go.numpy()
      pol_np = None if miss_cpu.policy_probs is None else miss_cpu.policy_probs.numpy()
      dist_np = None if miss_cpu.dist_probs is None else miss_cpu.dist_probs.numpy()
      q_np = None if miss_cpu.q_values is None else miss_cpu.q_values.numpy()
      unc_np = None if miss_cpu.uncertainty is None else miss_cpu.uncertainty.numpy()

      for k, u_idx in miss_unique_keys.items():
        entry = (
            float(costs_np[u_idx]),
            None if pol_np is None else pol_np[u_idx],
            None if dist_np is None else dist_np[u_idx],
            None if q_np is None else q_np[u_idx],
            None if unc_np is None else float(unc_np[u_idx]),
        )
        self._cache[k] = entry
        if len(self._cache) > self.max_entries:
          self._cache.popitem(last=False)

      for i in miss_positions:
        results[i] = self._cache[keys[i]]

    out_device = self._device
    cost_t = torch.tensor([r[0] for r in results], dtype=torch.float32, device=out_device)
    pol_t = (
        torch.from_numpy(np.stack([r[1] for r in results], axis=0)).to(out_device)
        if all(r[1] is not None for r in results)
        else None
    )
    dist_t = (
        torch.from_numpy(np.stack([r[2] for r in results], axis=0)).to(out_device)
        if all(r[2] is not None for r in results)
        else None
    )
    q_t = (
        torch.from_numpy(np.stack([r[3] for r in results], axis=0)).to(out_device)
        if all(r[3] is not None for r in results)
        else None
    )
    unc_t = (
        torch.tensor([r[4] for r in results], dtype=torch.float32, device=out_device)
        if all(r[4] is not None for r in results)
        else None
    )
    return EvalOutput(
        cost_to_go=cost_t,
        policy_probs=pol_t,
        q_values=q_t,
        dist_probs=dist_t,
        uncertainty=unc_t,
    )


# ==============================================================================
# 5. DECLARATIVE EVALUATOR FACTORY (CONFIG / JSON DRIVEN)
# ==============================================================================

def build_evaluator(spec: Any, device: str | torch.device | None = None) -> CubeEvaluator:
  """
  Builds a CubeEvaluator from:
    - An existing CubeEvaluator instance
    - A checkpoint path string ("checkpoints/.../best_ev.ckpt")
    - A list of checkpoint paths (automatically builds a linear EnsembleEvaluator)
    - A declarative dict spec with "type" in {"geode", "ensemble", "split_head", "cascade", "cached"}
  """
  if isinstance(spec, CubeEvaluator):
    return spec
  if isinstance(spec, (str, os.PathLike)):
    return GeodeModelEvaluator(spec, device=device)
  if isinstance(spec, (list, tuple)):
    if len(spec) == 1:
      return build_evaluator(spec[0], device=device)
    return EnsembleEvaluator([build_evaluator(s, device=device) for s in spec])
  if not isinstance(spec, dict):
    raise TypeError(f"Unsupported evaluator spec type: {type(spec).__name__}")

  kind = spec.get("type", "geode")
  if kind == "geode":
    return GeodeModelEvaluator(
        spec["ckpt"],
        device=spec.get("device", device),
        use_amp=spec.get("use_amp", True),
        max_expanded_batch=spec.get("max_expanded_batch", 8192),
        evaluator_id=spec.get("id"),
    )
  if kind == "ensemble":
    members = [build_evaluator(m, device=device) for m in spec["members"]]
    return EnsembleEvaluator(
        members=members,
        weights=spec.get("weights"),
        mode=spec.get("mode", "linear"),
        evaluator_id=spec.get("id"),
    )
  if kind == "split_head":
    return SplitHeadEvaluator(
        value_evaluator=build_evaluator(spec["value"], device=device),
        policy_evaluator=build_evaluator(spec["policy"], device=device),
        evaluator_id=spec.get("id"),
    )
  if kind == "cascade":
    return CascadeEvaluator(
        fast_evaluator=build_evaluator(spec["fast"], device=device),
        heavy_evaluator=build_evaluator(spec["heavy"], device=device),
        fast_sym_views=spec.get("fast_sym_views", 1),
        heavy_sym_views=spec.get("heavy_sym_views"),
        refine_ev_threshold=spec.get("refine_ev_threshold", 11.0),
        refine_uncertainty_threshold=spec.get("refine_uncertainty_threshold"),
        evaluator_id=spec.get("id"),
    )
  if kind == "cached":
    return CachedEvaluator(
        inner=build_evaluator(spec["inner"], device=device),
        max_entries=spec.get("max_entries", 200_000),
    )
  raise ValueError(f"Unknown evaluator spec type '{kind}'.")