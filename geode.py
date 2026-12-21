# 2026 - copyright - all rights reserved - clayton thomas baber

import argparse
import contextlib
import copy
import datetime
import json
import math
import os
import signal
import sys
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningDataModule, LightningModule, Trainer
from pytorch_lightning.callbacks import Callback, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.cuda import empty_cache
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from cube import Cube
from cube_ops import get_sym_view_indices
from dataset import ArchiveProcessor, MasterArchiveReader


# ==============================================================================
# 1. NUMERICALLY EXACT SOFTMAX / CE / KL (Barron et al., 2026 — FP32 Safe)
# ==============================================================================

def fixed_log_softmax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
  """
  Eliminates Softmax Collapse by excluding argmax from exp-sum and using log1p.
  Promotes logits to float32 so 16-mixed (float16) never truncates shifted
  margins or underflows gradients at m ~ 16.6.
  """
  z = z.float()
  i_max = torch.argmax(z, dim=dim, keepdim=True)
  z_max = torch.gather(z, dim, i_max)
  is_max = F.one_hot(i_max.squeeze(dim), num_classes=z.size(dim)).bool()
  if dim != -1 and dim != z.ndim - 1:
    is_max = is_max.movedim(-1, dim)
  zero = z.new_zeros(())
  shifted = torch.where(is_max, zero, z - z_max)
  exp_others = torch.where(is_max, zero, torch.exp(shifted))
  s = torch.sum(exp_others, dim=dim, keepdim=True)
  return shifted - torch.log1p(s)


def fixed_softmax(z: torch.Tensor, dim: int = -1) -> torch.Tensor:
  return torch.exp(fixed_log_softmax(z, dim=dim))


def fixed_cross_entropy(
    z: torch.Tensor,
    t: torch.Tensor,
    weight: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
  """
  Hard-target cross-entropy accurate down to float32 exponent underflow (~88)
  with exact zero-sum gradients (sum_k g_k == 0) and no log(0) NaN edge cases.
  """
  z = z.float()
  z_t = torch.gather(z, -1, t.unsqueeze(-1))
  is_t = F.one_hot(t, num_classes=z.size(-1)).bool()
  zero = z.new_zeros(())
  shifted = torch.where(is_t, zero, z - z_t)
  b = torch.amax(shifted, dim=-1, keepdim=True)
  s = torch.sum(torch.where(is_t, zero, torch.exp(shifted - b)), dim=-1)
  b_sq = b.squeeze(-1)
  loss = b_sq + torch.log1p(s + torch.expm1(-b_sq))

  if reduction == "none":
    return loss
  if weight is not None:
    w = weight[t].to(loss.dtype)
    return torch.sum(loss * w) / torch.sum(w).clamp(min=1e-12)
  return loss.mean()


def fixed_kl_div(
    z_s: torch.Tensor,
    log_p: torch.Tensor,
    log_q: torch.Tensor | None = None,
) -> torch.Tensor:
  """
  Numerically exact KL(p || q) in float32 using term-wise non-negative Bregman form:
    KL(p || q) = sum_i [q_i - p_i - p_i * (log q_i - log p_i)]
  Masks p == 0 bins so sharp targets (margins < -89) never inflate KL scalars,
  uses a Taylor/expm1 branch near delta == 0 to avoid catastrophic cancellation,
  and attaches the exact zero-sum straight-through gradient w.r.t. z_s.
  """
  z_s_f = z_s.float()
  log_p_f = log_p.float().detach()
  log_q_f = fixed_log_softmax(z_s_f, dim=-1) if log_q is None else log_q.float()

  with torch.no_grad():
    q = torch.exp(log_q_f)
    p = torch.exp(log_p_f)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-30)

    pos = p > 0.0
    delta = torch.where(pos, log_q_f - log_p_f, torch.zeros_like(log_q_f))
    small = pos & (delta.abs() < 1.0)
    tiny = pos & (delta.abs() < 1e-2)
    dc = delta.clamp(-1.0, 1.0)
    d2 = dc * dc
    taylor = d2 * (0.5 + dc * (1.0 / 6.0 + dc * (1.0 / 24.0 + dc / 120.0)))

    term_small = p * torch.where(tiny, taylor, torch.expm1(dc) - dc)
    term_large = torch.where(pos, q - p - p * delta, q)
    kl = torch.where(small, term_small, term_large).clamp(min=0.0).sum(dim=-1)

    u = torch.where(small, p * torch.expm1(dc), q - p)
    g = u - q * torch.sum(u, dim=-1, keepdim=True)

  loss = kl + torch.sum(g * (z_s_f - z_s_f.detach()), dim=-1)
  return loss.mean()


# ==============================================================================
# 2. FULL 48-ELEMENT O_h GROUP DERIVATION FROM CUBE
# ==============================================================================

def _comp_perm(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
  return tuple(a[i] for i in b)


def _inv_perm(p: tuple[int, ...]) -> tuple[int, ...]:
  out = [0] * len(p)
  for i, v in enumerate(p):
    out[v] = i
  return tuple(out)


def build_oh_sticker_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """
  Derives the unique 54-sticker L<->R mirror involution M matching Cube.action_mirror,
  then constructs all 48 O_h sticker permutations and their inverses aligned with
  Cube.action_transforms[0..47].

  Returns:
    oh_perms:     (48, 54) long  — P_t
    oh_perms_inv: (48, 54) long  — P_t^{-1} (Gram(S[P_t^{-1}]) == Gram(action_transforms[t](S)))
    non_bt_moves: (6, 15)  long  — valid next moves avoiding immediate same-face turns
  """
  # Face turn indices in Cube.actions: U=3, F=6, R=9, D=12, B=15, L=0
  face_turn_idx = {0: 3, 1: 6, 2: 9, 3: 12, 4: 15, 5: 0}
  face_mirror = {0: 0, 1: 1, 2: 5, 3: 3, 4: 4, 5: 2}  # Swaps R(2) <-> L(5)

  sigs = {}
  sig_to_sticker = {}
  for s in range(54):
    own_f = s // 9
    other_fs = frozenset(
        f for f, a in face_turn_idx.items()
        if f != own_f and Cube.actions[a][s] != s
    )
    sig = (own_f, other_fs)
    sigs[s] = sig
    sig_to_sticker[sig] = s

  mirror_perm = tuple(
      sig_to_sticker[(face_mirror[sigs[s][0]], frozenset(face_mirror[f] for f in sigs[s][1]))]
      for s in range(54)
  )

  # Verify M conjugates every Cube.action to Cube.action_mirror
  for a in range(18):
    conj = _comp_perm(_comp_perm(mirror_perm, Cube.actions[a]), mirror_perm)
    assert conj == Cube.actions[Cube.action_mirror[a]], f"Mirror mismatch on action {a}"

  # Build all 48 O_h elements and align them directly to Cube.action_transforms[0..47]
  action_to_idx = {tuple(Cube.actions[a]): a for a in range(18)}
  oh_candidates = list(Cube.rotations) + [_comp_perm(r, mirror_perm) for r in Cube.rotations]
  perm_by_act_map = {}
  for p in oh_candidates:
    p_inv = _inv_perm(p)
    act_map = tuple(
        action_to_idx[_comp_perm(_comp_perm(p, Cube.actions[a]), p_inv)]
        for a in range(18)
    )
    perm_by_act_map[act_map] = (p, p_inv)
  assert len(perm_by_act_map) == 48, f"Expected 48 unique O_h action maps, got {len(perm_by_act_map)}"

  oh_perms = []
  oh_perms_inv = []
  for t in range(48):
    key = tuple(Cube.action_transforms[t])
    assert key in perm_by_act_map, f"O_h mismatch: Cube.action_transforms[{t}] not in derived O_h group"
    p, p_inv = perm_by_act_map[key]
    oh_perms.append(p)
    oh_perms_inv.append(p_inv)

  non_bt_moves = torch.tensor(
      [[a for a in range(18) if (a // 3) != f] for f in range(6)],
      dtype=torch.long,
  )
  return (
      torch.tensor(oh_perms, dtype=torch.long),
      torch.tensor(oh_perms_inv, dtype=torch.long),
      non_bt_moves,
  )


# ==============================================================================
# 3. CONFIGURATION & TRAINING PLAN PERSISTENCE
# ==============================================================================

@dataclass
class GeodeConfig:
  # Run & Data
  run_name: str = ""
  checkpoints_root: str = "checkpoints"
  logs_root: str = "lightning_logs"
  archive_zip: str = "assets/htm4.zip"
  master_dir: str = "data/master_archive_data"
  split_seed: int = 42
  val_path_fraction: float = 0.05
  val_num_samples: int = 32768
  val_ood_samples: int = 1024

  # Representation & Backbone (Gram 1431 -> 4096 -> 2048 -> 21 [distances 0..20])
  arch: str = "mlp_v1"             # Backbone registry key ("mlp_v1", future residual/gated nets)
  input_type: str = "onehot"       # "onehot" (feat_dim=6) or "orthogonal" (feat_dim=3)
  hidden_dim: int = 4096
  max_distance: int = 20           # Produces max_distance + 1 = 21 distance classes (0..20)

  # Optimization & Virtual Epoch Budget
  batch_size: int = 4096
  steps_per_epoch: int = 5000      # Virtual epoch length (~20.48M supervised base states/epoch)
  total_epochs: int = 180
  val_check_interval: float = 0.5
  precision: str = "16-mixed"      # "16-mixed", "bf16-mixed", or "32-true"
  weight_decay: float = 1e-4
  adam_eps: float = 1e-8

  # Logarithmic Cosine LR Schedule
  start_lr: float = 1e-5
  peak_lr: float = 3.6e-4
  end_lr: float = 1e-6
  warmup_epochs: float = 1.0
  warmup_power: float = 0.5
  decay_power: float = 1.25

  # Gradient Clipping (Fixed or Auto-Adaptive Percentile)
  grad_clip: float = 5.0
  enable_adaptive_grad_clip: bool = False
  adaptive_clip_multiplier: float = 2.5
  adaptive_clip_min: float = 1.0
  adaptive_clip_max: float = 15.0
  grad_norm_ema_beta: float = 0.98

  # Pillar 1: Subpath Reservoir Auto-Curriculum + Descent-Cone Policy Head
  enable_auto_depth_curriculum: bool = True
  depth_curriculum_alpha: float = 0.50   # Blend weight toward hard depths (0=uniform, 1=pure loss-weighted)
  depth_curriculum_temp: float = 0.50    # Softmax temperature on normalized per-depth loss
  depth_curriculum_min_prob: float = 0.02
  depth_curriculum_ema_beta: float = 0.99

  enable_policy_head: bool = True
  policy_delay_epochs: float = 0.0
  policy_ramp_end_epoch: float = 15.0
  policy_target_ratio_pct: float = 0.12
  policy_max_weight: float = 5.0

  enable_policy_kl: bool = True
  policy_kl_delay_epochs: float = 20.0
  policy_kl_ramp_end_epoch: float = 50.0
  policy_kl_target_ratio_pct: float = 0.03
  policy_kl_max_weight: float = 5.0
  policy_gamma_start: float = 0.10
  policy_gamma_end: float = 0.05
  policy_gamma_delay_epochs: float = 20.0
  policy_gamma_ramp_end_epoch: float = 50.0

  # Pillar 2: 48-Fold O_h Symmetry Equivariance + Gamma-Blended KL Consistency
  enable_symmetry_consistency: bool = True
  use_mirror_symmetries: bool = True     # True = all 48 O_h; False = 24 proper rotations
  k_symmetries: int = 8                  # Views per supervised sample during training
  kl_delay_epochs: float = 0.0
  kl_ramp_end_epoch: float = 45.0
  kl_target_ratio_pct: float = 0.08
  kl_max_weight: float = 20.0
  gamma_start: float = 0.20
  gamma_end: float = 0.10
  gamma_delay_epochs: float = 10.0
  gamma_ramp_end_epoch: float = 120.0

  # Pillar 3: Non-Backtracking CDF Stochastic-Lipschitz Chains + Triangle Cone-Envelopes
  enable_w1_chain: bool = True
  enable_cone_envelope: bool = True
  chain_state_budget: int = 8192         # Fixed GPU budget per step (L=7 => 1024 walks * 8 states)
  chain_length: int = 7
  chain_solved_frac: float = 0.25        # 25% Solved-rooted (d=0), interior funnel
  chain_mid_frac: float = 0.35           # 35% Mid-geodesic-rooted (d in [4, 16])
  chain_mid_min_depth: int = 4
  chain_mid_max_depth: int = 16
  # Remaining 40% are outer-shell endpoints (d=20)
  w1_delay_epochs: float = 12.0
  w1_ramp_end_epoch: float = 45.0
  w1_target_ratio_pct: float = 0.05
  w1_max_weight: float = 25.0
  cone_delay_epochs: float = 12.0
  cone_ramp_end_epoch: float = 45.0
  cone_target_ratio_pct: float = 0.02
  cone_max_weight: float = 25.0

  # Pillar 4: Sink-Proof Distributional One-Sided Bellman Descent (Bellman+)
  enable_bellman_plus: bool = True
  bellman_batch_size: int = 256          # Off-root chain states expanded x18 in no_grad (4,608 fwd)
  bellman_bisided: bool = True           # Alternate left (a o S) and right (S o a) Cayley neighborhoods
  bellman_delay_epochs: float = 35.0
  bellman_ramp_end_epoch: float = 80.0
  bellman_target_ratio_pct: float = 0.015
  bellman_max_weight: float = 20.0
  bellman_ema_decay: float = 0.995       # Target network theta^- EMA decay (auto-warmed)

  # Pillar 5: Adaptive Ratio EMA + One-Sided Geodesic PCGrad
  ema_epoch_fraction: float = 0.30
  enable_pcgrad: bool = True
  pcgrad_every_n_steps: int = 1          # Set >1 (e.g. 2 or 4) to amortize double-backward overhead

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> "GeodeConfig":
    valid = {f.name for f in fields(cls)}
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def apply_preset(cfg: GeodeConfig, preset: str) -> GeodeConfig:
  if preset == "reservoir_baseline":
    cfg.enable_policy_head = False
    cfg.enable_policy_kl = False
    cfg.enable_w1_chain = False
    cfg.enable_cone_envelope = False
    cfg.enable_bellman_plus = False
    cfg.enable_pcgrad = False
  elif preset == "chains":
    cfg.enable_policy_head = True
    cfg.enable_policy_kl = True
    cfg.enable_w1_chain = True
    cfg.enable_cone_envelope = True
    cfg.enable_bellman_plus = False
    cfg.enable_pcgrad = False
  elif preset == "full_geode":
    cfg.enable_policy_head = True
    cfg.enable_policy_kl = True
    cfg.enable_w1_chain = True
    cfg.enable_cone_envelope = True
    cfg.enable_bellman_plus = True
    cfg.enable_pcgrad = True
  else:
    raise ValueError(f"Unknown preset '{preset}'. Choose from: reservoir_baseline, chains, full_geode")
  return cfg


def atomic_write_json(path: str, payload: dict[str, Any]) -> None:
  tmp_path = f"{path}.tmp"
  with open(tmp_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)
  os.replace(tmp_path, path)


def save_training_plan(run_dir: str, cfg: GeodeConfig) -> None:
  plan = {
      "version": "geode-1.0",
      "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
      "config": asdict(cfg),
  }
  atomic_write_json(os.path.join(run_dir, "training_plan.json"), plan)


def load_training_plan(run_dir: str) -> GeodeConfig:
  plan_path = os.path.join(run_dir, "training_plan.json")
  if not os.path.exists(plan_path):
    raise FileNotFoundError(f"No training_plan.json found in {run_dir}")
  with open(plan_path, "r", encoding="utf-8") as f:
    plan = json.load(f)
  return GeodeConfig.from_dict(plan["config"])


def find_latest_resumable_run(checkpoints_root: str) -> str | None:
  if not os.path.isdir(checkpoints_root):
    return None
  candidates = []
  for entry in os.listdir(checkpoints_root):
    run_dir = os.path.join(checkpoints_root, entry)
    plan_path = os.path.join(run_dir, "training_plan.json")
    last_ckpt = os.path.join(run_dir, "last.ckpt")
    if not (os.path.isdir(run_dir) and os.path.exists(plan_path) and os.path.exists(last_ckpt)):
      continue
    prog_path = os.path.join(run_dir, "progress.json")
    status = "unknown"
    updated = os.path.getmtime(last_ckpt)
    if os.path.exists(prog_path):
      try:
        with open(prog_path, "r", encoding="utf-8") as f:
          prog = json.load(f)
        status = prog.get("status", "unknown")
        updated = max(updated, os.path.getmtime(prog_path))
      except (OSError, json.JSONDecodeError):
        pass
    if status != "completed":
      candidates.append((updated, run_dir))
  if not candidates:
    return None
  candidates.sort(key=lambda x: x[0], reverse=True)
  return candidates[0][1]


# ==============================================================================
# 4. SCHEDULERS & RESUMABLE ADAPTIVE CONTROLLERS
# ==============================================================================

class LogarithmicSingleCycleCosineSchedule:
  """Quarter-wave log-warmup to peak_lr, followed by shaped log-cosine decay to end_lr."""

  def __init__(
      self,
      start_lr: float,
      peak_lr: float,
      end_lr: float,
      warmup_epochs: float,
      total_epochs: int,
      steps_per_epoch: int,
      warmup_power: float = 0.5,
      decay_power: float = 1.25,
  ):
    self.log_start_lr = math.log10(start_lr)
    self.log_peak_lr = math.log10(peak_lr)
    self.log_end_lr = math.log10(end_lr)
    self.warmup_steps = max(1, int(round(warmup_epochs * steps_per_epoch)))
    self.total_steps = max(2, int(round(total_epochs * steps_per_epoch)))
    self.decay_steps = max(1, self.total_steps - self.warmup_steps)
    self.warmup_power = float(warmup_power)
    self.decay_power = float(decay_power)

  def get_value(self, current_step: int) -> float:
    if current_step < self.warmup_steps:
      progress = (current_step / self.warmup_steps) ** self.warmup_power
      log_lr = self.log_start_lr + (self.log_peak_lr - self.log_start_lr) * math.sin(0.5 * math.pi * progress)
    else:
      progress = min(max((current_step - self.warmup_steps) / self.decay_steps, 0.0), 1.0)
      cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
      shaped_decay = cosine_decay ** self.decay_power
      log_lr = self.log_end_lr + (self.log_peak_lr - self.log_end_lr) * shaped_decay
    return 10.0 ** log_lr


if hasattr(torch.serialization, "add_safe_globals"):
  torch.serialization.add_safe_globals([LogarithmicSingleCycleCosineSchedule])


class _LRMultiplierCallable:
  """Picklable, primitive-only LR multiplier (weights_only=True & Windows spawn safe)."""

  def __init__(self, schedule: LogarithmicSingleCycleCosineSchedule, peak_lr: float):
    self.log_start_lr = float(schedule.log_start_lr)
    self.log_peak_lr = float(schedule.log_peak_lr)
    self.log_end_lr = float(schedule.log_end_lr)
    self.warmup_steps = int(schedule.warmup_steps)
    self.decay_steps = int(schedule.decay_steps)
    self.warmup_power = float(schedule.warmup_power)
    self.decay_power = float(schedule.decay_power)
    self.peak_lr = float(peak_lr)

  def __call__(self, step: int) -> float:
    if step < self.warmup_steps:
      progress = (step / self.warmup_steps) ** self.warmup_power
      log_lr = self.log_start_lr + (self.log_peak_lr - self.log_start_lr) * math.sin(0.5 * math.pi * progress)
    else:
      progress = min(max((step - self.warmup_steps) / self.decay_steps, 0.0), 1.0)
      cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
      shaped_decay = cosine_decay ** self.decay_power
      log_lr = self.log_end_lr + (self.log_peak_lr - self.log_end_lr) * shaped_decay
    return (10.0 ** log_lr) / self.peak_lr


class LinearScheduledValue:
  def __init__(self, start_val: float, end_val: float, delay_epochs: float, ramp_end_epoch: float):
    self.start_val = float(start_val)
    self.end_val = float(end_val)
    self.delay_epochs = float(delay_epochs)
    self.ramp_end_epoch = float(ramp_end_epoch)

  def get_value(self, current_epoch: float) -> float:
    if current_epoch < self.delay_epochs:
      return self.start_val
    if current_epoch >= self.ramp_end_epoch:
      return self.end_val
    progress = (current_epoch - self.delay_epochs) / max(1e-5, self.ramp_end_epoch - self.delay_epochs)
    return self.start_val + progress * (self.end_val - self.start_val)


class ResumableAdaptiveRatioSchedule(nn.Module):
  """
  Checkpoint-persistent adaptive loss balancer with bias-corrected EMAs,
  cubic smoothstep ramp, max-weight safety clamp, and per-batch hard ratio cap.
  """

  def __init__(
      self,
      delay_epochs: float,
      ramp_end_epoch: float,
      target_ratio_pct: float,
      ema_epoch_fraction: float,
      steps_per_epoch: int,
      max_weight: float = 25.0,
  ):
    super().__init__()
    self.delay_epochs = float(delay_epochs)
    self.ramp_end_epoch = float(ramp_end_epoch)
    self.target_ratio_pct = float(target_ratio_pct)
    self.max_weight = float(max_weight)

    steps_in_frac = max(1.0, float(ema_epoch_fraction) * max(1, int(steps_per_epoch)))
    self.beta = math.exp(-1.0 / steps_in_frac)

    self.register_buffer("ema_sup", torch.tensor(0.0, dtype=torch.float64))
    self.register_buffer("ema_reg", torch.tensor(0.0, dtype=torch.float64))
    self.register_buffer("num_updates", torch.tensor(0, dtype=torch.long))

  @torch.no_grad()
  def update(self, sup_loss: float, reg_loss: float) -> None:
    if not (math.isfinite(sup_loss) and math.isfinite(reg_loss)):
      return
    s_val = max(float(sup_loss), 1e-8)
    r_val = max(float(reg_loss), 1e-8)
    self.ema_sup.mul_(self.beta).add_(s_val * (1.0 - self.beta))
    self.ema_reg.mul_(self.beta).add_(r_val * (1.0 - self.beta))
    self.num_updates.add_(1)

  def get_desired_pct(self, current_epoch: float) -> float:
    if current_epoch < self.delay_epochs or self.target_ratio_pct <= 0.0:
      return 0.0
    if current_epoch < self.ramp_end_epoch:
      tau = (current_epoch - self.delay_epochs) / max(1e-5, self.ramp_end_epoch - self.delay_epochs)
      tau = min(max(tau, 0.0), 1.0)
      smooth = 3.0 * (tau ** 2) - 2.0 * (tau ** 3)
      return self.target_ratio_pct * smooth
    return self.target_ratio_pct

  def get_weight(self, current_epoch: float) -> float:
    desired_pct = self.get_desired_pct(current_epoch)
    n = int(self.num_updates.item())
    if desired_pct <= 0.0 or n == 0:
      return 0.0
    bc = max(1e-12, 1.0 - (self.beta ** n))
    sup_hat = float(self.ema_sup.item()) / bc
    reg_hat = max(float(self.ema_reg.item()) / bc, 1e-8)
    return min(desired_pct * (sup_hat / reg_hat), self.max_weight)

  def scale_and_cap(
      self,
      sup_loss: torch.Tensor,
      reg_loss: torch.Tensor,
      current_epoch: float,
      cap_multiplier: float = 2.0,
  ) -> tuple[torch.Tensor, float]:
    self.update(sup_loss.item(), reg_loss.item())
    weight = self.get_weight(current_epoch)
    desired_pct = self.get_desired_pct(current_epoch)
    if weight <= 0.0 or desired_pct <= 0.0:
      return reg_loss.new_zeros(()), 0.0
    # Cap the detached scalar multiplier (not the loss tensor) so gradients always flow
    hard_cap = (sup_loss.detach().item() + 1e-8) * desired_pct * cap_multiplier
    max_eff_w = hard_cap / max(reg_loss.detach().item(), 1e-8)
    eff_weight = min(weight, max_eff_w)
    return eff_weight * reg_loss, eff_weight


class AutoDepthCurriculum(nn.Module):
  """
  Resumable hardness-adaptive depth sampler over distances 0..D.
  Blends uniform sampling with softmax-weighted per-depth EMA CE loss,
  ensuring shallow solved layers stay anchored while deeper hard layers
  receive more batch capacity as training progresses.
  """

  def __init__(
      self,
      num_classes: int = 21,
      alpha: float = 0.50,
      temp: float = 0.50,
      min_prob: float = 0.02,
      beta: float = 0.99,
  ):
    super().__init__()
    self.num_classes = int(num_classes)
    self.alpha = float(alpha)
    self.temp = float(temp)
    self.min_prob = float(min_prob)
    self.beta = float(beta)
    self.register_buffer("loss_ema", torch.ones(self.num_classes, dtype=torch.float32))
    self.register_buffer("seen_counts", torch.zeros(self.num_classes, dtype=torch.long))

  @torch.no_grad()
  def update(self, depths: torch.Tensor, per_sample_loss: torch.Tensor) -> None:
    loss_f = per_sample_loss.detach().float()
    # Vectorized per-bin mean via bincount
    counts = torch.bincount(depths, minlength=self.num_classes)
    sums = torch.zeros(self.num_classes, device=loss_f.device, dtype=torch.float32)
    sums.scatter_add_(0, depths, loss_f)
    present = counts > 0
    means = sums / counts.clamp(min=1).float()
    first_seen = present & (self.seen_counts == 0)
    later_seen = present & (self.seen_counts > 0)
    self.loss_ema = torch.where(first_seen, means, self.loss_ema)
    self.loss_ema = torch.where(
        later_seen, self.beta * self.loss_ema + (1.0 - self.beta) * means, self.loss_ema
    )
    self.seen_counts.add_(present.long())

  @torch.no_grad()
  def get_probs(self) -> torch.Tensor:
    uniform = torch.full(
        (self.num_classes,), 1.0 / self.num_classes, device=self.loss_ema.device
    )
    if (self.seen_counts == 0).any() or self.alpha <= 0.0:
      return uniform
    norm_loss = self.loss_ema / self.loss_ema.mean().clamp(min=1e-6)
    hard_probs = torch.softmax(norm_loss / max(1e-3, self.temp), dim=0)
    blended = (1.0 - self.alpha) * uniform + self.alpha * hard_probs
    floor = min(self.min_prob, 0.5 / self.num_classes)
    probs = blended.clamp(min=floor)
    return probs / probs.sum()


# ==============================================================================
# 5. ZERO-I/O STATEFUL VIRTUAL EPOCH DATAMODULE + FROZEN VALIDATION SUITE
# ==============================================================================

class _StepIndexDataset(Dataset):
  """Yields virtual step indices; actual cube state generation happens on GPU."""

  def __init__(self, num_steps: int):
    self.num_steps = int(num_steps)

  def __len__(self) -> int:
    return self.num_steps

  def __getitem__(self, idx: int) -> int:
    return idx


class _StatefulStepDataLoader(DataLoader):
  """
  Zero-I/O stateful step loader implementing Lightning's state_dict / load_state_dict
  protocol so mid-epoch resumes continue at the exact remaining step count without
  warnings or restarting the interrupted epoch from 0.
  """

  def __init__(self, num_steps: int):
    super().__init__(_StepIndexDataset(num_steps), batch_size=None, num_workers=0)
    self.num_steps = int(num_steps)
    self._step_in_epoch = 0

  def __len__(self) -> int:
    return self.num_steps

  def __iter__(self):
    start = int(self._step_in_epoch) % self.num_steps
    for step in range(start, self.num_steps):
      self._step_in_epoch = step + 1
      yield step
    self._step_in_epoch = 0

  def state_dict(self) -> dict[str, int]:
    return {"step_in_epoch": int(self._step_in_epoch % self.num_steps)}

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    if isinstance(state_dict, dict) and "step_in_epoch" in state_dict:
      self._step_in_epoch = int(state_dict["step_in_epoch"]) % self.num_steps


class _FixedValidationDataset(Dataset):
  def __init__(self, states: torch.Tensor, depths: torch.Tensor, descent_moves: torch.Tensor):
    self.states = states
    self.depths = depths
    self.descent_moves = descent_moves

  def __len__(self) -> int:
    return self.states.size(0)

  def __getitem__(self, idx: int):
    return self.states[idx], self.depths[idx], self.descent_moves[idx]


class GeodeDataModule(LightningDataModule):
  """
  Reads master_paths.dat once, performs a deterministic path-level train/val split,
  and pre-builds a frozen validation suite (plus an OOD symmetry-variance probe).
  """

  def __init__(self, cfg: GeodeConfig):
    super().__init__()
    self.cfg = cfg
    self.train_paths_np: np.ndarray | None = None
    self.val_ds: _FixedValidationDataset | None = None
    self.ood_probe_states: torch.Tensor | None = None
    self._train_loader: _StatefulStepDataLoader | None = None
    self._pending_loader_state: dict[str, Any] | None = None

  def prepare_data(self) -> None:
    meta_path = os.path.join(self.cfg.master_dir, "master_meta.json")
    if not os.path.exists(meta_path):
      ArchiveProcessor.process_archive(
          self.cfg.archive_zip, output_dir=self.cfg.master_dir, chunk_size=50000
      )

  def setup(self, stage: str | None = None) -> None:
    if self.train_paths_np is not None:
      return

    reader = MasterArchiveReader(self.cfg.master_dir)
    num_total = reader.num_paths
    path_len = reader.path_len

    rng = np.random.default_rng(self.cfg.split_seed)
    perm = rng.permutation(num_total)
    n_val_paths = max(1, int(round(num_total * self.cfg.val_path_fraction)))
    val_indices = np.sort(perm[:n_val_paths])
    train_indices = np.sort(perm[n_val_paths:])

    self.train_paths_np = np.array(reader.paths[train_indices], dtype=np.uint8)
    val_paths_np = np.array(reader.paths[val_indices], dtype=np.uint8)

    # Build deterministic frozen validation benchmark across depths 0..max_distance
    num_classes = self.cfg.max_distance + 1
    n_val = self.cfg.val_num_samples
    action_perms = np.array(Cube.actions, dtype=np.int64)
    anti_actions = np.array(Cube.anti_actions, dtype=np.int64)
    action_transforms = np.array(Cube.action_transforms, dtype=np.int64)

    val_states = np.empty((n_val, 54), dtype=np.uint8)
    val_depths = np.empty((n_val,), dtype=np.int64)
    val_descents = np.zeros((n_val,), dtype=np.int64)

    num_val_sym = 48 if self.cfg.use_mirror_symmetries else 24
    p_idxs = rng.integers(0, len(val_paths_np), size=n_val)
    t_idxs = rng.integers(0, num_val_sym, size=n_val)
    inv_flags = rng.integers(0, 2, size=n_val)
    depths_arr = np.arange(n_val, dtype=np.int64) % num_classes
    rng.shuffle(depths_arr)

    for i in range(n_val):
      d = int(depths_arr[i])
      val_depths[i] = d
      if d == 0:
        val_states[i] = np.arange(54, dtype=np.uint8)
        val_descents[i] = 0
        continue
      word = action_transforms[t_idxs[i], val_paths_np[p_idxs[i]]]
      if inv_flags[i]:
        word = anti_actions[word[::-1]]
      start = int(rng.integers(0, path_len - d + 1))
      sub = word[start : start + d]
      s = np.arange(54, dtype=np.uint8)
      for a in sub:
        s = s[action_perms[a]]
      val_states[i] = s
      val_descents[i] = int(anti_actions[sub[-1]])

    self.val_ds = _FixedValidationDataset(
        torch.from_numpy(val_states),
        torch.from_numpy(val_depths),
        torch.from_numpy(val_descents),
    )

    # Fixed OOD probe (random 25-move non-backtracking scrambles from Solved) for symmetry-variance logging
    n_ood = self.cfg.val_ood_samples
    ood_states = np.empty((n_ood, 54), dtype=np.uint8)
    for i in range(n_ood):
      s = np.arange(54, dtype=np.uint8)
      prev_f = -1
      for _ in range(25):
        choices = [a for a in range(18) if (a // 3) != prev_f]
        a = choices[int(rng.integers(0, len(choices)))]
        prev_f = a // 3
        s = s[action_perms[a]]
      ood_states[i] = s
    self.ood_probe_states = torch.from_numpy(ood_states)

    print(
        f"[GEODE Data] Master paths: {num_total:,} -> "
        f"Train GPU reservoir: {len(self.train_paths_np):,} ({self.train_paths_np.nbytes / (1024**2):.2f} MiB) | "
        f"Held-out val paths: {len(val_paths_np):,} | Frozen val samples: {n_val:,}"
    )

  def train_dataloader(self) -> DataLoader:
    if self._train_loader is None:
      self._train_loader = _StatefulStepDataLoader(self.cfg.steps_per_epoch)
      if self._pending_loader_state is not None:
        self._train_loader.load_state_dict(self._pending_loader_state)
        self._pending_loader_state = None
    return self._train_loader

  def state_dict(self) -> dict[str, Any]:
    if self._train_loader is not None:
      return {"train_loader": self._train_loader.state_dict()}
    return {}

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    loader_sd = state_dict.get("train_loader") if isinstance(state_dict, dict) else None
    if loader_sd is not None:
      if self._train_loader is not None:
        self._train_loader.load_state_dict(loader_sd)
      else:
        self._pending_loader_state = loader_sd

  def val_dataloader(self) -> DataLoader:
    return DataLoader(
        self.val_ds,
        batch_size=min(self.cfg.batch_size, 2048),
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )


# ==============================================================================
# 6. GEODE BACKBONE & LIGHTNING MODULE (ALL FIVE PILLARS)
# ==============================================================================

class GeodeBackbone(nn.Module):
  """
  Maintains the baseline MLP geometry:
    Gram (1431) -> Linear(hidden_dim) -> ReLU -> Linear(hidden_dim // 2) -> ReLU
      -> distance_head (num_classes = 21 for distances 0..20)
      -> policy_head   (18 descent-cone logits, optional)
  """

  def __init__(
      self,
      pair_dim: int,
      hidden_dim: int,
      num_classes: int,
      enable_policy_head: bool = True,
  ):
    super().__init__()
    self.trunk = nn.Sequential(
        nn.Linear(pair_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim // 2),
        nn.ReLU(),
    )
    self.distance_head = nn.Linear(hidden_dim // 2, num_classes)
    self.policy_head = nn.Linear(hidden_dim // 2, 18) if enable_policy_head else None

  def forward(self, x_pairs: torch.Tensor, return_policy: bool = False):
    h = self.trunk(x_pairs)
    dist_logits = self.distance_head(h)
    if return_policy and self.policy_head is not None:
      return dist_logits, self.policy_head(h)
    return dist_logits


BACKBONE_REGISTRY: dict[str, Any] = {
    "mlp_v1": GeodeBackbone,
}


def register_backbone(name: str):
  # Decorator to register new GEODE backbone architectures for drop-in use.
  def _wrap(cls):
    BACKBONE_REGISTRY[name] = cls
    return cls
  return _wrap


def build_backbone(
    cfg: GeodeConfig,
    pair_dim: int,
    num_classes: int,
    enable_policy_head: bool,
) -> nn.Module:
  arch_name = getattr(cfg, "arch", "mlp_v1") or "mlp_v1"
  if arch_name not in BACKBONE_REGISTRY:
    raise ValueError(
        f"Unknown GEODE backbone arch '{arch_name}'. Available: {sorted(BACKBONE_REGISTRY)}"
    )
  return BACKBONE_REGISTRY[arch_name](
      pair_dim=pair_dim,
      hidden_dim=cfg.hidden_dim,
      num_classes=num_classes,
      enable_policy_head=enable_policy_head,
  )


class GeodePredictor(LightningModule):
  """
  GEODE: Geodesic Eikonal Orbit-Distributional Equivariance.
  """

  def __init__(
      self,
      cfg: GeodeConfig | dict[str, Any],
      train_paths_np: np.ndarray | None = None,
      ood_probe_states: torch.Tensor | None = None,
  ):
    super().__init__()
    if isinstance(cfg, dict):
      cfg = GeodeConfig.from_dict(cfg)
    self.cfg = cfg
    # Bind plain dict to local `cfg` so Lightning saves only primitives and skips array comparisons
    cfg = asdict(cfg)
    self.save_hyperparameters("cfg")
    cfg = self.cfg

    # Manual optimization enables exact One-Sided Geodesic PCGrad and true pre-clip norm logging
    self.automatic_optimization = False

    self.num_stickers = 54
    self.pair_dim = (self.num_stickers * (self.num_stickers - 1)) // 2  # 1431
    self.max_distance = int(cfg.max_distance)
    self.num_classes = self.max_distance + 1  # 21 classes: exact HTM distances 0..20
    self.feat_dim = 3 if cfg.input_type == "orthogonal" else 6
    self.num_symmetries = 48 if cfg.use_mirror_symmetries else 24

    # Core backbone + lagged EMA target network for Bellman+
    self.network = build_backbone(
        cfg=cfg,
        pair_dim=self.pair_dim,
        num_classes=self.num_classes,
        enable_policy_head=cfg.enable_policy_head,
    )
    if cfg.enable_bellman_plus:
      self.ema_network = build_backbone(
          cfg=cfg,
          pair_dim=self.pair_dim,
          num_classes=self.num_classes,
          enable_policy_head=False,
      )
      self._sync_ema_network(decay=0.0)
      for p in self.ema_network.parameters():
        p.requires_grad_(False)
    else:
      self.ema_network = None
    self.register_buffer("ema_updates", torch.tensor(0, dtype=torch.long))

    # Feature color lookup on GPU (supports both onehot and orthogonal Gram)
    if cfg.input_type == "orthogonal":
      color_lookup = torch.tensor(Cube.orthogonal_map, dtype=torch.float32)
    elif cfg.input_type == "onehot":
      color_lookup = torch.eye(6, dtype=torch.float32)
    else:
      raise ValueError(f"Unsupported input_type '{cfg.input_type}'. Expected 'onehot' or 'orthogonal'.")
    self.register_buffer("color_lookup", color_lookup, persistent=False)

    # Precomputed strict upper-triangle indices (1431)
    triu_row, triu_col = torch.triu_indices(self.num_stickers, self.num_stickers, offset=1)
    self.register_buffer("triu_row", triu_row, persistent=False)
    self.register_buffer("triu_col", triu_col, persistent=False)

    # Group permutation tables on GPU
    action_perms = torch.tensor(Cube.actions, dtype=torch.long)
    action_perms_pad = torch.cat(
        [action_perms, torch.arange(54, dtype=torch.long).unsqueeze(0)], dim=0
    )  # Row 18 = identity
    anti_actions_pad = torch.tensor(list(Cube.anti_actions) + [18], dtype=torch.long)
    action_transforms = torch.tensor(Cube.action_transforms, dtype=torch.long)
    oh_perms, oh_perms_inv, non_bt_moves = build_oh_sticker_tables()

    self.register_buffer("action_perms", action_perms, persistent=False)
    self.register_buffer("action_perms_pad", action_perms_pad, persistent=False)
    self.register_buffer("anti_actions_pad", anti_actions_pad, persistent=False)
    self.register_buffer("action_transforms", action_transforms, persistent=False)
    self.register_buffer("oh_perms_inv", oh_perms_inv, persistent=False)
    self.register_buffer("non_bt_moves", non_bt_moves, persistent=False)
    self.register_buffer("solved_state", torch.arange(54, dtype=torch.uint8), persistent=False)
    self.register_buffer("eval_distances", torch.arange(self.num_classes, dtype=torch.float32), persistent=False)

    # Precomputed 48-fold O_h induced permutations on the 1,431 Gram pairs (using P_t^{-1})
    pair_idx_matrix = torch.zeros((54, 54), dtype=torch.long)
    pair_idx_matrix[triu_row, triu_col] = torch.arange(self.pair_dim, dtype=torch.long)
    pair_idx_matrix[triu_col, triu_row] = torch.arange(self.pair_dim, dtype=torch.long)
    pair_oh_perms = pair_idx_matrix[oh_perms_inv[:, triu_row], oh_perms_inv[:, triu_col]]
    self.register_buffer("pair_oh_perms", pair_oh_perms, persistent=False)

    # GPU-resident master subpath reservoir (non-persistent so checkpoints stay lean)
    if train_paths_np is not None:
      self.register_buffer("train_paths", torch.from_numpy(train_paths_np), persistent=False)
    else:
      self.register_buffer("train_paths", None, persistent=False)

    if ood_probe_states is not None:
      self.register_buffer("ood_probe_states", ood_probe_states.to(torch.uint8), persistent=False)
    else:
      self.register_buffer("ood_probe_states", None, persistent=False)

    # Schedulers & Resumable Adaptive Controllers
    self.lr_schedule = LogarithmicSingleCycleCosineSchedule(
        start_lr=cfg.start_lr,
        peak_lr=cfg.peak_lr,
        end_lr=cfg.end_lr,
        warmup_epochs=cfg.warmup_epochs,
        total_epochs=cfg.total_epochs,
        steps_per_epoch=cfg.steps_per_epoch,
        warmup_power=cfg.warmup_power,
        decay_power=cfg.decay_power,
    )
    self.gamma_schedule = LinearScheduledValue(
        start_val=cfg.gamma_start,
        end_val=cfg.gamma_end,
        delay_epochs=cfg.gamma_delay_epochs,
        ramp_end_epoch=cfg.gamma_ramp_end_epoch,
    )
    self.depth_curriculum = AutoDepthCurriculum(
        num_classes=self.num_classes,
        alpha=cfg.depth_curriculum_alpha if cfg.enable_auto_depth_curriculum else 0.0,
        temp=cfg.depth_curriculum_temp,
        min_prob=cfg.depth_curriculum_min_prob,
        beta=cfg.depth_curriculum_ema_beta,
    )
    self.kl_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.kl_delay_epochs,
        ramp_end_epoch=cfg.kl_ramp_end_epoch,
        target_ratio_pct=cfg.kl_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.kl_max_weight,
    )
    self.policy_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.policy_delay_epochs,
        ramp_end_epoch=cfg.policy_ramp_end_epoch,
        target_ratio_pct=cfg.policy_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.policy_max_weight,
    )
    self.policy_gamma_schedule = LinearScheduledValue(
        start_val=cfg.policy_gamma_start,
        end_val=cfg.policy_gamma_end,
        delay_epochs=cfg.policy_gamma_delay_epochs,
        ramp_end_epoch=cfg.policy_gamma_ramp_end_epoch,
    )
    self.policy_kl_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.policy_kl_delay_epochs,
        ramp_end_epoch=cfg.policy_kl_ramp_end_epoch,
        target_ratio_pct=cfg.policy_kl_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.policy_kl_max_weight,
    )
    self.w1_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.w1_delay_epochs,
        ramp_end_epoch=cfg.w1_ramp_end_epoch,
        target_ratio_pct=cfg.w1_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.w1_max_weight,
    )
    self.cone_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.cone_delay_epochs,
        ramp_end_epoch=cfg.cone_ramp_end_epoch,
        target_ratio_pct=cfg.cone_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.cone_max_weight,
    )
    self.bellman_schedule = ResumableAdaptiveRatioSchedule(
        delay_epochs=cfg.bellman_delay_epochs,
        ramp_end_epoch=cfg.bellman_ramp_end_epoch,
        target_ratio_pct=cfg.bellman_target_ratio_pct,
        ema_epoch_fraction=cfg.ema_epoch_fraction,
        steps_per_epoch=cfg.steps_per_epoch,
        max_weight=cfg.bellman_max_weight,
    )

    # Persisted gradient telemetry buffers (survive power-outage resume seamlessly)
    self.register_buffer("grad_norm_ema", torch.tensor(0.0, dtype=torch.float32))
    self.register_buffer("clip_rate_ema", torch.tensor(0.0, dtype=torch.float32))
    self.register_buffer("pcgrad_conflict_ema", torch.tensor(0.0, dtype=torch.float32))
    self.register_buffer("grad_ema_steps", torch.tensor(0, dtype=torch.long))
    self.register_buffer("pcgrad_ema_steps", torch.tensor(0, dtype=torch.long))

    # Per-step scratch values bridged between training_step and on_before_optimizer_step
    self._last_pre_clip_norm: float = 0.0
    self._last_clip_val: float = cfg.grad_clip
    self._last_pcgrad_conflict: float | None = None

  def set_runtime_buffers(
      self,
      train_paths_np: np.ndarray,
      ood_probe_states: torch.Tensor | None = None,
  ) -> None:
    """Attaches non-persistent GPU buffers after load_from_checkpoint."""
    self.train_paths = torch.from_numpy(train_paths_np).to(self.device)
    if ood_probe_states is not None:
      self.ood_probe_states = ood_probe_states.to(device=self.device, dtype=torch.uint8)

  @torch.no_grad()
  def _sync_ema_network(self, decay: float) -> None:
    if self.ema_network is None:
      return
    src_sd = self.network.state_dict()
    for name, param in self.ema_network.named_parameters():
      src = src_sd[name].detach()
      if decay <= 0.0:
        param.copy_(src)
      else:
        param.mul_(decay).add_(src, alpha=1.0 - decay)

  @torch.no_grad()
  def _update_ema_network(self) -> float:
    if self.ema_network is None:
      return 0.0
    self.ema_updates.add_(1)
    n = float(self.ema_updates.item())
    # Auto-warmed EMA decay: tracks fast initially, then settles to bellman_ema_decay
    decay = min(self.cfg.bellman_ema_decay, (1.0 + n) / (10.0 + n))
    self._sync_ema_network(decay)
    return decay

  # ----------------------------------------------------------------------------
  # Feature Computation & Symmetry Expansion
  # ----------------------------------------------------------------------------

  def _states_to_gram(self, states_u8: torch.Tensor) -> torch.Tensor:
    """Maps (N, 54) uint8 sticker permutations -> (N, 1431) upper-triangular Gram features."""
    if states_u8.dim() == 1:
      states_u8 = states_u8.unsqueeze(0)
    colors = (states_u8 // 9).long()
    q = self.color_lookup[colors]  # (N, 54, feat_dim)
    m = torch.bmm(q, q.transpose(1, 2))
    return m[:, self.triu_row, self.triu_col]

  def _features_to_gram(self, x: torch.Tensor) -> torch.Tensor:
    """Accepts either (N, 54) uint8 states OR pre-encoded (N, 54*feat_dim) float tensors."""
    if x.dtype == torch.uint8 or x.size(-1) == 54:
      return self._states_to_gram(x.to(torch.uint8))
    if x.dim() == 1:
      x = x.unsqueeze(0)
    q = x.view(x.size(0), self.num_stickers, self.feat_dim)
    m = torch.bmm(q, q.transpose(1, 2))
    return m[:, self.triu_row, self.triu_col]

  def _expand_symmetries(self, x_pairs: torch.Tensor, k_sub: int | None = None):
    total_sym = self.num_symmetries
    if k_sub is not None and k_sub < total_sym:
      sym_idx = torch.randperm(total_sym, device=x_pairs.device)[:k_sub]
    else:
      sym_idx = torch.arange(total_sym, device=x_pairs.device)
    selected_perms = self.pair_oh_perms[sym_idx]  # (K, 1431)
    x_aug = x_pairs[:, selected_perms].reshape(-1, self.pair_dim)
    return x_aug, sym_idx

  # ----------------------------------------------------------------------------
  # Pillar 1: Branchless Subpath-Optimality GPU Reservoir
  # ----------------------------------------------------------------------------

  @torch.no_grad()
  def _sample_subpaths(
      self,
      batch_size: int,
      depths: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Samples exact-distance geodesics from the 21 MiB VRAM master path reservoir
    using random O_h word transforms, random Z_2 word inversion, and branchless
    padded 20-step GPU gathers.
    """
    device = self.device
    num_paths, path_len = self.train_paths.shape

    path_idx = torch.randint(0, num_paths, (batch_size,), device=device)
    words = self.train_paths[path_idx].long()  # (B, 20)

    t_idx = torch.randint(0, self.num_symmetries, (batch_size, 1), device=device)
    words = self.action_transforms[t_idx, words]

    inv_mask = torch.randint(0, 2, (batch_size, 1), device=device, dtype=torch.bool)
    words_inv = self.anti_actions_pad[torch.flip(words, dims=[1])]
    words = torch.where(inv_mask, words_inv, words)

    if depths is None:
      depth_probs = self.depth_curriculum.get_probs()
      depths = torch.multinomial(depth_probs, num_samples=batch_size, replacement=True)

    max_start = (path_len - depths).float()
    starts = (torch.rand(batch_size, device=device) * (max_start + 1.0)).long().clamp(max=path_len)

    step_arange = torch.arange(path_len, device=device).unsqueeze(0)
    gather_idx = (starts.unsqueeze(1) + step_arange).clamp(max=path_len - 1)
    active = step_arange < depths.unsqueeze(1)
    subwords = torch.where(active, words.gather(1, gather_idx), torch.full_like(gather_idx, 18))

    states = self.solved_state.unsqueeze(0).expand(batch_size, -1).clone().long()
    for step in range(path_len):
      states = torch.gather(states, 1, self.action_perms_pad[subwords[:, step]])

    last_pos = (depths - 1).clamp(min=0)
    last_act = subwords.gather(1, last_pos.unsqueeze(1)).squeeze(1)
    descent_move = torch.where(
        depths >= 1, self.anti_actions_pad[last_act], torch.zeros_like(last_act)
    )

    return states.to(torch.uint8), depths, descent_move

  # ----------------------------------------------------------------------------
  # Pillar 3 & 4: Non-Backtracking Chains, CDF W1-Chain, Cones & Bellman+
  # ----------------------------------------------------------------------------

  @torch.no_grad()
  def _sample_three_zone_chains(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Builds non-backtracking walks of length L from a 3-zone known-distance root mix:
      - Solved (d=0)
      - Mid-geodesics (d in [mid_min, mid_max])
      - Outer shell (d=max_distance)
    Returns unrotated chain states (B_w, L+1, 54), root depths (B_w,), and walk symmetry indices (B_w,).
    """
    device = self.device
    L = self.cfg.chain_length
    num_walks = max(16, self.cfg.chain_state_budget // (L + 1))

    n_solved = int(round(num_walks * self.cfg.chain_solved_frac))
    n_mid = int(round(num_walks * self.cfg.chain_mid_frac))
    n_outer = max(0, num_walks - n_solved - n_mid)

    depths_parts = []
    if n_solved > 0:
      depths_parts.append(torch.zeros(n_solved, device=device, dtype=torch.long))
    if n_mid > 0:
      depths_parts.append(
          torch.randint(
              self.cfg.chain_mid_min_depth,
              self.cfg.chain_mid_max_depth + 1,
              (n_mid,),
              device=device,
          )
      )
    if n_outer > 0:
      depths_parts.append(torch.full((n_outer,), self.max_distance, device=device, dtype=torch.long))
    root_depths = torch.cat(depths_parts, dim=0)

    roots, _, _ = self._sample_subpaths(num_walks, depths=root_depths)

    chain_list = [roots]
    curr = roots.long()
    prev_face = None
    for _ in range(L):
      if prev_face is None:
        acts = torch.randint(0, 18, (num_walks,), device=device)
      else:
        r15 = torch.randint(0, 15, (num_walks,), device=device)
        acts = self.non_bt_moves[prev_face, r15]
      prev_face = acts // 3
      curr = torch.gather(curr, 1, self.action_perms[acts])
      chain_list.append(curr.to(torch.uint8))

    chain_states = torch.stack(chain_list, dim=1)  # (B_w, L+1, 54)
    walk_sym = torch.randint(0, self.num_symmetries, (num_walks,), device=device)
    return chain_states, root_depths, walk_sym

  def _compute_geometric_regularizers(
      self,
      current_epoch: float,
      step_idx: int,
  ) -> dict[str, torch.Tensor | None]:
    need_w1 = self.cfg.enable_w1_chain and current_epoch >= self.cfg.w1_delay_epochs
    need_cone = self.cfg.enable_cone_envelope and current_epoch >= self.cfg.cone_delay_epochs
    need_bellman = (
        self.cfg.enable_bellman_plus
        and self.ema_network is not None
        and current_epoch >= self.cfg.bellman_delay_epochs
    )
    if not (need_w1 or need_cone or need_bellman):
      return {"w1": None, "cone": None, "bellman": None, "ood_ev": None, "viol_rate": None}

    chain_states, root_depths, walk_sym = self._sample_three_zone_chains()
    B_w, L_plus_1, _ = chain_states.shape
    L = L_plus_1 - 1

    # Apply coupled O_h symmetry identically along every state in each walk
    walk_perm = self.oh_perms_inv[walk_sym].unsqueeze(1).expand(-1, L_plus_1, -1)
    chain_rot = torch.gather(chain_states, 2, walk_perm)
    chain_gram = self._states_to_gram(chain_rot.reshape(-1, 54))
    chain_logits = self.network(chain_gram).view(B_w, L_plus_1, self.num_classes)
    chain_probs = fixed_softmax(chain_logits, dim=-1)  # float32
    chain_cdfs = torch.cumsum(chain_probs, dim=-1)

    with torch.no_grad():
      chain_evs = (chain_probs * self.eval_distances).sum(dim=-1)  # (B_w, L+1)
      ood_ev = chain_evs[:, 1:]
      step_deltas = (chain_evs[:, 1:] - chain_evs[:, :-1]).abs()
      viol_rate = (step_deltas > 1.0).float().mean()

    # Pillar 3A: CDF Stochastic-Lipschitz (dead-zone 1D Wasserstein-1 along chain)
    w1_loss = None
    if need_w1:
      F_a = chain_cdfs[:, :-1, :]
      F_b = chain_cdfs[:, 1:, :]
      zeros = torch.zeros_like(F_a[..., :1])
      ones = torch.ones_like(F_a[..., :1])
      F_a_prev = torch.cat([zeros, F_a[..., :-1]], dim=-1)
      F_a_next = torch.cat([F_a[..., 1:], ones], dim=-1)
      w1_loss = (
          torch.relu(F_b - F_a_next).pow(2) + torch.relu(F_a_prev - F_b).pow(2)
      ).sum(dim=-1).mean()

    # Pillar 3B: Exact Triangle Cone-Envelope [max(0, t-m), min(D, t+m)] for m=1..L
    cone_loss = None
    if need_cone:
      m_steps = torch.arange(1, L_plus_1, device=self.device).unsqueeze(0)  # (1, L)
      lo = (root_depths.unsqueeze(1) - m_steps).clamp(min=0)
      hi = (root_depths.unsqueeze(1) + m_steps).clamp(max=self.max_distance)
      bins = torch.arange(self.num_classes, device=self.device).view(1, 1, self.num_classes)
      cdfs_off = chain_cdfs[:, 1:, :]
      below = (cdfs_off * (bins < lo.unsqueeze(-1)).float()).pow(2)
      above = ((1.0 - cdfs_off) * (bins >= hi.unsqueeze(-1)).float()).pow(2)
      cone_loss = (below + above).sum(dim=-1).mean()

    # Pillar 4: Sink-Proof Distributional One-Sided Bellman Descent (Bellman+)
    bellman_loss = None
    if need_bellman:
      flat_unrot = chain_states[:, 1:, :].reshape(-1, 54).long()
      flat_sym = walk_sym.unsqueeze(1).expand(-1, L).reshape(-1)
      flat_cdfs = chain_cdfs[:, 1:, :].reshape(-1, self.num_classes)

      solved_long = self.solved_state.long().unsqueeze(0)
      non_solved_idx = torch.nonzero(
          ~(flat_unrot == solved_long).all(dim=-1), as_tuple=False
      ).squeeze(-1)

      if non_solved_idx.numel() > 0:
        n_pick = min(self.cfg.bellman_batch_size, non_solved_idx.numel())
        perm_pick = non_solved_idx[torch.randperm(non_solved_idx.numel(), device=self.device)[:n_pick]]
        b_states = flat_unrot[perm_pick]     # (M, 54)
        b_sym = flat_sym[perm_pick]          # (M,)
        b_cdfs = flat_cdfs[perm_pick]        # (M, C)

        with torch.no_grad():
          use_left = self.cfg.bellman_bisided and (step_idx % 2 == 1)
          if use_left:
            # Left Cayley neighbors: a o S
            n18 = self.action_perms[:, b_states].permute(1, 0, 2).contiguous()
          else:
            # Right Cayley neighbors: S o a
            n18 = b_states[:, self.action_perms]

          n_perm = self.oh_perms_inv[b_sym].unsqueeze(1).expand(-1, 18, -1)
          n_rot = torch.gather(n18, 2, n_perm).to(torch.uint8)
          n_gram = self._states_to_gram(n_rot.reshape(-1, 54))
          n_logits = self.ema_network(n_gram).view(n_pick, 18, self.num_classes)
          n_probs = fixed_softmax(n_logits, dim=-1)
          n_ev = (n_probs * self.eval_distances).sum(dim=-1)  # (M, 18)

          best_a = torch.argmin(n_ev, dim=-1)
          best_probs = n_probs[torch.arange(n_pick, device=self.device), best_a]
          best_cdf = torch.cumsum(best_probs, dim=-1)
          # Shift CDF right by 1 bin (+1 move), diameter-clamped at max_distance (bin 20)
          floor_cdf = torch.cat(
              [torch.zeros(n_pick, 1, device=self.device, dtype=best_cdf.dtype), best_cdf[:, :-1]],
              dim=-1,
          )
          floor_cdf[:, -1] = 1.0

        # Penalize mass below floor_cdf (bins 0..D-1)
        bellman_loss = torch.relu(b_cdfs[:, :-1] - floor_cdf[:, :-1]).pow(2).sum(dim=-1).mean()

    return {
        "w1": w1_loss,
        "cone": cone_loss,
        "bellman": bellman_loss,
        "ood_ev": ood_ev,
        "viol_rate": viol_rate,
    }

  # ----------------------------------------------------------------------------
  # Pillar 5: Manual Optimization with One-Sided PCGrad & Post-Unscale Clipping
  # ----------------------------------------------------------------------------

  def _get_grad_scaler_scale(self) -> float:
    scaler = getattr(self.trainer.precision_plugin, "scaler", None)
    if scaler is not None and scaler.is_enabled():
      return float(scaler.get_scale())
    return 1.0

  def _get_clip_threshold(self) -> float:
    if not self.cfg.enable_adaptive_grad_clip or int(self.grad_ema_steps.item()) < 50:
      return self.cfg.grad_clip
    n = int(self.grad_ema_steps.item())
    bc = max(1e-12, 1.0 - (self.cfg.grad_norm_ema_beta ** n))
    ema_norm = float(self.grad_norm_ema.item()) / bc
    return float(
        min(
            max(ema_norm * self.cfg.adaptive_clip_multiplier, self.cfg.adaptive_clip_min),
            self.cfg.adaptive_clip_max,
        )
    )

  def on_before_optimizer_step(self, optimizer) -> None:
    """
    Invoked by Lightning inside MixedPrecision.optimizer_step AFTER
    GradScaler.unscale_(optimizer) and BEFORE GradScaler.step(optimizer),
    guaranteeing true unscaled norm telemetry and accurate 16-mixed clipping.
    """
    params = [p for p in self.network.parameters() if p.requires_grad]
    grads = [p.grad for p in params if p.grad is not None]
    if grads:
      pre_clip_norm = torch.linalg.vector_norm(
          torch.stack([torch.linalg.vector_norm(g.detach().float(), 2.0) for g in grads]),
          2.0,
      ).item()
    else:
      pre_clip_norm = 0.0

    clip_val = self._get_clip_threshold()
    self._last_pre_clip_norm = pre_clip_norm
    self._last_clip_val = clip_val

    if math.isfinite(pre_clip_norm):
      was_clipped = 1.0 if pre_clip_norm > clip_val else 0.0
      b = self.cfg.grad_norm_ema_beta
      self.grad_norm_ema.mul_(b).add_(pre_clip_norm * (1.0 - b))
      self.clip_rate_ema.mul_(b).add_(was_clipped * (1.0 - b))
      if self._last_pcgrad_conflict is not None:
        self.pcgrad_conflict_ema.mul_(b).add_(self._last_pcgrad_conflict * (1.0 - b))
        self.pcgrad_ema_steps.add_(1)
      self.grad_ema_steps.add_(1)
      self.clip_gradients(optimizer, gradient_clip_val=clip_val, gradient_clip_algorithm="norm")

  def _backward_with_optional_pcgrad(
      self,
      opt: torch.optim.Optimizer,
      loss_geo: torch.Tensor,
      loss_reg: torch.Tensor | None,
      step_idx: int,
  ) -> tuple[float | None, float | None]:
    params = [p for p in self.network.parameters() if p.requires_grad]
    use_pcgrad = (
        self.cfg.enable_pcgrad
        and loss_reg is not None
        and (step_idx % max(1, self.cfg.pcgrad_every_n_steps) == 0)
    )

    opt.zero_grad(set_to_none=True)
    if not use_pcgrad:
      total_loss = loss_geo if loss_reg is None else (loss_geo + loss_reg)
      self.manual_backward(total_loss)
      return None, None

    # Pass 1: Supervised geodesic gradient (disjoint graph -> no retain_graph overhead)
    self.manual_backward(loss_geo)
    g_geo_list = [p.grad.detach().clone() if p.grad is not None else None for p in params]

    # Pass 2: Geometric OOD regularizer gradient
    opt.zero_grad(set_to_none=True)
    self.manual_backward(loss_reg)

    # Scale-invariant one-sided PCGrad projection computed in float64 to avoid scale^2 overflow
    dot = 0.0
    norm_geo_sq = 0.0
    norm_reg_sq = 0.0
    finite_ok = True
    for p, g_geo in zip(params, g_geo_list):
      if g_geo is None or p.grad is None:
        continue
      ga = g_geo.double()
      gr = p.grad.detach().double()
      d_val = torch.sum(ga * gr).item()
      na_val = torch.sum(ga * ga).item()
      nr_val = torch.sum(gr * gr).item()
      if not (math.isfinite(d_val) and math.isfinite(na_val) and math.isfinite(nr_val)):
        finite_ok = False
        break
      dot += d_val
      norm_geo_sq += na_val
      norm_reg_sq += nr_val

    if finite_ok and norm_geo_sq > 0.0 and norm_reg_sq > 0.0:
      cos_sim = dot / math.sqrt(norm_geo_sq * norm_reg_sq)
      conflict = 1.0 if dot < 0.0 else 0.0
      proj_coeff = (dot / (norm_geo_sq + 1e-12 * max(1.0, norm_geo_sq))) if dot < 0.0 else 0.0
    else:
      cos_sim = 0.0
      conflict = 0.0
      proj_coeff = 0.0

    # Combine: g_final = g_geo + (g_reg - proj_coeff * g_geo) = g_reg + (1 - proj_coeff) * g_geo
    geo_coeff = 1.0 - proj_coeff
    for p, g_geo in zip(params, g_geo_list):
      if g_geo is None:
        continue
      if p.grad is None:
        p.grad = g_geo
      else:
        p.grad.add_(g_geo, alpha=geo_coeff)

    return cos_sim, conflict

  # ----------------------------------------------------------------------------
  # Forward, Training Step & Validation Step
  # ----------------------------------------------------------------------------

  def predict_geode(
      self,
      x: torch.Tensor,
      *,
      sym_views: int | None = None,
      return_policy: bool = True,
      return_views: bool = False,
      max_expanded_batch: int = 8192,
      use_amp: bool | None = True,
  ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    # High-throughput deterministic O_h inference supporting arbitrary view counts
    # (1, 2, 4, 6, 8, 12, 24, 48) and optional per-view diagnostic stacks.
    # use_amp=None inherits any outer autocast context (e.g. Lightning validation).
    want_pol = bool(return_policy and self.network.policy_head is not None)
    dev_type = x.device.type

    if use_amp is None:
      amp_ctx = contextlib.nullcontext()
    elif use_amp:
      amp_ctx = torch.amp.autocast(
          device_type="cuda", dtype=torch.float16, enabled=(dev_type == "cuda")
      )
    else:
      amp_ctx = torch.amp.autocast(
          device_type=dev_type if dev_type in ("cuda", "cpu") else "cpu",
          enabled=False,
      )

    with torch.inference_mode():
      with amp_ctx:
        x_pairs = self._features_to_gram(x)
        if use_amp is False:
          x_pairs = x_pairs.float()

        if not self.cfg.enable_symmetry_consistency:
          view_indices = (0,)
        else:
          view_indices = get_sym_view_indices(sym_views, self.num_symmetries)
        S = len(view_indices)
        sym_idx = torch.tensor(view_indices, dtype=torch.long, device=x_pairs.device)
        selected_perms = self.pair_oh_perms[sym_idx]  # (S, 1431)
        act_map = self.action_transforms[sym_idx] if want_pol else None  # (S, 18)

        # Scale state chunk inversely with S so Beam/A* at S=1 runs full-width GPU batches
        eff_chunk = max(1, int(max_expanded_batch) // max(1, S))

        all_dist = []
        all_pol = []
        all_dist_views = [] if return_views else None
        all_pol_views = [] if (return_views and want_pol) else None

        for i in range(0, x_pairs.size(0), eff_chunk):
          chunk = x_pairs[i : i + eff_chunk]
          b_cur = chunk.size(0)
          if S == 1 and view_indices[0] == 0:
            x_exp = chunk
          else:
            x_exp = chunk[:, selected_perms].reshape(-1, self.pair_dim)

          out = self.network(x_exp, return_policy=want_pol)
          if want_pol:
            d_logits, p_logits = out
            d_views = fixed_softmax(d_logits.view(b_cur, S, self.num_classes), dim=-1)
            p_sym = fixed_softmax(p_logits.view(b_cur, S, 18), dim=-1)
            if S == 1 and view_indices[0] == 0:
              p_views = p_sym
            else:
              p_views = torch.gather(
                  p_sym, 2, act_map.unsqueeze(0).expand(b_cur, -1, -1)
              )
            all_dist.append(d_views.mean(dim=1))
            all_pol.append(p_views.mean(dim=1))
            if return_views:
              all_dist_views.append(d_views)
              all_pol_views.append(p_views)
          else:
            d_views = fixed_softmax(out.view(b_cur, S, self.num_classes), dim=-1)
            all_dist.append(d_views.mean(dim=1))
            if return_views:
              all_dist_views.append(d_views)

        dist_inf = torch.cat(all_dist, dim=0)
        pol_inf = torch.cat(all_pol, dim=0) if want_pol else None
        dv_inf = torch.cat(all_dist_views, dim=0) if all_dist_views is not None else None
        pv_inf = torch.cat(all_pol_views, dim=0) if all_pol_views is not None else None

    # Clone outside inference_mode so downstream cascades/RL never hit inference-tensor guards
    return (
        dist_inf.clone(),
        None if pol_inf is None else pol_inf.clone(),
        None if dv_inf is None else dv_inf.clone(),
        None if pv_inf is None else pv_inf.clone(),
    )

  def forward(
      self,
      x: torch.Tensor,
      return_policy: bool = False,
      sym_views: int | None = None,
  ):
    dist_out, pol_out, _, _ = self.predict_geode(
        x,
        sym_views=sym_views,
        return_policy=return_policy,
        return_views=False,
        use_amp=None,
    )
    if return_policy and pol_out is not None:
      return dist_out, pol_out
    return dist_out

  def training_step(self, batch, batch_idx: int):
    opt = self.optimizers()
    sch = self.lr_schedulers()
    step_idx = int(self.global_step)
    current_epoch = step_idx / max(1, self.cfg.steps_per_epoch)

    # ---- Pillar 1 & 2: Exact Subpath Geodesics + O_h Consistency + Policy Head ----
    states, depths, descent_move = self._sample_subpaths(self.cfg.batch_size)
    x_pairs = self._states_to_gram(states)

    want_policy = self.cfg.enable_policy_head and self.network.policy_head is not None
    gamma = min(max(self.gamma_schedule.get_value(current_epoch), 0.0), 1.0 - 1e-6)
    pol_gamma = min(max(self.policy_gamma_schedule.get_value(current_epoch), 0.0), 1.0 - 1e-6)

    if self.cfg.enable_symmetry_consistency:
      K = min(self.cfg.k_symmetries, self.num_symmetries)
      x_aug, sym_idx = self._expand_symmetries(x_pairs, k_sub=K)
      out = self.network(x_aug, return_policy=want_policy)
      if want_policy:
        dist_logits_flat, pol_logits_flat = out
      else:
        dist_logits_flat, pol_logits_flat = out, None

      B = states.size(0)
      dist_logits = dist_logits_flat.view(B, K, self.num_classes)
      y_exp = depths.unsqueeze(1).expand(-1, K).reshape(-1)
      per_sample_ce = fixed_cross_entropy(dist_logits_flat, y_exp, reduction="none")
      sup_loss = per_sample_ce.mean()

      # Update auto-depth curriculum using exact per-sample CE
      if self.cfg.enable_auto_depth_curriculum:
        self.depth_curriculum.update(depths, per_sample_ce.view(B, K).mean(dim=1))

      # Gamma-blended O_h KL consistency in float32
      log_probs = fixed_log_softmax(dist_logits, dim=-1)
      with torch.no_grad():
        b_max = log_probs.amax(dim=1, keepdim=True)
        log_centroid = (
            b_max + torch.log1p(torch.expm1(log_probs - b_max).mean(dim=1, keepdim=True))
        ).squeeze(1)
        if gamma > 0.0:
          is_t = F.one_hot(depths, num_classes=self.num_classes).bool()
          log_blended = torch.where(
              is_t,
              torch.log1p((1.0 - gamma) * torch.expm1(log_centroid)),
              log_centroid + math.log1p(-gamma),
          )
        else:
          log_blended = log_centroid

      log_probs_flat = log_probs.view(-1, self.num_classes)
      log_blended_flat = log_blended.unsqueeze(1).expand(-1, K, -1).reshape(-1, self.num_classes)
      kl_blended = fixed_kl_div(dist_logits_flat, log_blended_flat, log_q=log_probs_flat)
      weighted_kl, _ = self.kl_schedule.scale_and_cap(sup_loss, kl_blended, current_epoch)

      # Equivariant Descent-Cone Policy CE + Delayed Aligned Policy KL (masked to depth >= 1)
      weighted_pol = sup_loss.new_zeros(())
      pol_loss_raw = None
      weighted_pol_kl = sup_loss.new_zeros(())
      pol_kl_raw = None
      if want_policy and pol_logits_flat is not None:
        valid_b = depths >= 1
        if valid_b.any():
          pol_logits_sym = pol_logits_flat.view(B, K, 18)
          pol_logits_v_raw = pol_logits_sym[valid_b]  # (B_v, K, 18)
          pol_targets = self.action_transforms[sym_idx][:, descent_move[valid_b]].T.contiguous().reshape(-1)
          pol_loss_raw = fixed_cross_entropy(pol_logits_v_raw.reshape(-1, 18), pol_targets)
          weighted_pol, _ = self.policy_schedule.scale_and_cap(sup_loss, pol_loss_raw, current_epoch)

          if self.cfg.enable_policy_kl and current_epoch >= self.cfg.policy_kl_delay_epochs:
            align_idx = self.action_transforms[sym_idx].unsqueeze(0).expand(pol_logits_v_raw.size(0), -1, -1)
            p_logits_v = torch.gather(pol_logits_v_raw, dim=2, index=align_idx)  # (B_v, K, 18)
            p_log_q = fixed_log_softmax(p_logits_v, dim=-1)

            with torch.no_grad():
              p_bmax = p_log_q.amax(dim=1, keepdim=True)
              p_log_centroid = (
                  p_bmax + torch.log1p(torch.expm1(p_log_q - p_bmax).mean(dim=1, keepdim=True))
              ).squeeze(1)  # (B_v, 18)
              if pol_gamma > 0.0:
                is_move = F.one_hot(descent_move[valid_b], num_classes=18).bool()
                p_log_target = torch.where(
                    is_move,
                    torch.log1p((1.0 - pol_gamma) * torch.expm1(p_log_centroid)),
                    p_log_centroid + math.log1p(-pol_gamma),
                )
              else:
                p_log_target = p_log_centroid

            pol_kl_raw = fixed_kl_div(
                p_logits_v.reshape(-1, 18),
                p_log_target.unsqueeze(1).expand(-1, K, -1).reshape(-1, 18),
                log_q=p_log_q.reshape(-1, 18),
            )
            weighted_pol_kl, _ = self.policy_kl_schedule.scale_and_cap(
                sup_loss, pol_kl_raw, current_epoch
            )

      loss_geo = sup_loss + weighted_kl + weighted_pol + weighted_pol_kl
    else:
      out = self.network(x_pairs, return_policy=want_policy)
      if want_policy:
        dist_logits, pol_logits = out
      else:
        dist_logits, pol_logits = out, None

      per_sample_ce = fixed_cross_entropy(dist_logits, depths, reduction="none")
      sup_loss = per_sample_ce.mean()
      if self.cfg.enable_auto_depth_curriculum:
        self.depth_curriculum.update(depths, per_sample_ce)

      kl_blended = None
      weighted_kl = sup_loss.new_zeros(())
      weighted_pol = sup_loss.new_zeros(())
      pol_loss_raw = None
      weighted_pol_kl = sup_loss.new_zeros(())
      pol_kl_raw = None
      if want_policy and pol_logits is not None:
        pol_mask = depths >= 1
        if pol_mask.any():
          pol_loss_raw = fixed_cross_entropy(pol_logits[pol_mask], descent_move[pol_mask])
          weighted_pol, _ = self.policy_schedule.scale_and_cap(sup_loss, pol_loss_raw, current_epoch)
      loss_geo = sup_loss + weighted_pol

    # ---- Pillar 3 & 4: Geometric OOD Regularizers (W1-Chain, Cone, Bellman+) ----
    reg_out = self._compute_geometric_regularizers(current_epoch, step_idx)
    reg_terms = []
    weighted_w1 = sup_loss.new_zeros(())
    weighted_cone = sup_loss.new_zeros(())
    weighted_bellman = sup_loss.new_zeros(())

    if reg_out["w1"] is not None:
      weighted_w1, _ = self.w1_schedule.scale_and_cap(sup_loss, reg_out["w1"], current_epoch)
      if weighted_w1.requires_grad:
        reg_terms.append(weighted_w1)

    if reg_out["cone"] is not None:
      weighted_cone, _ = self.cone_schedule.scale_and_cap(sup_loss, reg_out["cone"], current_epoch)
      if weighted_cone.requires_grad:
        reg_terms.append(weighted_cone)

    if reg_out["bellman"] is not None:
      weighted_bellman, _ = self.bellman_schedule.scale_and_cap(sup_loss, reg_out["bellman"], current_epoch)
      if weighted_bellman.requires_grad:
        reg_terms.append(weighted_bellman)

    loss_reg = sum(reg_terms) if reg_terms else None

    # ---- Pillar 5: Backward (with optional PCGrad), Step (clips in on_before_optimizer_step) ----
    cos_sim, conflict = self._backward_with_optional_pcgrad(opt, loss_geo, loss_reg, step_idx)
    self._last_pcgrad_conflict = conflict

    scale_before = self._get_grad_scaler_scale()
    opt.step()  # Unscales -> on_before_optimizer_step (measures & clips) -> scaler.step -> scaler.update
    scale_after = self._get_grad_scaler_scale()

    # Only step LR and EMA when GradScaler did not skip due to FP16 overflow
    if scale_after >= scale_before:
      sch.step()
      ema_decay = self._update_ema_network()
    else:
      n_ema = float(self.ema_updates.item())
      ema_decay = min(self.cfg.bellman_ema_decay, (1.0 + n_ema) / (10.0 + n_ema)) if self.ema_network is not None else 0.0

    # ---- Focused, Non-Redundant Telemetry (explicit batch_size for int-indexed DataLoader) ----
    bs = self.cfg.batch_size
    total_loss_val = loss_geo.detach() + (loss_reg.detach() if loss_reg is not None else 0.0)
    denom = sup_loss.detach() + 1e-8
    self.log("train/loss", total_loss_val, on_step=True, on_epoch=True, prog_bar=True, batch_size=bs)
    self.log("train/geo_ce", sup_loss.detach(), on_step=False, on_epoch=True, prog_bar=True, batch_size=bs)
    self.log("sched/lr", opt.param_groups[0]["lr"], on_step=True, prog_bar=False, batch_size=bs)

    if kl_blended is not None:
      self.log("train/kl_blended", kl_blended.detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/kl_pct", (weighted_kl.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)
      self.log("sched/gamma", gamma, on_step=False, on_epoch=True, batch_size=bs)

    if pol_loss_raw is not None:
      self.log("train/policy_ce", pol_loss_raw.detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/policy_pct", (weighted_pol.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)

    if pol_kl_raw is not None:
      self.log("train/policy_kl", pol_kl_raw.detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/policy_kl_pct", (weighted_pol_kl.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)
      self.log("sched/policy_gamma", pol_gamma, on_step=False, on_epoch=True, batch_size=bs)

    if reg_out["w1"] is not None:
      self.log("train/w1_chain", reg_out["w1"].detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/w1_pct", (weighted_w1.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)

    if reg_out["cone"] is not None:
      self.log("train/cone", reg_out["cone"].detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/cone_pct", (weighted_cone.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)

    if reg_out["bellman"] is not None:
      self.log("train/bellman_plus", reg_out["bellman"].detach(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ratio/bellman_pct", (weighted_bellman.detach() / denom) * 100.0, on_step=False, on_epoch=True, batch_size=bs)
      self.log("sched/ema_decay", ema_decay, on_step=False, on_epoch=True, batch_size=bs)

    if reg_out["ood_ev"] is not None:
      self.log("ood/mean_ev", reg_out["ood_ev"].mean(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ood/min_ev", reg_out["ood_ev"].min(), on_step=False, on_epoch=True, batch_size=bs)
      self.log("ood/chain_viol_rate", reg_out["viol_rate"], on_step=False, on_epoch=True, batch_size=bs)

    n_g = int(self.grad_ema_steps.item())
    if n_g > 0:
      bc = max(1e-12, 1.0 - (self.cfg.grad_norm_ema_beta ** n_g))
      self.log("grad/pre_clip_norm", self._last_pre_clip_norm, on_step=True, on_epoch=False, batch_size=bs)
      self.log("grad/clip_rate_ema", float(self.clip_rate_ema.item()) / bc, on_step=True, on_epoch=False, batch_size=bs)
      if self.cfg.enable_adaptive_grad_clip:
        self.log("grad/clip_threshold", self._last_clip_val, on_step=True, on_epoch=False, batch_size=bs)
      if cos_sim is not None:
        self.log("grad/geo_reg_cosine", cos_sim, on_step=False, on_epoch=True, batch_size=bs)
        n_pc = int(self.pcgrad_ema_steps.item())
        if n_pc > 0:
          bc_pc = max(1e-12, 1.0 - (self.cfg.grad_norm_ema_beta ** n_pc))
          self.log("grad/pcgrad_conflict_rate", float(self.pcgrad_conflict_ema.item()) / bc_pc, on_step=False, on_epoch=True, batch_size=bs)

    if self.cfg.enable_auto_depth_curriculum and (batch_idx == 0 or (step_idx % max(1, self.cfg.steps_per_epoch) == 0)):
      p_d = self.depth_curriculum.get_probs()
      ent = -(p_d * torch.log(p_d.clamp(min=1e-12))).sum() / math.log(self.num_classes)
      self.log("sched/depth_norm_entropy", ent, on_step=False, on_epoch=True, batch_size=bs)

  def validation_step(self, batch, batch_idx: int):
    states, depths, descent_moves = batch
    bs = states.size(0)
    want_policy = self.cfg.enable_policy_head and self.network.policy_head is not None
    out = self.forward(states, return_policy=want_policy)
    if want_policy:
      probs, pol_probs = out
    else:
      probs, pol_probs = out, None

    val_loss = F.nll_loss(torch.log(probs.clamp(min=torch.finfo(probs.dtype).tiny)), depths)
    preds = torch.argmax(probs, dim=-1)
    acc = (preds == depths).float().mean()

    expected_d = (probs * self.eval_distances).sum(dim=-1)
    abs_err = torch.abs(expected_d - depths.float())
    ev_error = abs_err.mean()

    self.log("val_loss", val_loss, on_epoch=True, prog_bar=True, batch_size=bs)
    self.log("val_acc", acc, on_epoch=True, prog_bar=True, batch_size=bs)
    self.log("val_ev_error", ev_error, on_epoch=True, prog_bar=True, batch_size=bs)

    deep_mask = depths >= 12
    if deep_mask.any():
      self.log("val/ev_error_deep", abs_err[deep_mask].mean(), on_epoch=True, prog_bar=False, batch_size=int(deep_mask.sum().item()))

    if pol_probs is not None:
      pol_mask = depths >= 1
      if pol_mask.any():
        pol_acc = (torch.argmax(pol_probs[pol_mask], dim=-1) == descent_moves[pol_mask]).float().mean()
        self.log("val/policy_acc", pol_acc, on_epoch=True, prog_bar=False, batch_size=int(pol_mask.sum().item()))

    return val_loss

  def on_validation_epoch_end(self) -> None:
    """Zero-gradient diagnostic measuring OOD symmetry variance across all O_h frames."""
    if self.ood_probe_states is None or self.trainer.sanity_checking:
      return
    S = self.num_symmetries
    want_policy = self.cfg.enable_policy_head and self.network.policy_head is not None
    act_map = self.action_transforms[:S] if want_policy else None

    x_pairs = self._states_to_gram(self.ood_probe_states)
    evs_list = []
    kls_list = []
    pol_kls_list = []
    chunk_size = 64

    with torch.no_grad():
      for i in range(0, x_pairs.size(0), chunk_size):
        chunk = x_pairs[i : i + chunk_size]
        x_all, _ = self._expand_symmetries(chunk, k_sub=None)
        out = self.network(x_all, return_policy=want_policy)
        if want_policy:
          d_logits_raw, p_logits_raw = out
        else:
          d_logits_raw, p_logits_raw = out, None

        logits = d_logits_raw.view(-1, S, self.num_classes)
        log_q = fixed_log_softmax(logits, dim=-1)
        probs = torch.exp(log_q)
        evs = (probs * self.eval_distances).sum(dim=-1)
        evs_list.append(evs)

        b_max = log_q.amax(dim=1, keepdim=True)
        log_cent = b_max + torch.log1p(torch.expm1(log_q - b_max).mean(dim=1, keepdim=True))
        p_cent = torch.exp(log_cent)
        kl = (p_cent * (log_cent - log_q)).sum(dim=-1).mean(dim=-1)
        kls_list.append(kl)

        if want_policy and p_logits_raw is not None:
          p_logits_sym = p_logits_raw.view(-1, S, 18)
          p_aligned = torch.gather(
              p_logits_sym, 2, act_map.unsqueeze(0).expand(chunk.size(0), -1, -1)
          )
          p_log_q = fixed_log_softmax(p_aligned, dim=-1)
          p_bmax = p_log_q.amax(dim=1, keepdim=True)
          p_log_cent = p_bmax + torch.log1p(torch.expm1(p_log_q - p_bmax).mean(dim=1, keepdim=True))
          p_pol_cent = torch.exp(p_log_cent)
          p_kl = (p_pol_cent * (p_log_cent - p_log_q)).sum(dim=-1).mean(dim=-1)
          pol_kls_list.append(p_kl)

    all_evs = torch.cat(evs_list, dim=0)
    all_kls = torch.cat(kls_list, dim=0)
    n_ood = all_evs.size(0)
    self.log("val/ood_sym_std", all_evs.std(dim=-1).mean(), on_epoch=True, batch_size=n_ood)
    self.log("val/ood_sym_kl", all_kls.mean(), on_epoch=True, batch_size=n_ood)
    self.log("val/ood_probe_mean_ev", all_evs.mean(), on_epoch=True, batch_size=n_ood)
    if pol_kls_list:
      self.log("val/ood_pol_sym_kl", torch.cat(pol_kls_list, dim=0).mean(), on_epoch=True, batch_size=n_ood)

  def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
    """Scrubs legacy nested schedule object and backfills new buffers for clean resumes."""
    for sched_sd in checkpoint.get("lr_schedulers", []):
      for fn_state in sched_sd.get("lr_lambdas", []):
        if isinstance(fn_state, dict):
          fn_state.pop("schedule", None)
    sd = checkpoint.get("state_dict")
    if isinstance(sd, dict) and "pcgrad_ema_steps" not in sd:
      sd["pcgrad_ema_steps"] = torch.tensor(0, dtype=torch.long)

  def configure_optimizers(self):
    optimizer = AdamW(
        self.network.parameters(),
        lr=self.cfg.peak_lr,
        weight_decay=self.cfg.weight_decay,
        eps=self.cfg.adam_eps,
    )
    scheduler = LambdaLR(
        optimizer,
        lr_lambda=_LRMultiplierCallable(self.lr_schedule, self.cfg.peak_lr),
    )
    return {
        "optimizer": optimizer,
        "lr_scheduler": {
            "scheduler": scheduler,
            "interval": "step",
            "name": "lr_scheduler",
        },
    }


# ==============================================================================
# 7. ATOMIC PROGRESS TRACKER CALLBACK (POWER-OUTAGE RESUME SUPPORT)
# ==============================================================================

class ProgressTrackerCallback(Callback):
  """Atomically records live progress.json on every validation check and exit."""

  def __init__(self, run_dir: str, run_name: str):
    super().__init__()
    self.run_dir = run_dir
    self.run_name = run_name
    self.progress_path = os.path.join(run_dir, "progress.json")
    self.best_val_ev_error: float | None = None
    self.best_val_acc: float | None = None

    if os.path.exists(self.progress_path):
      try:
        with open(self.progress_path, "r", encoding="utf-8") as f:
          prev = json.load(f)
        self.best_val_ev_error = prev.get("best_val_ev_error")
        self.best_val_acc = prev.get("best_val_acc")
      except (OSError, json.JSONDecodeError):
        pass

  def _write(self, trainer: Trainer, status: str) -> None:
    metrics = trainer.callback_metrics
    val_ev = metrics.get("val_ev_error")
    val_acc = metrics.get("val_acc")
    if val_ev is not None:
      v = float(val_ev.item())
      if self.best_val_ev_error is None or v < self.best_val_ev_error:
        self.best_val_ev_error = v
    if val_acc is not None:
      a = float(val_acc.item())
      if self.best_val_acc is None or a > self.best_val_acc:
        self.best_val_acc = a

    last_ckpt = os.path.join(self.run_dir, "last.ckpt")
    payload = {
        "run_name": self.run_name,
        "status": status,
        "epoch": int(trainer.current_epoch),
        "global_step": int(trainer.global_step),
        "max_epochs": int(trainer.max_epochs),
        "best_val_ev_error": self.best_val_ev_error,
        "best_val_acc": self.best_val_acc,
        "last_ckpt": last_ckpt if os.path.exists(last_ckpt) else None,
        "updated_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    atomic_write_json(self.progress_path, payload)

  def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
    if not trainer.sanity_checking:
      self._write(trainer, "running")

  def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
    status = "completed" if trainer.current_epoch >= trainer.max_epochs else "interrupted"
    self._write(trainer, status)

  def on_exception(self, trainer: Trainer, pl_module: LightningModule, exception: BaseException) -> None:
    if trainer.global_step > 0:
      try:
        trainer.save_checkpoint(os.path.join(self.run_dir, "last.ckpt"))
      except Exception:
        pass
    self._write(trainer, "interrupted")


# ==============================================================================
# 8. INFERENCE LOADER
# ==============================================================================

def load_geode_model(ckpt_path: str, device: str = "cpu") -> GeodePredictor:
  """Loads a full Lightning .ckpt OR a shrunk geode_shrunk_v1 .pt model ready for inference."""
  shrunk_payload: dict[str, Any] | None = None
  try:
    candidate = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(candidate, dict) and candidate.get("format") == "geode_shrunk_v1":
      shrunk_payload = candidate
    else:
      del candidate
  except Exception:
    shrunk_payload = None

  if shrunk_payload is not None:
    cfg = GeodeConfig.from_dict(shrunk_payload["cfg"])
    # Skip allocating the unused training-only EMA network during inference
    cfg.enable_bellman_plus = False
    model = GeodePredictor(cfg=cfg)
    raw_sd = shrunk_payload["state_dict"]
    sd_fp32 = {
        k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
        for k, v in raw_sd.items()
    }
    model.network.load_state_dict(sd_fp32, strict=True)
    model.to(device)
    model.eval()
    return model

  model = GeodePredictor.load_from_checkpoint(ckpt_path, map_location=device, strict=False)
  model.to(device)
  model.eval()
  return model


# ==============================================================================
# 9. CLI LAUNCHER WITH TRAINING PLAN GENERATION & AUTO-RESUME
# ==============================================================================

def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Train or resume GEODE Rubik's Cube distance predictor.")
  p.add_argument(
      "--resume",
      type=str,
      default=None,
      help="Path to an existing run dir to resume, or 'auto' to resume the latest incomplete run.",
  )
  p.add_argument(
      "--preset",
      type=str,
      default="full_geode",
      choices=["reservoir_baseline", "chains", "full_geode"],
      help="Pillar preset for new runs (ignored when resuming an existing plan).",
  )
  p.add_argument("--name", type=str, default=None, help="Optional custom run name.")
  p.add_argument("--arch", type=str, default=None, choices=sorted(BACKBONE_REGISTRY))
  p.add_argument("--input-type", type=str, default=None, choices=["onehot", "orthogonal"])
  p.add_argument("--epochs", type=int, default=None)
  p.add_argument("--steps-per-epoch", type=int, default=None)
  p.add_argument("--batch-size", type=int, default=None)
  p.add_argument("--peak-lr", type=float, default=None)
  p.add_argument("--precision", type=str, default=None, choices=["16-mixed", "bf16-mixed", "32-true"])
  p.add_argument("--pcgrad-every", type=int, default=None)
  p.add_argument("--split-seed", type=int, default=None)
  p.add_argument("--checkpoints-root", type=str, default="checkpoints")
  return p.parse_args()


def main() -> None:
  args = parse_args()

  # Resolve new plan vs. resume plan
  ckpt_path: str | None = None
  if args.resume is not None:
    if args.resume.lower() == "auto":
      run_dir = find_latest_resumable_run(args.checkpoints_root)
      if run_dir is None:
        print(f"No incomplete resumable GEODE runs found in '{args.checkpoints_root}'. Starting a fresh run.")
      else:
        print(f"Auto-resuming latest incomplete run: {run_dir}")
    else:
      run_dir = args.resume

    if run_dir is not None and os.path.isfile(run_dir):
      # Convenience: allow passing a .ckpt file inside a run directory
      parent_dir = os.path.dirname(run_dir)
      if os.path.exists(os.path.join(parent_dir, "training_plan.json")):
        ckpt_path = run_dir
        run_dir = parent_dir

    if run_dir is not None and os.path.exists(os.path.join(run_dir, "training_plan.json")):
      cfg = load_training_plan(run_dir)
      if ckpt_path is None:
        candidate_ckpt = os.path.join(run_dir, "last.ckpt")
        if os.path.exists(candidate_ckpt):
          ckpt_path = candidate_ckpt
        else:
          print(f"Warning: {candidate_ckpt} not found; starting from epoch 0 using saved plan.")
    elif args.resume.lower() != "auto":
      raise FileNotFoundError(
          f"Cannot resume: no training_plan.json found at '{args.resume}'. "
          "Pass a GEODE run directory (or a .ckpt inside it), or use '--resume auto'."
      )
    else:
      run_dir = None
  else:
    run_dir = None

  if run_dir is None:
    cfg = apply_preset(GeodeConfig(checkpoints_root=args.checkpoints_root), args.preset)
    if args.arch is not None:
      cfg.arch = args.arch
    if args.input_type is not None:
      cfg.input_type = args.input_type
    if args.epochs is not None:
      cfg.total_epochs = args.epochs
    if args.steps_per_epoch is not None:
      cfg.steps_per_epoch = args.steps_per_epoch
    if args.batch_size is not None:
      cfg.batch_size = args.batch_size
    if args.peak_lr is not None:
      cfg.peak_lr = args.peak_lr
    if args.precision is not None:
      cfg.precision = args.precision
    if args.pcgrad_every is not None:
      cfg.pcgrad_every_n_steps = args.pcgrad_every
    if args.split_seed is not None:
      cfg.split_seed = args.split_seed

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg.run_name = args.name or f"GEODE_{args.preset}_{cfg.input_type}_{ts}"
    run_dir = os.path.join(cfg.checkpoints_root, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    save_training_plan(run_dir, cfg)
    print(f"Created new GEODE training plan: {os.path.join(run_dir, 'training_plan.json')}")

  # Graceful SIGTERM handler (e.g. UPS / systemd shutdown) triggers on_exception save
  def _sigterm_handler(signum, frame):
    raise KeyboardInterrupt("SIGTERM received; saving last.ckpt before exit.")

  signal.signal(signal.SIGTERM, _sigterm_handler)

  datamodule = GeodeDataModule(cfg)
  datamodule.prepare_data()
  datamodule.setup()

  model = GeodePredictor(
      cfg=cfg,
      train_paths_np=datamodule.train_paths_np,
      ood_probe_states=datamodule.ood_probe_states,
  )

  tb_logger = TensorBoardLogger(
      save_dir=cfg.logs_root,
      name="geode_runs",
      version=cfg.run_name,
  )

  ckpt_best_ev = ModelCheckpoint(
      dirpath=run_dir,
      filename="best_ev-{epoch:03d}-{val_ev_error:.4f}",
      monitor="val_ev_error",
      mode="min",
      save_top_k=1,
      save_last=True,
  )
  ckpt_best_acc = ModelCheckpoint(
      dirpath=run_dir,
      filename="best_acc-{epoch:03d}-{val_acc:.4f}",
      monitor="val_acc",
      mode="max",
      save_top_k=1,
      save_last=False,
  )
  progress_cb = ProgressTrackerCallback(run_dir=run_dir, run_name=cfg.run_name)

  trainer = Trainer(
      max_epochs=cfg.total_epochs,
      benchmark=True,
      accelerator="gpu" if torch.cuda.is_available() else "cpu",
      devices=1,
      logger=tb_logger,
      callbacks=[ckpt_best_ev, ckpt_best_acc, progress_cb],
      precision=cfg.precision,
      val_check_interval=cfg.val_check_interval,
      log_every_n_steps=50,
  )

  try:
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)
  except KeyboardInterrupt:
    print(f"\nInterrupted cleanly. Resume anytime with:\n  python geode.py --resume {run_dir}")
  finally:
    if torch.cuda.is_available():
      empty_cache()


if __name__ == "__main__":
  main()