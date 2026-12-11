# 2026 - copyright - all rights reserved - clayton thomas baber

import torch
import torch.nn.functional as F
from torch.nn import Linear, Sequential, ReLU, CrossEntropyLoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda import empty_cache
from pytorch_lightning import Trainer, LightningModule
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from dataset import RubikDataModule, DatasetBuilder, ArchiveProcessor
from cube import Cube
import numpy as np
import datetime
import os
import math
import json

def fixed_log_softmax(z, dim=-1):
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

def fixed_softmax(z, dim=-1):
  return torch.exp(fixed_log_softmax(z, dim=dim))

def fixed_cross_entropy(z, t, weight=None):
  z_t = torch.gather(z, -1, t.unsqueeze(-1))
  is_t = F.one_hot(t, num_classes=z.size(-1)).bool()
  zero = z.new_zeros(())
  shifted = torch.where(is_t, zero, z - z_t)
  b = torch.amax(shifted, dim=-1, keepdim=True)
  s = torch.sum(torch.where(is_t, zero, torch.exp(shifted - b)), dim=-1)
  b_sq = b.squeeze(-1)
  loss = b_sq + torch.log1p(s + torch.expm1(-b_sq))
  if weight is not None:
    w = weight[t].to(loss.dtype)
    return torch.sum(loss * w) / torch.sum(w)
  return loss.mean()

def fixed_kl_div(z_s, log_p, log_q=None):
  if log_q is None:
    log_q = fixed_log_softmax(z_s, dim=-1)
  q = torch.exp(log_q)
  p = torch.exp(log_p)
  p = p / p.sum(dim=-1, keepdim=True)
  delta = log_q - log_p
  d = delta - torch.sum(p * delta, dim=-1, keepdim=True)
  b = torch.amax(d, dim=-1, keepdim=True)
  b_shift = torch.where(b > 10.0, b, torch.zeros_like(b))
  kl = b_shift + torch.log1p(
      torch.sum(p * torch.expm1(d - b_shift), dim=-1, keepdim=True).clamp(min=0.0)
  )
  s = d - kl
  u = torch.where(torch.abs(s) < 1.0, p * torch.expm1(s.clamp(-1.0, 1.0)), q - p)
  g = u - q * torch.sum(u, dim=-1, keepdim=True)
  loss = kl.squeeze(-1).detach() + torch.sum(g.detach() * (z_s - z_s.detach()), dim=-1)
  return loss.mean()

class RubikDistancePredictor(LightningModule):

  def __init__(
      self,
      input_dim=324,
      feat_dim=6,
      hidden_dim=256,
      train_ds_size=23364033,
      batch_size=64,
      start_lr=3e-5,
      peak_lr=1.2e-3,
      end_lr=1e-6,
      warmup_epochs=10,
      warmup_power=0.5, # < 1.0 accelerates early warmup ramp
      decay_power=0.35, # < 1.0 holds high LR longer for a broader shoulder
      consistency_delay_epochs=20,
      total_epochs=180,
      ramp_end_epoch=120,
      target_ratio_pct=0.05,
      ema_epoch_fraction=0.3,
      k_rotations=8,
      gamma_start=0.35,
      gamma_end=0.10,
      gamma_delay_epochs=20,
      gamma_ramp_end_epoch=120,
      augment=False,
      num_classes=21,
      class_weights=None,
      grad_clip=0.5,
      # Metric Smoothness Parameters (Optional Regularizer)
      enable_smoothing=False,
      smoothing_endpoints_path=None,
      smooth_delay_epochs=15,
      smooth_ramp_end_epoch=60,
      smooth_target_ratio_pct=0.05,
      smooth_depth_sigma=5.0,
      smooth_max_depth=20,
  ):
    super().__init__()
    self.save_hyperparameters()

    self.clipping_history = []
    self.window_size = 100
    
    self.total_epochs = total_epochs
    self.steps_per_epoch = int(np.ceil(train_ds_size / batch_size))
    self.total_steps = self.total_epochs * self.steps_per_epoch

    # Upper-triangular pairwise dimensions for 54x54 Gram matrix (excluding diagonal)
    self.num_stickers = self.hparams.input_dim // self.hparams.feat_dim
    self.pair_dim = (self.num_stickers * (self.num_stickers - 1)) // 2  # 1431 for 54 stickers

    # Initialize Logarithmic Cosine scheduling engine for Learning Rate
    self.lr_schedule = LogarithmicSingleCycleCosineSchedule(
        start_lr=self.hparams.start_lr,
        peak_lr=self.hparams.peak_lr,
        end_lr=self.hparams.end_lr,
        warmup_epochs=self.hparams.warmup_epochs,
        total_epochs=self.total_epochs,
        steps_per_epoch=self.steps_per_epoch,
        warmup_power=self.hparams.warmup_power,
        decay_power=self.hparams.decay_power,
    )

    # Initialize dynamic consistency scheduler
    self.consistency_schedule = AdaptiveSigmoidalConsistencySchedule(
        consistency_delay_epochs=self.hparams.consistency_delay_epochs,
        ramp_end_epoch=self.hparams.ramp_end_epoch,
        target_ratio_pct=self.hparams.target_ratio_pct,
        ema_epoch_fraction=self.hparams.ema_epoch_fraction,
        steps_per_epoch=self.steps_per_epoch,
    )

    # Initialize scheduled gamma blending for consistency target
    self.gamma_schedule = LinearScheduledValue(
        start_val=self.hparams.gamma_start,
        end_val=self.hparams.gamma_end,
        delay_epochs=self.hparams.gamma_delay_epochs,
        ramp_end_epoch=self.hparams.gamma_ramp_end_epoch,
    )

    # Initialize dynamic smoothness scheduler
    self.smoothing_schedule = AdaptiveSigmoidalConsistencySchedule(
        consistency_delay_epochs=self.hparams.smooth_delay_epochs,
        ramp_end_epoch=self.hparams.smooth_ramp_end_epoch,
        target_ratio_pct=self.hparams.smooth_target_ratio_pct,
        ema_epoch_fraction=self.hparams.ema_epoch_fraction,
        steps_per_epoch=self.steps_per_epoch,
    )

    self.network = Sequential(
      Linear(self.pair_dim, self.hparams.hidden_dim), ReLU(),
      Linear(self.hparams.hidden_dim, self.hparams.hidden_dim // 2), ReLU(),
      Linear(self.hparams.hidden_dim // 2, self.hparams.num_classes) 
    )
    
    self.register_buffer('loss_weights', self.hparams.class_weights)
    self.loss_fn = CrossEntropyLoss(weight=self.loss_weights)

    # Precompute strict upper-triangle indices (1431 unique pairs)
    triu_row, triu_col = torch.triu_indices(self.num_stickers, self.num_stickers, offset=1)
    self.register_buffer('triu_row', triu_row)
    self.register_buffer('triu_col', triu_col)

    # Action permutations (18, 54) for in-VRAM random walks
    action_perms = torch.tensor(Cube.actions, dtype=torch.long)
    self.register_buffer('action_perms', action_perms)

    # Prepare 24 permutations and precompute induced permutations on the 1431 upper-triangle pairs
    rotation_perms = torch.tensor(Cube.rotations, dtype=torch.long)
    self.register_buffer('rotation_perms', rotation_perms)

    pair_idx_matrix = torch.zeros((self.num_stickers, self.num_stickers), dtype=torch.long)
    pair_arange = torch.arange(self.pair_dim, dtype=torch.long)
    pair_idx_matrix[triu_row, triu_col] = pair_arange
    pair_idx_matrix[triu_col, triu_row] = pair_arange
    pair_rotation_perms = pair_idx_matrix[rotation_perms[:, triu_row], rotation_perms[:, triu_col]]
    self.register_buffer('pair_rotation_perms', pair_rotation_perms)

    # Feature representation lookup table on GPU (onehot or orthogonal)
    if self.hparams.feat_dim == 3:
      self.register_buffer('color_lookup', torch.tensor(Cube.orthogonal_map, dtype=torch.float32))
    else:
      self.register_buffer('color_lookup', torch.eye(6, dtype=torch.float32))

    # Smoothing Endpoint Pool in VRAM (persistent=False prevents checkpoint bloat)
    if self.hparams.enable_smoothing and self.hparams.smoothing_endpoints_path and os.path.exists(self.hparams.smoothing_endpoints_path):
      raw_pool = np.fromfile(self.hparams.smoothing_endpoints_path, dtype=np.uint8).reshape(-1, 54)
      self.register_buffer('endpoint_pool', torch.from_numpy(raw_pool), persistent=False)
      print(f"Loaded {len(raw_pool):,} smoothing endpoints directly into model buffer.")
    else:
      self.register_buffer('endpoint_pool', None, persistent=False)

    # Pre-register class distance indices for EV calculations
    self.register_buffer('eval_distances', torch.arange(self.hparams.num_classes, dtype=torch.float32))

  def _compute_upper_gram(self, x):
    """Computes q @ q.T and extracts the strict upper triangle (B, 1431)."""
    if x.dim() == 1:
      x = x.unsqueeze(0)
    batch_size = x.size(0)
    q = x.view(batch_size, self.num_stickers, self.hparams.feat_dim)
    m = torch.bmm(q, q.transpose(1, 2))
    return m[:, self.triu_row, self.triu_col]

  def _apply_rotations(self, x, k_sub=None):
    """Computes upper-triangular Gram features once per state, then permutes pairs across rotations."""
    x_pairs = self._compute_upper_gram(x)
    
    if k_sub is not None and k_sub < 24:
      rand_indices = torch.randperm(24, device=x.device)[:k_sub]
      selected_pair_perms = self.pair_rotation_perms[rand_indices]
      num_rotations = k_sub
    else:
      selected_pair_perms = self.pair_rotation_perms
      num_rotations = 24

    x_aug = x_pairs[:, selected_pair_perms].reshape(-1, self.pair_dim)
    return x_aug, num_rotations

  def _get_current_consistency_weight(self):
    current_epoch = self.global_step / self.steps_per_epoch
    return self.consistency_schedule.get_weight(current_epoch)

  def _get_current_gamma(self):
    current_epoch = self.global_step / self.steps_per_epoch
    return self.gamma_schedule.get_value(current_epoch)

  def _get_current_smoothing_weight(self):
    current_epoch = self.global_step / self.steps_per_epoch
    return self.smoothing_schedule.get_weight(current_epoch)

  def _states_to_features(self, states):
    """Converts (B, 54) uint8 state sticker indices to (B, input_dim) float feature tensors."""
    colors = (states // 9).long()
    features = self.color_lookup[colors]
    return features.view(states.size(0), -1)

  @torch.no_grad()
  def _sample_perturbed_pairs(self, batch_size, device):
    """Samples base endpoints, rolls out random twists, generates 1-turn neighbors, and applies coupled rotation."""
    num_pool = self.endpoint_pool.size(0)
    rand_pool_indices = torch.randint(0, num_pool, (batch_size,), device=device)
    states = self.endpoint_pool[rand_pool_indices].clone().long()

    # Half-normal twist depths biased toward k=2 boundary
    depths = torch.clamp(
        (torch.randn(batch_size, device=device).abs() * self.hparams.smooth_depth_sigma).long(),
        0,
        self.hparams.smooth_max_depth
    )
    max_depth = int(depths.max().item())

    for step in range(max_depth):
      active_mask = (depths > step).unsqueeze(-1)
      rand_actions = torch.randint(0, 18, (batch_size,), device=device)
      step_perms = self.action_perms[rand_actions]
      next_states = torch.gather(states, 1, step_perms)
      states = torch.where(active_mask, next_states, states)

    # 1-turn adjacent neighbor
    adj_actions = torch.randint(0, 18, (batch_size,), device=device)
    adj_perms = self.action_perms[adj_actions]
    adj_states = torch.gather(states, 1, adj_perms)

    # Coupled Whole-Cube Rotation (sample 1 rotation per item, applied identically to both)
    rand_rot = torch.randint(0, 24, (batch_size,), device=device)
    rot_perms = self.rotation_perms[rand_rot]

    states_rot = torch.gather(states, 1, rot_perms)
    adj_states_rot = torch.gather(adj_states, 1, rot_perms)

    return states_rot.to(torch.uint8), adj_states_rot.to(torch.uint8)

  def _compute_metric_smoothness_loss(self, batch_size):
    """Evaluates one-sided Lipschitz drop across random Cayley graph edges."""
    states_rot, adj_states_rot = self._sample_perturbed_pairs(batch_size, self.device)

    x_base = self._states_to_features(states_rot)
    x_adj = self._states_to_features(adj_states_rot)

    # Stack to evaluate both in a single contiguous forward pass
    x_combined = torch.cat([x_base, x_adj], dim=0)
    gram_combined = self._compute_upper_gram(x_combined)
    logits_combined = self.network(gram_combined)
    probs_combined = fixed_softmax(logits_combined, dim=-1)

    probs_base, probs_adj = probs_combined.chunk(2, dim=0)

    h_base = (probs_base * self.eval_distances).sum(dim=-1)
    h_adj = (probs_adj * self.eval_distances).sum(dim=-1)

    # Metric condition: stepping 1 move can drop distance by at most 1.0
    drop = h_base - h_adj
    loss_smooth = torch.relu(drop - 1.0).pow(2).mean()
    return loss_smooth

  def forward(self, x, return_aug=False, k_sub=None):
    c_weight = self._get_current_consistency_weight()

    if x.dim() == 1:
      x = x.unsqueeze(0)

    if self.training or return_aug:
      x_all, num_rotations = self._apply_rotations(x, k_sub=k_sub)
      logits_all = self.network(x_all)
      if return_aug:
        return logits_all.view(-1, num_rotations, self.hparams.num_classes)
      return logits_all

    with torch.no_grad():
      if not self.hparams.augment or c_weight == 0.0:
        x_pairs = self._compute_upper_gram(x)
        logits = self.network(x_pairs)
        return fixed_softmax(logits, dim=-1)

      all_avg_probs = []
      chunk_size = 128
      for i in range(0, x.size(0), chunk_size):
        x_chunk = x[i : i + chunk_size]
        x_all, _ = self._apply_rotations(x_chunk, k_sub=None)
        logits_all = self.network(x_all)
        logits_reshaped = logits_all.view(-1, 24, self.hparams.num_classes)
        avg_probs = fixed_softmax(logits_reshaped, dim=-1).mean(dim=1)
        all_avg_probs.append(avg_probs)
      
      return torch.cat(all_avg_probs, dim=0)

  def training_step(self, batch, batch_idx):
    x, y = batch
    c_weight = self._get_current_consistency_weight()
    gamma = self._get_current_gamma()
    current_epoch = self.global_step / self.steps_per_epoch

    if y.dim() > 1:
      y_labels = y.argmax(dim=-1).long()
    else:
      y_labels = y.long()

    # -------------------------------------------------------------------------
    # 1. Supervised Pass (+ Optional Rotational Consistency)
    # -------------------------------------------------------------------------
    if self.hparams.augment:
      k_sub = self.hparams.k_rotations
      logits_aug = self.forward(x, return_aug=True, k_sub=k_sub)
      log_probs = fixed_log_softmax(logits_aug, dim=-1)

      y_expanded = y_labels.unsqueeze(1).expand(-1, k_sub).reshape(-1).long()
      sup_loss = fixed_cross_entropy(
          logits_aug.view(-1, self.hparams.num_classes),
          y_expanded,
          weight=self.loss_weights,
      )

      with torch.no_grad():
        b_max = log_probs.amax(dim=1, keepdim=True)
        log_centroid = (
            b_max + torch.log1p(torch.expm1(log_probs - b_max).mean(dim=1, keepdim=True))
        ).squeeze(1)
        is_t = F.one_hot(y_labels, num_classes=self.hparams.num_classes).bool()
        log_blended = torch.where(
            is_t,
            torch.log1p((1.0 - gamma) * torch.expm1(log_centroid)),
            log_centroid + math.log1p(-gamma),
        )

      logits_flat = logits_aug.view(-1, self.hparams.num_classes)
      log_probs_flat = log_probs.view(-1, self.hparams.num_classes)
      log_centroid_flat = log_centroid.unsqueeze(1).expand(-1, k_sub, -1).reshape(-1, self.hparams.num_classes)
      log_blended_flat = log_blended.unsqueeze(1).expand(-1, k_sub, -1).reshape(-1, self.hparams.num_classes)

      raw_consistency_loss = fixed_kl_div(logits_flat, log_centroid_flat, log_q=log_probs_flat)
      blended_consistency_loss = fixed_kl_div(logits_flat, log_blended_flat, log_q=log_probs_flat)

      self.consistency_schedule.record_losses(
          sup_loss=sup_loss.item(), raw_kl_loss=blended_consistency_loss.item()
      )

      unclipped_weighted_consistency = c_weight * blended_consistency_loss
      max_allowed_consistency = (sup_loss + 1e-8) * self.hparams.target_ratio_pct
      weighted_consistency = torch.minimum(unclipped_weighted_consistency, max_allowed_consistency)
      loss = sup_loss + weighted_consistency

      consistency_ratio = (weighted_consistency / (sup_loss + 1e-8)) * 100.0

      self.log('loss/sup_loss', sup_loss, on_step=True, on_epoch=True, prog_bar=False)
      self.log('loss/consistency_loss_raw', raw_consistency_loss, on_step=True, on_epoch=True, prog_bar=False)
      self.log('loss/consistency_loss_blended', blended_consistency_loss, on_step=True, on_epoch=True, prog_bar=False)
      self.log('loss/weighted_consistency', weighted_consistency, on_step=True, on_epoch=True, prog_bar=False)
      self.log('loss/consistency_ratio_pct', consistency_ratio, on_step=True, on_epoch=True, prog_bar=False)
      self.log('params/gamma', gamma, on_step=True, prog_bar=False)
    else:
      x_pairs = self._compute_upper_gram(x)
      logits = self.network(x_pairs)
      sup_loss = fixed_cross_entropy(logits, y_labels, weight=self.loss_weights)
      loss = sup_loss
      self.log('loss/sup_loss', sup_loss, on_step=True, on_epoch=True, prog_bar=False)

    # -------------------------------------------------------------------------
    # 2. Metric Smoothness Regularization (Lipschitz Graph Loss)
    # -------------------------------------------------------------------------
    if self.hparams.enable_smoothing and self.endpoint_pool is not None:
      # Bypass forward passes during delay epochs to conserve compute
      if current_epoch >= self.hparams.smooth_delay_epochs:
        loss_smooth = self._compute_metric_smoothness_loss(batch_size=x.size(0))

        self.smoothing_schedule.record_losses(
            sup_loss=sup_loss.item(), raw_kl_loss=loss_smooth.item()
        )

        s_weight = self._get_current_smoothing_weight()
        unclipped_weighted_smooth = s_weight * loss_smooth
        max_allowed_smooth = (sup_loss + 1e-8) * self.hparams.smooth_target_ratio_pct
        weighted_smooth = torch.minimum(unclipped_weighted_smooth, max_allowed_smooth)

        loss = loss + weighted_smooth

        smooth_ratio = (weighted_smooth / (sup_loss + 1e-8)) * 100.0
        self.log('loss/smooth_loss_raw', loss_smooth, on_step=True, on_epoch=True, prog_bar=False)
        self.log('loss/weighted_smooth', weighted_smooth, on_step=True, on_epoch=True, prog_bar=False)
        self.log('loss/smooth_ratio_pct', smooth_ratio, on_step=True, on_epoch=True, prog_bar=False)
        self.log('s_weight', s_weight, on_step=True, prog_bar=False)

    self.log('train_loss', loss, on_step=True, on_epoch=True, prog_bar=True)
    self.log('c_weight', c_weight, on_step=True, prog_bar=False)
    return loss

  def validation_step(self, batch, batch_idx):
    x, y = batch

    if y.dim() > 1:
      y_long = y.argmax(dim=-1).long()
      y_scalar = y.argmax(dim=-1).float()
    else:
      y_long = torch.clamp(y.long(), 0, self.hparams.num_classes - 1)
      y_scalar = y.float()
    
    probs = self.forward(x)
    val_loss = F.nll_loss(torch.log(probs.clamp(min=torch.finfo(probs.dtype).tiny)), y_long)
    preds = torch.argmax(probs, dim=-1)
    acc = (preds == y_long).float().mean()
    
    expected_distances = (probs * self.eval_distances).sum(dim=-1)
    ev_error = torch.abs(expected_distances - y_scalar).mean()
    
    self.log('val_loss', val_loss, on_epoch=True, prog_bar=True)
    self.log('val_acc', acc, on_epoch=True, prog_bar=False)
    self.log('val_ev_error', ev_error, on_epoch=True, prog_bar=False)

    return val_loss

  def configure_optimizers(self):
    optimizer = AdamW(self.parameters(), lr=self.hparams.peak_lr, weight_decay=1e-4)
    return {
      'optimizer': optimizer,
      'lr_scheduler': {
        'scheduler': LambdaLR(optimizer, lambda step: self.lr_schedule.get_value(step) / self.hparams.peak_lr),
        'interval': 'step',
        'name': 'lr_scheduler'
      }
    }

  def on_before_optimizer_step(self, optimizer):
    grads = [p.grad.detach() for p in self.parameters() if p.grad is not None]
    if grads:
      total_norm = torch.linalg.vector_norm(
          torch.stack([torch.linalg.vector_norm(g, 2.0) for g in grads]), 2.0
      ).item()
    else:
      total_norm = 0.0

    was_clipped = 1.0 if total_norm > self.hparams.grad_clip else 0.0
    self.clipping_history.append(was_clipped)
    if len(self.clipping_history) > self.window_size:
      self.clipping_history.pop(0)
    
    clipping_freq = sum(self.clipping_history) / len(self.clipping_history)
    self.log('grad/clipping_frequency', clipping_freq, on_step=True, prog_bar=False)
    self.log('grad/total_norm', total_norm, on_step=True)


def load_eval_model(path: str, device: str = "cpu") -> torch.nn.Module:
  if path.endswith(".ckpt"):
    model = RubikDistancePredictor.load_from_checkpoint(
        path, map_location=device, strict=False
    )
  else:
    payload = torch.load(path, map_location=device)
    if isinstance(payload, torch.nn.Module):
      model = payload
    elif isinstance(payload, dict) and "state_dict" in payload:
      hidden_dim = payload.get("hidden_dim", 4096)
      num_classes = payload.get("num_classes", 21)
      model = RubikDistancePredictor(hidden_dim=hidden_dim, num_classes=num_classes)
      model.network.load_state_dict(payload["state_dict"])
    elif isinstance(payload, dict):
      model = RubikDistancePredictor(hidden_dim=4096, num_classes=21)
      model.network.load_state_dict(payload)
    else:
      raise ValueError(f"Unrecognized model payload format in {path}")

  model.to(device)
  model.eval()
  return model


class RubikEnsemble:
  def __init__(self, models_or_paths, device: str = "cpu"):
    self.device = device
    self.models = []
    
    for item in models_or_paths:
      if isinstance(item, str):
        self.models.append(load_eval_model(item, device=device))
      else:
        item.to(device)
        item.eval()
        self.models.append(item)

    if hasattr(self.models[0], "hparams") and hasattr(self.models[0].hparams, "num_classes"):
      num_classes = self.models[0].hparams.num_classes
    elif hasattr(self.models[0], "eval_distances"):
      num_classes = len(self.models[0].eval_distances)
    else:
      num_classes = self.models[0].network[-1].out_features

    self.distances = torch.arange(num_classes, device=device).float()
    print(f"Ensemble loaded with {len(self.models)} model(s) on {device}.")

  def __call__(self, x: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
      if x.device != torch.device(self.device):
        x = x.to(self.device)
      preds = torch.stack([m(x) for m in self.models])
      avg_probs = torch.mean(preds, dim=0)
      expected_value = (avg_probs * self.distances).sum(dim=-1)
      return expected_value


class LogarithmicSingleCycleCosineSchedule:
  def __init__(
      self,
      start_lr: float,
      peak_lr: float,
      end_lr: float,
      warmup_epochs: int,
      total_epochs: int,
      steps_per_epoch: int,
      warmup_power: float = 0.5,
      decay_power: float = 0.35,
  ):
    self.log_start_lr = math.log10(start_lr)
    self.log_peak_lr = math.log10(peak_lr)
    self.log_end_lr = math.log10(end_lr)
    self.warmup_steps = int(warmup_epochs * steps_per_epoch)
    self.total_steps = int(total_epochs * steps_per_epoch)
    self.decay_steps = max(1, self.total_steps - self.warmup_steps)
    self.warmup_power = warmup_power
    self.decay_power = decay_power

  def get_value(self, current_step: int) -> float:
    if current_step < self.warmup_steps:
      progress = current_step / max(1, self.warmup_steps)
      progress = progress ** self.warmup_power
      log_lr = self.log_start_lr + (self.log_peak_lr - self.log_start_lr) * math.sin(0.5 * math.pi * progress)
    else:
      progress = (current_step - self.warmup_steps) / self.decay_steps
      progress = min(max(progress, 0.0), 1.0)
      cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
      shaped_decay = cosine_decay ** self.decay_power
      log_lr = self.log_end_lr + (self.log_peak_lr - self.log_end_lr) * shaped_decay
    
    return 10.0 ** log_lr


class AdaptiveSigmoidalConsistencySchedule:
  def __init__(
      self,
      consistency_delay_epochs=30,
      ramp_end_epoch=120,
      target_ratio_pct=0.05,
      ema_epoch_fraction=0.3,
      steps_per_epoch=36506,
  ):
    self.delay_epochs = consistency_delay_epochs
    self.ramp_end_epoch = ramp_end_epoch
    self.target_ratio_pct = target_ratio_pct

    steps_in_fraction = max(1.0, ema_epoch_fraction * steps_per_epoch)
    self.alpha = 1.0 - math.exp(-1.0 / steps_in_fraction)

    self.ema_sup = None
    self.ema_kl = None

  def record_losses(self, sup_loss: float, raw_kl_loss: float):
    if not (math.isfinite(sup_loss) and math.isfinite(raw_kl_loss)):
      return
    sup_val = max(float(sup_loss), 1e-8)
    kl_val = max(float(raw_kl_loss), 1e-8)
    if self.ema_sup is None:
      self.ema_sup = sup_val
      self.ema_kl = kl_val
    else:
      self.ema_sup = self.alpha * sup_val + (1.0 - self.alpha) * self.ema_sup
      self.ema_kl = self.alpha * kl_val + (1.0 - self.alpha) * self.ema_kl

  def get_weight(self, current_epoch: float) -> float:
    if self.ema_sup is None or self.ema_kl is None or self.ema_kl <= 1e-8:
      return 0.0

    if current_epoch < self.delay_epochs:
      return 0.0

    if current_epoch < self.ramp_end_epoch:
      tau = (current_epoch - self.delay_epochs) / max(1e-5, (self.ramp_end_epoch - self.delay_epochs))
      tau = min(max(tau, 0.0), 1.0)
      smooth_factor = 3.0 * (tau ** 2) - 2.0 * (tau ** 3)
      desired_pct = self.target_ratio_pct * smooth_factor
    else:
      desired_pct = self.target_ratio_pct

    base_factor = desired_pct / (1.0 - desired_pct)
    raw_weight = base_factor * (self.ema_sup / self.ema_kl)
    return raw_weight


class LinearScheduledValue:
  def __init__(self, start_val: float, end_val: float, delay_epochs: float, ramp_end_epoch: float):
    self.start_val = start_val
    self.end_val = end_val
    self.delay_epochs = delay_epochs
    self.ramp_end_epoch = ramp_end_epoch

  def get_value(self, current_epoch: float) -> float:
    if current_epoch < self.delay_epochs:
      return self.start_val
    if current_epoch >= self.ramp_end_epoch:
      return self.end_val
    progress = (current_epoch - self.delay_epochs) / max(1e-5, (self.ramp_end_epoch - self.delay_epochs))
    return self.start_val + progress * (self.end_val - self.start_val)


if __name__ == "__main__":  
  import signal
  def manual_skip_handler(signum, frame):
    raise ValueError("Manual skip signal received.")

  signal.signal(signal.SIGUSR1, manual_skip_handler)

  ARCHIVE_PATH = "assets/htm4.zip"
  MASTER_DIR = "data/master_archive_data"
  
  if not os.path.exists(os.path.join(MASTER_DIR, "master_meta.json")):
    ArchiveProcessor.process_archive(ARCHIVE_PATH, output_dir=MASTER_DIR, chunk_size=50000)

  for run in range(6):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"TEST_{timestamp}_run_{run}"
    run_dir = os.path.join("checkpoints", run_name)
    os.makedirs(run_dir, exist_ok=True)

    builder = DatasetBuilder(MASTER_DIR)
    builder.build_dataset(
        output_dir=run_dir,
        order_filter=None,
        num_select=640,
        max_shared_prefix=3,
        shift_offsets=[0],
        transform_indices=list(range(48)),
        off_path_penalty=0.1,
        branch_depth_k=2,
        extra_master_endpoints_ratio=1.0,
        num_workers=24,
        ram_limit_gb=64.0,
        paths_per_chunk=1200,
        random_seed=None
    )

    train_batch_size = 4096
    with open(os.path.join(run_dir, "dataset_meta.json"), "r") as f:
      meta = json.load(f)
    num_classes = meta["num_classes"]

    datamodule = RubikDataModule(
        data_dir=run_dir,
        input_type="onehot",
        target_type="onehot",
        batch_size=train_batch_size,
        num_workers=4,
        num_classes=num_classes,
        enable_online_rotations=True
    )
    datamodule.setup()

    tb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name="rubik_runs",
        version=run_name
    )

    lr_monitor = LearningRateMonitor(logging_interval='step')
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=run_dir,
        filename="{epoch:02d}-{val_acc:.4f}",
        monitor='val_acc',
        mode='max',
        save_last=True
    )

    model = RubikDistancePredictor(
        input_dim=datamodule.input_dim,
        feat_dim=datamodule.feat_dim,
        hidden_dim=4096,
        train_ds_size=len(datamodule.train_ds),
        batch_size=datamodule.batch_size,
        start_lr=1e-5,
        peak_lr=3.6e-4,
        end_lr=1e-6,
        warmup_epochs=1,
        warmup_power=0.5,
        decay_power=1.25,
        consistency_delay_epochs=0,
        total_epochs=180,
        ramp_end_epoch=60,
        target_ratio_pct=0.08,
        ema_epoch_fraction=0.3,
        k_rotations=8,
        gamma_start=0.2,
        gamma_end=0.10,
        gamma_delay_epochs=10,
        gamma_ramp_end_epoch=120,
        augment=True,
        num_classes=num_classes,
        class_weights=datamodule.class_weights,
        grad_clip=5.0,
        # Metric Smoothness Configuration:
        enable_smoothing=True,
        smoothing_endpoints_path=os.path.join(run_dir, "smoothing_endpoints.dat"),
        smooth_delay_epochs=15,
        smooth_ramp_end_epoch=60,
        smooth_target_ratio_pct=0.05,
        smooth_depth_sigma=5.0,
        smooth_max_depth=20,
    )

    trainer = Trainer(
        max_epochs=model.total_epochs,
        benchmark=True,
        accelerator="gpu",
        logger=tb_logger,
        callbacks=[lr_monitor, checkpoint_callback],
        precision="16-mixed",
        gradient_clip_val=model.hparams.grad_clip,
        val_check_interval=0.5
    )

    try:
      trainer.fit(model, datamodule)
    except Exception as e:
      print(f"Skipping Current Run: {e}")
      empty_cache()
      continue