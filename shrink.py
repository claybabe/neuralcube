# 2026 - copyright - all rights reserved - clayton thomas baber

"""
Shrinks full GEODE PyTorch Lightning checkpoints (~219 MiB) into compact
inference-only .pt bundles (~27.5 MiB in fp16 or ~54.7 MiB in fp32) safe for
GitHub and weights_only=True loading, with automatic round-trip drift checks.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from typing import Any

import numpy as np
import torch

from cube_ops import SOLVED_STATE, random_scrambles_batch
from geode import load_geode_model


SHRUNK_FORMAT_VERSION = "geode_shrunk_v1"

_DTYPE_MAP = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
}


def _pick_checkpoints_gui() -> list[str]:
  import tkinter as tk
  from tkinter import filedialog

  root = tk.Tk()
  root.withdraw()
  root.attributes("-topmost", True)
  paths = filedialog.askopenfilenames(
      initialdir="checkpoints" if os.path.isdir("checkpoints") else ".",
      title="Select GEODE Checkpoint(s) to Shrink (.ckpt or .pt)",
      filetypes=[
          ("GEODE Checkpoints (*.ckpt, *.pt)", "*.ckpt *.pt"),
          ("Lightning Checkpoints (*.ckpt)", "*.ckpt"),
          ("PyTorch Models (*.pt)", "*.pt"),
          ("All Files", "*.*"),
      ],
  )
  root.destroy()
  return list(paths)


def _default_output_path(ckpt_path: str, dtype: str) -> str:
  dir_name, file_name = os.path.split(ckpt_path)
  base_name, _ = os.path.splitext(file_name)
  for suffix in ("_shrunk_fp16", "_shrunk_bf16", "_shrunk_fp32", "_shrunk"):
    if base_name.endswith(suffix):
      base_name = base_name[: -len(suffix)]
      break
  tag = "_shrunk" if dtype == "fp16" else f"_shrunk_{dtype}"
  return os.path.join(dir_name, f"{base_name}{tag}.pt")


def _convert_state_dict(
    state_dict: dict[str, torch.Tensor],
    dtype_name: str,
    keep_heads_fp32: bool,
) -> dict[str, torch.Tensor]:
  target_dtype = _DTYPE_MAP[dtype_name]
  out: dict[str, torch.Tensor] = {}
  for k, v in state_dict.items():
    t = v.detach().cpu()
    if not t.is_floating_point():
      out[k] = t.clone()
      continue
    is_small_or_head = (
        t.ndim <= 1
        or k.startswith("distance_head.")
        or k.startswith("policy_head.")
    )
    if target_dtype == torch.float32 or (keep_heads_fp32 and is_small_or_head):
      out[k] = t.to(dtype=torch.float32).contiguous()
    else:
      out[k] = t.to(dtype=target_dtype).contiguous()
  return out


def _build_verify_states(num_states: int = 64, seed: int = 42) -> torch.Tensor:
  rng = np.random.default_rng(seed)
  parts = [SOLVED_STATE[None, :]]
  depths = (1, 2, 4, 8, 12, 16, 20)
  per_d = max(1, (num_states - 1) // len(depths))
  for d in depths:
    st, _ = random_scrambles_batch(per_d, d, rng=rng)
    parts.append(st)
  arr = np.concatenate(parts, axis=0)[:num_states]
  return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.uint8))


def _verify_roundtrip(
    orig_model: Any,
    shrunk_path: str,
    device: str,
    sym_views: int = 48,
) -> dict[str, float]:
  reloaded = load_geode_model(shrunk_path, device=device)
  orig_model = orig_model.to(device).eval()

  states = _build_verify_states(64, seed=42).to(device)
  # Evaluate both in FP32 (use_amp=False) to measure exact weight-quantization drift
  d_orig, p_orig, _, _ = orig_model.predict_geode(
      states, sym_views=sym_views, return_policy=True, use_amp=False
  )
  d_new, p_new, _, _ = reloaded.predict_geode(
      states, sym_views=sym_views, return_policy=True, use_amp=False
  )

  bins = torch.arange(d_orig.size(-1), device=d_orig.device, dtype=torch.float32)
  ev_orig = (d_orig * bins).sum(dim=-1)
  ev_new = (d_new * bins).sum(dim=-1)
  ev_diff = (ev_new - ev_orig).abs()

  stats: dict[str, float] = {
      "ev_mae": float(ev_diff.mean().item()),
      "ev_max_diff": float(ev_diff.max().item()),
      "pmf_max_diff": float((d_new - d_orig).abs().max().item()),
      "mode_match_pct": float((d_new.argmax(dim=-1) == d_orig.argmax(dim=-1)).float().mean().item() * 100.0),
  }
  if p_orig is not None and p_new is not None:
    stats["pol_max_diff"] = float((p_new - p_orig).abs().max().item())
    stats["pol_top1_match_pct"] = float((p_new.argmax(dim=-1) == p_orig.argmax(dim=-1)).float().mean().item() * 100.0)
  return stats


def shrink_checkpoint(
    ckpt_path: str,
    *,
    output_path: str | None = None,
    dtype: str = "fp16",
    keep_heads_fp32: bool = True,
    verify: bool = True,
    device: str | None = None,
    verify_views: int = 48,
) -> str:
  if not os.path.exists(ckpt_path):
    raise FileNotFoundError(f"Checkpoint not found: '{ckpt_path}'")

  orig_bytes = os.path.getsize(ckpt_path)
  print(f"\n[Shrink] Loading: {ckpt_path} ({orig_bytes / (1024**2):.2f} MiB)")

  model = load_geode_model(ckpt_path, device="cpu")
  model.eval()

  shrunk_sd = _convert_state_dict(model.network.state_dict(), dtype, keep_heads_fp32)
  payload = {
      "format": SHRUNK_FORMAT_VERSION,
      "dtype": dtype,
      "keep_heads_fp32": bool(keep_heads_fp32),
      "cfg": asdict(model.cfg),
      "state_dict": shrunk_sd,
  }

  out_path = output_path or _default_output_path(ckpt_path, dtype)
  out_dir = os.path.dirname(out_path)
  if out_dir:
    os.makedirs(out_dir, exist_ok=True)
  torch.save(payload, out_path)

  new_bytes = os.path.getsize(out_path)
  orig_mib = orig_bytes / (1024 ** 2)
  new_mib = new_bytes / (1024 ** 2)
  new_mb = new_bytes / 1e6
  ratio = orig_bytes / max(1, new_bytes)

  print(f"  Format:   {SHRUNK_FORMAT_VERSION} (arch={getattr(model.cfg, 'arch', 'mlp_v1')}, dtype={dtype}, heads_fp32={keep_heads_fp32})")
  print(f"  Original: {orig_mib:.2f} MiB")
  print(f"  Shrunk:   {new_mib:.2f} MiB ({new_mb:.2f} MB)  [{ratio:.2f}x smaller]")
  if new_mb < 50.0:
    print("  GitHub:   Clean push (< 50 MB, no warning / no LFS needed)")
  elif new_mb < 100.0:
    print("  GitHub:   Allowed (< 100 MB), though > 50 MB triggers a push warning")
  else:
    print("  GitHub:   Exceeds 100 MB hard limit (use Git LFS or --dtype fp16)")
  print(f"  Saved to: {out_path}")

  if verify:
    eval_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    stats = _verify_roundtrip(model, out_path, device=eval_dev, sym_views=verify_views)
    pol_msg = (
        f" | Pol top-1 match={stats['pol_top1_match_pct']:.1f}% (max d={stats['pol_max_diff']:.5f})"
        if "pol_top1_match_pct" in stats
        else ""
    )
    print(
        f"  Verify ({verify_views}-view on {eval_dev}): "
        f"EV MAE={stats['ev_mae']:.5f} (max={stats['ev_max_diff']:.5f}) | "
        f"Mode match={stats['mode_match_pct']:.1f}%{pol_msg}"
    )

  return out_path


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Shrink GEODE checkpoints into compact inference-only .pt bundles.")
  p.add_argument("--ckpt", type=str, nargs="+", default=None, help="One or more checkpoint paths (opens file picker if omitted).")
  p.add_argument("--output", type=str, default=None, help="Optional output path (only valid for a single --ckpt).")
  p.add_argument("--dtype", type=str, default="fp16", choices=sorted(_DTYPE_MAP), help="Weight storage dtype (default: fp16).")
  p.add_argument("--no-keep-heads-fp32", action="store_true", help="Also cast 1D biases and output heads to --dtype.")
  p.add_argument("--no-verify", action="store_true", help="Skip round-trip numerical drift verification.")
  p.add_argument("--verify-views", type=int, default=48, help="O_h symmetry views for round-trip verification (default: 48).")
  p.add_argument("--device", type=str, default=None, help="Device for round-trip verification ('cuda' or 'cpu').")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  ckpt_paths = list(args.ckpt) if args.ckpt else _pick_checkpoints_gui()
  if not ckpt_paths:
    print("No file selected. Exiting.")
    return
  if args.output is not None and len(ckpt_paths) > 1:
    raise ValueError("--output can only be specified when shrinking a single checkpoint.")

  for p in ckpt_paths:
    shrink_checkpoint(
        p,
        output_path=args.output,
        dtype=args.dtype,
        keep_heads_fp32=not args.no_keep_heads_fp32,
        verify=not args.no_verify,
        device=args.device,
        verify_views=args.verify_views,
    )


if __name__ == "__main__":
  main()