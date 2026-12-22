# 2026 - copyright - all rights reserved - clayton thomas baber

"""Headless benchmark suite comparing evaluators x solvers x sym_views across depths, endpoint files & arbitrary targets."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cube import Cube
from cube_ops import (
    ACTION_TRANSFORMS_NP,
    ANTI_ACTIONS_NP,
    SOLVED_STATE,
    TargetFrame,
    apply_word,
    as_state_u8,
    invert_word,
    random_scramble,
    random_scrambles_batch,
)
from evaluators import (
    CachedEvaluator,
    CascadeEvaluator,
    CubeEvaluator,
    EnsembleEvaluator,
    GeodeModelEvaluator,
)
from solvers import SOLVER_REGISTRY, SolveResult, build_solver


@dataclass
class BenchmarkCase:
  case_id: int
  suite: str
  depth: int              # Exact/nominal depth, or -1 if unknown (e.g. generic endpoint file)
  start_state: np.ndarray
  target_state: np.ndarray
  label: str = ""


# ==============================================================================
# 1. ENDPOINT FILE LOADER (.dat memmaps, master_paths.dat, .npy/.npz, .txt/.json)
# ==============================================================================

def parse_index_specs(specs: Sequence[str], total: int) -> list[int]:
  """Parses index specs like ['0', '5:10', '12,15,20', '30:40:2'] into valid integer indices."""
  indices: list[int] = []
  for raw in specs:
    for token in raw.split(","):
      tok = token.strip()
      if not tok:
        continue
      if ":" in tok:
        parts = tok.split(":")
        if len(parts) not in (2, 3):
          raise ValueError(f"Invalid slice syntax '{tok}'. Use start:stop or start:stop:step.")
        start = int(parts[0]) if parts[0] else 0
        stop = int(parts[1]) if parts[1] else total
        step = int(parts[2]) if (len(parts) == 3 and parts[2]) else 1
        indices.extend(range(*slice(start, stop, step).indices(total)))
      else:
        idx = int(tok)
        if idx < 0:
          idx += total
        if not (0 <= idx < total):
          raise IndexError(f"Endpoint index {tok} out of range for collection of size {total}.")
        indices.append(idx)
  return indices


def _resolve_endpoint_path(path: str) -> str:
  """If `path` is a directory, auto-locate train_endpoints.dat, master_endpoints.dat, or master_paths.dat."""
  if os.path.isdir(path):
    for cand in ("train_endpoints.dat", "master_endpoints.dat", "endpoints.dat", "master_paths.dat"):
      full = os.path.join(path, cand)
      if os.path.exists(full):
        return full
    raise FileNotFoundError(
        f"Directory '{path}' contains none of train_endpoints.dat, master_endpoints.dat, or master_paths.dat."
    )
  if not os.path.exists(path):
    raise FileNotFoundError(f"Endpoints file not found: '{path}'")
  return path


def _is_valid_sticker_rows(arr: np.ndarray) -> bool:
  if arr.ndim != 2 or arr.shape[1] != 54 or arr.shape[0] == 0:
    return False
  sample = arr[: min(64, arr.shape[0])]
  return bool(np.all(np.sort(sample, axis=1) == SOLVED_STATE[None, :]))


def _parse_text_entry(line: str) -> tuple[np.ndarray, int]:
  """Parses a line of Cube notation ('L1 U2 F3'), action ints, or 54 sticker ints."""
  toks = line.replace(",", " ").split()
  if not toks:
    raise ValueError("Empty endpoint line.")
  if len(toks) == 54 and all(t.isdigit() for t in toks):
    st = np.array([int(t) for t in toks], dtype=np.uint8)
    return as_state_u8(st), -1
  moves: list[int] = []
  for t in toks:
    if t in Cube.notation:
      moves.append(int(Cube.notation[t]))
    elif t.isdigit() and 0 <= int(t) < 18:
      moves.append(int(t))
    else:
      raise ValueError(f"Unrecognized move token '{t}' in endpoint line '{line}'.")
  return apply_word(SOLVED_STATE, moves), len(moves)


def load_endpoints_file(
    path: str,
    *,
    indices: Sequence[str] | None = None,
    offset: int = 0,
    num_cases: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
) -> tuple[np.ndarray, list[int], int, str]:
  """
  Loads selected cube states from an endpoint collection file without materializing
  gigabyte archives. Supports:
    - Raw (N, 54) uint8 binary memmaps (train_endpoints.dat, master_endpoints.dat)
    - Raw (N, L) uint8 action-word memmaps (master_paths.dat, auto-converted to states)
    - .npy / .npz arrays of (54,), (N, 54), or (N, L) action words
    - .txt (one move sequence or 54-sticker row per line) and .json lists
  Returns: (states_u8 (M, 54), selected_indices, inferred_depth, resolved_path)
  """
  resolved = _resolve_endpoint_path(path)
  ext = os.path.splitext(resolved)[1].lower()
  inferred_depth = -1

  def _pick_indices(total: int) -> list[int]:
    if indices:
      return parse_index_specs(indices, total)
    start = max(0, min(int(offset), total))
    if shuffle:
      rng = np.random.default_rng(seed)
      pool = np.arange(start, total, dtype=np.int64)
      k = len(pool) if num_cases is None else min(int(num_cases), len(pool))
      return [int(i) for i in rng.choice(pool, size=k, replace=False)]
    stop = total if num_cases is None else min(total, start + int(num_cases))
    return list(range(start, stop))

  if ext == ".dat":
    fsize = os.path.getsize(resolved)
    if fsize == 0:
      raise ValueError(f"Endpoint file '{resolved}' is empty.")

    # Check (N, 54) sticker memmap first
    if fsize % 54 == 0:
      n_rows = fsize // 54
      mm = np.memmap(resolved, dtype=np.uint8, mode="r", shape=(n_rows, 54))
      if _is_valid_sticker_rows(mm):
        sel = _pick_indices(n_rows)
        return np.ascontiguousarray(mm[sel], dtype=np.uint8), sel, inferred_depth, resolved

    # Fallback: check action-word memmap (e.g. master_paths.dat with path_len from master_meta.json or 20)
    path_len = 20
    meta_path = os.path.join(os.path.dirname(resolved), "master_meta.json")
    if os.path.exists(meta_path):
      try:
        with open(meta_path, "r", encoding="utf-8") as f:
          path_len = int(json.load(f).get("path_len", 20))
      except (OSError, json.JSONDecodeError, ValueError):
        pass
    if fsize % path_len == 0:
      n_rows = fsize // path_len
      mm_w = np.memmap(resolved, dtype=np.uint8, mode="r", shape=(n_rows, path_len))
      sample_w = mm_w[: min(64, n_rows)]
      if int(sample_w.max()) < 18:
        sel = _pick_indices(n_rows)
        states = np.stack([apply_word(SOLVED_STATE, mm_w[i]) for i in sel], axis=0)
        return np.ascontiguousarray(states, dtype=np.uint8), sel, path_len, resolved

    raise ValueError(
        f"Could not interpret binary file '{resolved}' ({fsize} bytes) as (N, 54) sticker states or (N, {path_len}) action paths."
    )

  if ext in (".npy", ".npz"):
    raw = np.load(resolved)
    if isinstance(raw, np.lib.npyio.NpzFile):
      key = next((k for k in ("states", "endpoints", "paths") if k in raw.files), raw.files[0])
      arr = np.asarray(raw[key])
    else:
      arr = np.asarray(raw)
    if arr.ndim == 1:
      arr = arr[None, :]
    sel = _pick_indices(arr.shape[0])
    sub = arr[sel]
    if sub.shape[1] == 54 and _is_valid_sticker_rows(sub.astype(np.uint8)):
      return np.ascontiguousarray(sub, dtype=np.uint8), sel, inferred_depth, resolved
    if int(sub.max()) < 18:
      states = np.stack([apply_word(SOLVED_STATE, row) for row in sub], axis=0)
      return np.ascontiguousarray(states, dtype=np.uint8), sel, int(sub.shape[1]), resolved
    raise ValueError(f"Unsupported array shape {arr.shape} in '{resolved}'.")

  if ext == ".txt":
    with open(resolved, "r", encoding="utf-8") as f:
      lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    sel = _pick_indices(len(lines))
    parsed = [_parse_text_entry(lines[i]) for i in sel]
    states = np.stack([p[0] for p in parsed], axis=0)
    depths_set = {p[1] for p in parsed}
    inferred_depth = next(iter(depths_set)) if len(depths_set) == 1 else -1
    return np.ascontiguousarray(states, dtype=np.uint8), sel, inferred_depth, resolved

  if ext == ".json":
    with open(resolved, "r", encoding="utf-8") as f:
      payload = json.load(f)
    items = payload.get("endpoints", payload.get("states", payload)) if isinstance(payload, dict) else payload
    sel = _pick_indices(len(items))
    states_list: list[np.ndarray] = []
    depths_set: set[int] = set()
    for i in sel:
      item = items[i]
      if isinstance(item, str):
        st, d_val = _parse_text_entry(item)
        states_list.append(st)
        depths_set.add(d_val)
      else:
        arr_i = np.asarray(item, dtype=np.int64)
        if arr_i.shape == (54,) and np.array_equal(np.sort(arr_i), SOLVED_STATE):
          states_list.append(arr_i.astype(np.uint8))
          depths_set.add(-1)
        else:
          states_list.append(apply_word(SOLVED_STATE, arr_i))
          depths_set.add(int(arr_i.size))
    inferred_depth = next(iter(depths_set)) if len(depths_set) == 1 else -1
    return np.ascontiguousarray(np.stack(states_list, axis=0), dtype=np.uint8), sel, inferred_depth, resolved

  raise ValueError(f"Unsupported endpoint file extension '{ext}' for '{resolved}'.")


def generate_endpoints_suite(
    endpoints_file: str,
    *,
    targets_file: str | None = None,
    indices: Sequence[str] | None = None,
    offset: int = 0,
    num_cases: int | None = None,
    shuffle: bool = False,
    seed: int = 42,
    arbitrary_targets: bool = False,
) -> tuple[list[BenchmarkCase], str]:
  starts, sel_idx, depth_hint, resolved = load_endpoints_file(
      endpoints_file,
      indices=indices,
      offset=offset,
      num_cases=num_cases,
      shuffle=shuffle,
      seed=seed,
  )
  n = starts.shape[0]
  if n == 0:
    raise ValueError(f"No endpoints selected from '{resolved}'.")

  base_name = os.path.splitext(os.path.basename(resolved))[0]
  suite_tag = base_name[:12]

  if targets_file is not None:
    targets, _, _, _ = load_endpoints_file(
        targets_file,
        indices=indices,
        offset=offset,
        num_cases=n,
        shuffle=shuffle,
        seed=seed + 1,
    )
    if targets.shape[0] < n:
      raise ValueError(f"targets_file had only {targets.shape[0]} states, need {n}.")
    cases = [
        BenchmarkCase(i, f"{suite_tag}*", -1, starts[i], targets[i], label=f"ep[{sel_idx[i]}]")
        for i in range(n)
    ]
  elif arbitrary_targets:
    # Shift each endpoint E by a random depth-20 target T via S = T[E], so T^{-1} o S == E (preserves exact distance!)
    rng = np.random.default_rng(seed + 17)
    targets, _ = random_scrambles_batch(n, 20, rng=rng)
    cases = [
        BenchmarkCase(
            i,
            f"{suite_tag}_a"[:12],
            depth_hint,
            np.ascontiguousarray(targets[i][starts[i]], dtype=np.uint8),
            targets[i],
            label=f"ep[{sel_idx[i]}]",
        )
        for i in range(n)
    ]
  else:
    cases = [
        BenchmarkCase(i, suite_tag, depth_hint, starts[i], SOLVED_STATE.copy(), label=f"ep[{sel_idx[i]}]")
        for i in range(n)
    ]
  return cases, resolved


# ==============================================================================
# 2. RANDOM & HELD-OUT HTM4 BENCHMARK SUITES
# ==============================================================================

def generate_random_suite(
    depths: Sequence[int],
    num_cases: int,
    seed: int = 42,
    arbitrary_targets: bool = False,
) -> list[BenchmarkCase]:
  rng = np.random.default_rng(seed)
  cases: list[BenchmarkCase] = []
  cid = 0
  for d in depths:
    d_int = int(d)
    if not arbitrary_targets:
      starts, _ = random_scrambles_batch(num_cases, d_int, rng=rng)
      for i in range(num_cases):
        cases.append(BenchmarkCase(cid, "random", d_int, starts[i], SOLVED_STATE.copy(), label=f"rnd_d{d_int}[{i}]"))
        cid += 1
    else:
      targets, _ = random_scrambles_batch(num_cases, 20, rng=rng)
      for i in range(num_cases):
        t_st = targets[i]
        s_st, _ = random_scramble(d_int, rng=rng, start=t_st)
        cases.append(BenchmarkCase(cid, "arb_target", d_int, s_st, t_st, label=f"arb_d{d_int}[{i}]"))
        cid += 1
  return cases


def generate_htm4_val_suite(
    depths: Sequence[int],
    num_cases: int,
    *,
    master_dir: str = "data/master_archive_data",
    split_seed: int = 42,
    val_path_fraction: float = 0.05,
    sample_seed: int = 1337,
    arbitrary_targets: bool = False,
) -> list[BenchmarkCase]:
  from dataset import MasterArchiveReader

  reader = MasterArchiveReader(master_dir)
  num_total = reader.num_paths
  path_len = reader.path_len

  split_rng = np.random.default_rng(split_seed)
  perm = split_rng.permutation(num_total)
  n_val = max(1, int(round(num_total * val_path_fraction)))
  val_indices = np.sort(perm[:n_val])
  val_paths = np.array(reader.paths[val_indices], dtype=np.uint8)

  rng = np.random.default_rng(sample_seed)
  cases: list[BenchmarkCase] = []
  cid = 0
  for d in depths:
    d_int = min(int(d), path_len)
    for i in range(num_cases):
      p_idx = int(rng.integers(0, len(val_paths)))
      t_idx = int(rng.integers(0, 48))
      word = ACTION_TRANSFORMS_NP[t_idx, val_paths[p_idx]]
      if int(rng.integers(0, 2)) == 1:
        word = ANTI_ACTIONS_NP[word[::-1]]
      start_pos = int(rng.integers(0, path_len - d_int + 1))
      sub = word[start_pos : start_pos + d_int]
      if not arbitrary_targets:
        s_st = apply_word(SOLVED_STATE, sub)
        t_st = SOLVED_STATE.copy()
        suite_name = "htm4_val"
      else:
        t_st, _ = random_scramble(20, rng=rng)
        s_st = apply_word(t_st, invert_word(sub))
        suite_name = "htm4_val_arb"
      cases.append(BenchmarkCase(cid, suite_name, d_int, s_st, t_st, label=f"val_d{d_int}[{i}]"))
      cid += 1
  return cases


# ==============================================================================
# 3. SUMMARY & REPORTING
# ==============================================================================

def summarize_results(
    evaluator_id: str,
    solver_name: str,
    sym_views: int,
    suite: str,
    depth: int,
    results: list[SolveResult],
) -> dict[str, Any]:
  n = len(results)
  solved_res = [r for r in results if r.solved]
  n_solved = len(solved_res)
  n_verified = sum(1 for r in solved_res if r.verify())
  if n_verified != n_solved:
    raise AssertionError(
        f"VERIFICATION FAILED for {solver_name} (depth={depth}): "
        f"{n_verified}/{n_solved} reported solves verified!"
    )

  moves = np.array([r.num_moves for r in solved_res], dtype=np.float64) if solved_res else np.array([])
  nodes = np.array([r.nodes_expanded for r in results], dtype=np.float64)
  evals = np.array([r.states_evaluated for r in results], dtype=np.float64)
  times = np.array([r.elapsed_ms for r in results], dtype=np.float64)
  total_sec = float(times.sum()) / 1000.0

  return {
      "evaluator": evaluator_id,
      "solver": solver_name,
      "sym_views": sym_views,
      "suite": suite,
      "depth": depth,
      "n": n,
      "solved": n_solved,
      "solve_rate": (100.0 * n_solved / n) if n > 0 else 0.0,
      "mean_moves": float(moves.mean()) if moves.size else float("nan"),
      "med_moves": float(np.median(moves)) if moves.size else float("nan"),
      "p95_moves": float(np.percentile(moves, 95)) if moves.size else float("nan"),
      "min_moves": int(moves.min()) if moves.size else -1,
      "mean_nodes": float(nodes.mean()) if nodes.size else 0.0,
      "mean_evals": float(evals.mean()) if evals.size else 0.0,
      "mean_ms": float(times.mean()) if times.size else 0.0,
      "med_ms": float(np.median(times)) if times.size else 0.0,
      "states_per_sec": (float(evals.sum()) / total_sec) if total_sec > 0 else 0.0,
  }


def _fmt_num(val: float, fmt: str = ".1f") -> str:
  return "   - " if (val != val) else format(val, fmt)


def print_summary_table(rows: list[dict[str, Any]]) -> None:
  header = (
      f"{'Solver':16s} | {'V':>2s} | {'Suite':12s} | {'D':>2s} | {'Solved':>9s} | "
      f"{'MeanMv':>6s} | {'MedMv':>5s} | {'P95Mv':>5s} | {'Nodes':>7s} | {'MeanMs':>8s} | {'St/s':>8s}"
  )
  print("\n" + "=" * len(header))
  print(header)
  print("-" * len(header))
  for r in rows:
    d_str = "--" if r["depth"] < 0 else f"{r['depth']:2d}"
    solved_str = f"{r['solved']:2d}/{r['n']:<2d} {r['solve_rate']:3.0f}%"
    print(
        f"{r['solver']:16s} | {r['sym_views']:2d} | {r['suite']:12s} | {d_str:>2s} | {solved_str:>9s} | "
        f"{_fmt_num(r['mean_moves'], '6.2f')} | {_fmt_num(r['med_moves'], '5.1f')} | {_fmt_num(r['p95_moves'], '5.1f')} | "
        f"{r['mean_nodes']:7.1f} | {r['mean_ms']:8.1f} | {r['states_per_sec']:8.0f}"
    )
  print("=" * len(header))


# ==============================================================================
# 4. CLI BUILDERS & ENTRYPOINT
# ==============================================================================

def build_cli_evaluator(args: argparse.Namespace) -> CubeEvaluator:
  members = [GeodeModelEvaluator(p, device=args.device, use_amp=not args.no_amp) for p in args.ckpt]
  ev: CubeEvaluator = (
      members[0]
      if len(members) == 1
      else EnsembleEvaluator(members, mode=args.ensemble_mode)
  )
  if args.cascade:
    ev = CascadeEvaluator(
        fast_evaluator=ev,
        heavy_evaluator=ev,
        fast_sym_views=1,
        heavy_sym_views=args.cascade_heavy_views,
        refine_ev_threshold=args.cascade_threshold,
    )
  if args.cache:
    ev = CachedEvaluator(ev, max_entries=args.cache_size)
  return ev


def default_max_steps_for(solver_name: str) -> int:
  base = solver_name[len("reverse:"):] if solver_name.startswith("reverse:") else solver_name
  if base in ("beam", "bi_beam"):
    return 32
  if base == "astar":
    return 500
  if base == "mcts":
    return 60
  return 250


def build_cli_solver(name: str, sym_views: int, args: argparse.Namespace):
  base = name[len("reverse:"):] if name.startswith("reverse:") else name
  kw: dict[str, Any] = {"sym_views": sym_views}
  if base in ("beam", "bi_beam", "astar"):
    kw["canonical_pruning"] = not getattr(args, "no_canonical", False)
  if base in ("greedy_ev", "blended_greedy", "beam", "bi_beam", "astar"):
    kw["heuristic"] = args.heuristic
    kw["quantile_q"] = args.quantile_q
  if base == "blended_greedy":
    kw["policy_weight"] = args.policy_weight
    kw["top_k"] = args.top_k
  elif base == "beam":
    kw["beam_width"] = args.beam_width
    kw["policy_weight"] = args.beam_policy_weight
    kw["top_k_policy"] = args.beam_top_k
    kw["target_shell_depth"] = args.target_shell
  elif base == "bi_beam":
    kw["beam_width"] = args.beam_width
    kw["target_shell_depth"] = args.bwd_shell
    kw["bwd_beam_steps"] = args.bwd_beam_steps
    kw["policy_weight"] = args.beam_policy_weight
  elif base == "astar":
    kw["batch_size"] = args.astar_batch
    kw["heuristic_weight"] = args.astar_weight
    kw["target_shell_depth"] = args.target_shell
  elif base == "mcts":
    kw["sims_per_move"] = args.mcts_sims
    kw["batch_leaves"] = args.mcts_batch
    kw["c_puct"] = args.mcts_cpuct
    kw["backup_mode"] = args.mcts_backup
    kw["target_shell_depth"] = args.mcts_shell
    kw["root_sym_views"] = max(sym_views, min(12, sym_views * 3))
  return build_solver(name, **kw)


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(description="Benchmark GEODE evaluators and solvers.")
  p.add_argument("--ckpt", type=str, nargs="+", required=True, help="One or more GEODE .ckpt paths (multiple = ensemble).")
  p.add_argument("--ensemble-mode", type=str, default="linear", choices=["linear", "log_pool"])
  p.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu').")
  p.add_argument("--no-amp", action="store_true", help="Disable CUDA FP16 autocast.")
  p.add_argument("--cascade", action="store_true", help="Wrap evaluator in 1-view -> heavy CascadeEvaluator.")
  p.add_argument("--cascade-heavy-views", type=int, default=12)
  p.add_argument("--cascade-threshold", type=float, default=11.0)
  p.add_argument("--cache", action="store_true", help="Wrap evaluator in CachedEvaluator LRU cache.")
  p.add_argument("--cache-size", type=int, default=200_000)

  p.add_argument(
      "--solvers",
      type=str,
      nargs="+",
      default=["greedy_ev", "policy_greedy", "blended_greedy", "beam", "bi_beam"],
      help=f"Solvers to benchmark (supports 'reverse:<name>'). Available: {sorted(SOLVER_REGISTRY)}",
  )
  p.add_argument("--sym-views", type=int, nargs="+", default=[4], help="Symmetry view counts to sweep.")

  # Benchmark suites & specific endpoint collections
  p.add_argument("--suite", type=str, default="random", choices=["random", "htm4", "endpoints"])
  p.add_argument("--endpoints-file", type=str, default=None, help="Path to endpoint collection (.dat/.npy/.npz/.txt/.json or dir).")
  p.add_argument("--targets-file", type=str, default=None, help="Optional target collection paired 1:1 with --endpoints-file.")
  p.add_argument("--endpoint-indices", type=str, nargs="+", default=None, help="Specific indices/slices (e.g. 0 5:10 12,15).")
  p.add_argument("--endpoint-offset", type=int, default=0, help="Start offset when loading sequential cases from --endpoints-file.")
  p.add_argument("--endpoint-shuffle", action="store_true", help="Sample --num-cases randomly from --endpoints-file.")
  p.add_argument("--depths", type=int, nargs="+", default=[8, 12, 16, 20])
  p.add_argument("--num-cases", type=int, default=20, help="Cases per depth (or total cases from --endpoints-file).")
  p.add_argument("--arbitrary-targets", action="store_true", help="Test arbitrary S -> T destinations.")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--master-dir", type=str, default="data/master_archive_data")
  p.add_argument("--per-case", action="store_true", help="Print per-endpoint solve status, moves, nodes, and ms.")

  # Budgets & solver knobs
  p.add_argument("--max-steps", type=int, default=None, help="Override max steps / layers per solver.")
  p.add_argument("--max-nodes", type=int, default=150_000)
  p.add_argument("--heuristic", type=str, default="ev", choices=["ev", "quantile", "mode"])
  p.add_argument("--quantile-q", type=float, default=0.25)
  p.add_argument("--policy-weight", type=float, default=0.5)
  p.add_argument("--top-k", type=int, default=18)
  p.add_argument("--beam-width", type=int, default=512)
  p.add_argument("--beam-policy-weight", type=float, default=0.0)
  p.add_argument("--beam-top-k", type=int, default=None, help="Optional policy top-k cap inside beam search.")
  p.add_argument("--target-shell", type=int, default=0, help="Optional exact BFS target shell depth for beam/astar (0..4).")
  p.add_argument("--no-canonical", action="store_true", help="Disable canonical opposite-face pruning in beam/bi_beam/astar.")
  p.add_argument("--bwd-shell", type=int, default=3, help="Exact BFS target shell depth for bi_beam (default 3 = 3,502 states).")
  p.add_argument("--bwd-beam-steps", type=int, default=2, help="Guided backward beam layers beyond shell for bi_beam.")
  p.add_argument("--astar-batch", type=int, default=512)
  p.add_argument("--astar-weight", type=float, default=3.0)
  p.add_argument("--mcts-sims", type=int, default=128)
  p.add_argument("--mcts-batch", type=int, default=32)
  p.add_argument("--mcts-cpuct", type=float, default=1.5)
  p.add_argument("--mcts-backup", type=str, default="max", choices=["max", "mix", "mean"])
  p.add_argument("--mcts-shell", type=int, default=2, help="Exact BFS target shell depth for MCTS (default 2 = 262 states).")

  p.add_argument("--json-out", type=str, default=None, help="Optional path to save benchmark summary JSON.")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  evaluator = build_cli_evaluator(args)
  print(f"[Evaluate] Evaluator: {evaluator.evaluator_id}")

  if args.endpoints_file is not None or args.suite == "endpoints":
    ep_src = args.endpoints_file or args.master_dir
    cases, resolved = generate_endpoints_suite(
        ep_src,
        targets_file=args.targets_file,
        indices=args.endpoint_indices,
        offset=args.endpoint_offset,
        num_cases=None if args.endpoint_indices else args.num_cases,
        shuffle=args.endpoint_shuffle,
        seed=args.seed,
        arbitrary_targets=args.arbitrary_targets,
    )
    print(f"[Evaluate] Loaded {len(cases)} endpoint(s) from: {resolved}")
  elif args.suite == "htm4":
    cases = generate_htm4_val_suite(
        args.depths, args.num_cases,
        master_dir=args.master_dir, sample_seed=args.seed,
        arbitrary_targets=args.arbitrary_targets,
    )
  else:
    cases = generate_random_suite(
        args.depths, args.num_cases,
        seed=args.seed, arbitrary_targets=args.arbitrary_targets,
    )

  grouped: dict[tuple[str, int], list[BenchmarkCase]] = {}
  for c in cases:
    grouped.setdefault((c.suite, c.depth), []).append(c)

  summary_rows: list[dict[str, Any]] = []
  t_all = time.perf_counter()

  for solver_name in args.solvers:
    step_cap = default_max_steps_for(solver_name) if args.max_steps is None else args.max_steps
    for sv in args.sym_views:
      solver = build_cli_solver(solver_name, sv, args)
      for (suite_name, depth), group in grouped.items():
        if isinstance(evaluator, CachedEvaluator):
          evaluator.clear()
        res_list: list[SolveResult] = []
        for c in group:
          frame = TargetFrame.from_state(c.target_state)
          r = solver.solve(
              c.start_state, frame, evaluator,
              max_steps=step_cap, max_nodes=args.max_nodes,
          )
          res_list.append(r)
          if args.per_case:
            st_tag = f"SOLVED {r.num_moves:3d} mv" if r.solved else f"{r.status.upper():10s}"
            print(
                f"    {c.label:12s} | {solver.name:14s} | {st_tag} | "
                f"nodes={r.nodes_expanded:6d} | {r.elapsed_ms:7.1f} ms"
            )
        row = summarize_results(evaluator.evaluator_id, solver.name, sv, suite_name, depth, res_list)
        summary_rows.append(row)
        d_tag = "--" if depth < 0 else f"{depth:2d}"
        print(
            f"  [Done] {solver.name:16s} | v={sv:2d} | {suite_name:12s} d={d_tag} | "
            f"{row['solved']}/{row['n']} ({row['solve_rate']:5.1f}%) | "
            f"med={_fmt_num(row['med_moves'], '.1f')} mv | {row['mean_ms']:.1f} ms"
        )

  print_summary_table(summary_rows)
  print(f"Total benchmark time: {time.perf_counter() - t_all:.2f}s")

  if args.json_out:
    os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
      json.dump({"evaluator": evaluator.evaluator_id, "rows": summary_rows}, f, indent=2)
    print(f"Saved JSON report to {args.json_out}")


if __name__ == "__main__":
  main()