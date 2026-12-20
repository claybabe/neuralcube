# 2026 - copyright - all rights reserved - clayton thomas baber

"""Headless benchmark suite comparing evaluators x solvers x sym_views across depths & arbitrary targets."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from cube_ops import (
    ACTION_TRANSFORMS_NP,
    ANTI_ACTIONS_NP,
    SOLVED_STATE,
    TargetFrame,
    apply_word,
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
  depth: int
  start_state: np.ndarray
  target_state: np.ndarray


def generate_random_suite(
    depths: Sequence[int],
    num_cases: int,
    seed: int = 42,
    arbitrary_targets: bool = False,
) -> list[BenchmarkCase]:
  """Builds reproducible non-backtracking random scrambles (solved or arbitrary S -> T targets)."""
  rng = np.random.default_rng(seed)
  cases: list[BenchmarkCase] = []
  cid = 0
  for d in depths:
    d_int = int(d)
    if not arbitrary_targets:
      starts, _ = random_scrambles_batch(num_cases, d_int, rng=rng)
      for i in range(num_cases):
        cases.append(BenchmarkCase(cid, "random", d_int, starts[i], SOLVED_STATE.copy()))
        cid += 1
    else:
      targets, _ = random_scrambles_batch(num_cases, 20, rng=rng)
      for i in range(num_cases):
        t_st = targets[i]
        s_st, _ = random_scramble(d_int, rng=rng, start=t_st)
        cases.append(BenchmarkCase(cid, "arb_target", d_int, s_st, t_st))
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
  """Samples exact-distance cases strictly from the held-out GEODE validation split (zero leakage)."""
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
    for _ in range(num_cases):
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
      cases.append(BenchmarkCase(cid, suite_name, d_int, s_st, t_st))
      cid += 1
  return cases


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
    solved_str = f"{r['solved']:2d}/{r['n']:<2d} {r['solve_rate']:3.0f}%"
    print(
        f"{r['solver']:16s} | {r['sym_views']:2d} | {r['suite']:12s} | {r['depth']:2d} | {solved_str:>9s} | "
        f"{_fmt_num(r['mean_moves'], '6.2f')} | {_fmt_num(r['med_moves'], '5.1f')} | {_fmt_num(r['p95_moves'], '5.1f')} | "
        f"{r['mean_nodes']:7.1f} | {r['mean_ms']:8.1f} | {r['states_per_sec']:8.0f}"
    )
  print("=" * len(header))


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
  if base in ("greedy_ev", "blended_greedy", "beam", "bi_beam", "astar"):
    kw["heuristic"] = args.heuristic
    kw["quantile_q"] = args.quantile_q
  if base == "blended_greedy":
    kw["policy_weight"] = args.policy_weight
    kw["top_k"] = args.top_k
  elif base in ("beam", "bi_beam"):
    kw["beam_width"] = args.beam_width
    if base == "beam":
      kw["policy_weight"] = args.beam_policy_weight
  elif base == "astar":
    kw["batch_size"] = args.astar_batch
    kw["heuristic_weight"] = args.astar_weight
  elif base == "mcts":
    kw["sims_per_move"] = args.mcts_sims
    kw["batch_leaves"] = args.mcts_batch
    kw["c_puct"] = args.mcts_cpuct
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
  p.add_argument("--suite", type=str, default="random", choices=["random", "htm4"])
  p.add_argument("--depths", type=int, nargs="+", default=[8, 12, 16, 20])
  p.add_argument("--num-cases", type=int, default=20, help="Cases per depth.")
  p.add_argument("--arbitrary-targets", action="store_true", help="Test arbitrary S -> T destinations.")
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--master-dir", type=str, default="data/master_archive_data")

  p.add_argument("--max-steps", type=int, default=None, help="Override max steps / layers per solver.")
  p.add_argument("--max-nodes", type=int, default=150_000)
  p.add_argument("--heuristic", type=str, default="ev", choices=["ev", "quantile", "mode"])
  p.add_argument("--quantile-q", type=float, default=0.25)
  p.add_argument("--policy-weight", type=float, default=0.5)
  p.add_argument("--top-k", type=int, default=18)
  p.add_argument("--beam-width", type=int, default=512)
  p.add_argument("--beam-policy-weight", type=float, default=0.0)
  p.add_argument("--astar-batch", type=int, default=256)
  p.add_argument("--astar-weight", type=float, default=1.25)
  p.add_argument("--mcts-sims", type=int, default=128)
  p.add_argument("--mcts-batch", type=int, default=16)
  p.add_argument("--mcts-cpuct", type=float, default=1.5)

  p.add_argument("--json-out", type=str, default=None, help="Optional path to save benchmark summary JSON.")
  return p.parse_args()


def main() -> None:
  args = parse_args()
  evaluator = build_cli_evaluator(args)
  print(f"[Evaluate] Evaluator: {evaluator.evaluator_id}")

  if args.suite == "htm4":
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
        row = summarize_results(evaluator.evaluator_id, solver.name, sv, suite_name, depth, res_list)
        summary_rows.append(row)
        print(
            f"  [Done] {solver.name:16s} | v={sv:2d} | {suite_name:10s} d={depth:2d} | "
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