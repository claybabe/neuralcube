# 2026 - copyright - all rights reserved - clayton thomas baber

import os
import sys
import json
import argparse
import numpy as np
import torch
from collections import defaultdict
from tkinter import Tk, filedialog
from tqdm import tqdm

from cube import Cube
from model import RubikEnsemble
from solver import (
  GreedySolver,
  ReverseGreedySolver,
  BidirectionalGreedySolver,
  BeamSearchSolver,
  SolveStatus,
)

# ==============================================================================
# SOLVER REGISTRY PATTERN
# ==============================================================================
# To add a new search strategy:
#   1. Implement the strategy as a subclass of BaseSolver in solver.py
#   2. Import it above: from solver import MyNewSolver
#   3. Register it below: "mynewsolver": MyNewSolver
SOLVER_REGISTRY = {
  "greedy": GreedySolver,
  "reverse_greedy": ReverseGreedySolver,
  "bidirectional": BidirectionalGreedySolver,
  "beam": BeamSearchSolver,
  # "astar": AStarSolver,
  # "idastar": IDASolver,
}


def pick_model_files(initial_dir: str = "checkpoints") -> list[str]:
  """Interactive file dialog for selecting .ckpt or .pt checkpoints."""
  root = Tk()
  root.withdraw()
  root.attributes("-topmost", True)

  try:
    num_models_str = input("Number of models to evaluate / ensemble (default 1): ").strip()
    num_models = int(num_models_str) if num_models_str else 1
  except ValueError:
    num_models = 1

  model_paths = []
  for i in range(num_models):
    path = filedialog.askopenfilename(
      initialdir=initial_dir,
      title=f"Select Model File {i + 1} of {num_models} (.ckpt or .pt)",
      filetypes=[
        ("Model Checkpoint or Shrunk", "*.ckpt *.pt"),
        ("Lightning Checkpoints", "*.ckpt"),
        ("Shrunk PyTorch Models", "*.pt"),
        ("All Files", "*.*"),
      ]
    )
    if path:
      model_paths.append(path)

  root.destroy()
  return model_paths


def load_endpoints_from_models(model_paths: list[str], deduplicate: bool = True) -> np.ndarray:
  """Finds, loads, and optionally deduplicates train_endpoints.dat from model directories."""
  all_endpoints = []
  for path in model_paths:
    run_dir = os.path.dirname(os.path.abspath(path))
    endpoints_file = os.path.join(run_dir, "train_endpoints.dat")
    if os.path.exists(endpoints_file):
      file_size = os.path.getsize(endpoints_file)
      num_ep = file_size // 54
      mmap_ep = np.memmap(endpoints_file, dtype="uint8", mode="r", shape=(num_ep, 54))
      all_endpoints.append(np.array(mmap_ep))
      print(f"Loaded {num_ep:,} endpoints from {endpoints_file}")

  if not all_endpoints:
    fallback = "precomputed_rubiks_data/train_endpoints.dat"
    if os.path.exists(fallback):
      file_size = os.path.getsize(fallback)
      num_ep = file_size // 54
      mmap_ep = np.memmap(fallback, dtype="uint8", mode="r", shape=(num_ep, 54))
      print(f"Loaded {num_ep:,} endpoints from fallback: {fallback}")
      all_endpoints.append(np.array(mmap_ep))
    else:
      raise FileNotFoundError(
        "Could not locate train_endpoints.dat in model directories or precomputed_rubiks_data."
      )

  max_len = max(len(ep) for ep in all_endpoints)
  interleaved = []
  for idx in range(max_len):
    for ep_list in all_endpoints:
      if idx < len(ep_list):
        interleaved.append(ep_list[idx])

  endpoints_arr = np.array(interleaved, dtype=np.uint8)
  if deduplicate:
    endpoints_arr = np.unique(endpoints_arr, axis=0)
    print(f"Deduplicated to {len(endpoints_arr):,} unique physical cube states.")

  return endpoints_arr


def evaluate(
  model_paths: list[str],
  solver_name: str = "greedy",
  budget: int = 42,
  beam_width: int = 16,
  max_delta_h: float = 1.05,
  max_endpoints: int | None = None,
  deduplicate: bool = True,
  device: str | None = None,
):
  eval_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
  print(f"\nDevice: {eval_device}")
  print(f"Loading {len(model_paths)} model(s) into RubikEnsemble...")
  model = RubikEnsemble(model_paths, device=eval_device)

  # ----------------------------------------------------------------------------
  # Solver Factory Resolution
  # ----------------------------------------------------------------------------
  solver_key = solver_name.strip().lower()
  if solver_key not in SOLVER_REGISTRY:
    available = ", ".join(list(SOLVER_REGISTRY.keys()))
    raise ValueError(f"Unknown solver '{solver_name}'. Available solvers: [{available}]")

  solver_cls = SOLVER_REGISTRY[solver_key]
  solver_kwargs = {"model": model, "max_steps": budget, "device": eval_device}
  if solver_key == "beam":
    solver_kwargs["beam_width"] = beam_width
    solver_kwargs["max_delta_h"] = max_delta_h

  solver = solver_cls(**solver_kwargs)
  solver_label = (
    f"{solver_cls.__name__} (width={beam_width})"
    if solver_key == "beam"
    else solver_cls.__name__
  )
  # ----------------------------------------------------------------------------

  endpoints = load_endpoints_from_models(model_paths, deduplicate=deduplicate)

  if max_endpoints is not None and max_endpoints < len(endpoints):
    endpoints = endpoints[:max_endpoints]

  num_endpoints = len(endpoints)
  print(f"\nEvaluating with [{solver_label}] across {num_endpoints:,} endpoints (Budget: {budget} moves)...")

  tallies = {
    "total": 0,
    "solved": 0,
    "dead": 0,
    "timeout": 0,
    "moves": defaultdict(int),
  }

  cube = Cube()
  pbar = tqdm(endpoints, desc="Solving endpoints", unit="cube")

  for ep in pbar:
    cube.reset()
    cube.setState(ep)
    result = solver.solve(cube)

    tallies["total"] += 1
    if result.status == SolveStatus.SOLVED:
      tallies["solved"] += 1
      tallies["moves"][result.moves] += 1
    elif result.status == SolveStatus.DEAD:
      tallies["dead"] += 1
    elif result.status == SolveStatus.TIMEOUT:
      tallies["timeout"] += 1

    solved_pct = (tallies["solved"] / tallies["total"]) * 100
    pbar.set_postfix({
      "Solve%": f"{solved_pct:.1f}%",
      "Dead": tallies["dead"],
      "Timeout": tallies["timeout"],
    })

  total = tallies["total"]
  solved = tallies["solved"]
  dead = tallies["dead"]
  timeout = tallies["timeout"]

  if total == 0:
    print("No endpoints were evaluated.")
    return

  print("\n" + "=" * 55)
  print(f"EVALUATION SUMMARY ({solver_label})")
  print("=" * 55)
  print(f"Total Scrambles Evaluated: {total:>8,}")
  print(f"Solved:                   {solved:>8,}  ({(solved / total) * 100:>6.2f}%)")
  print(f"Dead (No unvisited exit): {dead:>8,}  ({(dead / total) * 100:>6.2f}%)")
  print(f"Timed Out (Hit {budget:>2d} steps): {timeout:>8,}  ({(timeout / total) * 100:>6.2f}%)")
  print("=" * 55)

  if solved > 0:
    print("\nSOLVE MOVE DISTRIBUTION:")
    print(" Moves |   Count  | % of Solved | Cumulative %")
    print("-------+----------+-------------+--------------")
    cum_solved = 0
    sorted_moves = sorted(tallies["moves"].keys())
    for m in sorted_moves:
      cnt = tallies["moves"][m]
      cum_solved += cnt
      pct = (cnt / solved) * 100
      cum_pct = (cum_solved / solved) * 100
      print(f"  {m:>3d}  | {cnt:>8,} |   {pct:>6.2f}%   |   {cum_pct:>6.2f}%")

    move_list = [m for m, cnt in tallies["moves"].items() for _ in range(cnt)]
    print("-" * 55)
    print(f"Min Moves:    {min(move_list)}")
    print(f"Max Moves:    {max(move_list)}")
    print(f"Mean Moves:   {np.mean(move_list):.2f}")
    print(f"Median Moves: {np.median(move_list):.1f}")
    print("=" * 55 + "\n")

  out_dir = os.path.dirname(os.path.abspath(model_paths[0]))
  run_tag = f"{solver_key}_w{beam_width}" if solver_key == "beam" else solver_key
  summary_path = os.path.join(out_dir, f"eval_{run_tag}_tallies.json")
  summary_data = {
    "solver": solver_cls.__name__,
    "budget": budget,
    "deduplicated": deduplicate,
    "total": total,
    "solved": solved,
    "dead": dead,
    "timeout": timeout,
    "solve_rate": solved / total,
    "move_distribution": {int(k): v for k, v in sorted(tallies["moves"].items())},
  }
  if solver_key == "beam":
    summary_data["beam_width"] = beam_width

  with open(summary_path, "w") as f:
    json.dump(summary_data, f, indent=2)
  print(f"Tally results saved to: {summary_path}")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Evaluate Neuralcube search strategies across endpoints.")
  parser.add_argument("--models", nargs="+", type=str, default=None, help="Paths to .ckpt or .pt model files.")
  parser.add_argument(
    "--solver",
    type=str,
    default="greedy",
    help=f"Search strategy to execute. Registered options: {list(SOLVER_REGISTRY.keys())}",
  )
  parser.add_argument(
    "--budget",
    type=int,
    default=42,
    help="Max move/step budget allowed per scramble before timing out (default: 42).",
  )
  parser.add_argument(
    "--beam_width",
    type=int,
    default=16,
    help="Active frontier width for BeamSearchSolver (default: 16).",
  )
  parser.add_argument(
    "--max_delta_h",
    type=float,
    default=1.05,
    help="Max allowable heuristic drop per step in BeamSearchSolver before rejecting as OOD (default: 1.05).",
  )
  parser.add_argument("--max_endpoints", type=int, default=None, help="Limit number of endpoints to evaluate.")
  parser.add_argument("--no_dedup", action="store_true", help="Disable physical state deduplication.")
  args = parser.parse_args()

  paths = args.models if args.models else pick_model_files()
  if not paths:
    print("No model files selected. Exiting.")
    sys.exit(0)

  evaluate(
    model_paths=paths,
    solver_name=args.solver,
    budget=args.budget,
    beam_width=args.beam_width,
    max_endpoints=args.max_endpoints,
    deduplicate=not args.no_dedup,
  )