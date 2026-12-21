# 2026 - copyright - all rights reserved - clayton thomas baber

"""
GEODE Master Archive Processor & Reader.

Converts raw HTM path archives (e.g. assets/htm4.zip) into compact, memory-mapped
binary files for zero-I/O GPU reservoir training and evaluation:
  - master_paths.dat     : (N, L) uint8 action indices (0..17)
  - master_endpoints.dat : (N, 54) uint8 sticker permutations
  - master_cycles.dat    : (N,) int32 permutation orders (cycle lengths)
  - master_meta.json     : archive dimensions and order-family distribution
"""
from __future__ import annotations

import argparse
import io
import json
import os
import zipfile

import numpy as np
import torch
from tqdm import tqdm

from cube import Cube


DEFAULT_INPUT = "assets/htm4.zip"
DEFAULT_OUTPUT = "data/master_archive_data"
DEFAULT_CHUNK_SIZE = 50000


def _parse_text_paths(text_stream) -> list[list[int]]:
  paths: list[list[int]] = []
  notation = Cube.notation
  for line in tqdm(text_stream, desc="Parsing path notation", unit="lines"):
    line = line.strip()
    if not line:
      continue
    actions = [line[i : i + 2] for i in range(0, len(line), 2)]
    paths.append([notation[a] for a in actions])
  return paths


class ArchiveProcessor:
  """
  Reads raw path archives (.zip or .txt), computes endpoints and permutation orders
  (cycle lengths) in vectorized GPU/CPU chunks, and writes a master memmap index.
  """

  @staticmethod
  def process_archive(
      zip_filepath: str,
      output_dir: str = DEFAULT_OUTPUT,
      chunk_size: int = DEFAULT_CHUNK_SIZE,
      device: str | None = None,
  ) -> None:
    if not os.path.exists(zip_filepath):
      raise FileNotFoundError(f"Archive file not found: '{zip_filepath}'")

    eval_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    chunk_size = max(1, int(chunk_size))
    os.makedirs(output_dir, exist_ok=True)
    print(f"=== Processing Raw Archive: {zip_filepath} (device={eval_device}, chunk_size={chunk_size:,}) ===")

    if zipfile.is_zipfile(zip_filepath):
      with zipfile.ZipFile(zip_filepath, "r") as zf:
        txt_files = [
            f for f in zf.namelist()
            if f.endswith(".txt") and not f.startswith("__MACOSX")
        ]
        target_filename = txt_files[0] if txt_files else zf.namelist()[0]
        with zf.open(target_filename, "r") as f:
          paths = _parse_text_paths(io.TextIOWrapper(f, encoding="utf-8"))
    else:
      with open(zip_filepath, "r", encoding="utf-8") as f:
        paths = _parse_text_paths(f)

    if not paths:
      raise ValueError(f"No valid paths parsed from '{zip_filepath}'.")

    paths_np = np.asarray(paths, dtype=np.uint8)
    num_paths, path_len = paths_np.shape
    print(f"Parsed {num_paths:,} paths of length {path_len}.")

    endpoints_np = np.empty((num_paths, 54), dtype=np.uint8)
    cycle_lengths = np.empty((num_paths,), dtype=np.int32)

    with torch.inference_mode():
      action_perms = torch.tensor(Cube.actions, device=eval_device, dtype=torch.long)
      solved_long = torch.arange(54, device=eval_device, dtype=torch.long)
      solved_u8 = torch.arange(54, device=eval_device, dtype=torch.uint8)

      num_chunks = (num_paths + chunk_size - 1) // chunk_size
      for start_idx in tqdm(
          range(0, num_paths, chunk_size),
          total=num_chunks,
          desc="Computing endpoints & cycle orders",
          unit="chunk",
      ):
        end_idx = min(start_idx + chunk_size, num_paths)
        chunk_paths = torch.from_numpy(paths_np[start_idx:end_idx]).to(
            device=eval_device, dtype=torch.long
        )
        b_size = chunk_paths.size(0)

        # Compose full path permutation on GPU/CPU (this IS the exact path endpoint)
        curr_perm = solved_long.unsqueeze(0).expand(b_size, -1).clone()
        for step in range(path_len):
          curr_perm = torch.gather(curr_perm, 1, action_perms[chunk_paths[:, step]])

        endpoints_np[start_idx:end_idx] = curr_perm.to(dtype=torch.uint8).cpu().numpy()

        # Compute permutation order (smallest k >= 1 with perm^k == identity)
        states = solved_u8.unsqueeze(0).expand(b_size, -1).clone()
        cycles = torch.zeros(b_size, device=eval_device, dtype=torch.int32)
        active = torch.ones(b_size, device=eval_device, dtype=torch.bool)

        while active.any():
          cycles[active] += 1
          states[active] = torch.gather(states[active], 1, curr_perm[active])
          is_solved = (states == solved_u8.unsqueeze(0)).all(dim=1)
          active = active & (~is_solved)

        cycle_lengths[start_idx:end_idx] = cycles.cpu().numpy()

    print("Writing master memory-mapped index to disk...")
    paths_mmap = np.memmap(
        os.path.join(output_dir, "master_paths.dat"),
        dtype="uint8",
        mode="w+",
        shape=(num_paths, path_len),
    )
    endpoints_mmap = np.memmap(
        os.path.join(output_dir, "master_endpoints.dat"),
        dtype="uint8",
        mode="w+",
        shape=(num_paths, 54),
    )
    cycles_mmap = np.memmap(
        os.path.join(output_dir, "master_cycles.dat"),
        dtype="int32",
        mode="w+",
        shape=(num_paths,),
    )

    paths_mmap[:] = paths_np[:]
    endpoints_mmap[:] = endpoints_np[:]
    cycles_mmap[:] = cycle_lengths[:]

    paths_mmap.flush()
    endpoints_mmap.flush()
    cycles_mmap.flush()
    del paths_mmap, endpoints_mmap, cycles_mmap

    unique_cycles, counts = np.unique(cycle_lengths, return_counts=True)
    meta = {
        "num_paths": int(num_paths),
        "path_len": int(path_len),
        "cycle_counts": {int(c): int(cnt) for c, cnt in zip(unique_cycles, counts)},
    }
    meta_path = os.path.join(output_dir, "master_meta.json")
    tmp_meta = f"{meta_path}.tmp"
    with open(tmp_meta, "w", encoding="utf-8") as f:
      json.dump(meta, f, indent=2)
    os.replace(tmp_meta, meta_path)

    print(f"Done! Master archive saved to {output_dir}\n")


class MasterArchiveReader:
  """Zero-copy memmap reader for inspecting and slicing the master archive."""

  def __init__(self, archive_dir: str = DEFAULT_OUTPUT):
    meta_path = os.path.join(archive_dir, "master_meta.json")
    if not os.path.exists(meta_path):
      raise FileNotFoundError(
          f"Master archive metadata not found at '{meta_path}'. Run 'python dataset.py' first."
      )
    with open(meta_path, "r", encoding="utf-8") as f:
      self.meta = json.load(f)

    self.archive_dir = archive_dir
    self.num_paths = int(self.meta["num_paths"])
    self.path_len = int(self.meta["path_len"])

    self.paths = np.memmap(
        os.path.join(archive_dir, "master_paths.dat"),
        dtype="uint8",
        mode="r",
        shape=(self.num_paths, self.path_len),
    )
    self.endpoints = np.memmap(
        os.path.join(archive_dir, "master_endpoints.dat"),
        dtype="uint8",
        mode="r",
        shape=(self.num_paths, 54),
    )
    self.cycles = np.memmap(
        os.path.join(archive_dir, "master_cycles.dat"),
        dtype="int32",
        mode="r",
        shape=(self.num_paths,),
    )

  def print_metadata(self) -> None:
    print(f"Archive Directory:   {self.archive_dir}")
    print(f"Archive Total Paths: {self.num_paths:,} (length {self.path_len})")
    print("Order (Cycle Length) Distribution:")
    for c, cnt in sorted(self.meta["cycle_counts"].items(), key=lambda x: int(x[0])):
      print(f"  Order {int(c):>3d}: {cnt:>8,} paths")

  def get_paths_by_order(
      self, order_filter: int | list[int] | None = None
  ) -> dict[int, np.ndarray]:
    if order_filter is None:
      orders = [int(c) for c in self.meta["cycle_counts"].keys()]
    elif isinstance(order_filter, int):
      orders = [order_filter]
    else:
      orders = [int(o) for o in order_filter]

    grouped_paths: dict[int, np.ndarray] = {}
    for o in sorted(set(orders)):
      indices = np.where(self.cycles == o)[0]
      if len(indices) > 0:
        grouped_paths[o] = np.array(self.paths[indices])
      else:
        print(f"Warning: No paths found in archive for order {o}.")
    return grouped_paths

  def get_paths_by_cycle(self, cycle_length: int) -> np.ndarray:
    indices = np.where(self.cycles == cycle_length)[0]
    return np.array(self.paths[indices])


def parse_args() -> argparse.Namespace:
  p = argparse.ArgumentParser(
      description="Build or inspect the GEODE master archive memmaps from a raw path archive."
  )
  p.add_argument(
      "-i", "--input",
      type=str,
      default=DEFAULT_INPUT,
      help=f"Input path archive (.zip or .txt). Default: {DEFAULT_INPUT}",
  )
  p.add_argument(
      "-o", "--output",
      type=str,
      default=DEFAULT_OUTPUT,
      help=f"Output master archive directory. Default: {DEFAULT_OUTPUT}",
  )
  p.add_argument(
      "-c", "--chunk-size",
      type=int,
      default=DEFAULT_CHUNK_SIZE,
      help=f"Chunk size for vectorized endpoint & cycle-order computation. Default: {DEFAULT_CHUNK_SIZE}",
  )
  p.add_argument(
      "--device",
      type=str,
      default=None,
      help="Compute device override ('cuda' or 'cpu'). Defaults to CUDA if available.",
  )
  p.add_argument(
      "-f", "--force",
      action="store_true",
      help="Rebuild master archive even if master_meta.json already exists.",
  )
  return p.parse_args()


def main() -> None:
  args = parse_args()
  meta_path = os.path.join(args.output, "master_meta.json")

  if args.force or not os.path.exists(meta_path):
    ArchiveProcessor.process_archive(
        args.input,
        output_dir=args.output,
        chunk_size=args.chunk_size,
        device=args.device,
    )
  else:
    print(f"Master archive already exists at '{args.output}' (pass --force to rebuild).\n")

  reader = MasterArchiveReader(args.output)
  reader.print_metadata()


if __name__ == "__main__":
  main()