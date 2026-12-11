# 2026 - copyright - all rights reserved - clayton thomas baber

import os
import io
import json
import zipfile
import shutil
import heapq
import numpy as np
import torch
from torch import tensor, float32, from_numpy
from torch.utils.data import Dataset, DataLoader, Sampler
from pytorch_lightning import LightningDataModule
from tqdm import tqdm
from collections import deque, defaultdict
from multiprocessing import Pool, cpu_count

from cube import Cube


# ==============================================================================
# BINARY CHUNK STORAGE SCHEMA (59 bytes per record)
# ==============================================================================
CHUNK_RECORD_DTYPE = np.dtype([
    ("state", "V54"),
    ("pen_dist", np.float32),
    ("raw_dist", np.uint8)
])
CHUNK_RECORD_SIZE = CHUNK_RECORD_DTYPE.itemsize


# ==============================================================================
# MODULE-LEVEL WORKER & STREAMING UTILITIES (Multiprocessing Safe)
# ==============================================================================

def _worker_process_chunk(args: tuple) -> tuple[str, int]:
    """
    Top-level worker function for parallel BFS expansion and chunk sorting.
    Processes a slice of paths into a local dictionary, packs into a structured
    numpy array, sorts in-place by state bytes, and writes to a binary chunk file.
    """
    chunk_id, paths_chunk, off_path_penalty, branch_depth_k, temp_dir = args
    chunk_path = os.path.join(temp_dir, f"chunk_{chunk_id:05d}.bin")

    local_table = {}  # state_bytes -> (penalized_d, raw_d)

    # Root solved state anchor
    solved_bytes = bytes(Cube.solved)
    local_table[solved_bytes] = (0.0, 0)

    for path in paths_chunk:
        cube = Cube()
        cube.reset()

        for i, action in enumerate(path, start=1):
            cube.act(action)
            state_bytes = bytes(cube.state)
            raw_d = i
            pen_d = float(raw_d)

            if state_bytes not in local_table or pen_d < local_table[state_bytes][0]:
                local_table[state_bytes] = (pen_d, raw_d)

            # Depth-k BFS Branching off-path
            frontier = deque([(cube.state, raw_d, 0)])
            while frontier:
                curr_state, base_raw_d, depth = frontier.popleft()
                if depth >= branch_depth_k:
                    continue

                temp_cube = Cube()
                temp_cube.setState(curr_state)

                for adj in temp_cube.getAdjacent():
                    adj_bytes = bytes(adj.state)
                    adj_depth = depth + 1
                    adj_raw_d = base_raw_d + adj_depth
                    additive_penalty = min(1.0, adj_depth * off_path_penalty)
                    adj_pen_d = float(base_raw_d + adj_depth + additive_penalty)

                    if adj_bytes not in local_table or adj_pen_d < local_table[adj_bytes][0]:
                        local_table[adj_bytes] = (adj_pen_d, adj_raw_d)
                        frontier.append((adj.state, base_raw_d, adj_depth))

    # Pack into structured contiguous array and sort lexicographically by state bytes
    num_records = len(local_table)
    records = np.empty(num_records, dtype=CHUNK_RECORD_DTYPE)
    for idx, (s_bytes, (pen_d, raw_d)) in enumerate(local_table.items()):
        records[idx] = (s_bytes, pen_d, raw_d)

    records.sort(order="state")
    records.tofile(chunk_path)

    del records
    del local_table
    return chunk_path, num_records


def _stream_chunk_records(filepath: str, buffer_records: int = 8192):
    """
    Generator yielding (state_bytes, pen_dist, raw_dist) from a sorted chunk file
    using buffered binary reads. Memory footprint is bounded by buffer_records * 59 bytes.
    """
    bytes_per_read = buffer_records * CHUNK_RECORD_SIZE
    with open(filepath, "rb") as f:
        while True:
            raw_bytes = f.read(bytes_per_read)
            if not raw_bytes:
                break
            batch = np.frombuffer(raw_bytes, dtype=CHUNK_RECORD_DTYPE)
            for item in batch:
                yield (item["state"].tobytes(), float(item["pen_dist"]), int(item["raw_dist"]))


# ==============================================================================
# 1. ARCHIVE PROCESSING & ORDER COMPUTATION (GPU-Chunked)
# ==============================================================================

class ArchiveProcessor:
    """
    Reads raw htm4.zip paths, steps endpoints via Cube class, calculates 
    permutation order (cycle length) in GPU chunks, and saves a master memmap index.
    """
    @staticmethod
    def process_archive(
        zip_filepath: str,
        output_dir: str = "master_archive_data",
        chunk_size: int = 50000,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        os.makedirs(output_dir, exist_ok=True)
        print(f"=== Processing Raw Archive: {zip_filepath} ===")

        paths = []
        with zipfile.ZipFile(zip_filepath, 'r') as zf:
            txt_files = [f for f in zf.namelist() if f.endswith('.txt') and not f.startswith('__MACOSX')]
            target_filename = txt_files[0] if txt_files else zf.namelist()[0]

            with zf.open(target_filename, 'r') as f:
                text_stream = io.TextIOWrapper(f, encoding='utf-8')
                for line in tqdm(text_stream, desc="Parsing path notation", unit="lines"):
                    line = line.strip()
                    if not line:
                        continue
                    actions = [line[i:i+2] for i in range(0, len(line), 2)]
                    path = [Cube.notation[action] for action in actions]
                    paths.append(path)

        paths_np = np.array(paths, dtype=np.uint8)
        num_paths, path_len = paths_np.shape
        print(f"Parsed {num_paths:,} paths of length {path_len}.")

        endpoints_np = np.zeros((num_paths, 54), dtype=np.uint8)
        for idx in tqdm(range(num_paths), desc="Computing path endpoints"):
            c = Cube()
            for act in paths_np[idx]:
                c.act(act)
            endpoints_np[idx] = c.state.copy()

        action_perms_gpu = torch.tensor(Cube.actions, device=device, dtype=torch.long)
        cycle_lengths = np.zeros(num_paths, dtype=np.int32)
        solved_state = torch.arange(54, device=device, dtype=torch.uint8)

        for start_idx in range(0, num_paths, chunk_size):
            end_idx = min(start_idx + chunk_size, num_paths)
            chunk_paths = torch.tensor(paths_np[start_idx:end_idx], device=device, dtype=torch.long)
            b_size = chunk_paths.shape[0]

            curr_perm = torch.arange(54, device=device, dtype=torch.long).unsqueeze(0).repeat(b_size, 1)
            for step in range(path_len):
                step_actions = chunk_paths[:, step]
                step_perms = action_perms_gpu[step_actions]
                curr_perm = curr_perm.gather(1, step_perms)

            states = solved_state.unsqueeze(0).repeat(b_size, 1)
            cycles = torch.zeros(b_size, device=device, dtype=torch.int32)
            active_mask = torch.ones(b_size, device=device, dtype=torch.bool)

            while active_mask.any():
                cycles[active_mask] += 1
                states[active_mask] = states[active_mask].gather(1, curr_perm[active_mask])
                is_solved = (states == solved_state.unsqueeze(0)).all(dim=1)
                active_mask = active_mask & (~is_solved)

            cycle_lengths[start_idx:end_idx] = cycles.cpu().numpy()

        print("Writing master memory-mapped index to disk...")
        paths_mmap = np.memmap(os.path.join(output_dir, "master_paths.dat"), dtype='uint8', mode='w+', shape=(num_paths, path_len))
        endpoints_mmap = np.memmap(os.path.join(output_dir, "master_endpoints.dat"), dtype='uint8', mode='w+', shape=(num_paths, 54))
        cycles_mmap = np.memmap(os.path.join(output_dir, "master_cycles.dat"), dtype='int32', mode='w+', shape=(num_paths,))

        paths_mmap[:] = paths_np[:]
        endpoints_mmap[:] = endpoints_np[:]
        cycles_mmap[:] = cycle_lengths[:]

        paths_mmap.flush()
        endpoints_mmap.flush()
        cycles_mmap.flush()

        unique_cycles, counts = np.unique(cycle_lengths, return_counts=True)
        meta = {
            "num_paths": num_paths,
            "path_len": path_len,
            "cycle_counts": {int(c): int(cnt) for c, cnt in zip(unique_cycles, counts)}
        }
        with open(os.path.join(output_dir, "master_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

        print(f"Done! Master archive distribution saved to {output_dir}\n")


class MasterArchiveReader:
    """Reader class to inspect master archive metadata and extract paths by order family."""
    def __init__(self, archive_dir: str = "master_archive_data"):
        with open(os.path.join(archive_dir, "master_meta.json"), "r") as f:
            self.meta = json.load(f)

        self.num_paths = self.meta["num_paths"]
        self.path_len = self.meta["path_len"]

        self.paths = np.memmap(os.path.join(archive_dir, "master_paths.dat"), dtype='uint8', mode='r', shape=(self.num_paths, self.path_len))
        self.endpoints = np.memmap(os.path.join(archive_dir, "master_endpoints.dat"), dtype='uint8', mode='r', shape=(self.num_paths, 54))
        self.cycles = np.memmap(os.path.join(archive_dir, "master_cycles.dat"), dtype='int32', mode='r', shape=(self.num_paths,))

    def print_metadata(self):
        print(f"Archive Total Paths: {self.num_paths:,}")
        print("Order (Cycle Length) Distribution:")
        for c, cnt in sorted(self.meta["cycle_counts"].items(), key=lambda x: int(x[0])):
            print(f"  Order {int(c):>3d}: {cnt:>8,} paths")

    def get_paths_by_order(self, order_filter: int | list[int] | None = None) -> dict[int, np.ndarray]:
        if order_filter is None:
            orders = [int(c) for c in self.meta["cycle_counts"].keys()]
        elif isinstance(order_filter, int):
            orders = [order_filter]
        else:
            orders = [int(o) for o in order_filter]

        orders = sorted(list(set(orders)))
        grouped_paths = {}
        for o in orders:
            indices = np.where(self.cycles == o)[0]
            if len(indices) > 0:
                grouped_paths[o] = np.array(self.paths[indices])
            else:
                print(f"Warning: No paths found in archive for order {o}.")
        return grouped_paths

    def get_paths_by_cycle(self, cycle_length: int) -> np.ndarray:
        indices = np.where(self.cycles == cycle_length)[0]
        return np.array(self.paths[indices])


# ==============================================================================
# 2. DATASET BUILDER (Chunked Map-Reduce with Bounded RAM)
# ==============================================================================

class DatasetBuilder:
    """
    Pipeline for generating global manifold distances across arbitrary group orders,
    fair quota allocation, two-tier diversity sampling, and train/val stratification.
    Uses chunked worker multiprocessing and an external k-way merge to strictly bound RAM.
    """
    def __init__(self, archive_dir: str = "master_archive_data"):
        self.reader = MasterArchiveReader(archive_dir)

    def build_dataset(
        self,
        output_dir: str = "precomputed_rubiks_data",
        num_select: int | dict[int, int] = 1000,
        order_filter: int | list[int] | None = None,
        cycle_filter: int | None = None,
        max_shared_prefix: int = 3,
        prefix_decay: float = 0.85,
        train_split: float = 0.9,
        shift_offsets: list[int] | None = None,
        transform_indices: list[int] | None = None,
        off_path_penalty: float = 0.1,
        branch_depth_k: int = 2,
        target_num_meta_groups: int = 5,
        anchors: list[int] = [0, 1, 2, 3],
        extra_master_endpoints_ratio: float = 1.0,
        num_workers: int | None = None,
        ram_limit_gb: float = 4.0,
        paths_per_chunk: int | None = None,
        random_seed: int | None = 42
    ):
        os.makedirs(output_dir, exist_ok=True)
        print(f"\n=== Building Dataset in {output_dir} ===")

        if cycle_filter is not None and order_filter is None:
            order_filter = cycle_filter

        # 1. Fetch available candidate paths grouped by order family
        order_groups = self.reader.get_paths_by_order(order_filter)
        if not order_groups:
            raise ValueError(f"No paths found matching order_filter={order_filter}.")

        raw_counts = {o: len(paths) for o, paths in order_groups.items()}

        # 2. Compute per-order quotas via max-min fair allocation
        if isinstance(num_select, dict):
            quotas = {o: min(raw_counts.get(o, 0), num_select.get(o, 0)) for o in order_groups}
        else:
            quotas = self._allocate_quotas(raw_counts, want=num_select)

        print("\nPer-Order Selection Quotas:")
        for o, q in quotas.items():
            print(f"  Order {o:>3d}: Target {q:>5,} | Available {raw_counts[o]:>6,}")

        # 3. Two-Tier Diversity: Trie Filtering with Seeded FPS Fallback
        selected_seed_list = []
        for o, candidate_paths in order_groups.items():
            order_quota = quotas.get(o, 0)
            if order_quota <= 0:
                continue

            accepted, rejected = self._filter_trie_prefixes_with_rejected(
                candidate_paths, max_shared_prefix=max_shared_prefix
            )

            if len(accepted) >= order_quota:
                chosen = self._run_seeded_fps(
                    accepted,
                    num_select=order_quota,
                    prefix_decay=prefix_decay,
                    random_seed=random_seed
                )
            else:
                deficit = order_quota - len(accepted)
                print(f"  Order {o:>3d}: Trie yielded {len(accepted)} / {order_quota}. Harvesting {deficit} via seeded FPS from rejected pool.")
                fallback = self._run_seeded_fps(
                    rejected,
                    num_select=deficit,
                    initial_seeds=accepted,
                    prefix_decay=prefix_decay,
                    random_seed=random_seed
                )
                chosen = np.vstack([accepted, fallback]) if len(accepted) > 0 else fallback

            selected_seed_list.append(chosen)

        if not selected_seed_list:
            raise ValueError("No seed paths were selected across the specified orders.")

        selected_paths = np.vstack(selected_seed_list)
        print(f"\nTotal stratified seed paths selected: {len(selected_paths):,}")

        # 4. Global Orbit Expansion (Shifts, Actions, and Inversions)
        resolved_shifts = shift_offsets if shift_offsets is not None else [0]
        shifted_paths = self._apply_cyclic_shifts(selected_paths, resolved_shifts)

        action_transforms = np.array(Cube.action_transforms, dtype=np.uint8)
        resolved_transforms = transform_indices if transform_indices is not None else list(range(48))
        transformed_paths = self._apply_action_transformations(
            shifted_paths, action_transforms, resolved_transforms
        )
        all_expanded_paths = self._apply_reversed_antiactions(transformed_paths)
        all_expanded_paths = np.unique(all_expanded_paths, axis=0)
        num_paths = len(all_expanded_paths)
        print(f"Total fully expanded unique global paths: {num_paths:,}")

        # 5. Compute Path Endpoints and Train/Val Path Partitioning
        print("\nComputing endpoints and partitioning train/val paths...")
        path_endpoints = np.zeros((num_paths, 54), dtype=np.uint8)
        for idx, p in enumerate(tqdm(all_expanded_paths, desc="Path endpoints", unit="path")):
            c = Cube()
            for act in p:
                c.act(act)
            path_endpoints[idx] = c.state.copy()

        if random_seed is not None:
            np.random.seed(random_seed)

        shuffled_path_indices = np.random.permutation(num_paths)
        split_idx = int(num_paths * train_split)

        train_path_indices = set(shuffled_path_indices[:split_idx])
        val_path_indices = set(shuffled_path_indices[split_idx:])
        print(f"Split {num_paths:,} paths -> Train: {len(train_path_indices):,}, Val: {len(val_path_indices):,}")

        # Save training endpoints memory map
        train_endpoints = path_endpoints[sorted(list(train_path_indices))]
        ep_path = os.path.join(output_dir, "train_endpoints.dat")
        ep_mmap = np.memmap(ep_path, dtype='uint8', mode='w+', shape=train_endpoints.shape)
        ep_mmap[:] = train_endpoints[:]
        ep_mmap.flush()

        # 5b. Construct Smoothing Endpoints Pool (Solved + Train Endpoints + Master Endpoints)
        print(f"\nConstructing smoothing endpoints pool (multiplier: {extra_master_endpoints_ratio}x)...")
        solved_state = np.array(Cube.solved, dtype=np.uint8).reshape(1, 54)
        num_train_ep = len(train_endpoints)
        num_extra_master = int(num_train_ep * max(0.0, extra_master_endpoints_ratio))

        extra_endpoints_list = []
        if num_extra_master > 0 and self.reader.num_paths > 0:
            replace = (num_extra_master > self.reader.num_paths)
            sampled_master_idxs = np.random.choice(self.reader.num_paths, size=num_extra_master, replace=replace)
            extra_endpoints = np.array(self.reader.endpoints[sampled_master_idxs], dtype=np.uint8)
            extra_endpoints_list.append(extra_endpoints)

        all_smoothing_candidates = np.vstack([solved_state, train_endpoints] + extra_endpoints_list)
        unique_smoothing_pool = np.unique(all_smoothing_candidates, axis=0)

        smooth_ep_path = os.path.join(output_dir, "smoothing_endpoints.dat")
        smooth_mmap = np.memmap(smooth_ep_path, dtype='uint8', mode='w+', shape=unique_smoothing_pool.shape)
        smooth_mmap[:] = unique_smoothing_pool[:]
        smooth_mmap.flush()
        print(f"Saved {len(unique_smoothing_pool):,} unique smoothing endpoints to {smooth_ep_path} ({unique_smoothing_pool.nbytes / (1024**2):.2f} MB).")

        # Collect validation path state signatures (low RAM: only path states, not BFS expansions)
        val_state_bytes = set()
        for i in val_path_indices:
            for s_bytes in self._get_path_states(all_expanded_paths[i]):
                val_state_bytes.add(s_bytes)
        print(f"Validation paths anchor set: {len(val_state_bytes):,} on-path states tracked for disjoint splitting.")

        # 6. Map Phase: Chunked Multiprocessing BFS Expansion
        workers = num_workers or min(cpu_count() or 4, 16)
        if paths_per_chunk is None:
            ram_per_worker_mb = (ram_limit_gb * 1024) / max(1, workers)
            paths_per_chunk = int(np.clip(ram_per_worker_mb * 50, a_min=50, a_max=800))

        temp_chunks_dir = os.path.join(output_dir, "temp_chunks")
        os.makedirs(temp_chunks_dir, exist_ok=True)

        path_batches = [
            all_expanded_paths[i : i + paths_per_chunk]
            for i in range(0, num_paths, paths_per_chunk)
        ]
        tasks = [
            (chunk_id, batch, off_path_penalty, branch_depth_k, temp_chunks_dir)
            for chunk_id, batch in enumerate(path_batches)
        ]

        print("\n" + "=" * 65)
        print(f"MAP PHASE: {len(tasks)} chunks across {workers} workers (Batch size: {paths_per_chunk} paths)")
        print(f"Memory Budget: {ram_limit_gb:.1f} GB total (~{ram_limit_gb / workers:.2f} GB/worker)")
        print("=" * 65)

        with Pool(processes=workers) as pool:
            results = list(tqdm(
                pool.imap_unordered(_worker_process_chunk, tasks),
                total=len(tasks),
                desc="Map BFS Chunks",
                unit="chunk"
            ))

        chunk_files = [r[0] for r in results]
        total_raw_records = sum(r[1] for r in results)
        print(f"Map phase completed: {total_raw_records:,} raw records written to {len(chunk_files)} chunk files.")

        # 7. Reduce Phase: Streaming K-Way Merge & Disjoint Split to Disk
        print("\n" + "=" * 65)
        print("REDUCE PHASE: Streaming K-way external merge & dataset stratification")
        print("=" * 65)

        train_dir = os.path.join(output_dir, "train")
        val_dir = os.path.join(output_dir, "val")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(val_dir, exist_ok=True)

        train_counts, val_counts, raw_dist_counts = self._stream_merge_to_disk(
            chunk_files=chunk_files,
            train_dir=train_dir,
            val_dir=val_dir,
            val_state_bytes=val_state_bytes,
            anchors=set(anchors),
            total_estimated=total_raw_records
        )

        shutil.rmtree(temp_chunks_dir, ignore_errors=True)

        # 8. Contiguous Smooth Meta-Grouping
        print("\nConstructing Meta-Group Bins for Training Set...")
        meta_groups = self._pack_meta_groups(raw_dist_counts, target_num_bins=target_num_meta_groups)

        raw_to_group = {}
        for g_idx, group in enumerate(meta_groups):
            for d in group["raw_distances"]:
                raw_to_group[d] = g_idx

        num_classes = int(max(raw_dist_counts.keys())) + 1
        group_lut = np.zeros(num_classes, dtype=np.int32)
        for d, g_idx in raw_to_group.items():
            group_lut[d] = g_idx

        train_raw_mmap = np.memmap(
            os.path.join(train_dir, "raw_targets.dat"), dtype=np.int32, mode="r", shape=(train_counts,)
        )
        train_meta_mmap = np.memmap(
            os.path.join(train_dir, "meta_groups.dat"), dtype=np.int32, mode="w+", shape=(train_counts,)
        )

        MAP_CHUNK_SIZE = 1_000_000
        for start_i in range(0, train_counts, MAP_CHUNK_SIZE):
            end_i = min(start_i + MAP_CHUNK_SIZE, train_counts)
            train_meta_mmap[start_i:end_i] = group_lut[train_raw_mmap[start_i:end_i]]
        train_meta_mmap.flush()

        # 9. Compute Effective Class and Meta-Group Weights
        meta_group_counts = np.array([g["total_count"] for g in meta_groups], dtype=np.float32)
        meta_group_weights = meta_group_counts.sum() / (len(meta_groups) * meta_group_counts)

        class_weights = np.zeros(num_classes, dtype=np.float32)
        for g in meta_groups:
            group_total = float(g["total_count"])
            for d in g["raw_distances"]:
                count_d = max(raw_dist_counts.get(d, 0), 1)
                class_weights[d] = group_total / count_d

        class_weights = np.sqrt(class_weights)
        class_weights = np.clip(class_weights, a_min=0.1, a_max=20.0)
        active_mask = class_weights > 0
        if active_mask.any():
            class_weights[active_mask] /= class_weights[active_mask].mean()

        print("\n" + "=" * 60)
        print("RAW DISTANCE COUNTS (Training Set):")
        for d in sorted(raw_dist_counts.keys()):
            print(f"  Distance {d:>2d}: {raw_dist_counts[d]:>8,} samples")

        print("\nMETA-GROUPS DISTANCE BINS & GROUP COUNTS:")
        for g_idx, group in enumerate(meta_groups):
            d_list = sorted(group["raw_distances"])
            print(f"  Group {g_idx}: Bins {d_list} -> Total Count: {group['total_count']:>8,} | Weight: {meta_group_weights[g_idx]:.4f}")
        print("=" * 60 + "\n")

        # 10. Write Metadata Headers
        with open(os.path.join(train_dir, "metadata.json"), "w") as f:
            json.dump({"num_samples": train_counts}, f, indent=2)

        with open(os.path.join(val_dir, "metadata.json"), "w") as f:
            json.dump({"num_samples": val_counts}, f, indent=2)

        dataset_meta = {
            "num_train_samples": train_counts,
            "num_val_samples": val_counts,
            "num_train_endpoints": len(train_endpoints),
            "num_smoothing_endpoints": len(unique_smoothing_pool),
            "raw_distance_counts": raw_dist_counts,
            "meta_groups": meta_groups,
            "meta_group_weights": meta_group_weights.tolist(),
            "class_weights": class_weights.tolist(),
            "num_classes": num_classes
        }
        with open(os.path.join(output_dir, "dataset_meta.json"), "w") as f:
            json.dump(dataset_meta, f, indent=2)

        print(f"=== Dataset Pipeline Completed: {train_counts:,} Train | {val_counts:,} Val ===\n")

    def _stream_merge_to_disk(
        self,
        chunk_files: list[str],
        train_dir: str,
        val_dir: str,
        val_state_bytes: set[bytes],
        anchors: set[int],
        total_estimated: int,
        write_buffer_size: int = 16384
    ) -> tuple[int, int, dict[int, int]]:
        streams = [_stream_chunk_records(path) for path in chunk_files]
        merged_stream = heapq.merge(*streams, key=lambda rec: rec[0])

        f_tr_in = open(os.path.join(train_dir, "inputs.dat"), "wb")
        f_tr_tgt = open(os.path.join(train_dir, "targets.dat"), "wb")
        f_tr_raw = open(os.path.join(train_dir, "raw_targets.dat"), "wb")

        f_va_in = open(os.path.join(val_dir, "inputs.dat"), "wb")
        f_va_tgt = open(os.path.join(val_dir, "targets.dat"), "wb")
        f_va_raw = open(os.path.join(val_dir, "raw_targets.dat"), "wb")

        tr_in_buf = np.empty((write_buffer_size, 54), dtype=np.uint8)
        tr_tgt_buf = np.empty(write_buffer_size, dtype=np.float32)
        tr_raw_buf = np.empty(write_buffer_size, dtype=np.int32)
        tr_ptr = 0

        va_in_buf = np.empty((write_buffer_size, 54), dtype=np.uint8)
        va_tgt_buf = np.empty(write_buffer_size, dtype=np.float32)
        va_raw_buf = np.empty(write_buffer_size, dtype=np.int32)
        va_ptr = 0

        train_total = 0
        val_total = 0
        raw_dist_counts = defaultdict(int)

        current_state = None
        best_pen_d = None
        best_raw_d = None

        pbar = tqdm(total=total_estimated, desc="Reduce & Stream Merge", unit="records")

        def emit_record(s_bytes, pen_d, raw_d):
            nonlocal tr_ptr, va_ptr, train_total, val_total
            state_arr = np.frombuffer(s_bytes, dtype=np.uint8)

            is_anchor = (raw_d in anchors)
            is_val = (s_bytes in val_state_bytes)

            if is_anchor or not is_val:
                tr_in_buf[tr_ptr] = state_arr
                tr_tgt_buf[tr_ptr] = pen_d
                tr_raw_buf[tr_ptr] = raw_d
                tr_ptr += 1
                train_total += 1
                raw_dist_counts[raw_d] += 1

                if tr_ptr >= write_buffer_size:
                    tr_in_buf.tofile(f_tr_in)
                    tr_tgt_buf.tofile(f_tr_tgt)
                    tr_raw_buf.tofile(f_tr_raw)
                    tr_ptr = 0

            if is_anchor or is_val:
                va_in_buf[va_ptr] = state_arr
                va_tgt_buf[va_ptr] = pen_d
                va_raw_buf[va_ptr] = raw_d
                va_ptr += 1
                val_total += 1

                if va_ptr >= write_buffer_size:
                    va_in_buf.tofile(f_va_in)
                    va_tgt_buf.tofile(f_va_tgt)
                    va_raw_buf.tofile(f_va_raw)
                    va_ptr = 0

        for state_bytes, pen_d, raw_d in merged_stream:
            pbar.update(1)
            if state_bytes != current_state:
                if current_state is not None:
                    emit_record(current_state, best_pen_d, best_raw_d)
                current_state = state_bytes
                best_pen_d = pen_d
                best_raw_d = raw_d
            else:
                if pen_d < best_pen_d:
                    best_pen_d = pen_d
                    best_raw_d = raw_d

        if current_state is not None:
            emit_record(current_state, best_pen_d, best_raw_d)

        if tr_ptr > 0:
            tr_in_buf[:tr_ptr].tofile(f_tr_in)
            tr_tgt_buf[:tr_ptr].tofile(f_tr_tgt)
            tr_raw_buf[:tr_ptr].tofile(f_tr_raw)

        if va_ptr > 0:
            va_in_buf[:va_ptr].tofile(f_va_in)
            va_tgt_buf[:va_ptr].tofile(f_va_tgt)
            va_raw_buf[:va_ptr].tofile(f_va_raw)

        f_tr_in.close()
        f_tr_tgt.close()
        f_tr_raw.close()
        f_va_in.close()
        f_va_tgt.close()
        f_va_raw.close()
        pbar.close()

        return train_total, val_total, dict(raw_dist_counts)

    def _allocate_quotas(self, has: dict[int, int], want: int) -> dict[int, int]:
        target = min(want, sum(has.values()))
        sorted_items = sorted(has.items(), key=lambda x: x[1])
        counts = {k: 0 for k in has}

        remaining_budget = target
        for i, (k, available) in enumerate(sorted_items):
            if remaining_budget <= 0:
                break
            remaining_families = len(sorted_items) - i
            fair_share = (remaining_budget + remaining_families - 1) // remaining_families
            take = min(available, fair_share)
            counts[k] = take
            remaining_budget -= take

        return counts

    def _filter_trie_prefixes_with_rejected(
        self,
        paths: np.ndarray,
        max_shared_prefix: int,
        max_paths_per_prefix: int = 1,
    ) -> tuple[np.ndarray, np.ndarray]:
        prefix_counts = {}
        accepted_indices = []
        rejected_indices = []

        for idx, path in enumerate(paths):
            prefix = tuple(path[:max_shared_prefix])
            count = prefix_counts.get(prefix, 0)
            if count < max_paths_per_prefix:
                prefix_counts[prefix] = count + 1
                accepted_indices.append(idx)
            else:
                rejected_indices.append(idx)

        accepted = paths[accepted_indices] if accepted_indices else np.empty((0, paths.shape[1]), dtype=paths.dtype)
        rejected = paths[rejected_indices] if rejected_indices else np.empty((0, paths.shape[1]), dtype=paths.dtype)
        return accepted, rejected

    def _run_seeded_fps(
        self,
        candidates: np.ndarray,
        num_select: int,
        initial_seeds: np.ndarray | None = None,
        prefix_decay: float = 0.85,
        random_seed: int | None = 42
    ) -> np.ndarray:
        num_candidates, path_length = candidates.shape
        if num_candidates == 0 or num_select <= 0:
            return np.empty((0, path_length), dtype=candidates.dtype)

        num_select = min(num_select, num_candidates)
        weights = (prefix_decay ** np.arange(path_length, dtype=np.float32))

        if initial_seeds is not None and len(initial_seeds) > 0:
            min_distances = np.full(num_candidates, np.inf, dtype=np.float32)
            for seed in initial_seeds:
                d = np.sum((candidates != seed) * weights, axis=1)
                min_distances = np.minimum(min_distances, d)
            first_idx = int(np.argmax(min_distances))
            selected_indices = [first_idx]
        else:
            rng = np.random.default_rng(random_seed)
            first_idx = int(rng.integers(0, num_candidates))
            selected_indices = [first_idx]
            mismatches = (candidates != candidates[first_idx])
            min_distances = np.sum(mismatches * weights, axis=1)

        for _ in range(1, num_select):
            next_idx = int(np.argmax(min_distances))
            selected_indices.append(next_idx)

            mismatches = (candidates != candidates[next_idx])
            distances_to_latest = np.sum(mismatches * weights, axis=1)
            min_distances = np.minimum(min_distances, distances_to_latest)

        return candidates[selected_indices]

    def _apply_cyclic_shifts(self, paths: np.ndarray, shift_offsets: list[int]) -> np.ndarray:
        path_len = paths.shape[1]
        valid_shifts = list(dict.fromkeys([offset % path_len for offset in shift_offsets]))
        shifts = [np.roll(paths, -offset, axis=1) for offset in valid_shifts]
        return np.vstack(shifts)

    def _apply_action_transformations(
        self, paths: np.ndarray, transform_table: np.ndarray, transform_indices: list[int]
    ) -> np.ndarray:
        transformed_list = [transform_table[t, paths] for t in transform_indices]
        return np.vstack(transformed_list)

    def _apply_reversed_antiactions(self, paths: np.ndarray) -> np.ndarray:
        antiaction_map = np.array(Cube.anti_actions, dtype=paths.dtype)
        reversed_paths = antiaction_map[np.flip(paths, axis=1)]
        return np.vstack((paths, reversed_paths))

    def _get_path_states(self, path: np.ndarray) -> list[bytes]:
        cube = Cube()
        cube.reset()
        states = [bytes(cube.state)]
        for action in path:
            cube.act(action)
            states.append(bytes(cube.state))
        return states

    def _pack_meta_groups(self, raw_counts: dict[int, int], target_num_bins: int) -> list[dict]:
        sorted_distances = sorted(raw_counts.keys())
        chunks = np.array_split(sorted_distances, target_num_bins)

        bins = []
        for chunk in chunks:
            if len(chunk) == 0:
                continue
            dist_list = [int(d) for d in chunk]
            total_cnt = sum(raw_counts[d] for d in dist_list)
            bins.append({
                "raw_distances": dist_list,
                "total_count": total_cnt
            })

        return bins


# ==============================================================================
# 3. STRATIFIED SAMPLER & MMAP DATASET
# ==============================================================================

class StratifiedMetaGroupSampler(Sampler):
    """
    Probabilistic sampler that samples indices based on meta-group balance,
    guaranteeing uniform representation across non-contiguous distance meta-groups.
    """
    def __init__(self, meta_group_ids: np.ndarray, batch_size: int):
        self.meta_group_ids = meta_group_ids
        self.batch_size = batch_size
        self.num_samples = len(meta_group_ids)

        self.group_indices = {}
        unique_groups = np.unique(meta_group_ids)
        for g_id in unique_groups:
            self.group_indices[g_id] = np.where(meta_group_ids == g_id)[0]

        self.num_groups = len(unique_groups)

    def __iter__(self):
        sampled_indices = []
        samples_per_group = self.batch_size // self.num_groups

        shuffled_groups = {g_id: np.random.permutation(indices) for g_id, indices in self.group_indices.items()}
        group_ptrs = {g_id: 0 for g_id in self.group_indices}

        num_batches = self.num_samples // self.batch_size

        for _ in range(num_batches):
            batch_idxs = []
            for g_id in shuffled_groups:
                ptr = group_ptrs[g_id]
                g_idxs = shuffled_groups[g_id]

                if ptr + samples_per_group > len(g_idxs):
                    shuffled_groups[g_id] = np.random.permutation(self.group_indices[g_id])
                    ptr = 0

                batch_idxs.extend(g_idxs[ptr : ptr + samples_per_group])
                group_ptrs[g_id] = ptr + samples_per_group

            np.random.shuffle(batch_idxs)
            sampled_indices.extend(batch_idxs)

        return iter(sampled_indices)

    def __len__(self):
        return (self.num_samples // self.batch_size) * self.batch_size


class RubikMmapDataset(Dataset):
    """Zero-RAM PyTorch Dataset reading from numpy memmaps with dynamic target transformation."""
    def __init__(
        self,
        subset_dir: str,
        input_type: str = "onehot",
        target_type: str = "gaussian",
        num_classes: int = 22,
        sigma: float = 1.0
    ):
        meta_path = os.path.join(subset_dir, "metadata.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata not found in {subset_dir}.")

        with open(meta_path, "r") as f:
            meta = json.load(f)

        self.num_samples = meta['num_samples']
        self.target_type = target_type
        self.num_classes = num_classes
        self.sigma = sigma
        self.subset_dir = subset_dir

        self.input_type = input_type
        if self.input_type == "onehot":
            self.lookup_map = np.eye(6, dtype=np.float32)
        elif self.input_type == "orthogonal":
            self.lookup_map = np.array(Cube.orthogonal_map, dtype=np.float32)
        else:
            raise ValueError(f"Invalid input_type '{input_type}'. Expected 'onehot' or 'orthogonal'.")

        self.inputs = np.memmap(os.path.join(subset_dir, "inputs.dat"), dtype='uint8', mode='r', shape=(self.num_samples, 54))
        self.targets = np.memmap(os.path.join(subset_dir, "targets.dat"), dtype='float32', mode='r', shape=(self.num_samples,))
        self.raw_targets = np.memmap(os.path.join(subset_dir, "raw_targets.dat"), dtype='int32', mode='r', shape=(self.num_samples,))

        meta_groups_path = os.path.join(subset_dir, "meta_groups.dat")
        if os.path.exists(meta_groups_path):
            self.meta_groups = np.memmap(meta_groups_path, dtype='int32', mode='r', shape=(self.num_samples,))
        else:
            self.meta_groups = None

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        state_ints = self.inputs[idx]
        color_indices = state_ints // 9

        x_tensor = from_numpy(self.lookup_map[color_indices].ravel())
        penalized_d = float(self.targets[idx])

        if self.target_type == "gaussian":
            bins = np.arange(self.num_classes, dtype=np.float32)
            y_target = np.exp(-0.5 * ((bins - penalized_d) / self.sigma) ** 2)
            y_target /= (y_target.sum() + 1e-8)
            y_tensor = from_numpy(y_target.astype(np.float32))

        elif self.target_type == "ordinal":
            bins = np.arange(self.num_classes, dtype=np.float32)
            y_target = (penalized_d >= bins).astype(np.float32)
            y_tensor = from_numpy(y_target)

        elif self.target_type == "onehot":
            class_idx = int(np.clip(np.round(penalized_d), 0, self.num_classes - 1))
            y_target = np.zeros(self.num_classes, dtype=np.float32)
            y_target[class_idx] = 1.0
            y_tensor = from_numpy(y_target)

        else:  # "scalar"
            y_tensor = tensor(penalized_d, dtype=float32)

        return x_tensor, y_tensor


# ==============================================================================
# 4. PYTORCH LIGHTNING DATAMODULE
# ==============================================================================

class RubikDataModule(LightningDataModule):
    """Lightning DataModule with stratified meta-group sampling and online rotations."""
    def __init__(
        self,
        data_dir: str = "precomputed_rubiks_data",
        input_type: str = "onehot",
        target_type: str = "gaussian",
        num_classes: int = 22,
        batch_size: int = 1024,
        num_workers: int = 4,
        enable_online_rotations: bool = True
    ):
        super().__init__()
        self.data_dir = data_dir
        self.input_type = input_type
        self.target_type = target_type
        self.num_classes = num_classes
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.enable_online_rotations = enable_online_rotations
        self.rotation_permutations = torch.tensor(Cube.rotations, dtype=torch.long)

        self.feat_dim = 3 if self.input_type == "orthogonal" else 6
        self.input_dim = 54 * self.feat_dim

        meta_json_path = os.path.join(data_dir, "dataset_meta.json")
        if os.path.exists(meta_json_path):
            with open(meta_json_path, "r") as f:
                meta = json.load(f)
            self.class_weights = torch.tensor(meta["class_weights"], dtype=torch.float32)
            self.meta_group_weights = torch.tensor(meta["meta_group_weights"], dtype=torch.float32)
        else:
            self.class_weights = None
            self.meta_group_weights = None

    def setup(self, stage=None):
        self.train_ds = RubikMmapDataset(
            os.path.join(self.data_dir, "train"),
            input_type=self.input_type,
            target_type=self.target_type,
            num_classes=self.num_classes
        )
        self.val_ds = RubikMmapDataset(
            os.path.join(self.data_dir, "val"),
            input_type=self.input_type,
            target_type=self.target_type,
            num_classes=self.num_classes
        )

    def collate_fn_train(self, batch):
        inputs, targets = zip(*batch)
        x = torch.stack(inputs)
        y = torch.stack(targets)

        if self.enable_online_rotations:
            batch_size = x.shape[0]
            rand_rot_indices = torch.randint(0, 24, (batch_size,))
            x_reshaped = x.view(batch_size, 54, self.feat_dim)

            rot_perms = self.rotation_permutations[rand_rot_indices]
            x_rotated = torch.gather(x_reshaped, 1, rot_perms.unsqueeze(-1).expand(-1, -1, self.feat_dim))
            x = x_rotated.reshape(batch_size, self.input_dim)

        return x, y

    def collate_fn_val(self, batch):
        inputs, targets = zip(*batch)
        return torch.stack(inputs), torch.stack(targets)

    def train_dataloader(self):
        if self.train_ds.meta_groups is not None:
            sampler = StratifiedMetaGroupSampler(self.train_ds.meta_groups, batch_size=self.batch_size)
            return DataLoader(
                self.train_ds,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=self.num_workers,
                pin_memory=True,
                persistent_workers=(self.num_workers > 0),
                collate_fn=self.collate_fn_train
            )
        else:
            return DataLoader(
                self.train_ds,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=self.num_workers,
                pin_memory=True,
                persistent_workers=(self.num_workers > 0),
                collate_fn=self.collate_fn_train
            )

    def val_dataloader(self):
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=(self.num_workers > 0),
            collate_fn=self.collate_fn_val
        )


# ==============================================================================
# 5. PIPELINE EXECUTION ENTRYPOINT
# ==============================================================================

if __name__ == "__main__":
    ARCHIVE_PATH = "assets/htm4.zip"
    MASTER_DIR = "data/master_archive_data"
    DATASET_DIR = "data/precomputed_rubiks_data"

    if not os.path.exists(os.path.join(MASTER_DIR, "master_meta.json")):
        ArchiveProcessor.process_archive(ARCHIVE_PATH, output_dir=MASTER_DIR, chunk_size=50000)

    reader = MasterArchiveReader(MASTER_DIR)
    reader.print_metadata()

    builder = DatasetBuilder(MASTER_DIR)
    builder.build_dataset(
        output_dir=DATASET_DIR,
        order_filter=[21, 3, 2, 63],
        num_select=10,
        max_shared_prefix=3,
        shift_offsets=[0],
        transform_indices=list(range(48)),
        off_path_penalty=0.1,
        branch_depth_k=2,
        target_num_meta_groups=5,
        extra_master_endpoints_ratio=1.0,
        num_workers=4,
        ram_limit_gb=4.0,
        paths_per_chunk=None,
        random_seed=42
    )

    dm = RubikDataModule(
        data_dir=DATASET_DIR,
        input_type="onehot",
        target_type="onehot",
        batch_size=768,
        num_workers=0,
        num_classes=23,
        enable_online_rotations=False
    )
    dm.setup()

    print(f"Train dataset size: {len(dm.train_ds):,} states")
    print(f"Val dataset size:   {len(dm.val_ds):,} states")

    x_tr, y_tr = dm.train_ds[13]
    x_va, y_val = dm.val_ds[13]

    print(f"\n--- Train Sample [13] ---")
    print(f"Input Tensor Shape:  {x_tr.shape} (Expected: {dm.input_dim})")
    print(f"Input Value:\n{x_tr}")
    print(f"Target Tensor Shape: {y_tr.shape}")
    print(f"Target Value:\n{y_tr}")

    if dm.class_weights is not None:
        print(f"\nClass Weights Loaded (Shape {dm.class_weights.shape}):")
        print(dm.class_weights)

    del dm, builder, reader