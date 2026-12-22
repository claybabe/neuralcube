# neuralcube

<p align="center">
  <img src="assets/GEODE.jpg" alt="GEODE — Geodesic Eikonal Orbit-Distributional Equivariance" width="680">
</p>

**neuralcube** is a neural-network Rubik's Cube distance predictor, modular search solver, and GPU-accelerated interactive telemetry visualizer built in PyTorch and ModernGL.

Instead of relying on hand-crafted human algorithms or multi-gigabyte precomputed BFS datasets, **neuralcube** trains a lightweight 14.3M-parameter neural network directly on group-theoretic symmetries and exact shortest-path geodesics (**GEODE**), then pairs it with fast batched GPU search (`bi_beam`, `beam`, `astar`) to solve random scrambles, God's-number distance-20 antipodes, and arbitrary start-to-target configurations ($S \to T$) in ~1 second.

> **Pretrained model included:** A compact FP16-shrunk GEODE model (`~27.5 MiB`) is included directly in the repository at `trained_models/GEODE_full_geode_onehot_20261219_021424/last_shrunk.pt` so you can launch the interactive simulator or run benchmarks right after cloning.

---

## GEODE Overview

**GEODE** (*Geodesic Eikonal Orbit-Distributional Equivariance*) learns both a **21-class exact Half-Turn Metric (HTM) distance distribution** $P(d \mid s)$ for $d \in \{0, \dots, 20\}$ and an **18-move equivariant descent policy** $\pi(a \mid s)$ from raw `(54,)` sticker permutations.

### Representation & Architecture
Each cube state is encoded as its 54-sticker color matrix $Q \in \mathbb{R}^{54 \times 6}$ and projected to the strict upper triangle of the pairwise Gram matrix $G = Q Q^\top$ (`1,431` binary same-color pair indicators). This representation is inherently invariant to global color relabeling and transforms cleanly by index permutation under all 48 cube symmetries. The reference `mlp_v1` backbone (`1431 -> 4096 -> 2048`) splits into the distance head (`21` logits) and descent policy head (`18` logits).

### The Five Pillars
1. **Subpath-Optimality Reservoir & Auto-Depth Curriculum:** Loads ~1.13M exact distance-20 paths (`htm4.zip`, ~21 MiB in VRAM) and samples random $O_h$ transforms, $\mathbb{Z}_2$ inversions, and contiguous subwords on GPU with zero disk I/O. Every contiguous subword of an optimal geodesic is itself guaranteed optimal, giving exact ground-truth labels across depths $0 \dots 20$ alongside an adaptive per-depth loss curriculum and descent-cone policy supervision.
2. **48-Fold $O_h$ Symmetry Equivariance:** Enforces distance invariance and action-conjugated policy equivariance across the full octahedral symmetry group $O_h$ (24 proper rotations $SO(3)$ plus 24 mirror reflections) via $\gamma$-blended KL consistency in FP32.
3. **Distributional Lipschitz Chains & Triangle Cones:** Rolls out non-backtracking random walks rooted across solved, mid-geodesic, and outer-shell states, constraining step-to-step CDF shifts via 1D Wasserstein-1 smoothness ($\vert{}d(s') - d(s)\vert{} \le 1$) and exact triangle-inequality cones $[\vert{}d_0 - m\vert{}, \min(20, d_0 + m)]$.
4. **One-Sided Distributional Bellman Descent ($\text{Bellman}^+$):** Uses a lagged EMA target network ($\theta^-$) over alternating left ($a \circ S$) and right ($S \circ a$) Cayley neighborhoods to suppress false local minima (sinks) in off-geodesic regions of the cube graph.
5. **Adaptive Ratio Scheduling & One-Sided PCGrad:** Dynamically balances auxiliary regularizers against supervised geodesic cross-entropy using bias-corrected EMAs with gradient-preserving scalar caps, and projects conflicting regularizer gradients onto the normal plane of the supervised geodesic gradient.

### Arbitrary Destination Solving ($S \to T$)
Because right-acting face turns commute with left-multiplication in the Rubik's Cube group,

$$(T^{-1} \circ S) \circ M = e \iff S \circ M = T,$$

a single network trained strictly "back to solved" becomes a universal heuristic for **any** reachable target state $T$. Precomputing $T^{-1}$ (`TargetFrame`) and remapping candidate batches via `T_inv[states]` preserves both exact HTM distance and policy move alignment—enabling arbitrary target solving, reverse solving, and meet-in-the-middle bidirectional search with negligible overhead.

---

## Benchmark Highlights

Evaluated with the included FP16-shrunk Run #2 model (`mlp_v1`, 14.3M params, `27.5 MiB`) using 4-view $O_h$ subgroup consensus (`sym_views=4`), canonical opposite-face pruning, and **no endgame table** (`target_shell=0`) on a single NVIDIA RTX 2080 Super:

| Suite (`N = 10,000`) | Solver | Solved | Mean Moves | Median | P95 | Min | Mean Time | Median Time | Throughput |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random scrambles (`d=42`) | `astar` (`w=3.0`, `B=512`) | **10,000 / 10,000 (100.0%)** | 20.70 | 21.0 | 23.0 | 15 | 0.74 s | 0.72 s | 164.6k st/s |
| Random scrambles (`d=42`) | `beam` (`W=512`) | 9,918 / 10,000 (99.18%) | 20.73 | 21.0 | 23.0 | 15 | 0.62 s | 0.62 s | 191.1k st/s |
| `master_endpoints` (`d=20` antipodes) | `astar` (`w=3.0`, `B=512`) | **10,000 / 10,000 (100.0%)** | 22.38 | 22.0 | 25.0 | 20 | 0.82 s | 0.77 s | 164.3k st/s |
| `master_endpoints` (`d=20` antipodes) | `beam` (`W=512`) | 9,902 / 10,000 (99.02%) | 22.43 | 22.0 | 25.0 | 20 | 0.68 s | 0.67 s | 190.1k st/s |

*(Every reported solution is algebraically reduced to canonical normal form and mathematically verified against the cube group before being counted. Disabling canonical pruning via `--no-canonical` shaves ~0.04 moves off mean solution length—`20.66` random / `22.34` antipodes for `astar` at 100.0% solved—at the cost of ~7–9% longer solve times.)*

---

## Installation

> **CUDA Note:** Training (`geode.py`) and high-throughput search (`evaluate.py`, `simulate.py`) are designed for a CUDA-capable GPU via PyTorch. Ensure your Python environment has a working CUDA-enabled PyTorch installation for your system (CPU execution is supported as a fallback, though significantly slower).

### Debian / Linux
```bash
sudo apt install git python3-venv python3-tk
git clone https://github.com/claybabe/neuralcube
cd neuralcube

python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
```

*(On Windows, create and activate a virtual environment via `python -m venv env` and `.\env\Scripts\activate`, then run `pip install -r requirements.txt`.)*

---

## Usage

### 1. Interactive Visual Simulation (ModernGL Console)
<p align="center">
  <img src="assets/simulate.png" alt="Screenshot of the GEODE Console" width="680">
</p>
Launch with the included pretrained model:

```bash
python simulate.py --ckpt trained_models/GEODE_full_geode_onehot_20261219_021424/last_shrunk.pt
```
Or launch with no arguments to open the file picker (supports selecting multiple `.ckpt` / `.pt` models for live ensembling):

```bash
python simulate.py
```
Useful flags: `--fullscreen`, `--solver bi_beam|beam|astar|blended_greedy|greedy_ev|policy_greedy|mcts`, `--sym-views 48|24|12|8|4|1`, `--endpoints-file <path>`, `--no-glide`, `--glide-ms 140`.

### 2. Build the Master Archive (Required for Training & `htm4` Benchmarks)
Converts `assets/htm4.zip` into compact memory-mapped binary files (`data/master_archive_data/`):
```bash
python dataset.py
```
Optional CLI flags:
```bash
python dataset.py --input assets/htm4.zip --output data/master_archive_data --chunk-size 50000 --force
```

### 3. Train a GEODE Model
```bash
# Start a new full GEODE run
python geode.py

# Resume the latest interrupted run automatically (or pass a run directory / .ckpt path)
python geode.py --resume auto
```

### 4. Shrink Checkpoints for Sharing / Inference
Strips optimizer states and the training-only EMA network, converting a ~219 MiB Lightning `.ckpt` into a ~27.5 MiB FP16 `.pt` bundle with automatic round-trip numerical verification:
```bash
# Opens file picker if --ckpt is omitted
python shrink.py --ckpt checkpoints/<run_dir>/last.ckpt

# Optional full FP32 (~54.7 MiB)
python shrink.py --ckpt checkpoints/<run_dir>/last.ckpt --dtype fp32
```

### 5. Headless Solver Benchmarks
```bash
# Compare search solvers on random scrambles
python evaluate.py \
  --ckpt trained_models/GEODE_full_geode_onehot_20261219_021424/last_shrunk.pt \
  --solvers bi_beam beam astar \
  --sym-views 4 --depths 12 16 20 --num-cases 20

# Benchmark arbitrary S -> T targets on held-out htm4 validation geodesics
python evaluate.py \
  --ckpt trained_models/GEODE_full_geode_onehot_20261219_021424/last_shrunk.pt \
  --suite htm4 --arbitrary-targets --solvers bi_beam astar --depths 20 --num-cases 20

# Evaluate specific endpoints from any .dat, .npy, .txt, or .json collection
python evaluate.py \
  --ckpt trained_models/GEODE_full_geode_onehot_20261219_021424/last_shrunk.pt \
  --endpoints-file data/master_archive_data --endpoint-indices 0:20 --solvers bi_beam astar --per-case
```

### 6. Verify Cube Group Axioms
```bash
python cube.py
```

---

## Interactive Simulation & Controls

`simulate.py` renders the unfolded 2D `9×12` staircase cube net (derived directly from the original hand-numbered physical cube layout) using **ModernGL 3.3 Core** shaders for smooth native 4K performance:

* **Center Arena:** Live cube state with toggleable straight-line planar sticker glide and motion trails, flanked by nestled mini-nets for the **Destination Target ($T$, lower-left)** and **Origin Endpoint ($S$, upper-right)**.
* **Left Telemetry Column:** Real-time expected distance ($\text{EV}$), MAP/mode, interquartile band ($Q_{25}\text{–}Q_{75}$), Shannon entropy / certainty %, $O_h$ or ensemble standard deviation $\sigma$, 21-bin distance PMF histogram, and a **3D stacked ridgeline waterfall** across all 48 $O_h$ rotations (24 proper rotations in cyan, 24 mirrors in magenta) or ensemble members.
* **Right Telemetry Column:** Paired 18-move **Policy $\pi(a \mid s)$** vs. **Neighbor $\Delta\text{EV}$** matrix, live EV descent sparkline with uncertainty ribbon and planned trajectory preview, and a move sequence tape.

| Keys | Action |
| :--- | :--- |
| `Q A Z` · `W S X` · `E D C` · `R F V` · `T G B` · `Y H N` | Perform single HTM face turn (`L`, `U`, `F`, `R`, `D`, `B` × 3 turns) |
| `U J` · `I K` · `O L` | Rotate the entire cube (rotates active state, origin, and target together) |
| `Enter` | Start solve / resume playback |
| `.` (period) | Single step of active solver / plan |
| `,` (comma) | Undo / step backward |
| `Space` | Pause / resume playback |
| `Tab` / `Shift+Tab` | Cycle active solver (`bi_beam`, `beam`, `astar`, `blended_greedy`, `greedy_ev`, `policy_greedy`, `mcts`) |
| `1` | Single anti-greedy step (largest neighbor $\Delta\text{EV}$) |
| `2` / `3` / `4` | Reload current endpoint / next endpoint / previous endpoint |
| `5` | Load fresh random depth-20 scramble |
| `6` | Cycle $O_h$ symmetry views (`48`, `24`, `12`, `8`, `4`, `1`) |
| `7` | Cycle 3D waterfall mode (`O_h Dist`, `O_h Policy`, `Ensemble Dist`, `Ensemble Policy`) |
| `8` | Toggle straight-line sticker glide animation ON / OFF |
| `[` / `]` | Slower / faster sticker glide speed |
| `9` / `Shift+9` | Set current state as arbitrary Destination Target $T$ / reset $T$ to Solved |
| `0` | Swap Origin $S \leftrightarrow$ Destination Target $T$ |
| `Home` | Stop solver and reset both cube and target to Solved |
| `End` | Stop solver and clear queued plan |
| `F11` / `Esc` | Toggle native fullscreen / quit |

---

## Project Layout

* `cube.py` — Core 54-sticker cube permutations, 18 HTM actions, 24 rotations, and 48 $O_h$ action transforms.
* `cube_ops.py` — Vectorized `(B, 54)` `uint8` group ops, $O_h$ subgroup view tables, `TargetFrame` ($T^{-1} \circ S$) remapping, center alignment, and `BatchCubeEnv`.
* `dataset.py` — Vectorized `ArchiveProcessor` and zero-copy `MasterArchiveReader` for `htm4.zip`.
* `geode.py` — GEODE training pipeline, backbone registry, resumable training plans, and unified `.ckpt`/`.pt` inference loader.
* `evaluators.py` — Model-agnostic `CubeEvaluator` interface (`GeodeModelEvaluator`, `EnsembleEvaluator`, `SplitHeadEvaluator`, `CascadeEvaluator`, `CachedEvaluator`).
* `solvers.py` — Steppable solvers (`GreedyEV`, `PolicyGreedy`, `BlendedGreedy`, `BeamSearch`, `BidirectionalBeam`, `BatchWeightedAStar`, `MCTS`, and `ReverseSolver`).
* `evaluate.py` — Headless benchmark CLI across random scrambles, held-out `htm4` geodesics, arbitrary $S \to T$ targets, and custom endpoint collections.
* `simulate.py` & `gl_renderer.py` — ModernGL 3.3 Core interactive telemetry console and batched SDF/polyline renderer.
* `shrink.py` — Checkpoint shrinker (`.ckpt` $\to$ compact `.pt`) with automatic round-trip drift verification.

---

## Acknowledgments & References

### Dataset & Permission
* **`htm4.zip` (Distance-20 Half-Turn Metric Positions):** Obtained from [cube20.org](https://cube20.org/), generated during the computational proof of God's Number by **Tomas Rokicki, Herbert Kociemba, Morley Davidson, and John Dethridge** (*"The Diameter of the Rubik's Cube Group Is Twenty"*, SIAM Journal on Discrete Mathematics / SIAM Review). Special thanks to **Tomas Rokicki** for graciously granting permission to rehost `htm4.zip` in this repository.

### Research Influences
Several ideas in GEODE and the search stack were directly informed by the following papers:
* **Jonathan T. Barron et al. (2026)**, *"A Fix for Softmax and Cross-Entropy"* (`arXiv:2610.31642`) — Inspired the cancellation-free FP32 `fixed_log_softmax`, `fixed_cross_entropy`, and `fixed_kl_div` formulations used to avoid Softmax Collapse in high-confidence regimes.
* **Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, and Chelsea Finn (2020)**, *"Gradient Surgery for Multi-Task Learning"* (NeurIPS 2020, `arXiv:2001.06782`) — Inspired GEODE's one-sided geodesic PCGrad projection for resolving gradient conflict between supervised distance learning and OOD geometric regularizers.
* **Forest Agostinelli, Stephen McAleer, Alexander Shmakov, and Pierre Baldi (2019)**, *"Solving the Rubik's Cube with Deep Reinforcement Learning and Search"* (DeepCubeA, *Nature Machine Intelligence*) — Informed the batch weighted A\* search implementation and neural cost-to-go framing for permutation puzzles.