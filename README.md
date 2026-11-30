# neuralcube

neural simulations of rubik's cube

## Debian 13
install prereqs `sudo apt install git python3-venv python3-tk`

clone repo `git clone https://github.com/claybabe/neuralcube`

`cd neuralcube`

create environment `python3 -m venv env`

activate environment `source env/bin/activate`

install requirements `pip install -r requirements.txt`

test the cube `python cube.py`

build the data `python dataset.py`

train the model `python model.py`

evaluate ensembles `python evaluate.py`

interactive visual simulation `python simulate.py`


qaz wsx edc rfv tgb yhn - perform single action

uj ik ol                - rotate the entire cube

Home                    - stop solve and reset

End                     - stop solve

Enter                   - start solve attempt

. (period)              - single step of solve

1                       - single step to largest probed distance

2                       - go to endpoint of path

3                       - increment to next endpoint



# Acknowledgments & Data Credits

This project utilizes dataset assets generated during the God's Number is 20 computational proof:

    Dataset: htm4.zip (20-move Half-Turn Metric positions)

    Credits: Tomas Rokicki, Herbert Kociemba, Morley Davidson, and John Dethridge

    Source: Cube20.org

We are deeply grateful to Tomas Rokicki and the Cube20 team for making these fundamental combinatorial assets available to the Rubik's Cube research community.


# Tests

## cube.py
    --- Testing Notations ---
    Notation L1 | Cycle Length: 4 | PASSED
    Notation L2 | Cycle Length: 2 | PASSED
    Notation L3 | Cycle Length: 4 | PASSED
    Notation U1 | Cycle Length: 4 | PASSED
    Notation U2 | Cycle Length: 2 | PASSED
    Notation U3 | Cycle Length: 4 | PASSED
    Notation F1 | Cycle Length: 4 | PASSED
    Notation F2 | Cycle Length: 2 | PASSED
    Notation F3 | Cycle Length: 4 | PASSED
    Notation R3 | Cycle Length: 4 | PASSED
    Notation R2 | Cycle Length: 2 | PASSED
    Notation R1 | Cycle Length: 4 | PASSED
    Notation D3 | Cycle Length: 4 | PASSED
    Notation D2 | Cycle Length: 2 | PASSED
    Notation D1 | Cycle Length: 4 | PASSED
    Notation B3 | Cycle Length: 4 | PASSED
    Notation B2 | Cycle Length: 2 | PASSED
    Notation B1 | Cycle Length: 4 | PASSED
    All notation tests passed. Unique states across notation cycles: 19

    --- Testing Actions & Computing Anti-Actions ---
    Computed anti_actions: (2, 1, 0, 5, 4, 3, 8, 7, 6, 11, 10, 9, 14, 13, 12, 17, 16, 15)
    --- Anti-Actions correctly defined ---

    --- Testing Rotations & Computing Anti-Rotations ---
    Rotation  0 | Cycle Length: 1 | PASSED
    Rotation  1 | Cycle Length: 4 | PASSED
    Rotation  2 | Cycle Length: 2 | PASSED
    Rotation  3 | Cycle Length: 4 | PASSED
    Rotation  4 | Cycle Length: 4 | PASSED
    Rotation  5 | Cycle Length: 2 | PASSED
    Rotation  6 | Cycle Length: 4 | PASSED
    Rotation  7 | Cycle Length: 4 | PASSED
    Rotation  8 | Cycle Length: 2 | PASSED
    Rotation  9 | Cycle Length: 4 | PASSED
    Rotation 10 | Cycle Length: 3 | PASSED
    Rotation 11 | Cycle Length: 3 | PASSED
    Rotation 12 | Cycle Length: 2 | PASSED
    Rotation 13 | Cycle Length: 2 | PASSED
    Rotation 14 | Cycle Length: 2 | PASSED
    Rotation 15 | Cycle Length: 2 | PASSED
    Rotation 16 | Cycle Length: 2 | PASSED
    Rotation 17 | Cycle Length: 3 | PASSED
    Rotation 18 | Cycle Length: 3 | PASSED
    Rotation 19 | Cycle Length: 3 | PASSED
    Rotation 20 | Cycle Length: 3 | PASSED
    Rotation 21 | Cycle Length: 3 | PASSED
    Rotation 22 | Cycle Length: 3 | PASSED
    Rotation 23 | Cycle Length: 2 | PASSED
    All rotation tests passed. Unique state representations across non-identity rotations: 24

    --- Action Transforms correctly defined ---

    --- Testing Orthogonal Encodings ---
    All orthogonal encoding tests passed.


    All tests complete successfully.

## dataset.py

    Archive Total Paths: 1,130,279
    Order (Cycle Length) Distribution:
      Order   2:   10,842 paths
      Order   3:       61 paths
      Order   4:    3,817 paths
      Order   6:   16,787 paths
      Order   8:   17,604 paths
      Order   9:      572 paths
      Order  10:    1,281 paths
      Order  12:   92,423 paths
      Order  14:    1,112 paths
      Order  16:    2,254 paths
      Order  18:   51,017 paths
      Order  20:    4,698 paths
      Order  21:        3 paths
      Order  22:       32 paths
      Order  24:  100,779 paths
      Order  28:    2,492 paths
      Order  30:   61,921 paths
      Order  33:       45 paths
      Order  35:      354 paths
      Order  36:   82,504 paths
      Order  40:   23,062 paths
      Order  42:   34,442 paths
      Order  44:    1,557 paths
      Order  45:    1,174 paths
      Order  48:   14,436 paths
      Order  56:   15,734 paths
      Order  60:   89,342 paths
      Order  63:    1,667 paths
      Order  66:    8,321 paths
      Order  70:    2,954 paths
      Order  72:   56,198 paths
      Order  77:       34 paths
      Order  80:      104 paths
      Order  84:   43,920 paths
      Order  90:   62,623 paths
      Order  99:      198 paths
      Order 105:    2,639 paths
      Order 110:       86 paths
      Order 112:      581 paths
      Order 120:   49,663 paths
      Order 126:   31,927 paths
      Order 132:   11,023 paths
      Order 140:    1,724 paths
      Order 144:   10,029 paths
      Order 154:    2,569 paths
      Order 165:      367 paths
      Order 168:   26,970 paths
      Order 180:   39,176 paths
      Order 198:   14,069 paths
      Order 210:   33,583 paths
      Order 231:      804 paths
      Order 240:    5,723 paths
      Order 252:   12,763 paths
      Order 280:      606 paths
      Order 315:    1,211 paths
      Order 330:    6,288 paths
      Order 336:    4,458 paths
      Order 360:   14,123 paths
      Order 420:   13,840 paths
      Order 462:   15,166 paths
      Order 495:      232 paths
      Order 504:    3,568 paths
      Order 630:    7,748 paths
      Order 720:    1,655 paths
      Order 840:    4,899 paths
      Order 990:    5,795 paths
      Order 1260:      630 paths

    === Building Dataset in data/precomputed_rubiks_data ===

    Per-Order Selection Quotas:
      Order   2: Target     2 | Available 10,842
      Order   3: Target     3 | Available     61
      Order  21: Target     3 | Available      3
      Order  63: Target     2 | Available  1,667

    Total stratified seed paths selected: 10
    Total fully expanded unique global paths: 960

    Computing endpoints and partitioning train/val paths...
    Path endpoints: 100%|██████████████████████| 960/960 [00:00<00:00, 15444.43path/s]
    Split 960 paths -> Train: 864, Val: 96
    Validation paths anchor set: 1,805 on-path states tracked for disjoint splitting.

    =================================================================
    MAP PHASE: 2 chunks across 4 workers (Batch size: 800 paths)
    Memory Budget: 4.0 GB total (~1.00 GB/worker)
    =================================================================
    Map BFS Chunks: 100%|████████████████████████████| 2/2 [00:25<00:00, 12.75s/chunk]
    Map phase completed: 3,266,146 raw records written to 2 chunk files.

    =================================================================
    REDUCE PHASE: Streaming K-way external merge & dataset stratification
    =================================================================
    Reduce & Stream Merge: 100%|███| 3266146/3266146 [00:13<00:00, 242191.02records/s]

    Constructing Meta-Group Bins for Training Set...

    ============================================================
    RAW DISTANCE COUNTS (Training Set):
      Distance  0:        1 samples
      Distance  1:       18 samples
      Distance  2:      243 samples
      Distance  3:    3,240 samples
      Distance  4:   40,717 samples
      Distance  5:  157,044 samples
      Distance  6:  177,696 samples
      Distance  7:  183,378 samples
      Distance  8:  187,920 samples
      Distance  9:  183,072 samples
      Distance 10:  189,984 samples
      Distance 11:  184,800 samples
      Distance 12:  189,984 samples
      Distance 13:  186,528 samples
      Distance 14:  189,984 samples
      Distance 15:  184,800 samples
      Distance 16:  189,984 samples
      Distance 17:  183,072 samples
      Distance 18:  188,256 samples
      Distance 19:  184,681 samples
      Distance 20:  185,475 samples
      Distance 21:  148,560 samples
      Distance 22:  110,376 samples

    META-GROUPS DISTANCE BINS & GROUP COUNTS:
      Group 0: Bins [0, 1, 2, 3, 4] -> Total Count:   44,219 | Weight: 14.6987
      Group 1: Bins [5, 6, 7, 8, 9] -> Total Count:  889,110 | Weight: 0.7310
      Group 2: Bins [10, 11, 12, 13, 14] -> Total Count:  941,280 | Weight: 0.6905
      Group 3: Bins [15, 16, 17, 18] -> Total Count:  746,112 | Weight: 0.8711
      Group 4: Bins [19, 20, 21, 22] -> Total Count:  629,092 | Weight: 1.0332
    ============================================================

    === Dataset Pipeline Completed: 3,249,813 Train | 5,121 Val ===

    Train dataset size: 3,249,813 states
    Val dataset size:   5,121 states

    --- Train Sample [13] ---
    Input Tensor Shape:  torch.Size([324]) (Expected: 324)
    Input Value:
    tensor([1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.,
            1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.,
            1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0.,
            0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.,
            0., 0., 0., 0., 1., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.,
            0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
            0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0.,
            0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1.,
            0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0.,
            0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0.,
            0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0.,
            0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0., 0.,
            0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0.,
            0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1., 0.,
            0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1., 0.,
            0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
            0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 1.,
            0., 0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 1.])
    Target Tensor Shape: torch.Size([23])
    Target Value:
    tensor([0., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0., 0.,
            0., 0., 0., 0., 0.])

    --- Val Sample [13] ---
    Input Tensor Shape:  torch.Size([324])
    Target Tensor Shape: torch.Size([23])

    Class Weights Loaded (Shape torch.Size([23])):
    tensor([4.7551, 4.7551, 3.2073, 0.8783, 0.2478, 0.5657, 0.5318, 0.5235, 0.5172,
            0.5240, 0.5292, 0.5366, 0.5292, 0.5341, 0.5292, 0.4777, 0.4712, 0.4800,
            0.4733, 0.4388, 0.4379, 0.4893, 0.5676])

    Input Dimension:   324
    Feature Dimension: 6