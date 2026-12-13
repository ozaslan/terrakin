# TerraKin: Terrain-Aware SE(2) Path Planning for Heterogeneous Ground Vehicles on 3D Point Clouds

**Authors:** Tolga Özaslan and M. Fatih Demirci  
**Affiliation:** Department of Computer Engineering, Ankara Yıldırım Beyazıt University, Ankara, Türkiye  
**Contact:** `{tozaslan, mfdemirci}@aybu.edu.tr`  
**Target Venue:** IEEE ISIE 2027 (Track 01 — Motion Control: Trajectory Planning and Optimization)  
**Project Page:** `docs/index.html` (GitHub Pages ready at `https://ozaslan.github.io/terrakin/`)

---

![TerraKin Multi-Vehicle Path Planning on GOOSE Winter Speedway](docs/assets/fig1_teaser_multi_vehicle.png)

## Overview

**TerraKin** is a deterministic Hybrid A\* path planner in SE(2) operating on a shared eight-layer 2D terrain map derived directly from raw near-ground 3D LiDAR point clouds. It plans kinematically feasible paths for heterogeneous Ackermann and skid-steer ground vehicles (AGV, Car, SUV, and Box Truck) without precomputing per-vehicle 3D orientation lookup tables or relying on semantic point-cloud labels.

Key components implemented in this repository:
1. **Shared Eight-Layer Point-Cloud Terrain Map (`tkp_core`, `tkp_proc`):** Extracts bare-earth elevation, upward unit surface normal, terrain slope, roughness, four-neighbor step height, overhead clearance, surface roughness regime, and upright obstacle occupancy directly from raw 3D point coordinates.
2. **Lazy Two-Stage SE(2) Pose Evaluation Cascade:** Rejects invalid poses in O(1) time via nine oriented boundary checkpoints (Stage 1), followed by an oriented body-frame checkpoint grid enforcing heading-projected pitch and roll bounds, four-wheel support-plane underbody clearance, and overhead canopy clearance (Stage 2).
3. **Vehicle-Specific Lower-Bound Terrain Potential:** Computes an admissible and continuous step-consistent 2D potential heuristic via morphological erosion and four-triangle interpolation over a cos(π/8)-scaled 16-neighbor corner graph, pruning unreachable obstacle and low-canopy regions early at zero node expansions.
4. **Full-Resolution 3D Swept-Volume Audit & Reproducibility Suite:** Evaluates planned paths against ungridded 0.08 m voxelized 3D point clouds and includes 52 CTest targets (51 core GoogleTest cases plus the offscreen Qt5/OpenGL studio test suite) and all 8,100-trial benchmark queries and results across five GOOSE LiDAR maps.

<p align="center">
  <img src="docs/assets/fig2_geometric_model.png" alt="TerraKin Geometric Footprint and Clearance Model" width="49%" />
  <img src="docs/assets/fig3_evaluation_cascade.png" alt="TerraKin Two-Stage SE(2) Pose Evaluation Cascade" width="49%" />
</p>

---

## Key Benchmark Results (5 GOOSE Maps, 8,100 Planning Trials)

Across five recorded multi-scan [GOOSE](https://goose-dataset.de/) 3D LiDAR maps (83.15M audit points across Campus Roads, Suburban, Narrow Bush, Gravel Forest, and Winter Speedway) and four vehicle classes (900 vehicle-query tasks per planner, 781 endpoint-valid SG, 2,700 isolated single-thread timing runs on AMD Ryzen 7 4800U, GCC 13.3 `-O3`):

- **Complete Grid-Based Pose Feasibility:** All sampled poses on all 159 returned TerraKin paths satisfy the tile-map geometric feasibility constraints (`Feas = 100.00%`).
- **38%–54% Lower 3D Swept-Volume Intrusion (Paired Common-Solved Queries):**

| Baseline Adaptation | Common Solved | Baseline Mean HitVol (m³) | TerraKin Mean HitVol (m³) | Intrusion Reduction | Baseline-Only Mean Feas (%) |
|---|---:|---:|---:|---:|---:|
| **B1** Binary EDT | 159 | 0.1958 | **0.0902** | **−53.9% (2.17×)** | 44.9% (256 paths) |
| **B2** Fixed-Radius Isotropic | 143 | 0.1743 | **0.0941** | **−46.0% (1.85×)** | 46.6% (59 paths) |
| **B3** Vehicle-Scaled Isotropic | 155 | 0.1354 | **0.0838** | **−38.1% (1.62×)** | 64.2% (35 paths) |
| **B4** Single-Plane SE(2) | 153 | 0.1303 | **0.0811** | **−37.7% (1.61×)** | 53.0% (16 paths) |

- **3.38× Median Search Speedup:** Replacing the vehicle-specific potential with Euclidean distance (A3) solves the identical 159 tasks while raising median single-thread latency from **107.4 ms** to **363.0 ms** (**3.38×** slower; **3.83×** slower for single-plane B4 at **411.7 ms**).
- **Bidirectional Non-Nested Reachability:** Across 222 shared endpoint-valid tasks for AGV and SUV, 36 are solved by both, **8 exclusively by the compact AGV**, and **13 exclusively by the high-clearance SUV**.

![TerraKin 3D Swept-Volume Audit and Quantitative Synthesis](docs/assets/fig4_3d_audit_synthesis.png)

---

## Repository Structure

```text
terrakin/
├── code/                               # C++17 libraries, CLI tools, Qt5/OpenGL Studio, and GoogleTest suite
│   ├── CMakeLists.txt                  # CMake 3.18+ build (tkp_core, tkp_octree, tkp_proc, CLIs, tests)
│   ├── include/tkp/                    # Public C++17 headers (terrain, vehicle, traversability, planning, proc)
│   ├── src/                            # Implementations (Hybrid A*, lower-bound potential, 3D audit, Studio)
│   ├── tests/                          # 52 CTest targets (51 core GoogleTest + Qt5/OpenGL studio suite)
│   ├── config/                         # Vehicle YAML profile definitions
│   └── scripts/                        # Point-cloud conversion and plotting utilities
├── benchmarks/
│   ├── verify_paper_tables.py          # Pure-Python script reproducing Table III, Table IV, and paired metrics
│   └── isie2027_4veh_r00/              # Query banks, recipe manifests, 8,100-trial & 2,700-timing CSVs
└── docs/                               # Static GitHub Pages project website
    ├── index.html
    └── assets/                         # Manuscript figures
```

---

## Building and Running Unit Tests

### Dependencies (Ubuntu 22.04 / 24.04)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake libeigen3-dev libyaml-cpp-dev libgtest-dev
# Optional (for interactive Point Cloud Studio & headless campaign screenshot runner):
sudo apt-get install -y qtbase5-dev libgl1-mesa-dev
```

### Build & Run All Unit Tests

```bash
cmake -S code -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

To build headless CLI tools and core unit tests without Qt5/OpenGL:

```bash
cmake -S code -B build -DCMAKE_BUILD_TYPE=Release -DTKP_BUILD_STUDIO=OFF
cmake --build build -j$(nproc)
ctest --test-dir build --output-on-failure
```

---

## Reproducing Paper Tables and Statistics

All benchmark queries (`query_bank.csv`, `query_bank.yaml`), map-processing recipes (`recipes_manifest.yaml`), raw 8,100-trial outcomes (`campaign_results.csv`), and 2,700 single-thread timing measurements (`single_thread_plan_timing.csv`) are included under `benchmarks/isie2027_4veh_r00/`.

To verify every number reported in Tables III and IV, paired common-solved reductions, AGV/SUV reachability counts, and single-thread timing speedups (requires Python 3.9+, standard library only):

```bash
python3 benchmarks/verify_paper_tables.py
```

### Re-running From Raw GOOSE LiDAR Scans

Raw multi-scan point clouds are not redistributed here due to file size (83.15M points). Obtain the GOOSE dataset from [https://goose-dataset.de/](https://goose-dataset.de/), index point clouds with `build/bin/tkp_ply_to_tkoc`, and execute `build/bin/tkp_recipe_campaign` with the included `recipes_manifest.yaml` and `query_bank.yaml` files. Note that raw CSV columns map internal preset names `Passenger Car`, `4x4 SUV`, and `Rigid Box Truck` to the paper labels **Car**, **SUV**, and **Box Truck**, and geometric `SSR` is evaluated strictly from `feas_pct == 100.0` and `max_pen_cm < 5.0` without using semantic labels.

---

## Citation

```bibtex
@inproceedings{ozaslan2027terrakin,
  author    = {\"{O}zaslan, Tolga and Demirci, M. Fatih},
  title     = {Terrain-Aware {SE(2)} Path Planning for Heterogeneous Ground Vehicles on {3D} Point Clouds},
  booktitle = {Proc. IEEE International Symposium on Industrial Electronics (ISIE)},
  year      = {2027},
  note      = {Submitted}
}
```

## Funding Acknowledgment

This study was funded by Scientific Research Projects Coordination Unit of Ankara Yıldırım Beyazıt University. Project number: **FBG-2023-2497**.

## License

Released under the [MIT License](LICENSE).
