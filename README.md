# TerraKin: Terrain-Aware SE(2) Path Planning for Heterogeneous Ground Vehicles on 3D Point Clouds

**Authors:** Tolga Özaslan and M. Fatih Demirci  
**Affiliation:** Department of Computer Engineering, Ankara Yıldırım Beyazıt University, Ankara, Türkiye  
**Contact:** `{tozaslan, mfdemirci}@aybu.edu.tr`  
**Target Venue:** IEEE ISIE 2027 (Track 01 — Motion Control: Trajectory Planning and Optimization)  
**Project Page:** `docs/index.html` (GitHub Pages at `https://ozaslan.github.io/terrakin/`)

---

![TerraKin Multi-Vehicle Path Planning on GOOSE Winter Speedway](docs/assets/fig1_teaser_multi_vehicle.png)

## Overview

**TerraKin** is a deterministic Hybrid A\* path planner in SE(2) operating on a shared eight-layer 2D terrain map derived directly from registered near-ground 3D LiDAR point clouds. It plans kinematically feasible paths for heterogeneous Ackermann and skid-steer ground vehicles (AGV, Car, SUV, and Box Truck) without precomputing per-vehicle 3D orientation lookup tables or relying on semantic point-cloud labels.

Key components implemented in this repository:
1. **Shared Eight-Layer Point-Cloud Terrain Map (`tkp_core`, `tkp_proc`):** Extracts bare-earth elevation, upward unit surface normal, terrain slope, roughness, four-neighbor step height, overhead clearance, quantized surface roughness regime, and binary upright-obstacle occupancy directly from raw 3D point coordinates.
2. **Two-Stage On-Demand SE(2) Pose Evaluation Cascade:** Rejects invalid poses in O(1) time via nine oriented footprint points (Stage 1), followed by an oriented body-frame checkpoint lattice enforcing heading-dependent pitch and roll limits, four-wheel support-plane underbody clearance, and overhead clearance (Stage 2).
3. **Vehicle-Specific Lower-Bound Terrain Heuristic:** Computes a continuous, vehicle-specific 2D terrain heuristic via morphological erosion and four-triangle interpolation over a cos(π/8)-scaled 16-neighbor corner graph, proving conditional step consistency and lower-bound guarantees while rejecting disconnected regions before expansion.
4. **Sampled 3D Swept-Volume Audit & Benchmark Verification Suite:** Evaluates returned paths against pre-downsampled 0.08 m voxel-centroid 3D reference point clouds, includes 52 CTest targets (51 core GoogleTest cases plus the offscreen Qt5/OpenGL studio test suite), and archives all 8,100-trial benchmark queries, recipes, and CSV outputs across five GOOSE LiDAR maps.

<p align="center">
  <img src="docs/assets/fig2_geometric_model.png" alt="TerraKin Geometric Footprint and Clearance Model" width="49%" />
  <img src="docs/assets/fig3_evaluation_cascade.png" alt="TerraKin Two-Stage SE(2) Pose Evaluation Cascade" width="49%" />
</p>

---

## Key Benchmark Results (5 GOOSE Maps, 8,100 Planning Trials)

Across five multi-scan [GOOSE](https://goose-dataset.de/) 3D LiDAR maps (83.15M reference points across Campus Roads, Suburban, Narrow Bush, Gravel Forest, and Winter Speedway) and four vehicle classes (900 vehicle-query tasks per planner, 781 endpoint-valid SG under TerraKin, 300 timed single-thread tasks per profile on AMD Ryzen 7 4800U, GCC 13.3 `-O3`):

- **Complete Sampled Grid Feasibility & Residual 3D Audit Transparency:** All sampled poses on all 159 returned TerraKin paths pass the tile-map constraints (`Feas = 100.00%`). Against the 0.08 m reference point cloud, 61 of 159 paths also satisfy `MaxPen < 5.0 cm` (`6.78%` sampled success rate, SSR, across 900 tasks), 36 have no interior reference points inside the sampled boxes, and 98 exhibit residual penetrations `MaxPen ≥ 5.0 cm`.
- **37.7%–53.9% Lower Mean 3D Swept-Volume Intrusion on Matched Tasks (B1–B4):**

| Baseline Adaptation | Matched Tasks | Baseline Mean HitVol (m³) | TerraKin Mean HitVol (m³) | Mean HitVol Reduction | Baseline-Only Mean Feas (%) |
|---|---:|---:|---:|---:|---:|
| **B1** Binary EDT | 159 | 0.1958 | **0.0902** | **−53.9%** | 44.9% (256 paths) |
| **B2** Fixed-Radius Isotropic | 143 | 0.1743 | **0.0941** | **−46.0%** | 46.6% (59 paths) |
| **B3** Vehicle-Scaled Isotropic | 155 | 0.1354 | **0.0838** | **−38.1%** | 64.2% (35 paths) |
| **B4** Single-Plane SE(2) | 153 | 0.1303 | **0.0811** | **−37.7%** | 53.0% (16 paths) |

On the 136 five-way common tasks, TerraKin lowers mean HitVol by **39.7%–58.9%** (`0.0769 m³` vs. `0.1275–0.1872 m³`). On the 153 B4-matched tasks, TerraKin achieved lower HitVol on 60, equal on 56, and higher on 37; excluding the 26 Box Truck tasks reduces the mean HitVol advantage over B4 from **37.7%** to **4.3%** (127 tasks).

- **3.38× Lower Median All-Query Latency via Early Rejection:** Relative to Euclidean guidance (A3, solving the identical 159 tasks), the vehicle-specific heuristic reduces median single-thread latency across all 300 timed queries from **363.0 ms** to **107.4 ms** (**3.38×** ratio of medians), primarily by rejecting 63 disconnected queries at zero expansions (median **5.2 ms**; 9.21M of 9.24M total saved expansions across all 900 tasks came from 184 disconnected queries). Mean latency on the 59 solved timed queries rose slightly from **382.3 ms** to **396.8 ms**.
- **Complementary Vehicle-Specific Solutions Under Finite Budgets:** Across 222 shared endpoint-valid tasks for AGV and SUV, 36 were solved by both, **8 only by the AGV**, and **13 only by the SUV**. The AGV exhausted its expansion budget on all 13 SUV-only tasks, whereas the SUV reached its budget three times and returned `Blocked` five times on the 8 AGV-only tasks, reflecting both vehicle constraints and finite search budgets.

![TerraKin Sampled 3D Swept-Volume Audits](docs/assets/fig4_3d_swept_volume_audit.png)

<p align="center">
  <img src="docs/assets/fig5_quant_synthesis.png" alt="TerraKin Distance Tier Scaling and Latency vs Geometric SSR" width="66%" />
</p>

---

## Repository Structure

```text
terrakin/
├── code/                               # C++17 libraries, CLI tools, Qt5/OpenGL Studio, and GoogleTest suite
│   ├── CMakeLists.txt                  # CMake 3.18+ build (tkp_core, tkp_octree, tkp_proc, CLIs, tests)
│   ├── include/tkp/                    # Public C++17 headers (terrain, vehicle, traversability, planning, proc)
│   ├── src/                            # Implementations (Hybrid A*, lower-bound heuristic, 3D audit, Studio)
│   ├── tests/                          # 52 CTest targets (51 core GoogleTest + Qt5/OpenGL studio suite)
│   ├── config/                         # Vehicle YAML profile definitions
│   └── scripts/                        # Point-cloud conversion and plotting utilities
├── benchmarks/
│   ├── verify_paper_tables.py          # Pure-Python script reproducing Table III, Table IV, and paired metrics
│   └── isie2027_4veh_r00/              # Query banks, recipe manifests, 8,100-trial & 2,700-timing CSVs
└── docs/                               # Static GitHub Pages project website
    ├── index.html
    └── assets/                         # Final manuscript figures (Figs. 1–5)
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

All benchmark queries (`query_bank.csv`, `query_bank.yaml`), map-processing recipes (`recipes_manifest.yaml`), raw 8,100-trial outcomes (`campaign_results.csv`), and 2,700 single-thread timing measurements (`single_thread_plan_timing.csv`) are archived under `benchmarks/isie2027_4veh_r00/`.

To verify every number reported in Tables III and IV, matched HitVol reductions, AGV/SUV outcomes, and single-thread timing statistics (requires Python 3.9+, standard library only):

```bash
python3 benchmarks/verify_paper_tables.py
```

### Re-running From Raw GOOSE LiDAR Scans

Raw multi-scan point clouds are not hosted in this repository due to file size (83.15M reference points). Obtain the GOOSE dataset from [https://goose-dataset.de/](https://goose-dataset.de/), index point clouds with `build/bin/tkp_ply_to_tkoc`, and execute `build/bin/tkp_recipe_campaign` with the included `recipes_manifest.yaml` and `query_bank.yaml` files. Raw CSV columns map internal preset names `Passenger Car`, `4x4 SUV`, and `Rigid Box Truck` to the paper labels **Car**, **SUV**, and **Box Truck**, and sampled success rate (`SSR`) is evaluated strictly from `feas_pct == 100.0` and `max_pen_cm < 5.0` without using semantic labels.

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
