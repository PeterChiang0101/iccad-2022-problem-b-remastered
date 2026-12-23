# `placer3d` — 3D Analytical Placer with D2D Vertical Connections

High-performance, self-contained **C++20 + OpenMP** solver for the **ICCAD 2022 CAD Contest Problem B: 3D Placement with D2D Vertical Connections**, built from scratch with zero third-party or commercial EDA dependencies.

## Key Features & Architecture

- **Fast Streaming Parser & Exact Verifier** (`src/parser.cpp`, `src/evaluator.cpp`):
  - Parses 220K+ instances and 800K+ pins in < 0.3s into cache-friendly CSR netlists.
  - Built-in $O(N \log(N/R) + T)$ exact legality verifier (utilization, row alignment, die bounds, overlaps, crossing-net coverage, boundary spacing, and Chebyshev terminal spacing) matching the official `Problem B_evaluator_0719` bit-for-bit.
- **In-House OpenMP 2D Electrostatic Field Solver** (`src/fft2d.cpp`):
  - Radix-2 FFT-based 2D DCT-II, IDCT-II, and IDST-II solving $-\nabla^2 \phi = \rho$ with exact Neumann boundary conditions to machine precision ($< 10^{-16}$).
- **Multi-Paradigm 3D Global Placement** (`src/global_placer.cpp`):
  - **Shrunk-2D ePlace** (`runStage1Shrunk2D`): 3D-scaled effective cell footprints under a single sharp 2D electrostatic field.
  - **True-3D Dual-Die ePlace** (`runStage1True3D`): Continuous $(x_i, y_i, z_i)$ optimization with coupled Top/Bottom Poisson potentials and exact utilization projection.
  - **Coupled Bi-Die + Terminal ePlace** (`runStage2BiDie`): Joint optimization of TopDie cells, BottomDie cells, and crossing-net virtual terminals under three 2D electrostatic fields with real-cell-only overflow tracking, DREAMPlace sharp WA $\gamma$ schedule, and properly preconditioned filler cells.
- **Pin-Density & Geometry-Aware Tier Partitioning** (`src/partitioner.cpp`):
  - Exploits pin-density asymmetry (packing high-connectivity small cells on the denser/smaller-tech die while placing large low-degree cells underneath on the opposite die) with exact heterogeneous utilization feasibility repair (handles windows as tight as 0.33%).
  - **Local Spatial-Bin Pin-Density Partitioning** + **Gain-Ordered Exact 2-Cell FM Swaps** directly optimizing exact 2-die HPWL with optimal terminals.
- **Legalization & Hybrid Bonding Terminal Optimization** (`src/legalizer.cpp`, `src/terminal_placer.cpp`):
  - Capacity-aware multi-row **Abacus** legalization with exact quadratic cluster collapse and guaranteed overflow repair.
  - Priority optimal-box terminal grid assignment, local swap refinement, and **off-grid integer coordinate descent** with exact Chebyshev clearance.
- **Iterative 3D Detailed Placement Suite** (`src/detailed_placer.cpp`):
  - Exact $O(n \log n)$ single-row L1 isotonic regression (**Pool-Adjacent-Violators** clumping DP).
  - Optimal-region moves into whitespace & compatible-width cell swaps.
  - Heterogeneous-width **local row re-insertion** with minimal neighbor ripple shifting.
  - Exact $k = 3, 4$ sliding-window permutation reordering.
  - **Independent Set Matching (ISM)** solved via exact $O(K^3)$ Hungarian linear assignment.
  - **True-3D Cross-Die Migration & Cross-Die Swaps** + mid-pass and post-pass terminal re-optimization.
- **Small-Design Exact Partition + SA Solver** (`src/small_solver.cpp`):
  - Exhaustive feasible partition enumeration + parallel Simulated Annealing for tiny benchmarks ($N \le 16$).
- **Supercomputer Multi-Core Portfolio** (`src/main.cpp`):
  - Uses POSIX `fork()` process-level parallelism across 8 diverse strategies (each running its own persistent OpenMP thread pool across up to 128 physical CPU cores) and selects the strictly legal solution with minimum exact HPWL.

## Project Structure

```text
.
├── CMakeLists.txt
├── README.md
├── docs/PLAN.md
├── include/placer3d/
│   ├── types.hpp
│   ├── design.hpp
│   ├── placement.hpp
│   ├── parser.hpp
│   ├── evaluator.hpp
│   ├── fft2d.hpp
│   ├── global_placer.hpp
│   ├── partitioner.hpp
│   ├── legalizer.hpp
│   ├── terminal_placer.hpp
│   ├── detailed_placer.hpp
│   └── small_solver.hpp
├── src/
│   ├── main.cpp
│   ├── parser.cpp
│   ├── evaluator.cpp
│   ├── fft2d.cpp
│   ├── global_placer.cpp
│   ├── partitioner.cpp
│   ├── legalizer.cpp
│   ├── terminal_placer.cpp
│   ├── detailed_placer.cpp
│   └── small_solver.cpp
├── tests/
│   └── unit_tests.cpp
└── scripts/
    └── benchmark.py
```

## Build & Run

Requires a C++20 compiler with OpenMP (e.g. `g++ >= 11`) and CMake `>= 3.16`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build -j16
OMP_NUM_THREADS=16 ctest --test-dir build --output-on-failure
```

### Contest-Format Execution

```bash
./build/placer3d <input.txt> <output.txt> [--threads 128] [--mode portfolio|shrunk2d|pinden|true3d] [--seed 42] [--quiet]
```

### Full Benchmark & Official Evaluator Validation

```bash
python3 scripts/benchmark.py --threads 128
```

## Benchmark Results (Validated with Official `Problem B_evaluator_0719`)

Measured on dual AMD EPYC 7713 (128 physical cores, `--threads 128`). All 7 outputs passed the official evaluator with **zero violations** well under the 3,600s contest runtime limit.

| Benchmark | Instances | Nets | Status | Time (s) | **Our HPWL** | Final Rank #1 | vs Final #1 | Final Rank Equiv. | Beta Rank #1 |
|---|---:|---:|---|---:|---:|---:|---:|---|---:|
| `case1` | 8 | 6 | LEGAL | 0.12 | **81** | 97 | **0.835x** | **#1** (beats #1) | 100 |
| `case2` | 2,735 | 2,644 | LEGAL | 23.71 | **2,014,016** | 1,960,913 | 1.027x | **#2** (beats #2) | 2,189,151 |
| `case2_hidden` | 2,735 | 2,644 | LEGAL | 21.97 | **2,541,573** | 2,555,461 | **0.995x** | **#1** (beats #1) | 2,958,953 |
| `case3` | 44,764 | 44,360 | LEGAL | 115.02 | **32,447,580** | 30,247,740 | 1.073x | **#4** (beats #4) | 36,191,154 |
| `case3_hidden` | 44,764 | 44,360 | LEGAL | 107.71 | **28,399,283** | 27,650,329 | 1.027x | **#4** (beats #4) | 31,911,473 |
| `case4` | 220,845 | 220,071 | LEGAL | 369.81 | **290,672,857** | 274,026,678 | 1.061x | **#4** (beats #4) | 328,483,651 |
| `case4_hidden` | 220,845 | 220,071 | LEGAL | 416.29 | **312,591,420** | 301,193,374 | 1.038x | **#4** (beats #4) | 361,787,452 |
| **Total** | — | — | **7/7 LEGAL** | **1,055s** | **668,666,810** | **637,634,592** | **1.049x** | **#4 Overall** | **763,521,934** |
