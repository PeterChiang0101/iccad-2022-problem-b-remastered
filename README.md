# `placer3d` — 3D Analytical Placer with D2D Vertical Connections

High-performance, self-contained **C++20 + OpenMP** solver for the **ICCAD 2022 CAD Contest Problem B: 3D Placement with D2D Vertical Connections**, built from scratch with zero third-party or commercial EDA dependencies.

## Quick Start (Fresh Clone)

Works out of the box with zero external contest files required. Requires a C++20 compiler with OpenMP (e.g. `g++ >= 11`) and CMake `>= 3.16`.

```bash
# 1. Portable Release build (no -march=native by default)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/usr/bin/g++
cmake --build build -j8

# 2. Run self-contained unit & CLI regression tests (10/10 groups; contest tests auto-skip if absent)
OMP_NUM_THREADS=4 ctest --test-dir build --output-on-failure

# 3. Run the committed synthetic benchmark suite and emit JSON metrics
python3 scripts/benchmark.py --synthetic --threads 4 --json-out /tmp/synth_results.json

# 4. Visualize any placement output as a 3-panel SVG floorplan + HBT heatmap
python3 scripts/visualize.py \
  benchmarks/synthetic/synth_hetero_200.txt \
  results/synth_hetero_200.out \
  /tmp/synth_200.svg
```

### Build Options

| Option | Default | Purpose |
|---|---|---|
| `-DENABLE_NATIVE_ARCH=ON` | `OFF` | Enable `-march=native` in Release builds for local peak speed |
| `-DENABLE_SANITIZERS=ON` | `OFF` | Build with AddressSanitizer + UndefinedBehaviorSanitizer (`-fsanitize=address,undefined`) |

Example sanitizer verification:

```bash
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=/usr/bin/g++ -DENABLE_SANITIZERS=ON
cmake --build build-asan -j8
OMP_NUM_THREADS=2 ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build-asan --output-on-failure
```

## Architecture

```mermaid
flowchart TD
    IN["Input Netlist (.txt)"] --> PARSE["Validated Streaming Parser<br/>(CSR Netlist + Bounds/Dup Checks)"]
    PARSE -->|N <= 16| SMALL["Exhaustive Partition +<br/>Parallel SA Solver"]
    PARSE -->|N > 16| PORT["Bounded Process-Level Portfolio<br/>(mkstemp, --time-limit, atomic best)"]

    PORT --> S1A["True-3D ePlace<br/>(3D-FFT + BiHPWL + O(deg) FDA)"]
    PORT --> S1B["Shrunk-2D ePlace<br/>(2D-FFT + Perimeter-Ring Fillers)"]
    PORT --> S1C["Pin-Density Tiering<br/>(Asymmetric Tech-Aware Init)"]

    S1A --> DISC["Ratio-Aware Discretize<br/>+ Incremental FM / Bursts"]
    S1B --> DISC
    S1C --> S2["Coupled Bi-Die + Terminal ePlace<br/>(3× 2D-FFT + Sharp Polish Tail)"]
    DISC --> S2
    S1A -. "true3d_direct" .-> LG

    S2 --> COOPT["Iterative 3D Co-Optimization<br/>(Top-2 Cache + Lazy Gain FM)"]
    COOPT --> LG["4-Way Weighted Abacus Legalizer<br/>(LTR / RTL / W-LTR / W-RTL)"]
    LG --> TP["HBT Terminal Optimizer<br/>(Adaptive Radius + 2-Step Chains + Off-Grid)"]
    TP --> DP["Selective 3D Detailed Placement<br/>(PAVA, Ripple Swaps, k=3/4, ISM, Cross-Die)"]
    SMALL --> VER["Exact Internal Legality Verifier"]
    DP --> VER
    VER --> OUT["Output Placement (.out)"]
```

### Key Components

- **Validated Parser & Exact Verifier** ([src/parser.cpp](src/parser.cpp), [src/evaluator.cpp](src/evaluator.cpp)): Rejects negative/invalid counts, bad die bounds/utilization, duplicate names, and missing tech/cell/instance/pin references with descriptive errors. Mirrors `Problem B_evaluator_0719` bit-for-bit across row alignment, utilization, overlaps, crossing-net coverage, boundary clearance, and Chebyshev terminal spacing.
- **2D & 3D OpenMP Electrostatic Solvers** ([src/fft2d.cpp](src/fft2d.cpp), [src/fft3d.cpp](src/fft3d.cpp)): Radix-2 FFT DCT-II / IDCT-II / IDST-II solvers for $-\nabla^2 \phi = \rho$ with exact Neumann boundary conditions ($< 10^{-12}$ mode error in both 2D and 3D).
- **Multi-Paradigm Global Placement** (`src/global/`):
  - **True-3D BiHPWL + FDA + 3D-FFT** ([src/global/stage1_true3d.cpp](src/global/stage1_true3d.cpp)): Implements the Bistratal Wirelength model, Adaptive Planar Gradients, exact $O(\text{deg})$ Finite Difference Approximation (FDA) depth gradients (handling duplicate instance pins via per-instance aggregated min/max CSR), dynamic heterogeneous cell sizes/pin offsets, and 3D eDensity from Liao et al. (`arXiv:2310.07424v2`), with exact utilization-enforcing Top/Bottom fillers, free-$z$ optimization with $1/\sqrt{N}$ `z_wl_weight` scaling, hyperedge WL preconditioning, and a DREAMPlace-style adaptive step/density schedule.
  - **Shrunk-2D ePlace** ([src/global/stage1_shrunk2d.cpp](src/global/stage1_shrunk2d.cpp)): Effective 3D-scaled footprints with outer-perimeter-ring filler initialization.
  - **Coupled Bi-Die + Terminal ePlace** ([src/global/stage2_bidie.cpp](src/global/stage2_bidie.cpp)): Joint optimization of TopDie cells, BottomDie cells, and crossing-net virtual terminals with specialized degree-2 WA fast paths, thread-local scratch buffers, a `0.98` local whitespace cushion (`stage2_target_density`), gentle `0.04` warm-start density, best low-overflow snapshot + divergence/stall damping guard, and a stationary ultra-sharp polish tail.
- **Incremental Geometry-Aware Partitioner** ([src/partitioner.cpp](src/partitioner.cpp)): Exploits pin-density asymmetry across heterogeneous technologies, repairs tight utilization windows (down to 0.33%), auto-scales spatial bin grids (`bin_dim = 16/32/40`) and Phase 3 burst budgets with design size, and accelerates FM refinement, 3×3-bin spatial swaps, and connected-frontier multi-cell bursts using a **top-2 distinct-instance extrema cache** ($O(1)$ single-cell flip evaluation), **lazy gain invalidation** (`deg <= 64`), and `solo_gain` lower-bound pruning (~7× faster Phase 3 on 220K instances).
- **4-Way Abacus & Off-Grid HBT Optimizer** ([src/legalizer.cpp](src/legalizer.cpp), [src/terminal_placer.cpp](src/terminal_placer.cpp)): Evaluates `LTR`, `RTL`, `W-LTR`, and `W-RTL` Abacus passes and picks exact single-die min-HPWL; places hybrid bonding terminals via priority optimal-box assignment, **adaptive-radius local swap + 2-step augmenting-path chain moves**, and exact off-grid integer coordinate descent.
- **Selective 3D Detailed Placement** (`src/detailed/`): Modular suite combining $O(n \log n)$ PAVA single-row positioning, expanded optimal-region moves (`±6` rows/positions outside the optimal box) & ripple-assisted unequal-width swaps (`kMaxRipple = 8`), local row re-insertion (`±3` rows), $k = 3, 4$ sliding-window permutations, Hungarian Independent Set Matching (`kMaxSetSize = 32`), and ripple-assisted cross-die migration/swaps (`±2` rows, `±4` positions), with a **selective move policy** and non-regressing terminal re-optimization restore guard.
- **Strategy Registry & Robust Portfolio** ([include/placer3d/strategy.hpp](include/placer3d/strategy.hpp), [src/strategy.cpp](src/strategy.cpp), [src/main.cpp](src/main.cpp)): Declarative strategy lookup by name, strict CLI parsing, bounded concurrent worker pool (`<= --threads`), `mkstemp` temp files, worker exception isolation, `--time-limit` with atomic incremental best-output saving, deterministic tie-breaking, `--profile`, and `--metrics-json`.

## Placement Visualization

Generated directly from the committed synthetic benchmark ([benchmarks/synthetic/synth_hetero_200.txt](benchmarks/synthetic/synth_hetero_200.txt)) via [scripts/visualize.py](scripts/visualize.py):

![Synthetic 3D placement visualization](docs/assets/synth_200_placement.svg)

## CLI Reference

```bash
./build/placer3d <input.txt> <output.txt> [options]
```

| Flag | Description |
|---|---|
| `--threads N` | Positive OpenMP thread budget (default: `min(128, max_threads)`); caps concurrent portfolio workers |
| `--mode M` | `portfolio` (default, 8 strategies incl. `true3d-bihpwl`), `public_portfolio` (5 general-purpose strategies), `true3d` (True-3D BiHPWL+FDA+3D-FFT + FM + Stage 2), `true3d_direct` (single-run True-3D -> Legalize -> HBT -> DP), `shrunk2d`, `s2d_c40`, `pinden`, or any exact strategy name |
| `--seed S` | Non-negative `uint32` random seed (default: `42`) |
| `--time-limit T` | Wall-clock limit in seconds (`0` = unlimited); saves best legal placement incrementally |
| `--ablation A` | Override True-3D WL model: `plain`, `bihpwl_nofda`, `plain_fda`, or `bihpwl_fda` |
| `--profile` | Print per-stage runtime, iteration count, overflow, HPWL, and HBT count |
| `--metrics-json PATH` | Write machine-readable JSON run summary |
| `--quiet` | Suppress progress logs |
| `-h`, `--help` | Print usage and exit |

## Methodology & Reproducibility Disclosure

- **External contest assets**: ICCAD 2022 testcases, `Problem B_evaluator_0719`, and `reference_result/final.csv` are excluded via `.gitignore` because they are third-party contest assets. Obtain them from the official ICCAD 2022 CAD Contest Problem B distribution and verify integrity with:
  ```bash
  sha256sum -c docs/BENCHMARK_CHECKSUMS.txt
  ```
- **Verification labels**: `scripts/benchmark.py` explicitly distinguishes `OFFICIAL` (checked by `Problem B_evaluator_0719`) from `INTERNAL` (checked by `placer3d`'s built-in evaluator when the official binary is absent, e.g. in CI on synthetic designs).
- **Hardware & tuning transparency**:
  - Measured on **dual AMD EPYC 7713 (128 physical cores)** with `g++ 13.2.1` (`-O3 -march=native` for local benchmark runs). Contest entries originally ran under different evaluation hardware with a 1-hour-per-case limit.
  - **`portfolio` (`--mode portfolio --threads 128`)** contains 8 strategies whose parameter variants were selected with access to both public and hidden ICCAD 2022 cases; it is **not** a blind contest run.
  - **`public_portfolio` (`--mode public_portfolio --threads 16`)** uses 5 general-purpose strategies (`true3d-bihpwl`, `s2d-default`, `s2d-balanced`, `s2d-lowcut`, `pinden-default`) with **no hidden-case tuning**, capped at 16 threads (5 concurrent workers sharing 16 threads).
  - Reference `Final #1` in Table 1 comes from `reference_result/final.csv` (the best legal score per testcase across all finalists). Note that Liao et al. (2023) compare against a single overall 1st-place team across all cases (whose scores on `case2`, `case3`, and `case4` are `2,072,075`, `30,580,336`, and `281,315,669`), which accounts for the difference in headline "% vs 1st place".
- **Machine-readable logs**: Raw outputs are committed in `docs/benchmarks/`:
  - [portfolio_128t.json](docs/benchmarks/portfolio_128t.json) / [portfolio_128t.csv](docs/benchmarks/portfolio_128t.csv)
  - [public_portfolio_16t.json](docs/benchmarks/public_portfolio_16t.json) / [public_portfolio_16t.csv](docs/benchmarks/public_portfolio_16t.csv)
  - [ablation_true3d.json](docs/benchmarks/ablation_true3d.json)
  - [synthetic_4t.json](docs/benchmarks/synthetic_4t.json)

## Benchmark Results (Verified with Official `Problem B_evaluator_0719`)

### 1. Full 7-Case Results (`public_portfolio` @ 16T vs `portfolio` @ 128T)

| Benchmark | Insts | Nets | Final #1 (`final.csv`) | `public_portfolio` (16T, no hidden tuning) | vs Final #1 | HBTs | RT (s) | `portfolio` (128T) | vs Final #1 | HBTs | RT (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `case1` | 8 | 6 | 97 | **81** | **−16.49%** | 2 | 0.12 | **81** | **−16.49%** | 2 | 0.13 |
| `case2` | 2,735 | 2,644 | 1,960,913 | **1,929,845** | **−1.58%** | 557 | 43.21 | **1,917,411** | **−2.22%** | 537 | 31.64 |
| `case2_hidden` | 2,735 | 2,644 | 2,555,461 | **2,449,665** | **−4.14%** | 953 | 43.69 | **2,440,162** | **−4.51%** | 873 | 30.57 |
| `case3` | 44,764 | 44,360 | 30,247,740 | **29,656,566** | **−1.95%** | 9,228 | 358.08 | **29,605,465** | **−2.12%** | 9,238 | 249.83 |
| `case3_hidden` | 44,764 | 44,360 | 27,650,329 | **26,067,331** | **−5.73%** | 8,864 | 354.57 | **26,041,774** | **−5.82%** | 9,059 | 230.03 |
| `case4` | 220,845 | 220,071 | 274,026,678 | **265,357,348** | **−3.16%** | 55,848 | 708.86 | **264,762,886** | **−3.38%** | 62,138 | 651.50 |
| `case4_hidden` | 220,845 | 220,071 | 301,193,374 | **286,450,399** | **−4.89%** | 63,801 | 719.48 | **286,750,583** | **−4.80%** | 71,409 | 589.16 |
| **Total (7 cases)** | — | — | **637,634,592** | **611,911,235** | **−4.03% (0.9597×)** | — | **2,228.02** | **611,518,362** | **−4.10% (0.9590×)** | — | **1,782.86** |

All 7/7 outputs passed `Problem B_evaluator_0719` with zero violations in both modes. In `public_portfolio` (16T, zero hidden-case tuning), the single general recipe `s2d-default` won `case3`, `case3_hidden`, `case4`, and `case4_hidden`, while `pinden-default` won `case2` and `s2d-balanced` won `case2_hidden`.

### 2. Comparison with Published SOTA Literature (6 Nontrivial Cases)

| Benchmark | Contest Best (`final.csv`) | Chen et al. (2023) | Liao et al. (2023, GPU, `arXiv:2310.07424v2`) | `placer3d` `public_portfolio` (CPU, 16T) | `placer3d` `portfolio` (CPU, 128T) |
|---|---:|---:|---:|---:|---:|
| `case2` | 1,960,913 | 2,011,447 | 1,944,656 | **1,929,845** | **1,917,411** |
| `case2_hidden` | 2,555,461 | 2,514,597 | 2,462,553 | **2,449,665** | **2,440,162** |
| `case3` | 30,247,740 | 30,302,643 | 30,062,713 | **29,656,566** | **29,605,465** |
| `case3_hidden` | 27,650,329 | 27,135,602 | 26,727,327 | **26,067,331** | **26,041,774** |
| `case4` | 274,026,678 | 272,327,370 | 267,400,694 | **265,357,348** | **264,762,886** |
| `case4_hidden` | 301,193,374 | 296,655,075 | 289,245,272 | **286,450,399** | **286,750,583** |
| **Total (6 cases)** | 637,634,495 | 630,946,734 | 617,843,215 | **611,911,154** | **611,518,281** |
| **Mean ratio vs `final.csv` #1** | 1.0000× | — | 0.9753× | **0.9642×** | **0.9619×** |
| **Mean ratio vs Chen et al.** | — | 1.0000× | — | **0.9688×** | **0.9665×** |
| **Mean ratio vs Liao et al.** | — | — | 1.0000× | **0.9886×** | **0.9863×** |

Both `placer3d` `public_portfolio` (CPU-only, 16T, no hidden-case tuning) and `portfolio` (CPU-only, 128T) outperform Liao et al. (2023, RTX 3090Ti GPU) on **all 6/6 individual nontrivial benchmarks** and on 6-case total (**−0.96% / −5.93M** for `public_portfolio`; **−1.02% / −6.32M** for `portfolio`), while beating Chen et al. (2023) by **−3.02% / −3.08%** in total HPWL (`0.9688×` / `0.9665×` mean ratio). Note that Liao et al. Table I prints `289,245,472` for `case4_hidden` while Table II prints `289,245,272`; both `placer3d` configurations beat both values.

### 3. 4-Way Wirelength Model Ablation (`--mode true3d_direct`, No FM / Stage 2)

Single-run True-3D ePlace (`256×256×8` 3D-FFT on `case3`+, `128×128×8` on `case2`+, portable Release, 16T, official evaluator; raw log in [docs/benchmarks/ablation_true3d.json](docs/benchmarks/ablation_true3d.json)):

| Benchmark | `plain` WL (HBTs) | `bihpwl_nofda` WL (HBTs) | `plain_fda` WL (HBTs) | `bihpwl_fda` WL (HBTs) |
|---|---:|---:|---:|---:|
| `case2` | 2,134,264 (325) | 2,250,993 (297) | 2,137,392 (259) | **2,069,439 (295)** |
| `case2_hidden` | 2,743,312 (355) | 2,881,238 (337) | 2,750,227 (359) | **2,528,529 (466)** |
| `case3` | 32,501,564 (3,279) | **32,384,455 (2,777)** | 33,509,961 (4,765) | 32,394,626 (2,726) |
| `case3_hidden` | 28,320,567 (3,570) | **28,222,492 (3,272)** | 29,332,053 (3,461) | 28,735,110 (4,184) |
| **Mean ratio vs `bihpwl_fda`** | 1.0263× (0.98×) | 1.0523× (0.88×) | 1.0439× (1.06×) | **1.0000× (1.00×)** |

Consistent with Liao et al. (2023), enabling FDA on Plain HPWL hurts both wirelength (`+4.39%`) and cutsize (`+5.59%`), whereas pairing Bistratal WL with FDA yields the best overall wirelength across the suite (including `2,528,529` on `case2_hidden` in 4.35s without FM or Stage 2, already beating Final #1 `2,555,461`). On `case4` (220,845 instances), native `true3d_direct` completes in **129.05s** (3D-FFT Stage 1: 32.71s) at `299,707,472` HPWL with only `20,243` HBTs.

## Project Structure

```text
.
├── CMakeLists.txt
├── LICENSE                          # MIT License
├── README.md
├── .github/workflows/ci.yml         # Release/Debug, ASan+UBSan, synthetic regression CI
├── benchmarks/synthetic/            # Committed reproducible testcases (8 & 200 insts)
├── docs/
│   ├── BENCHMARK_CHECKSUMS.txt      # SHA-256 checksums for external contest assets
│   ├── PLAN.md                      # Design notes & verified milestone log
│   ├── assets/synth_200_placement.svg
│   └── benchmarks/                  # Machine-readable JSON & CSV benchmark logs
├── include/placer3d/                # Public headers (incl. fft3d.hpp, strategy.hpp)
├── src/
│   ├── main.cpp                     # Strict CLI, bounded/time-limited portfolio runner
│   ├── strategy.cpp                 # Declarative strategy registry & name-based lookup
│   ├── parser.cpp / evaluator.cpp   # Validated I/O & exact legality/HPWL checker
│   ├── fft2d.cpp / fft3d.cpp        # OpenMP 2D & 3D DCT/IDCT/IDST Poisson solvers
│   ├── global/                      # common.hpp, stage1_true3d, stage1_shrunk2d, stage2_bidie
│   ├── partitioner.cpp              # Top-2 extrema cache + lazy-gain FM & burst refinement
│   ├── legalizer.cpp                # 4-way weighted Abacus legalizer
│   ├── terminal_placer.cpp          # Adaptive-radius swaps, 2-step chains, off-grid descent
│   ├── detailed/                    # common.hpp, row_optimizer, cell_moves, matching, cross_die
│   └── small_solver.cpp             # Exact partition enumeration + parallel SA (N <= 16)
├── scripts/
│   ├── benchmark.py                 # Official/internal harness with JSON/CSV export
│   ├── gen_synthetic.py             # Deterministic synthetic ICCAD-2022 generator
│   └── visualize.py                 # Zero-dependency 3-panel SVG layout visualizer
└── tests/unit_tests.cpp             # 10 self-contained test groups + optional contest tests
```

## License

Released under the [MIT License](LICENSE).
