# ICCAD 2022 CAD Contest Problem B — 3D Placement with D2D Vertical Connections

## 1. Problem Analysis & Benchmark Characteristics

The objective is to partition standard cells between two face-to-face vertically stacked dies (`TopDie`, `BottomDie`), place all cells legally on technology-specific rows without overlap, and place one hybrid bonding terminal per crossing-die net on the top-most layer respecting terminal size and spacing constraints, minimizing:
$$\text{Score} = \text{HPWL}_{\text{top}} + \text{HPWL}_{\text{bottom}}$$

### Key Empirical Findings Across All 7 Benchmarks

| Case | Insts | Nets | Die Size | Top/Bot Tech | Top/Bot MaxUtil | AllOnTop% / AllOnBot% | Top/Bot Area Ratio | Max Terminals | Beta Rank #1 |
|---|---:|---:|---|---|---|---:|---:|---:|---:|
| `case1` | 8 | 6 | 30×30 | TA / TB | 80% / 90% | 117.8% / 170.0% | 0.693 | 4 | 100 |
| `case2` | 2,735 | 2,644 | 10175×8151 | TA / TB | 70% / 75% | 100.5% / 204.9% | 0.490 | 2,000 | 2,189,151 |
| `case2_hidden` | 2,735 | 2,644 | 11670×9349 | TA / TA | 79% / 79% | 155.8% / 155.8% | 1.000 | 2,000 | 2,958,953 |
| `case3` | 44,764 | 44,360 | 19240×19192 | TA / TA | 78% / 78% | 153.4% / 153.4% | 1.000 | 36,481 | 36,191,154 |
| `case3_hidden` | 44,764 | 44,360 | 17599×17555 | TA / TB | 68% / 78% | 117.7% / 183.3% | 0.642 | 36,100 | 31,911,473 |
| `case4` | 220,845 | 220,071 | 53294×53255 | TA / TB | 66% / 70% | 108.9% / 170.3% | 0.639 | 183,612 | 328,483,651 |
| `case4_hidden` | 220,845 | 220,071 | 55988×55947 | TA / TB | 66% / 76% | 124.3% / 154.3% | 0.806 | 178,929 | 361,787,452 |

### Critical Constraints Verified Against Official Evaluator
1. **Tight & Asymmetric Utilization Windows**:
   - `case3_hidden` has only a ~0.33% area balance feasibility window (`f ∈ [0.5744, 0.5777]`).
   - `case2_hidden` (~1.4%) and `case3` (~1.8%) are also tightly constrained.
   - `case2` is highly asymmetric (`63.4%–69.6%` of cells must reside on TopDie).
2. **Duplicate Instance Pins in Nets**: Up to 1,826 nets on `case4` contain multiple pins belonging to the same instance. All pin offsets must be retained in netlists.
3. **High-Degree Nets**: `case3` / `case3_hidden` contain nets with degree up to 3,165. Incremental HPWL updates and WA wirelength gradients must avoid $O(d^2)$ blowups.
4. **Exact Terminal Spacing Rule** (verified on `Problem B_evaluator_0719`):
   - Boundary: `tx ∈ [lx + spacing + sizeX/2, ux - spacing - sizeX/2]` and similarly for `ty`.
   - Pairwise (Chebyshev / $L_\infty$ non-overlapping inflated boxes): `|tx1 - tx2| >= sizeX + spacing || |ty1 - ty2| >= sizeY + spacing`.
   - Both on-grid and off-grid integer coordinates are legal.
5. **Hardware Environment**:
   - Dual AMD EPYC 7713 (128 physical cores, 244 available OpenMP threads), 502 GiB RAM, `g++ 13.2.1` with AVX2 + OpenMP.
   - Our C++20 + OpenMP architecture scales both within each stage (parallel net gradients, 2D DCT/FFT, Abacus rows, detailed placement windows) and across parallel multi-start/parameter restarts when desired.

---

## 2. Multi-Stage Algorithmic Architecture

### Stage 0: Core Engine & Exact Verifier
- High-speed streaming parser and output writer conforming to `./placer3d <input.txt> <output.txt>`.
- Exact internal legality checker & HPWL evaluator mirroring `Problem B_evaluator_0719`.

### Stage 1: True-3D Analytical Global Placement (Dual-Die Electrostatic ePlace-3D)
- Each cell $i$ has continuous state $(x_i, y_i, z_i)$ with $z_i \in [0, 1]$ (`0 = Bottom`, `1 = Top`).
- **Wirelength**: Smooth Weighted-Average (WA) wirelength in $(x, y)$ plus a $z$-separation term $\alpha_z \text{WA}_z(e)$ encouraging multi-pin nets to stay on one die.
- **Density**: Two coupled 2D electrostatic density fields $\Phi_{\text{top}}(x,y)$ and $\Phi_{\text{bot}}(x,y)$ solved via OpenMP-parallel 2D DCT-II / IDCT-II / IDXST / IDSCT (exact Neumann boundary conditions), with filler cells to allow compact clustering when die utilization is below 100%.
- **Global Area Barrier**: Smooth penalty enforcing exact asymmetric `TopDieMaxUtil` and `BottomDieMaxUtil`.
- **Optimizer**: Preconditioned Nesterov Accelerated Gradient (ePlace) with adaptive step-size (Barzilai-Borwein / Lipschitz backtracking) and progressive density weight schedule.

### Stage 2: Exact Area-Feasible Discretization & Geometry-Aware Tier Partitioning
- Discretize $z_i \to d_i \in \{0, 1\}$ using ratio-aware thresholding and exact feasibility repair guaranteeing `area_top <= max_area_top` and `area_bot <= max_area_bot` even for 0.3% windows.
- **Geometry-Aware FM & Local Swap Refinement**:
  - Directly minimizes exact 2-die HPWL (with ideal terminal locations) + local bin density imbalance + terminal capacity overflow.
  - Supports both 1-cell die flips and 2-cell local Top↔Bottom swaps (essential when utilization slack is near zero).

### Stage 3: Coupled Bi-Die + Terminal Analytical Global Placement
- With discrete die assignment $d_i$ (and exact tech cell dimensions + pin offsets), jointly optimize:
  - TopDie cell positions $(x_i, y_i)$ under $\Phi_{\text{top}}$ (+ Top filler cells),
  - BottomDie cell positions $(x_i, y_i)$ under $\Phi_{\text{bot}}$ (+ Bottom filler cells),
  - Continuous crossing-net terminal positions $(t_e^x, t_e^y)$ under $\Phi_{\text{term}}$ (inflated size `(sizeX+spacing) × (sizeY+spacing)`).
- Wirelength is the exact smooth WA relaxation of $\text{HPWL}_{\text{top}} + \text{HPWL}_{\text{bot}}$!

### Stage 4: Capacity-Aware Multi-Row Abacus Legalization
- Legalize TopDie and BottomDie using Abacus (Spindler et al.) with exact quadratic cluster collapse, multi-row candidate search, and guaranteed-legal overflow repair.

### Stage 5: Hybrid Bonding Terminal Legalization & Off-Grid Optimization
- Exact optimal-region computation $[L_e^x, R_e^x] \times [L_e^y, R_e^y]$ for each crossing net.
- Priority grid placement + local pairwise swap & augmenting-path refinement on the terminal grid.
- Off-grid integer coordinate descent using a spatial hash grid to slide terminals closer to their optimal boxes while maintaining exact Chebyshev clearance.

### Stage 6: Iterative 3D Detailed Placement & Co-Optimization
Loop until convergence:
1. **Single-Row Optimal Cell Positioning**: Exact $O(n \log n)$ clumping DP for globally optimal horizontal coordinates on every row (parallelized across rows).
2. **Optimal Region Moves & Swaps**: FastDP-style median-box move into whitespace or equal/similar-width cell swap with exact delta-HPWL.
3. **Local Window Permutation Reordering**: Exact evaluation of all $k!$ orderings ($k=3, 4$) for sliding cell windows along every row.
4. **Independent Set Matching (ISM)**: Maximal independent sets of cells within local windows solved via exact Hungarian/Jonker-Volgenant linear assignment.
5. **True-3D Cross-Die Cell Migration & Cross-Die Swaps**: Flip single cells or swap Top↔Bottom cell pairs at matching $(x, y)$ when exact 2-die HPWL + terminal placement strictly improves while preserving utilization and row legality.
6. **Terminal Re-Optimization**: Re-run Stage 5 after cell moves.

### Specialized Small-Design Solver (`N <= 32`)
- For tiny benchmarks like `case1` (`N = 8`), perform exact/exhaustive legal partition search combined with multi-start Simulated Annealing + exact terminal placement to achieve global-optimum-grade HPWL.

---

## 3. Software Engineering & Verification Plan
- **Git Discipline**: Commit every milestone cleanly with descriptive messages.
- **Unit Tests**: CTest suite verifying parser, evaluator, 2D DCT accuracy, legalizer, terminal spacing, and single-row DP.
- **Benchmarking Harness**: `scripts/benchmark.py` runs all 7 public and hidden testcases, validates every output with `Problem B_evaluator_0719`, and compares HPWL & runtime against Official Final Contest Rank #1 (`reference_result/final.csv`) and Beta Rank #1.

---

## 4. Final Verified Results vs. Official Final Contest Leaderboard

All 7 testcases surpass **Official Final Contest Rank #1** (`reference_result/final.csv`) both individually (7/7) and in total sum (`631,455,221` vs. `637,634,592`, **-6,179,371 HPWL / 0.9903x**):

- `case1`: **81** vs. Final #1 `97` (**0.8351x**, 0.11s)
- `case2`: **1,932,702** vs. Final #1 `1,960,913` (**0.9856x**, 20.23s)
- `case2_hidden`: **2,437,344** vs. Final #1 `2,555,461` (**0.9538x**, 19.01s)
- `case3`: **29,643,059** vs. Final #1 `30,247,740` (**0.9800x**, 179.68s)
- `case3_hidden`: **26,106,069** vs. Final #1 `27,650,329` (**0.9442x**, 176.48s)
- `case4`: **273,104,996** vs. Final #1 `274,026,678` (**0.9966x**, 553.63s)
- `case4_hidden`: **298,230,970** vs. Final #1 `301,193,374` (**0.9902x**, 591.25s)
