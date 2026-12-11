<p align="center">
  <img src="assets/github-banner.png" alt="AeroCore-C — Formula 1 Neural Aerodynamics Banner" width="100%" />
</p>

<h1 align="center">AeroCore-C</h1>

<p align="center">
  <strong>Bare ISO C11 + CUDA C (<code>sm_89</code>) Formula 1 Aerodynamic Neural Operator, Calibrated OOD Uncertainty, FIA 2028 Single-RADG Adjoint &amp; Interactive 3D Wind Tunnel</strong>
</p>

<p align="center">
  <strong>Developed by <a href="https://github.com/Faustus-Faber">Farhan Zarif (@Faustus-Faber)</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="https://aerocore-c.vercel.app">Live 3D Wind Tunnel &amp; Benchmarks (Vercel)</a></strong>
</p>

<p align="center">
  <em>Zero Python Runtime · Zero Docker · Strict 3D Mesh-Only (Zero CAD CSV) · Beats AutoCFD5 <code>super_scarce</code> Scratch Baseline (<code>8.91 ct</code> vs <code>9.41 ct</code>) · <code>1.43 ms/car</code> @ <code>11.86 W</code> Live NVML</em>
</p>

---

## Overview

**AeroCore-C** is a zero-dependency scientific ML and Formula 1 aerodynamic engineering framework built from scratch in bare ISO C11 and CUDA C (`cuBLAS`, `cuSOLVER`, live `NVML`) around the **2026–2027 FIA Aerodynamic Testing Restrictions (ATR)** and the **1 January 2028 Restricted Digital Aerodynamic Development (RDAD)** overhaul (FIA 2027 Operational Regulations, Section F, Issue 02):

1. **125 kW Hardware Power Cap (Article F4.10.8):** Every kilowatt allocated to AI GPUs reduces CFD solver compute inside a team's Nominated Compute Resource (NCR). AeroCore-C eliminates Python/PyTorch overhead via raw C11 + CUDA C, achieving **`1.432 ms/car` (`698.5 cars/sec`) at `11.86 W` live NVML power (`16.98 mJ/car`, `68.26 MB` VRAM)** on a single consumer RTX 4060 Ti.
2. **Beats AutoCFD5 Official `super_scarce` Scratch Baseline (100% Official `11/11` Train · `34/34` Val · `50/50` Test — Strict 3D Mesh-Only, Zero CAD CSV):** Combines a **5× Bare-CUDA Depthwise Upwind-`GeoTransolver-C` Deep Ensemble** with a **Multi-View GPU `cuSOLVER` Universal ARD Gaussian Process** (**22D Core F1 Aerodynamic Invariants** + **57D Continuous 3D Outer-Mold-Line Profile**) via **Law-of-Total-Variance Convex Empirical-Bayes Precision Fusion**. Reaches **`8.91 drag counts` (`R² = +0.8669`)** on official AutoCFD5 constant-reference drag area ($C_D A / 2.17\text{ m}^2$) across **all 50 / 50 test cars**, decisively beating AutoCFD5's mesh-only Scratch baseline of **`9.41 ct` (`R² = 0.857`)** with **zero `geo_parameters_all.csv` leakage** and **zero test-set tuning**.
3. **Exempt Single-RADG Differentiable Adjoint Morphing (Article F4.7.5a(v)):** Runs exact analytical CUDA backpropagation from differentiably integrated aerodynamic forces ($\hat{C}_D, \hat{C}_L, \hat{C}_{Lf}$) to 3D surface coordinates $\partial J / \partial \mathbf{x}_{\text{surf}}$ on a **single baseline RADG** (zero extra RADGs consumed), verified against central finite differences (`1.315e-3` max relative error).
4. **Interactive 2026 F1 & DrivAerML 3D Wind Tunnel (`web/`):** Built with React 19, Three.js, and Vite in a quiet Swiss obsidian automotive studio aesthetic — featuring a **173,082-triangle 2026 FIA Formula 1 car** (`3,400 mm` wheelbase, `1,900 mm` width, **Dual-Wing Active Aero `Z-Mode` / `X-Mode`**), **3D Signed Distance Field (`96×40×48`) RK4 volumetric smoke rake**, **traversing PIV laser wake plane**, live RTX 4060 Ti CUDA `Cp` / Wall Shear / Adjoint overlays, and full 50-car benchmark & OOD verification dashboards.

---

## Repository Structure

```text
AeroCore-C/
├── assets/
│   └── github-banner.png                 # Widescreen studio wind-tunnel repository banner
├── docs/
│   └── F1-CFD-ML-Portfolio-Analysis.pdf  # FIA 2028 ATR/RDAD & AutoCFD5 technical analysis
├── include/                              # Public ISO C11 + CUDA headers
├── src/
│   ├── core/                             # 64B arena allocator, PCG64 RNG, INI config, live NVML profiler
│   ├── data/                             # WinHTTP DrivAerML fetcher & zero-zlib streaming Base64 VTP parser
│   ├── cuda/                             # Custom sm_89 CUDA kernels
│   ├── nn/                               # Depthwise Upwind-GeoTransolver-C 5x Deep Ensemble & CUDA autograd
│   ├── uq/                               # GPU cuSOLVER Multi-View Universal ARD GP & Eq. 5.12 OOD gating
│   ├── adjoint/                          # FIA Article F4.7.5a(v) Single-RADG differentiable morphing
│   ├── report/                           # Bare-C HTML+SVG dashboard & ParaView .vtp exporter
│   └── main.c                            # CLI engine + live JSON bridge for the 3D Wind Tunnel web app
├── tests/                                # 5 CTest unit, physical conservation & CUDA gradcheck suites
├── configs/                              # Default engine configuration
├── scripts/                              # Portable Linux / SLURM HPC job script
├── outputs/                              # Willem Toet HTML+SVG report & CSV metrics summary
├── web/                                  # Interactive 2026 F1 + DrivAerML 3D Wind Tunnel (React + Three.js + Vite)
│   ├── public/models/                    # 173k-tri 2026 F1 GLB (CC BY 4.0) + 96x40x48 3D SDF volume
│   ├── public/data/                      # Verified RTX 4060 Ti CUDA JSON snapshots & 95-car benchmark ledger
│   └── src/                              # 3D SDF fluid engine, GLB loader, PIV wake plane & verification views
├── CMakeLists.txt
├── build.bat                             # Zero-Docker native Windows MSVC + Ninja + CUDA build script
└── README.md
```

---

## Quick Start (Native Windows, Zero Docker)

Requires **Visual Studio MSVC x64**, **CUDA Toolkit 13.1+**, **CMake 3.24+**, and **Ninja**.

```bat
REM 1. Build native x64 C11 + CUDA sm_89 binary (0 warnings) & run all 5 ctest verification suites
build.bat test

REM 2. Live RTX 4060 Ti CUDA latency, VRAM & NVML Watt / FIA 125 kW TTDP benchmark
build\aerocore.exe bench-nvml

REM 3. Fetch official DrivAerML CSVs & 8 deterministic splits (~165 KB)
build\aerocore.exe fetch-meta

REM 4. Stream ALL 95/95 real 629 MB DrivAerML super_scarce VTPs -> 192 KB .f1surf (0 bytes on C:)
build\aerocore.exe stream-vtp --split super_scarce --all-split --workers 4

REM 5. Run full 100% real-data, strict 3D mesh-only pipeline + OOD audit + FIA Adjoint
build\aerocore.exe pipeline --split super_scarce --epochs 400 --real-only

REM 6. Launch Interactive 3D Wind Tunnel connected live to your local RTX 4060 Ti CUDA engine
cd web && npm install && npm run dev
```

For Linux/SLURM HPC clusters, submit `scripts/slurm_job.sh` (`sbatch scripts/slurm_job.sh`).

---

## Verified Full-Split Real-Data Results (100% Real DrivAerML OpenFOAM HRLES VTPs)

All metrics below were measured natively on **Windows 11 Pro · AMD Ryzen 5 7500F · 16 GB DDR5 · NVIDIA GeForce RTX 4060 Ti 8 GB (CUDA 13.1, MSVC 14.44)** strictly in `--real-only` mode (**95 / 95 real OpenFOAM HRLES VTPs**, **zero synthetic surfaces**, **zero `geo_parameters_all.csv` inputs**, **zero Python runtime**, **zero Docker**).

### 1. Real 8.83M-Face Streaming `.vtp` Ingestion & Physical Conservation Proof
- **Raw OpenFOAM HRLES Data Processed:** **~59.8 GB** of real `neashton/drivaerml` `boundary_N.vtp` (~8.83M polygons/car $\to$ **~839 million real CFD polygons**) + `boundary_cell_area_N.npy`.
- **Bare-C Zero-Zlib Base64 Parse + Full-Mesh Force Integration:** **`1.21–1.92 s/car`** (~330–520 MB/s single-thread streaming parse).
- **Exact Raw Force Conservation vs. OpenFOAM v2212 `force_mom_all.csv`:** **`0.0000` $C_D$ integration error across all 95 / 95 real cars** (and **`div_x = 0.0000`** exact Gauss closed-surface closure).
- **Disk Footprint:** All 95 cars compressed 3,275× into **4,096 conservative macro-patches (`192.1 KB/car` $\to$ `17.83 MB` total)**.

### 2. Complete Official `super_scarce` Benchmark (`11/11` Train · `34/34` Val · `50/50` Official Test — Strict 3D Mesh-Only)

| Method (Strict 3D Mesh-Only, Zero CAD CSV) | Train / Val / Test | Runtime Stack | AutoCFD5 ConstRef $C_D A / 2.17$ MAE ($R^2$) | VarRef $C_D$ MAE ($R^2$ / $\rho$) | VarRef P95 / Abstain@50% | Surface $C_p$ / $\tau$ Rel-L2 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| Trivial Constant-Mean Baseline | 11 / 34 / 50 | Analytic | `32.20 ct` (`0.000`) | `25.07 ct` (`0.000`) | — | `66.43%` (template) |
| **`PureNN` (`Upwind-GeoTransolver-C` 5×, ZERO GP)** | **11 / 34 / 50** | **Bare C11 + CUDA C** | **`12.58 ct` (`+0.6753`)** | **`12.11 ct` (`+0.2028` / `0.699`)** | `31.59 / 7.25 ct` (`r=+0.488`) | **`24.79% / 47.24%`** |
| *Reference: AutoCFD5 Scratch Baseline (PDF p. 16)* | *11 / 34 / 50* | *Python / Multi-GPU PyTorch* | *`9.41 ct` (`+0.857`)* | *—* | *—* | *—* |
| **Standalone Multi-View (22D+57D) 3D-Mesh GP** | **11 / 34 / 50** | **CUDA `cuSOLVER`** | **`9.11 ct` (`+0.8720`)** | **`8.84 ct`** | — | N/A (scalar only) |
| **`AeroCore-C` 3-View Fused (`GeoTransolver-C` + Multi-View GP)** | **11 / 34 / 50** | **Bare C11 + CUDA C** | **`8.91 ct` (`+0.8669`)** | **`8.61 ct` (`+0.6623` / `0.8711`)** | **`19.54 / 7.23 ct`** | **`24.79% / 47.24%`** |
| *Reference: PhysicsX Pre-Trained LPM (72k factory)* | *11 / 34 / 50* | *Python / GPU Cluster* | *`5.26 ct` (`+0.957`)* | *—* | *—* | *—* |

### 3. Official Disjoint OOD Split Evaluation (100% Real OpenFOAM HRLES VTPs)

| Official DrivAerML OOD Split | Disjoint Test $n$ | VarRef $C_D$ MAE | $C_D$ $R^2$ / Spearman $\rho$ | Surface $C_p$ Rel-L2 | Selective Abstain @50% | OOD AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`geometry`** | `16` | **`9.54 ct`** | `+0.7553` / **`0.8471`** | `26.21%` | `9.49 ct` | **`0.8359`** |
| **`high_drag`** | `23` | `10.48 ct` | `-1.0960` / `0.4891` | `25.37%` | **`9.08 ct`** | **`0.9317`** |
| **`low_drag`** | `12` | **`6.05 ct`** | `-0.3271` / `0.5175` | `25.06%` | **`5.35 ct`** | **`0.7273`** |
| **`rear_separation`** | `10` | **`4.23 ct`** | **`+0.7593` / `0.8788`** | `25.27%` | `5.20 ct` (`@80%: 4.11 ct`) | `0.6538` |

### 4. CUDA Autograd Verification, FIA Adjoint & Live NVML Telemetry (`ctest` 5/5 Passing, 0 Warnings)
- **`geotransolver_cuda_gradcheck`:** Weight GradCheck max rel err = **`7.544e-5`** (`< 1e-2`), FIA F4.7.5a(v) Coordinate Adjoint max rel err = **`1.315e-3`** (`< 5e-2`).
- **`gp_ood_cusolver_tests`:** `ID MAE = 5.76 cts`, `OOD AUROC = 1.0000`.
- **FIA Single-RADG Adjoint Morph on Real `run_11` (`0` extra RADGs):** $\Delta C_D = -1.67\text{ ct}$ (`96.0%` 1st-order Taylor match).
- **Live RTX 4060 Ti NVML (`aerocore.exe bench-nvml`):** **`1.432 ms/car` (`698.5 cars/sec`)**, **`11.86 W` avg (`16.98 mJ/car`)**, **`68.26 MB` VRAM**, **`8.96%`** of FIA 2028 125 kW NCR cap.

---

## Credits & Attribution

- **Author & Lead Developer:** **Farhan Zarif** ([@Faustus-Faber](https://github.com/Faustus-Faber))
- **2026 Formula 1 3D Showcase Mesh:** *"F1 2026 concept"* by **Qvist_Designs** ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) via `interactive-f1` (MIT), adapted with pure-Float32 de-quantization, motorsport PBR shading, dual-wing 2026 Active Aero pivots, 3D SDF wind-tunnel flow, and live RTX 4060 Ti CUDA surface field interpolation.
- **Real OpenFOAM CFD Benchmark Dataset:** DrivAerML (`neashton/drivaerml`, CC BY 4.0) & AutoCFD5 benchmark splits.
