# umlip-al-bench

**Protocol-driven uMLIP Stress-Testing & Active Learning Closed-Loop Benchmark Framework**

**English** | [中文](README_zh.md)

[![CPU CI](https://github.com/sayazss92226-droid/Umlip-al-benchmark-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/sayazss92226-droid/Umlip-al-benchmark-framework/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

`umlip-al-bench` is a **protocol-decoupled, leakage-proof active learning (AL) benchmark and stress-testing framework** for universal Machine Learning Interatomic Potentials (uMLIPs). Built around 7 runtime `@runtime_checkable` Python `Protocol` boundaries and a canonical `.extxyz` data contract, it evaluates active learning strategies against strictly paired `Random` baselines from identical Round-0 weights—spanning **4 chemical bonding regimes (Cu, Si, 3C-SiC, MgO) × 4 frame selection strategies (16/16 completed experiments on RTX 5080)**.

---

## Key Highlights & Results Overview

![4x4 Benchmark Learning Curves](docs/figures/matrix_learning_curves.png)

- **Protocol-Driven 9-Layer Architecture**: Swap interatomic potential backends (`MACEBackend`), oracles (`TeacherMLIPOracle`, `QEOracle` for Quantum ESPRESSO), samplers (`MDStressSampler`), UQ estimators (`QbCUncertainty`), selectors, replay trainers, and frozen evaluators independently.
- **Zero-Leakage `.extxyz` Contract**: Every train/val/frozen-test boundary is enforced across 3 independent checks: `frame_id`, PBC-wrapped `geom_hash`, and trajectory-level `split_group` isolation, plus automatic interatomic-collapse checks and student calculator stripping.
- **Controlled 4 × 4 Empirical Findings**:
  - On **elemental pools** (Cu FCC metallic, Si diamond covalent), `QuantileFPS` with `mean_force_std` achieves **14.00 meV/Å** on Cu (**-29.4%** vs. Random, matching Random's 46-frame accuracy at **26 frames**) and reaches the `mace-small` ($L=0$) cross-melting floor on Si (**40.23 meV/Å**, **-22.8%** early advantage at Round 1).
  - On **polar covalent (3C-SiC) and ionic (MgO) mixed pools**, unstratified UQ selection lets high-disagreement non-stoichiometric vacancy structures (Si vacancies in 3C-SiC; O and Mg vacancies in MgO) monopolize **70%–75%** of the labeling budget, triggering minority-config forgetting in Round 4. **`StratifiedQuantileFPS`** solves this completely—winning **all 4 rounds** on both systems (**-7.8%** Force RMSE / -23.7% Energy MAE on 3C-SiC; **-30.2%** Force RMSE to **150.76 meV/Å** on MgO, beating Random's 48-frame finale already at **18–28 frames**).

---

## Frame Selection Strategies Explained

All selectors implement the shared `FrameSelector` protocol in [src/umlip_al_bench/selectors/](src/umlip_al_bench/selectors/) and avoid previously labeled geometries in descriptor space via `existing_descriptors`:

| Selector | Mechanism & Acquisition Logic | Strengths & Known Failure Modes |
| :--- | :--- | :--- |
| **`RandomSelector`** | Uniform sampling without replacement from clean MD stress candidates using the same budget and shared Round-0 committee. | Unbiased baseline covering all config families/temperatures uniformly, but wastes early budget on already-learned equilibrium frames and can destabilize on noisy defect tails. |
| **`WindowFPSSelector`** | Static UQ window (`[low_threshold_ev_ang, high_threshold_ev_ang]`) + greedy Max-Min Farthest Point Sampling (FPS) over L2-normalized MACE descriptors. | Works well when committee uncertainty stays calibrated (Cu: -12.0%), **but static thresholds fail to transfer across bonding scales/rounds**. On 3C-SiC and MgO, a fixed lower threshold (0.03 eV/Å) passes nearly the whole pool, degrading into pure geometric FPS that pulls 25%–35% room-temperature (300 K) equilibrium boundary outliers. |
| **`QuantileFPSSelector`** | Safety bounds + adaptive top `top_uq_fraction` (default 25%) ranking (`max_force_std` or `mean_force_std`) + cross-round FPS deduplication. | Eliminates manual per-system threshold tuning; excels on homogeneous **elemental** systems (Cu: **-29.4%**, Si: **40.23 meV/Å**). However, on heterogeneous multi-element pools it still lets one high-UQ vacancy family consume 70%–75% of total budget. |
| **`StratifiedQuantileFPSSelector`** | Groups candidates by structural family (stripping MD temperature suffixes via `extract_config_group`) → guarantees `floor=1` per family → caps any single family at `ceil(max_group_fraction * budget)` (default 40%) → allocates remaining slots via **D'Hondt highest averages** (`score[g] / (alloc[g] + 1)`) → per-family top-quantile gating + cross-round FPS. | Prevents both starvation and single-defect monopoly while concentrating extra quota on the hardest structural family (38% instead of 75%). Essential for binary polar covalent and ionic crystal pools. |

---

## Completed 4 × 4 Benchmark Matrix & Mechanistic Analysis

All 16 closed-loop GPU benchmarks were executed on a single **NVIDIA RTX 5080 (16 GB)** with `mace-mp large` ($L=2$, `float64`) as Teacher and `mace-mp small` ($L=0$, `float32`) as Student (10 frames/round × 4 rounds; Cu: 6 → 46, Si / 3C-SiC / MgO: 8 → 48 frames), evaluated read-only on held-out 24-frame out-of-distribution (OOD) test splits.

### Table 1: 4 Systems × 4 Selectors (16/16 Main Evolution Matrix)

Cells report final Round-4 **Force RMSE (meV/Å) / Energy MAE (meV/atom)** and relative reduction vs. paired `Random` (best Force RMSE and best Energy MAE per row in **bold**). Canonical per-selector settings: `WindowFPS` uses `max_force_std`; `QuantileFPS` and `StratifiedQuantileFPS` use `mean_force_std`.

| Material System (Bonding) | Frames | `Random` (Baseline) | `WindowFPS (max)` | `QuantileFPS (mean)` | `StratifiedQuantileFPS (mean)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cu (FCC Metallic)** | 6 → 46 | 19.82 / **9.17** | 17.45 (-12.0%) / 9.99<br>*(beats R4 Random at N=36)* | **14.00** (**-29.4%**) / 10.31<br>*(beats R4 Random at **N=26**)* | 14.57 (-26.5%) / 12.54<br>*(R1 -47.9%, beats R4 at N=36)* |
| **Si ($sp^3$ Covalent)** | 8 → 48 | 42.59 / 24.62 | 41.82 (-1.8%) / 22.64<br>*(R1 -19.1%, beats R4 at N=38)* | **40.23** (**-5.6%**) / 20.13<br>*(R1 -22.8%, hits $L=0$ floor)* | 41.62 (-2.3%) / **19.60** (**-20.4%**)<br>*(best Energy & Stress 0.485 GPa)* |
| **3C-SiC (Polar Covalent)** | 8 → 48 | 185.37–189.49 / 56.15–57.23 | 210.98 (+12.4%) / **41.46**<br>*(threshold drift pulls 35% 300 K frames)* | 202.10 (+8.7%) / 83.97<br>*(wins R1–R3; Round-4 C-vacancy forgetting)* | **174.76** (**-7.8%**) / 43.21 (-23.7%)<br>*(**wins R1–R4, beats R4 at N=28**)* |
| **MgO (Rock-Salt Ionic)** | 8 → 48 | 175.92–216.12 / 10.06–13.66 | 176.72 (-5.1%) / 14.12<br>*(rejects only 1–19 frames)* | 169.23 (-3.8%) / **9.49** (**-17.9%**)<br>*(vacancies 72.5%, best Energy MAE)* | **150.76** (**-30.2%**) / 19.30<br>*(**wins R1–R4, beats R4 at N=18**)* |

### Table 2: UQ Aggregation Ablation on Heterogeneous Pools (`QuantileFPS`, `max` vs. `mean`)

| System | UQ Aggregation | F_RMSE (meV/Å) | E_MAE (meV/atom) | High-T Share | Defect Share | Observed Behavior |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **3C-SiC** | `max_force_std` | **190.74** (+2.9%) | **53.45** | 55.0% (1500–2400 K) | Si-vacancy 75% (30/40) | Local force spikes pin budget to Si-vacancy & 300 K outliers |
| **3C-SiC** | `mean_force_std` | R3 179.20 → R4 202.10 | 83.97 | **62.5%** | Si-vacancy 70% (28/40) | Beats Random in R1–R3 (N=28 < R4), then C-vacancy (3/40) forgets in R4 |
| **MgO** | `max_force_std` | **167.64** (-20.0%) | 13.42 | 65.0% (1800–2800 K) | Vacancies 72.5% (O-vac 18 / Mg-vac 11) | Cuts O-vacancy error 30%–32%, but squeezes Mg-vacancy & bulk |
| **MgO** | `mean_force_std` | 169.23 (-3.8%) | **9.49** (-17.9%) | **85.0%** | Vacancies 72.5% (O-vac 15 / Mg-vac 14) | Balances both vacancies and cuts Energy MAE, still starves bulk & slab |

### Why This Happens: Five Root Causes

![Defect Monopoly vs Stratified Selection](docs/figures/mechanism_monopoly_vs_stratified.png)

1. **Bonding Character Governs the Teacher–Student ($L=2 \to L=0$) Gap**: Un-finetuned gap Force RMSE rises sharply with bond directionality and heteronuclear polarity: Cu (~65 meV/Å) < Si (~132–143 meV/Å) < 3C-SiC (~574–703 meV/Å), while oxygen vacancies in ionic MgO jump +40% over pristine bulk due to broken local electrostatics.
2. **Static Thresholds Collapse Under Distribution Shift (`WindowFPS`)**: A fixed uncertainty window cannot track changing disagreement scales across systems and rounds. Once the lower threshold admits >90% of candidates (as on SiC and MgO), greedy FPS over structural descriptors gravitates toward isolated room-temperature (300 K) equilibrium outliers (25%–35% of picks), diluting high-temperature force coverage.
3. **`mean_force_std` Rejects Single-Atom Spikes & Targets High-T Distortion**: Averaging force uncertainty across atoms suppresses isolated room-temperature (300 K) under-coordinated atomic spikes and raises high-temperature selection to 62.5% (3C-SiC: 1500–2400 K), 85.0% (MgO: 1800–2800 K), and 62.5%–77.5% at 2200 K (Si).
4. **Elemental vs. Multi-Element Optimal Strategy Split**:
   - **Elemental systems (Cu, Si)** share a single species baseline, so `QuantileFPS` with `mean_force_std` can aggressively concentrate on steep surface/defect gradients (24/40 frames on the Cu(111) surface → -29.4%) without stoichiometry drift.
   - **Binary polar/ionic systems (3C-SiC, MgO)** suffer catastrophic minority-family starvation under global ranking (C-vacancy structures receive only 3/40 frames across 4 rounds in 3C-SiC, causing Round-4 error to jump 166 → 279 meV/Å). `StratifiedQuantileFPS` restores balanced coverage (8/40 frames for C-vacancy in 3C-SiC; 8/40 each for bulk and slab in MgO) while retaining 38% budget on the hardest defect, winning all 4 rounds. *(Note: In the stratified MgO run, selecting more O-vacancy (15) than Mg-vacancy (9) frames alongside unstratified experience replay introduces mild atomic-baseline energy bias via MACE's `--E0s average`, lifting Energy MAE to 19.30 vs. 9.49 meV/atom under unstratified `QuantileFPS` where the two vacancies happened to be balanced 15:14—pointing directly to config-stratified replay as a clean next improvement.)*
5. **Committee Bagging & Capacity Ceilings**: When fine-tuning a shared checkpoint, `replay_ratio < 1.0` (~0.72) is required to prevent committee homogenization (Spearman rank correlation $\rho$ between predicted UQ and true force error collapses from 0.52+ down to 0.069 at `replay_ratio=1.0`). When lightweight students approach their $L=0$ capacity floor (~40 meV/Å on cross-melting Si), AL's primary payoff is **reaching that plateau 25%–50% faster**.

### Practical Selection Guide

| System Regime | Recommended Selector & UQ | Key Settings |
| :--- | :--- | :--- |
| **Elemental metals / covalent crystals** (Cu, Si) | `QuantileFPSSelector` + `mean_force_std` | `top_uq_fraction: 0.25`, `replay_ratio: 0.72` |
| **Multi-element polar / ionic crystals** (3C-SiC, MgO) | `StratifiedQuantileFPSSelector` + `mean_force_std` | `top_uq_fraction: 0.25`, `max_group_fraction: 0.40`, `replay_ratio: 0.72` |

---

## Quickstart

### 1. Install & Run CPU CI Suite + 10-Second Mock Demo (No GPU Needed)

```bash
pip install -e ".[dev]"

# Run the 68 fast CPU unit & anti-leakage tests (< 5s)
pytest -m "not gpu" -v

# Run a 3-round mock AL vs Random closed-loop benchmark on CPU (< 5s)
python scripts/run_mock_demo.py --output-dir runs/mock_demo
```

### 2. Full MLIP + CUDA GPU Benchmarks

```bash
pip install -e ".[dev,mlip]"

# Run all 76 unit + MACE/CUDA integration tests
pytest -v

# Fast RTX 5080 smoke benchmark (~2-3 min)
python scripts/run_al_vs_random.py --smoke

# Reproduce flagship stratified runs on 3C-SiC or MgO (~22 min each)
python scripts/run_al_vs_random.py --config configs/benchmark_sic_stratified_quantile_fps_mean.yaml
python scripts/run_al_vs_random.py --config configs/benchmark_mgo_ionic_stratified_quantile_fps_mean.yaml

# Regenerate docs/figures/*.png from runs/
python scripts/generate_benchmark_figures.py
```

---

## Architecture & Repository Layout

```text
umlip-al-bench/
├── .github/workflows/ci.yml               # GitHub Actions CPU CI (Python 3.11 & 3.12 + mock demo)
├── pyproject.toml                         # Core dependencies + `gpu` pytest marker
├── README.md / README_zh.md               # Bilingual documentation
├── docs/figures/                          # Summary plots embedded in README
├── configs/                               # 16 validated YAML configs covering the 4x4 matrix + ablations
├── scripts/
│   ├── run_al_vs_random.py                # CLI runner for MACE/GPU AL vs Random experiments
│   ├── run_mock_demo.py                   # 5-second CPU-only closed-loop demonstration
│   └── generate_benchmark_figures.py      # Reproduces summary plots from runs/
├── src/umlip_al_bench/
│   ├── contracts/                         # 7 @runtime_checkable Protocols, RunConfig, .extxyz & anti-leakage
│   ├── backends/                          # MACEBackend (single/batched inference, descriptors, ASE Calc)
│   ├── oracles/                           # TeacherMLIPOracle & QEOracle (Quantum ESPRESSO DFT adapter)
│   ├── samplers/                          # Standard cu/si/sic/mgo seeds & anti-collapse MDStressSampler
│   ├── uq/                                # SO(3)-invariant QbCUncertainty (max/mean force std)
│   ├── selectors/                         # Random, WindowFPS, QuantileFPS, StratifiedQuantileFPS + cross-round FPS
│   ├── trainers/                          # Experience Replay + multi-member MACEFinetuneTrainer
│   ├── eval/                              # Read-only OOD StandardBenchmarkEvaluator + Spearman rho
│   └── loop/                              # ActiveLearningLoop & paired run_al_vs_random_benchmark
└── tests/                                 # 76 pytest tests (68 CPU + 8 `@pytest.mark.gpu`)
```

Built with strict `.extxyz` data contracts and protocol boundaries for rapid extension to new MLIP architectures (`PotentialBackend`), DFT codes (`ReferenceOracle`), single-model UQ (`UncertaintyEstimator`), and stratified experience replay (`trainers/replay.py`).
