# umlip-al-bench

**Protocol-driven uMLIP Stress-Testing & Active Learning Closed-Loop Benchmark Framework**

`umlip-al-bench` 是一个面向通用机器学习原子间势（uMLIP）的**协议解耦型压力测试与主动学习闭环基准框架（v0.1）**。框架通过 `typing.Protocol` 将势函数后端、高温高压采样、不确定性量化（UQ）、选帧策略、真值标注器、经验回放微调、冻结评估与外层闭环调度彻底解耦，并在严格防数据泄露与统一 `.extxyz` 契约下，提供 **Active Learning（QbC + 双阈值窗口 + FPS 去重） vs Random** 的公平定量样本效率对照实验台。

---

## 1. 核心特性

- **9 层协议驱动架构**：基于 Python `@runtime_checkable Protocol` 划分边界，任何模块只要满足结构子类型即可热插拔替换（如 MACE → CHGNet/SevenNet，Teacher MLIP → Quantum ESPRESSO DFT，Committee QbC → 单模型 UQ）。
- **严格 `.extxyz` 数据契约与 3 级防泄露门禁**：
  - 规范真值标签：`REF_energy`（eV）、`REF_forces`（eV/Å）、Voigt-6 `REF_stress`（eV/Å³，非全周期 2D slab / 0D 团簇自动置 `None`），存储前强制剥离学生模型挂载的 `calculator` 与预测键。
  - 三级泄露检测（`check_split_leakage`）：跨 `train / val / frozen_test` 检查 `frame_id`、`geom_hash`（PBC 周期归一化几何指纹）与 `split_group`（整条 MD 轨迹级隔离）。
- **物理自洽的主动学习闭环**：
  - **采样探索（M2）**：对 FCC 块体、`(111)` 表面板、单空位缺陷施加多温 Langevin NVT + 各向同性周期应变（2D slab 严格保持真空层不变），并设原子间距坍塌熔断。
  - **裁判与去重（M3）**：$SO(3)$ 旋转不变的 Committee QbC 原子力标准差 + 双阈值窗口 `[low, high]`（滤除已掌握冗余帧与炸飞帧）+ 归一化描述符最远点采样（FPS，同时避开历史训练集）。
  - **防遗忘微调（M4）**：Experience Replay 比例混合 + `geom_hash` 去重 + 多成员独立 `mace_run_train` 子进程微调。
  - **只读考场与诊断（M5）**：在冻结 OOD 测试集上计算能量/力/应力误差、分体系分桶指标，以及 UQ 校准指标 `uq_spearman_rho`（绝不回流训练）。
- **公平双轨对照与可视化（M6）**：在完全相同的 `init_train / val / frozen_test` 与共享 Round 0 权重起点下并行跑完 `window_fps` 与 `random`，自动输出 `comparison_summary.json`、`learning_curve.csv` 与学习曲线 PNG。

---

## 2. 完整项目目录树

```text
umlip-al-bench/
├── pyproject.toml                         # 包元数据、依赖配置与 pytest markers (milestone0_todo..milestone6_todo)
├── README.md                              # 项目总览、目录树、协议接口契约与使用指南
├── configs/
│   ├── default.yaml                       # 默认 RunConfig 实验配置（供单测与常规实验基线使用）
│   └── benchmark_large_teacher.yaml       # 大教师对比实验配置（mace-large Teacher vs mace-small Student）
├── scripts/
│   └── run_al_vs_random.py                # 真实 GPU 端到端 AL vs Random 对照实验 CLI 入口（支持 --config / --smoke）
├── src/
│   └── umlip_al_bench/
│       ├── __init__.py
│       ├── contracts/                     # [M0] 核心法律层：Protocol、DTO、YAML Schema 与防泄露契约
│       │   ├── __init__.py
│       │   ├── protocols.py               # 7 个 @runtime_checkable Protocol 接口定义
│       │   ├── schema.py                  # 5 个运行时 DTO dataclass + Pydantic v2 严格配置 RunConfig
│       │   └── extxyz.py                  # .extxyz 清洗、校验、读写、最小间距/PBC 几何哈希与 3 级防泄露检测
│       ├── backends/                      # [M1] 势函数推理适配层
│       │   ├── __init__.py
│       │   └── mace_backend.py            # MACEBackend：单帧/批量推理、描述符提取与 ASE Calculator 封装
│       ├── oracles/                       # [M1] 真值标注层
│       │   ├── __init__.py
│       │   ├── teacher_oracle.py          # TeacherMLIPOracle：基于高精度 PotentialBackend 的快速本地真值老师
│       │   └── qe_oracle.py               # QEOracle：Quantum ESPRESSO DFT 最小适配器（含 k 点/应力物理边界控制）
│       ├── samplers/                      # [M2] 压力测试构型探索层
│       │   ├── __init__.py
│       │   ├── seeds.py                   # 标准无标签初态种子构造器（FCC bulk / fcc111 slab / monovacancy）
│       │   └── md_stress.py               # MDStressSampler：周期轴应变 apply_strain + 防坍塌 Langevin MD 采样
│       ├── uq/                            # [M3] 不确定性量化层
│       │   ├── __init__.py
│       │   └── qbc.py                     # QbCUncertainty：SO(3) 不变原子力分歧与委员会能量/力方差打分
│       ├── selectors/                     # [M3] 主动学习选帧策略层
│       │   ├── __init__.py
│       │   ├── random_selector.py         # RandomSelector：受控随机基线选帧器
│       │   └── window_fps.py              # WindowFPSSelector + compute_frame_embeddings + farthest_point_sampling
│       ├── trainers/                      # [M4] 模型微调与防遗忘层
│       │   ├── __init__.py
│       │   ├── replay.py                  # build_replay_training_set：Experience Replay 混采、去重与 train-val 查泄露
│       │   └── mace_trainer.py            # MACEFinetuneTrainer：构建 mace_run_train 命令、解析验证集指标与多成员训练
│       ├── eval/                          # [M5] 只读基准评估与学习曲线层
│       │   ├── __init__.py
│       │   ├── metrics.py                 # compute_error_metrics（meV/atom, meV/Å, GPa）+ compute_uq_spearman_rho
│       │   └── evaluator.py               # StandardBenchmarkEvaluator（含按 config_type 分桶）与 JSON/CSV 导出
│       └── loop/                          # [M6] 最外圈闭环总控与对照实验层
│           ├── __init__.py
│           ├── runner.py                  # CommitteeMeanBackend、filter_leaking_candidates 与 ActiveLearningLoop
│           └── experiment.py              # BenchmarkSplits、validate_benchmark_splits、run_al_vs_random_benchmark 与绘图
└── tests/                                 # 全套 pytest 单元测试与 RTX 5080 GPU 端到端测试（共 70 项）
    ├── __init__.py
    ├── test_contracts.py                  # 7 Protocol 结构子类型与 YAML 配置校验（3 项）
    ├── test_extxyz_contract.py            # .extxyz 清洗、MIC 最小距离、PBC 几何哈希与 3 级防泄露（14 项）
    ├── test_backends_and_oracles.py       # MACEBackend / TeacherMLIPOracle / QEOracle 单测与 GPU 测试（12 项）
    ├── test_samplers.py                   # 种子构造、应变物理不变量、MD 可复现性与 GPU 采样测试（8 项）
    ├── test_uq_and_selectors.py           # QbC SO(3) 不变性、FPS 聚类去重、历史池避让与 GPU 表征测试（9 项）
    ├── test_trainers.py                   # Replay 混采防泄露、命令行构造与真实 GPU 2-epoch 闭环微调（9 项）
    ├── test_eval.py                       # 单位换算、Spearman rho 校准、分桶统计与学习曲线导出（8 项）
    └── test_loop.py                       # CommitteeMean、入场过滤、0 帧回退、Oracle 泄露阻断与对照闭环（7 项）
```

---

## 3. 闭环数据流与核心接口契约

### 3.1 闭环执行流程

```text
[阶段 0：分叉前共享冻结（仅一次）]
  init_train.extxyz / val.extxyz / frozen_test.extxyz
  ──(check_split_leakage 三级零泄露)──▶ 共享 Round 0 委员会权重 ──▶ M5 记录 Round 0 起点成绩

[阶段 1：单轨多轮闭环（Round t = 1 ... T）]
  seed_structures + 当前委员会[0]
       │
       ▼  [M2 StructureSampler] 多温 + 应变 NVT MD 采样
  raw_candidates ──▶ filter_leaking_candidates(对照 val & frozen_test) ──▶ clean_candidates
       │
       ▼  [M3 UncertaintyEstimator + FrameSelector]
       ├─ window_fps: QbC 力分歧 → [u_low, u_high] 过滤 → 归一化描述符 + FPS（避开 labeled_pool）
       └─ random:     等预算随机抽取
       │
       ▼  [M1 ReferenceOracle] 仅对挑出的 B 帧标注真值（REF_energy / REF_forces / REF_stress）
  newly_labeled ──▶ 合并进 labeled_pool ──▶ check_split_leakage(train vs val vs frozen_test)
       │
       ▼  [M4 ModelTrainer] (若本轮选出 0 帧则保留旧委员会并跳过训练)
  build_replay_training_set ──▶ 独立微调 K 个成员 ──▶ 释放旧 CUDA 显存并重载下一轮委员会 ──┐
       │                                                                                    │ (进入 Round t+1)
       ▼  [M5 BenchmarkEvaluator — 旁路只读，指标绝不回流模型或筛选器]                        │
  用 CommitteeMeanBackend 评估 frozen_test ──▶ 追加写入 learning_curve.json / .csv          │
       ▲                                                                                    │
       └────────────────────────────────────────────────────────────────────────────────────┘

[阶段 2：外层定量对照]
  run_al_vs_random_benchmark 汇总双轨学习曲线 ──▶ comparison_summary.json + al_vs_random_learning_curve.png
```

### 3.2 七大 `Protocol` 接口总览（`src/umlip_al_bench/contracts/protocols.py`）

| Protocol 接口 | 核心方法签名 | v0.1 现有实现 | 可拓展方向 |
|---|---|---|---|
| `PotentialBackend` | `predict(atoms) -> PredictionResult`<br>`predict_batch(frames) -> list[PredictionResult]`<br>`as_ase_calculator() -> Calculator`<br>`get_descriptors(atoms) -> np.ndarray` | `MACEBackend`<br>`CommitteeMeanBackend` | CHGNet / SevenNet / MatterSim / MatGL 后端 |
| `StructureSampler` | `sample(seed_structures, backend, al_round) -> list[Atoms]` | `MDStressSampler` | 表面吸附遍历、间隙/晶界/剪切滑移采样器 |
| `UncertaintyEstimator` | `score(frames) -> list[UQScore]` | `QbCUncertainty` | 单模型特征距离（GMM/Mahalanobis）、MC Dropout、LLPR |
| `FrameSelector` | `select(frames, uq_scores, budget, existing_pool=None, descriptors=None) -> SelectionResult` | `WindowFPSSelector`<br>`RandomSelector` | BatchBALD、基于梯度/力误差期望的选帧器 |
| `ReferenceOracle` | `label(frames) -> list[Atoms]` | `TeacherMLIPOracle`<br>`QEOracle` | Slurm + VASP / CP2K / ORCA 异步超算提交器 |
| `ModelTrainer` | `train(train_path, val_path, output_dir, init_checkpoint=None, replay_path=None, al_round=0) -> TrainResult` | `MACEFinetuneTrainer` | 自定义多头蒸馏微调器、LoRA/弹性权重固化防遗忘 |
| `BenchmarkEvaluator` | `evaluate(backend, test_frames, uq_scores=None) -> EvalMetrics` | `StandardBenchmarkEvaluator` | 声子谱、空位形成能、扩散势垒等物性基准评估 |

### 3.3 核心数据对象、配置与 `.extxyz` 契约

- **5 个运行时 DTO（`contracts/schema.py`）**：
  - `PredictionResult`：`energy`、`forces (N, 3)`、`stress (6,)`（Voigt `[xx, yy, zz, yz, xz, xy]`，可选）、`per_atom_energies`（可选）。
  - `UQScore`：`frame_id`、`force_std_max`、`force_std_mean`、`energy_std_per_atom`、`atom_force_std`。
  - `SelectionResult`：`selected_indices`、`rejected_too_low`、`rejected_too_high`、`strategy`、`metadata`。
  - `TrainResult`：`checkpoint_paths`、`best_val_loss`、`metrics`。
  - `EvalMetrics`：`split_name`、`n_frames`、`energy_mae_mev_atom`、`energy_rmse_mev_atom`、`force_mae_mev_ang`、`force_rmse_mev_ang`、`stress_mae_gpa`、`uq_spearman_rho`、`per_config_type`。
- **严格 YAML 配置（`RunConfig.from_yaml`）**：
  - 使用 Pydantic v2 `ConfigDict(extra="forbid")`，任何拼写错误的键名或非法双阈值（要求 `0 <= low_threshold_ev_ang < high_threshold_ev_ang`）会在加载阶段立即报错。
- **`.extxyz` 与防泄露红线（`contracts/extxyz.py`）**：
  - 所有落盘标注帧统一经 `sanitize_atoms_for_storage` + `validate_frame` 校验，强制包含 `REF_energy` / `REF_forces`、物理最小间距不小于 `min_interatomic_distance_ang`（默认 `0.8 Å`），且禁止残留 `calc` 或学生预测键。
  - `check_split_leakage` 在训练集混合与每轮入库时严格校验 `frame_id`、`geom_hash`、`split_group` 三级零重叠。

---

## 4. 安装与使用指南

### 4.1 环境安装（Python >= 3.11 + Conda）

在项目根目录下激活环境并安装可编辑包：

```bash
conda activate compmat-ml
pip install -e ".[dev,mlip]"

# 若环境已装好依赖且处于离线状态，可直接轻量安装：
pip install --no-build-isolation --no-deps -e .
```

> 首次使用 `mace-mp` 时模型会自动下载至 `~/.cache/mace/`（如 `small` 与 `large` 模型）。

### 4.2 运行单元测试

在项目根目录下运行：

```bash
# 运行全部 70 项单测与 GPU 测试
pytest -v

# 单独运行某个测试文件（例如闭环测试）
pytest -v tests/test_loop.py
```

### 4.3 运行 AL vs Random 对照实验

`scripts/run_al_vs_random.py` 会自动构建隔离的 `init_train / val / frozen_test` 三分集，训练 1 次共享 Round 0 起点，并分别运行 `window_fps` 与 `random`：

```bash
# 1) 快速冒烟测试（2 轮、committee=2、2 epochs，约 2-3 分钟）
python scripts/run_al_vs_random.py --smoke

# 2) 使用指定 YAML 配置运行正式大教师基准实验（mace-large Teacher vs mace-small Student）
python scripts/run_al_vs_random.py \
  --config configs/benchmark_large_teacher.yaml

# 3) 可选：自定义输出目录
python scripts/run_al_vs_random.py \
  --config configs/benchmark_large_teacher.yaml \
  --work-dir runs/custom_exp_01
```

### 4.4 实验输出目录结构

运行完成后会在 `work_dir` 下生成完整可回溯的实验资产（`runs/` 已被 `.gitignore` 忽略）：

```text
runs/<experiment>/
├── comparison_summary.json            # 双轨对比汇总 JSON（含每轮采样/筛选统计、分体系误差与相对降幅）
├── al_vs_random_learning_curve.png    # 学习曲线对比图（Force RMSE / Energy MAE / UQ Spearman rho）
├── shared_round0/                     # 双轨共享的 Round 0 初始训练集与初始委员会权重
├── window_fps/                        # 主动学习轨道产出
│   ├── splits/                        # 冻结的 init_train / val / frozen_test.extxyz
│   ├── round_01/ ... round_0N/        # 每轮 candidates.extxyz、newly_labeled.extxyz、replay_pool.extxyz、checkpoints
│   ├── learning_curve.csv / .json     # 逐轮学习曲线数据
│   ├── round_reports.json             # 逐轮筛选拒绝桶（too_low / too_high）与训练指标
│   └── final_labeled_pool.extxyz      # 最终累计标注训练集
└── random/                            # 同预算 Random 基线轨道（目录结构同上）
```

### 4.5 RTX 5080 实测基准结果（`configs/benchmark_large_teacher.yaml`）

实验设置：`mace-mp` `small`（`float32`）作为 Student（`committee_size=3`），`mace-mp` `large`（`float64`）作为 Teacher；`init_train=6`、`val=6`、OOD `frozen_test=24`（700 K / 950 K + ±4% 应变下的 `bulk / slab111 / vacancy`）；每轮从 270 帧候选池挑选 `10` 帧，共 4 轮（总标注 `6 → 46` 帧，Experience Replay `replay_ratio=1.0`，`max_epochs=20`，`low_threshold_ev_ang=0.005`）：

| 策略 | Round | 累计标注帧 | Force RMSE (meV/Å) | Energy MAE (meV/atom) | Stress MAE (GPa) | UQ Spearman $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| **共享起点** | 0 | 6 | **66.55** | 19.63 | 1.713 | 0.729 |
| **WindowFPS (AL)** | 1 | 16 | **27.07** | 14.86 | **0.584** | 0.763 |
| **Random** | 1 | 16 | 51.50 | 11.94 | 1.186 | 0.898 |
| **WindowFPS (AL)** | 2 | 26 | **23.70** | 10.39 | **0.453** | 0.709 |
| **Random** | 2 | 26 | 25.36 | 10.89 | 0.604 | 0.839 |
| **WindowFPS (AL)** | 3 | 36 | **19.10** | 9.69 | **0.399** | 0.670 |
| **Random** | 3 | 36 | 24.70 | 9.66 | 0.539 | 0.738 |
| **WindowFPS (AL)** | 4 | 46 | **17.45** | 9.99 | **0.405** | 0.392 |
| **Random** | 4 | 46 | 19.82 | 9.17 | 0.512 | 0.817 |

- **样本效率**：`WindowFPS` 仅用 1 轮（16 帧）即将 Force RMSE 压降至 `27.07 meV/Å`（Random 到第 2 轮 26 帧才追至 `25.36 meV/Å`）；第 3 轮（36 帧，`19.10 meV/Å`）即已超越 Random 跑满 4 轮（46 帧，`19.82 meV/Å`）的最终水平，最终 Force RMSE 相对降低 **`12.00%`**，Stress MAE 相对降低 **`20.9%`**。

---

## 5. 模块化拓展指南

- **切换新体系或更强极端采样**：在 `samplers/seeds.py` 新增种子（如共价 Si、Cu-O 表面吸附、自间隙原子/晶界超胞），并在 YAML 中将 `sampler.temperatures_k` 推至跨熔点区间、加大 `sampler.strains`（如 `[-0.08, 0.0, 0.08]`）。
- **接入其他 uMLIP 后端**：新建实现 `PotentialBackend` 4 个方法的类并传入 `ActiveLearningLoop(..., backend_loader=...)`，无需改动采样、UQ、FPS、评估或闭环逻辑。
- **替换为真实 DFT（Quantum ESPRESSO）**：使用 `oracles/qe_oracle.py` 中的 `QEOracle`（配置 `qe_command` 与 `qe_pseudo_dir`），所有 2D slab 非周期轴 `k` 点自动锁 1、`tstress` 自动关闭，其余流程完全复用。
- **拓展单模型 UQ / 新选帧器**：分别实现 `UncertaintyEstimator.score` 或 `FrameSelector.select` 后注入 `ActiveLearningLoop(uq_factory=..., selector=...)` 即可做多策略消融。

---

## 6. Milestone 演进记录

- **Milestone 0**：仓库初始化、7 大 `Protocol` 接口、Pydantic v2 YAML Schema、`.extxyz` 契约与三级防泄露检测。
- **Milestone 1**：`MACEBackend`、`TeacherMLIPOracle` 与 `QEOracle` 最小 DFT 适配器。
- **Milestone 2**：`bulk / slab111 / vacancy` 种子构造与多温多应变 `MDStressSampler`。
- **Milestone 3**：$SO(3)$ 不变 `QbCUncertainty`、双阈值窗口 + 归一化描述符去重 `WindowFPSSelector` 与 `RandomSelector`。
- **Milestone 4**：`build_replay_training_set` 防遗忘混采与多成员 `MACEFinetuneTrainer`。
- **Milestone 5**：`StandardBenchmarkEvaluator`、分体系误差拆解、Spearman $\rho$ UQ 校准与 JSON/CSV 学习曲线导出。
- **Milestone 6**：`ActiveLearningLoop`、`run_al_vs_random_benchmark`、学习曲线绘图与 RTX 5080 端到端实验验证。
