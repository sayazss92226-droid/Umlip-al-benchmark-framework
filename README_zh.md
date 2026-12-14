# umlip-al-bench

**Protocol-driven uMLIP Stress-Testing & Active Learning Closed-Loop Benchmark Framework**

[English](README.md) | **中文**

[![CPU CI](https://github.com/sayazss92226-droid/Umlip-al-benchmark-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/sayazss92226-droid/Umlip-al-benchmark-framework/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)

`umlip-al-bench` 是一个面向通用机器学习原子间势（uMLIP）的**协议解耦型压力测试与主动学习闭环基准框架**。框架通过 `typing.Protocol` 将势函数后端、高温高压采样、不确定性量化（UQ）、选帧策略、真值标注器、经验回放微调、冻结评估与外层闭环调度彻底解耦，并在严格防数据泄露与统一 `.extxyz` 契约下，针对 **Cu（金属）、Si（纯共价）、3C-SiC（二元极性共价）、MgO（岩盐离子晶体）** 四大典型化学键体系，系统完成了 **Random / WindowFPS / QuantileFPS / StratifiedQuantileFPS** 的 **4 × 4（16/16 满格）**定量样本效率对照基准与机理消融分析。

---

## 1. 核心特性

- **9 层协议驱动架构**：基于 Python `@runtime_checkable Protocol` 划分边界，任何模块只要满足结构子类型即可热插拔替换（如 MACE → CHGNet/SevenNet，Teacher MLIP → Quantum ESPRESSO DFT，Committee QbC → 单模型 UQ）。
- **四大化学键标准测试体系（`samplers/seeds.py`）**：
  - `cu`（FCC 金属）：`cu_bulk`（体相）、`cu_slab111`（(111) 表面）、`cu_vacancy`（单空位）
  - `si`（$sp^3$ 纯共价金刚石相）：`si_diamond_bulk`（体相）、`si_slab100`（(100) 表面）、`si_vacancy`（单空位）、`si_interstitial`（自间隙）
  - `sic`（闪锌矿极性共价，保持全局化学计量配比）：`sic_bulk`（体相）、`sic_slab110`（非极性 (110) 表面）、`sic_v_c`（碳空位）、`sic_v_si`（硅空位）
  - `mgo`（岩盐相强离子晶体）：`mgo_bulk`（体相）、`mgo_slab100`（Tasker I 型非极性 (100) 表面）、`mgo_v_o`（氧空位）、`mgo_v_mg`（镁空位）
- **严格 `.extxyz` 数据契约与 3 级防泄露门禁**：
  - 规范真值标签：`REF_energy`（eV）、`REF_forces`（eV/Å）、Voigt-6 `REF_stress`（eV/Å³，非全周期 2D slab / 0D 团簇自动置 `None`），存储前强制剥离学生模型挂载的 `calculator` 与预测键。
  - 三级泄露检测（`check_split_leakage`）：跨 `train / val / frozen_test` 检查 `frame_id`、`geom_hash`（PBC 周期归一化几何指纹）与 `split_group`（整条 MD 轨迹级隔离）。
- **多策略可插拔选帧与跨轮历史池避让**：
  - 内置 `RandomSelector`、`WindowFPSSelector`、`QuantileFPSSelector`、`StratifiedQuantileFPSSelector` 4 种选帧策略，统一支持 `max_force_std` / `mean_force_std` 两种 QbC 聚合口径，并通过 `existing_descriptors` 在跨轮 FPS 去重中真实避开已标注训练集。
- **防遗忘微调与开箱即用 CPU CI**：
  - Experience Replay 比例混合 + `geom_hash` 去重 + 多成员独立 `mace_run_train` 子进程微调（支持 `replay_ratio < 1.0` 委员会 Bagging）。
  - 配备 `.github/workflows/ci.yml` 免费 CPU CI、10 秒零 GPU 依赖 Demo（`scripts/run_mock_demo.py`）与 `@pytest.mark.gpu` 用例隔离。

---

## 2. 完整项目目录树

```text
umlip-al-bench/
├── .github/workflows/ci.yml               # GitHub Actions CPU CI（Python 3.11 / 3.12 + Mock Demo）
├── pyproject.toml                         # 核心依赖配置与 pytest markers (`gpu`)
├── README.md                              # 英文主文档（面向国际开源展示与 GitHub 主页）
├── README_zh.md                           # 中文完整技术文档（结构、接口契约、选帧方法与 4x4 分析）
├── docs/
│   └── figures/                           # 4x4 学习曲线拼图与预算垄断机制拆解图
├── configs/                               # 16 份严格校对的 YAML RunConfig（覆盖 4 体系 x 4 策略 + UQ 消融）
│   ├── default.yaml                       # 默认 Cu 基线配置（供单测与 --smoke 使用）
│   ├── benchmark_large_teacher.yaml       # Cu: WindowFPS (max_force_std)
│   ├── benchmark_cu_quantile_fps_mean.yaml
│   ├── benchmark_cu_stratified_quantile_fps_mean.yaml
│   ├── benchmark_si_covalent.yaml         # Si: 初始 WindowFPS 基线（暴露阈值漂移与 replay=1.0 塌缩）
│   ├── benchmark_si_covalent_tuned.yaml   # Si: 调参 WindowFPS（committee=4, replay=0.72, low=0.017）
│   ├── benchmark_si_covalent_quantile_fps_mean.yaml
│   ├── benchmark_si_covalent_stratified_quantile_fps_mean.yaml
│   ├── benchmark_sic_polar_covalent.yaml  # 3C-SiC: WindowFPS (max_force_std)
│   ├── benchmark_sic_quantile_fps.yaml    # 3C-SiC: QuantileFPS (max_force_std)
│   ├── benchmark_sic_quantile_fps_mean.yaml
│   ├── benchmark_sic_stratified_quantile_fps_mean.yaml
│   ├── benchmark_mgo_ionic_window_fps.yaml
│   ├── benchmark_mgo_ionic_quantile_fps.yaml
│   ├── benchmark_mgo_ionic_quantile_fps_mean.yaml
│   └── benchmark_mgo_ionic_stratified_quantile_fps_mean.yaml
├── scripts/
│   ├── run_al_vs_random.py                # 真实 GPU 端到端 AL vs Random 对照实验 CLI 入口
│   ├── run_mock_demo.py                   # 5 秒零 GPU/MACE 依赖的纯 CPU 闭环演示脚本
│   └── generate_benchmark_figures.py      # 从 runs/ 生成 docs/figures/ 汇总对比图
├── src/
│   └── umlip_al_bench/
│       ├── __init__.py
│       ├── contracts/                     # [M0] 核心契约层：Protocol、DTO、YAML Schema 与防泄露检查
│       │   ├── __init__.py
│       │   ├── protocols.py               # 7 个 @runtime_checkable Protocol 接口定义
│       │   ├── schema.py                  # 5 个运行时 DTO dataclass + Pydantic v2 严格配置 RunConfig
│       │   └── extxyz.py                  # .extxyz 清洗、校验、读写、最小间距/PBC 几何哈希与 3 级防泄露
│       ├── backends/                      # [M1] 势函数推理适配层
│       │   ├── __init__.py
│       │   └── mace_backend.py            # MACEBackend：单帧/批量推理、描述符提取与 ASE Calculator 封装
│       ├── oracles/                       # [M1] 真值标注层
│       │   ├── __init__.py
│       │   ├── teacher_oracle.py          # TeacherMLIPOracle：基于高精度 PotentialBackend 的快速真值老师
│       │   └── qe_oracle.py               # QEOracle：Quantum ESPRESSO DFT 最小适配器（含 k 点/应力物理边界控制）
│       ├── samplers/                      # [M2] 压力测试构型探索层
│       │   ├── __init__.py
│       │   ├── seeds.py                   # 4 体系标准无标签初态种子构造器（cu / si / sic / mgo）
│       │   └── md_stress.py               # MDStressSampler：周期轴应变 apply_strain + 防坍塌 Langevin MD 采样
│       ├── uq/                            # [M3] 不确定性量化层
│       │   ├── __init__.py
│       │   └── qbc.py                     # QbCUncertainty：SO(3) 不变原子力分歧与 max/mean/energy 方差打分
│       ├── selectors/                     # [M3] 主动学习选帧策略层
│       │   ├── __init__.py
│       │   ├── random_selector.py         # RandomSelector：受控随机基线选帧器
│       │   ├── window_fps.py              # WindowFPSSelector + FPS / 历史池嵌入对齐工具
│       │   ├── quantile_fps.py            # QuantileFPSSelector：自适应高分位截断 + FPS
│       │   └── stratified_quantile_fps.py # StratifiedQuantileFPSSelector：构型家族分桶 + D'Hondt 配额 + 分位 FPS
│       ├── trainers/                      # [M4] 模型微调与防遗忘层
│       │   ├── __init__.py
│       │   ├── replay.py                  # build_replay_training_set：Experience Replay 混采、去重与查泄露
│       │   └── mace_trainer.py            # MACEFinetuneTrainer：mace_run_train 命令构建与多成员训练
│       ├── eval/                          # [M5] 只读基准评估与学习曲线层
│       │   ├── __init__.py
│       │   ├── metrics.py                 # compute_error_metrics（meV/atom, meV/Å, GPa）+ compute_uq_spearman_rho
│       │   └── evaluator.py               # StandardBenchmarkEvaluator（含按 config_type 分桶）与 JSON/CSV 导出
│       └── loop/                          # [M6] 最外圈闭环总控与对照实验层
│           ├── __init__.py
│           ├── runner.py                  # CommitteeMeanBackend、filter_leaking_candidates 与 ActiveLearningLoop
│           └── experiment.py              # BenchmarkSplits、4 体系构型分割、run_al_vs_random_benchmark 与绘图
└── tests/                                 # 全套 pytest 单元测试与 GPU 集成测试（68 CPU + 8 GPU = 76 项）
    ├── __init__.py
    ├── test_contracts.py                  # 7 Protocol 结构子类型与 YAML 配置校验（3 项）
    ├── test_extxyz_contract.py            # .extxyz 清洗、MIC 最小距离、PBC 几何哈希与 3 级防泄露（14 项）
    ├── test_backends_and_oracles.py       # MACEBackend / TeacherMLIPOracle / QEOracle 单测与 GPU 测试（12 项）
    ├── test_samplers.py                   # 4 体系种子、应变物理不变量、MD 可复现性与 GPU 采样测试（11 项）
    ├── test_uq_and_selectors.py           # QbC SO(3)、Window/Quantile/Stratified 选择器与跨轮避让测试（12 项）
    ├── test_trainers.py                   # Replay 混采防泄露、命令行构造与 GPU 2-epoch 闭环微调（9 项）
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
       ├─ AL 轨道: QbC 力分歧 + 描述符(clean & labeled_pool) ──▶ WindowFPS / QuantileFPS / StratifiedQuantileFPS
       └─ Random:  等预算随机抽取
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

| Protocol 接口 | 核心方法签名 | 现有实现 | 可拓展方向 |
|---|---|---|---|
| `PotentialBackend` | `predict(atoms) -> PredictionResult`<br>`predict_batch(frames) -> list[PredictionResult]`<br>`as_ase_calculator() -> Calculator`<br>`get_descriptors(atoms) -> np.ndarray` | `MACEBackend`<br>`CommitteeMeanBackend` | CHGNet / SevenNet / MatterSim / MatGL 后端 |
| `StructureSampler` | `sample(seed_structures, backend, al_round) -> list[Atoms]` | `MDStressSampler` | 表面吸附遍历、间隙/晶界/剪切滑移采样器 |
| `UncertaintyEstimator` | `score(frames) -> list[UQScore]` | `QbCUncertainty` | 单模型特征距离（GMM/Mahalanobis）、MC Dropout、LLPR |
| `FrameSelector` | `select(frames, uq_scores, budget, existing_pool=None, descriptors=None, existing_descriptors=None) -> SelectionResult` | `RandomSelector`<br>`WindowFPSSelector`<br>`QuantileFPSSelector`<br>`StratifiedQuantileFPSSelector` | BatchBALD、基于梯度/力误差期望的选帧器 |
| `ReferenceOracle` | `label(frames) -> list[Atoms]` | `TeacherMLIPOracle`<br>`QEOracle` | Slurm + VASP / CP2K / ORCA 异步超算提交器 |
| `ModelTrainer` | `train(train_path, val_path, output_dir, init_checkpoint=None, replay_path=None, al_round=0) -> TrainResult` | `MACEFinetuneTrainer` | 分层 Replay、LoRA / 弹性权重固化防遗忘 |
| `BenchmarkEvaluator` | `evaluate(backend, test_frames, uq_scores=None) -> EvalMetrics` | `StandardBenchmarkEvaluator` | 声子谱、空位形成能、扩散势垒等物性基准评估 |

---

## 4. 四种主动学习筛选方法详解

在 `src/umlip_al_bench/selectors/` 下，四套选择器严格实现同一 `FrameSelector` 协议，并在所有 FPS 步骤中通过 `existing_descriptors` 真实避开历史 `labeled_pool` 描述符分布：

1. **`RandomSelector`（受控随机基线 — `random_selector.py`）**
   - **机制**：在通过泄露过滤的候选池内无放回等概率抽样 $B$ 帧，作为同起点、同超参、同预算对照基线。
   - **特点**：天然保持构型族与温度带近似均匀覆盖，但在高样本成本的早期轮次会抽入大量低信息冗余平衡态帧，且在极难构型尾部（如高温带电空位）可能后期震荡。

2. **`WindowFPSSelector`（固定双阈值窗口 + FPS — `window_fps.py`）**
   - **机制**：保留绝对不确定度落在静态区间 `[low_threshold_ev_ang, high_threshold_ev_ang]` 内的帧（低阈值滤除已学会的冗余帧，高阈值阻断 MD 坍塌/非物理异常帧），以窗口内最高 UQ 帧为起点（若开启历史池避让则从距 `existing_pool` 最远点起步），在归一化 MACE 描述符空间做贪心最远点采样（FPS）。
   - **局限**：静态绝对阈值无法跨化学键和跨微调轮次迁移。一旦面对教师–学生代差大或前期收敛快的体系（如 Si / 3C-SiC / MgO），若下阈值设得偏低则会让几乎全池通过，退化为**纯几何 FPS**（倾向抓取远离高温团簇的 300 K 室温稀疏边界点）；设高了则可能 0 帧入选。

3. **`QuantileFPSSelector`（自适应高分位截断 + FPS — `quantile_fps.py`）**
   - **机制**：先用宽松安全窗仅剔除坍塌极值与数值零点，再将剩余合法候选按标量 UQ（支持 `max_force_std` 或 `mean_force_std`）降序截断保留前 `top_uq_fraction`（默认前 **25%**，同时保证候选池不少于 `min_pool_multiplier * budget`），最后在高分歧子集内跑 FPS 去重。
   - **演进与局限**：彻底解决了绝对阈值随体系/轮次漂移的问题；结合 `mean_force_std` 还可避免 300 K 室温单原子局域毛刺误导采样。但在多构型混合池（尤其是二元极性/离子晶体）中，由于未做构型隔离，某一高分歧非化学计量超胞（如 3C-SiC 硅空位或 MgO 空位）仍会垄断 **70%–75%** 预算，挤压体相、表面或另一类缺陷，在后期引发**少数构型灾难性遗忘**。

4. **`StratifiedQuantileFPSSelector`（构型家族分桶 + D'Hondt 配额 + 分位 FPS — `stratified_quantile_fps.py`）**
   - **机制**：专为异质多构型混池设计，在安全窗后按以下 4 步决策：
     1. **构型家族分桶**：通过 `extract_config_group` 剥离 `_md_T*` 温度后缀（如 `sic_v_si_md_T2400 -> sic_v_si`），避免跨温碎片化；
     2. **保底 + 封顶约束**：当轮次预算 $B$ 不少于非空桶数 $G$ 时，每桶保底 1 帧防止任何构型族饿死；单桶配额上限 `ceil(max_group_fraction * budget)`（默认 `max_group_fraction: 0.40`，即 `budget=10` 时单族最多 4 帧，彻底锁死 70% 垄断）；
     3. **D'Hondt 边际 UQ 余数分配**：用各桶前 `top_uq_fraction` 候选的均值 UQ 作为桶分歧代表值 `score[g]`，按 $score[g] / (alloc[g] + 1)$ 依次分配剩余名额（若全体触顶则顺延放宽至桶容量），在“防垄断”与“重兵攻克最难构型族”之间自动折中；
     4. **桶内独立分位截断 + 跨轮 FPS**：在每个桶自身的高 UQ 分位子集内做 FPS 去重，保证同族内同样覆盖多种温度/应变。

---

## 5. 安装与使用指南

### 5.1 纯 CPU 单测与 5 秒 Mock Demo（无需 GPU）

```bash
pip install -e ".[dev]"

# 运行 68 项纯 CPU 单元测试与防泄露验证（< 5 秒）
pytest -m "not gpu" -v

# 运行 3 轮闭环 CPU 演示（自动生成 comparison_summary.json 与学习曲线图）
python scripts/run_mock_demo.py --output-dir runs/mock_demo
```

### 5.2 完整 MLIP + CUDA GPU 基准测试

```bash
pip install -e ".[dev,mlip]"

# 运行全套 76 项单元 + GPU 集成测试
pytest -v

# 快速冒烟联调（Cu，约 2-3 分钟）
python scripts/run_al_vs_random.py --smoke

# 运行 3C-SiC 或 MgO 旗舰分层配置（约 22 分钟）
python scripts/run_al_vs_random.py --config configs/benchmark_sic_stratified_quantile_fps_mean.yaml
python scripts/run_al_vs_random.py --config configs/benchmark_mgo_ionic_stratified_quantile_fps_mean.yaml

# 从 runs/ 重新绘制汇总对比图到 docs/figures/
python scripts/generate_benchmark_figures.py
```

---

## 6. 4 × 4 全矩阵实验结果、原因分析与结论

![4x4 学习曲线拼图](docs/figures/matrix_learning_curves.png)

全部基准均在单张 **NVIDIA RTX 5080 (16 GB)** 上完成：Teacher 为 `mace-mp large`（$L=2$, `float64`），Student 与委员会基座为 `mace-mp small`（$L=0$, `float32`）；每轮从 240–270 帧 MD 应力候选池中严格按防泄露门禁筛选 **10 帧**，共推进 **4 轮**（Cu：6 → 46 帧；Si / 3C-SiC / MgO：8 → 48 帧），并在每轮结束后于独立冻结的 24 帧分布外（OOD）测试集上只读评估。

### 6.1 主表：4 体系 × 4 策略终局对比矩阵（16/16 满格）

各策略采用对应代表口径（`WindowFPS` 用 `max_force_std`，`QuantileFPS` 与 `StratifiedQuantileFPS` 用 `mean_force_std`；单元格格式为终局 **Force RMSE (meV/Å) / Energy MAE (meV/atom)** 及相对同轮 `Random` 降幅，每行最优 Force RMSE 与最优 Energy MAE 以**粗体**标出）：

| 体系（化学键） | 帧数 | `Random`（基线对照） | `WindowFPS (max)` | `QuantileFPS (mean)` | `StratifiedQuantileFPS (mean)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cu（FCC 金属）** | 6 → 46 | 19.82 / **9.17** | 17.45 (-12.0%) / 9.99<br>（36 帧超随机终点） | **14.00** (**-29.4%**) / 10.31<br>（**26 帧**即超随机终点） | 14.57 (-26.5%) / 12.54<br>（R1 -47.9%，36 帧超随机） |
| **Si（$sp^3$ 纯共价）** | 8 → 48 | 42.59 / 24.62 | 41.82 (-1.8%) / 22.64<br>（R1 -19.1%，38 帧超随机） | **40.23** (**-5.6%**) / 20.13<br>（R1 -22.8%，触 $L=0$ 平台） | 41.62 (-2.3%) / **19.60** (**-20.4%**)<br>（全策略最优能量与应力 0.485 GPa） |
| **3C-SiC（极性共价）** | 8 → 48 | 185.37–189.49 / 56.15–57.23 | 210.98 (+12.4%) / **41.46**<br>（固定下限退化，拉入 35% 的 300 K 室温帧） | 202.10 (+8.7%) / 83.97<br>（R1–R3 连胜；第 4 轮碳空位遗忘） | **174.76** (**-7.8%**) / 43.21 (-23.7%)<br>（**R1–R4 全胜，28 帧超随机，根治遗忘**） |
| **MgO（岩盐离子）** | 8 → 48 | 175.92–216.12 / 10.06–13.66 | 176.72 (-5.1%) / 14.12<br>（固定下限仅过滤 1–19 帧） | 169.23 (-3.8%) / **9.49** (**-17.9%**)<br>（空位 72.5%，能量 MAE 最低） | **150.76** (**-30.2%**) / 19.30<br>（**R1–R4 全胜，18 帧超 216.12，力误差新低**） |

### 6.2 副表：困难多构型体系的 UQ 聚合消融（`QuantileFPS` 下 `max_force_std` vs `mean_force_std`）

| 体系 | UQ 聚合 | F_RMSE (meV/Å) | E_MAE (meV/atom) | 高温帧占比 | 缺陷预算占比 | 核心诊断 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **3C-SiC** | `max_force_std` | **190.74** (+2.9%) | **53.45** | 55.0% (1500–2400 K) | 硅空位 75% (30/40) | 局部峰值锁定高热缺陷与少量 300 K 室温帧 |
| **3C-SiC** | `mean_force_std` | R3 179.20 → R4 202.10 | 83.97 | **62.5%** | 硅空位 70% (28/40) | R1–R3 领先，第 4 轮因仅 3 帧碳空位爆发遗忘 |
| **MgO** | `max_force_std` | **167.64** (-20.0%) | 13.42 | 65.0% (1800–2800 K) | 空位 72.5% (氧空位 18 / 镁空位 11) | 氧空位误差降 30%–32%，但镁空位与体相受挤压 |
| **MgO** | `mean_force_std` | 169.23 (-3.8%) | **9.49** (-17.9%) | **85.0%** | 空位 72.5% (氧空位 15 / 镁空位 14) | 自动平衡双空位并大幅降能量误差，但仍欠体相与表面 |

### 6.3 物理与算法成因深度分析

![预算垄断与分层采样机制对比](docs/figures/mechanism_monopoly_vs_stratified.png)

1. **化学键性质决定 Teacher–Student（$L=2 \to L=0$）基础代差尺度与筛选器敏感度**：
   - 未微调预实验探测显示：各向同性金属 Cu 初始力代差仅 ~65 meV/Å；强方向性 $sp^3$ 纯共价 Si 升至 ~132–143 meV/Å；而异核极性共价 3C-SiC 高达 ~574–703 meV/Å；强离子晶体 MgO 在引入破坏局域电中性的氧空位后误差相对完美晶格骤增 +40%。代差越大、构型越异质，对筛选器“既选高不确定度又防少数构型饿死”的要求越高。
2. **为什么 `WindowFPS` 在复杂体系上失灵甚至落后于 `Random`**：
   - 当绝对下阈值 `low_threshold_ev_ang` 偏宽松时（如 Si 基线第 2–3 轮 216/216 全过、3C-SiC 第 2–4 轮仅拒 1/17/4 帧、MgO 第 1–4 轮仅拒 12/19/9/1 帧），窗口剪枝失效，算法退化为**全池无差别几何 FPS**。由于 300 K 室温平衡态稀疏点在描述符空间中位于高温密集热震团簇之外，纯 FPS 会反常拉入 25%–35% 的低信息 300 K 室温帧，稀释了对高温难区的覆盖（3C-SiC 终局 210.98 > 187.76 meV/Å）。
3. **为什么 `mean_force_std` 优于 `max_force_std`，但仍不足以独立解决混池垄断**：
   - `max_force_std` 容易被单个欠配位表面原子或空位邻域尖峰支配；换用 `mean_force_std` 后，在 3C-SiC（1500–2400 K 高温占 62.5%）、MgO（1800–2800 K 高温占 85.0%）与 Si（2200 K 占 62.5%–77.5%）上均一致地将采样重心推向真正影响力场稳定性与能量校准的高温热震构型。
   - 然而，小超胞缺陷（如 15 原子的 3C-SiC 硅空位或 MgO 空位）因整胞对称性破缺与化学计量偏离，其**整帧平均分歧依然高于体相与非极性表面**，因此不分层时依然拿走 70%–72.5% 预算（3C-SiC 第 4 轮因碳空位总计仅 3 帧而由第 3 轮 166/204 遗忘反弹至 279/321 meV/Å）。
4. **为什么单质体系（Cu/Si）与二元极性/离子体系（3C-SiC/MgO）的最优选择器呈现分化**：
   - **单质均质原子基线（Cu / Si）**：全池同元素、无原子基准能化学计量偏置，且没有极端“一族压死三族”的遗忘风险。此时 `QuantileFPS` 配合 `mean_force_std` 可放手把配额聚焦在高梯度区域（例如 Cu 将 24/40 帧投向 (111) 表面，达成全项目最深 **-29.4%** 力降幅且 26 帧打平 46 帧 Random）。
   - **多组元极性/离子体系（3C-SiC / MgO）**：必须启用 **`StratifiedQuantileFPS` 配合 `mean_force_std`**。通过构型家族保底 1 帧 + `max_group_fraction: 0.40` 封顶 + D'Hondt 边际 UQ 分配，既保留 37.5% 重兵持续攻克 3C-SiC 硅空位与 MgO 氧空位，又将体相、表面与另一类空位稳住（3C-SiC 碳空位从 3 帧升至 8 帧，MgO 体相与表面升至各 8 帧），最终实现 **SiC（174.76, -7.8% 力 / -23.7% 能量）与 MgO（150.76, -30.2% 力）在 R1–R4 四轮全胜**，并仅用 18–28 帧超越 Random 48 帧终点。
   - **遗留交互效应（MgO 分层采样能量 MAE 提示）**：MgO 分层采样中氧空位（15 帧，Mg:O=8:7）多于镁空位（9 帧，7:8），而 `replay.py` 当前仍使用无分层随机重放，导致后期 MACE `--E0s average` 原子基准能轻微向缺氧/富镁侧漂移，使分层采样的全局能量 MAE（19.30）高于双空位恰好接近平衡的 `QuantileFPS`（9.49 meV/atom）。
5. **委员会同质化抑制与学生架构容量平台**：
   - 共享预训练起点微调委员会必须配合 `replay_ratio < 1.0`（如 0.72）引入 Bagging 随机性，否则成员同质化会导致 UQ–误差相关性塌缩（Si 初始全量回放 `replay_ratio=1.0` 基线的第 3 轮相关性 $\rho$ 跌至 0.069，开启 Bagging 调参后恢复至 0.370–0.609 且第 1 轮力误差反超 Random 19.1%–22.8%）。
   - 当轻量化学生（`mace-small`, $L=0$）逼近自身表征下界时（例如跨熔点 Si 的 ~40 meV/Å 平台），AL 与 Random 终局收敛接近，核心价值在于 **前 1–2 轮节省 25%–50% Oracle 标注成本**。

### 6.4 工程实战选型结论

| 目标材料体系特征 | 推荐配置组合 | 推荐参数要点 | 预期收益 |
| :--- | :--- | :--- | :--- |
| **单质金属 / 单质共价晶体**（无多组元计量失衡，如 Cu / Si） | `QuantileFPSSelector`<br>+ `mean_force_std` | `top_uq_fraction: 0.25`、`low_threshold_ev_ang` 仅设防零安全下限（0.001–0.002 eV/Å）、`replay_ratio: 0.72` | 兼顾最高力误差降幅与最快前期收敛（26 帧追平 46 帧） |
| **二元/多元极性共价与离子晶体**（含带电/非计量空位/界面，如 3C-SiC / MgO） | `StratifiedQuantileFPSSelector`<br>+ `mean_force_std` | `top_uq_fraction: 0.25`、`max_group_fraction: 0.40`、`replay_ratio: 0.72`（建议配合分层 Replay） | 四轮全胜 Random，根治少数构型遗忘，18–28 帧超越 48 帧随机终点 |
| **任何共享底座委员会微调** | 强制 Bagging 重采样 | `committee_size >= 3`、`replay_ratio: 0.70–0.75` | 防止同源委员会过早同质化与 UQ 相关性（`uq_spearman_rho`）塌缩 |

---

## 7. 模块化拓展指南

- **切换新体系或更强极端采样**：在 `samplers/seeds.py` 新增构型家族种子（含 `config_type` 家族前缀，以自动协同 `StratifiedQuantileFPSSelector`），并在 YAML 中调整 `sampler.temperatures_k` 与 `sampler.strains`。
- **接入其他 uMLIP 后端**：新建实现 `PotentialBackend` 4 个方法的类并传入 `ActiveLearningLoop(..., backend_loader=...)`，无需改动采样、UQ、选帧或闭环逻辑。
- **替换为真实 DFT（Quantum ESPRESSO）**：使用 `oracles/qe_oracle.py` 中的 `QEOracle`（配置 `qe_command` 与 `qe_pseudo_dir`），所有 2D slab 非周期轴 `k` 点自动锁 1、`tstress` 自动关闭，其余流程完全复用。
- **下一步优先演进**：在 `trainers/replay.py` 中接入可选的按 `config_type` 分层 Experience Replay，以消除含非计量空位体系（如 MgO）后期 `--E0s average` 能量校准偏移，并接入 RDF/MSD/空位形成能等物理下游可观测量评估。