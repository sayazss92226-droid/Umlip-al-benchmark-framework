# umlip-al-bench

Protocol-driven universal machine learning interatomic potential (uMLIP) stress-testing and active learning closed-loop benchmark framework.

## Environment Setup

```bash
conda activate /home/rog/anaconda3/envs/compmat-ml
pip install --no-build-isolation --no-deps -e /home/rog/umlip-al-bench
```

## Architecture (9 Decoupled Layers)

1. `contracts`: Runtime `Protocol` interfaces, Pydantic v2 YAML config schemas, and `.extxyz` data/anti-leakage contracts.
2. `backends`: Interchangeable MLIP inference adapters (`MACEBackend`, future CHGNet/SevenNet/MatGL).
3. `samplers`: Stress-testing structure generators (temperature + strain MD exploration, surface/defect perturbations).
4. `uq`: Uncertainty quantification estimators (Query-by-Committee ensemble std, future single-model UQ).
5. `selectors`: Active learning selection strategies (Random baseline vs. dual-threshold UQ window + FPS deduplication).
6. `oracles`: Reference labelers (`TeacherMLIPOracle` for rapid local benchmarking, `QEOracle` for real DFT).
7. `trainers`: Fine-tuning & Experience Replay anti-forgetting wrappers.
8. `eval`: Out-of-distribution accuracy metrics, UQ Spearman calibration, and sample-efficiency curves.
9. `loop`: End-to-end AL vs. Random closed-loop orchestrator.

## Roadmap

- **Milestone 0**: Repository initialization, core `Protocol` interfaces, Pydantic config schema, and `.extxyz` anti-leakage contract.
- **Milestone 1**: `MACEBackend` + `TeacherMLIPOracle` + minimal `QEOracle` adapter.
- **Milestone 2**: `StructureSampler` (high-T / strained MD stress generator).
- **Milestone 3**: `QbCUncertainty` + `WindowFPSSelector` vs. `RandomSelector`.
- **Milestone 4**: `MACEFinetuneTrainer` with Experience Replay.
- **Milestone 5**: `BenchmarkEvaluator` (accuracy, calibration, learning curves).
- **Milestone 6**: Full AL vs. Random closed-loop benchmark & comparison report.
