"""CLI entrypoint to run a controlled AL (WindowFPS) vs Random benchmark from YAML config."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import RunConfig
from umlip_al_bench.eval import StandardBenchmarkEvaluator
from umlip_al_bench.loop import (
    build_default_benchmark_splits,
    run_al_vs_random_benchmark,
)
from umlip_al_bench.oracles import TeacherMLIPOracle
from umlip_al_bench.samplers import MDStressSampler
from umlip_al_bench.selectors import (
    QuantileFPSSelector,
    RandomSelector,
    StratifiedQuantileFPSSelector,
    WindowFPSSelector,
)
from umlip_al_bench.trainers import MACEFinetuneTrainer
from umlip_al_bench.uq import QbCUncertainty


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run controlled Active Learning (WindowFPS) vs. Random benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML RunConfig.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a fast RTX 5080 smoke benchmark (2 rounds, committee=2, 2 epochs).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Override loop.work_dir from YAML.",
    )
    parser.add_argument(
        "--system",
        choices=["cu", "si", "sic", "mgo"],
        default=None,
        help="Benchmark material system (defaults to backend.extra.system or 'cu').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = RunConfig.from_yaml(args.config)

    if args.smoke:
        cfg.uq.committee_size = 2
        cfg.trainer.max_epochs = 2
        cfg.sampler.temperatures_k = [300.0, 600.0]
        cfg.sampler.strains = [-0.03, 0.03]
        cfg.sampler.steps_per_trajectory = 40
        cfg.sampler.stride = 10
        cfg.selector.budget_per_round = 6
        cfg.loop.n_rounds = 2
        cfg.oracle.model_name_or_path = cfg.backend.model_name_or_path
        cfg.loop.work_dir = str(args.work_dir or Path("runs/smoke_al_vs_random"))
    elif args.work_dir is not None:
        cfg.loop.work_dir = str(args.work_dir)

    work_dir = Path(cfg.loop.work_dir)
    oracle = TeacherMLIPOracle.from_config(cfg.oracle, cfg.data)
    seed_backend = MACEBackend.from_config(cfg.backend)
    sampler = MDStressSampler.from_config(cfg.sampler, cfg.data)
    evaluator = StandardBenchmarkEvaluator.from_config(cfg.data, cfg.uq, split_name="frozen_test")
    trainer = MACEFinetuneTrainer.from_config(cfg.trainer, cfg.backend, cfg.uq, cfg.data)

    if cfg.selector.kind == "quantile_fps":
        al_selector = QuantileFPSSelector.from_config(cfg.selector, cfg.uq)
    elif cfg.selector.kind == "stratified_quantile_fps":
        al_selector = StratifiedQuantileFPSSelector.from_config(cfg.selector, cfg.uq)
    else:
        cfg.selector.kind = "window_fps"
        al_selector = WindowFPSSelector.from_config(cfg.selector, cfg.uq)
    random_selector = RandomSelector(seed=cfg.selector.seed)

    system = args.system or str(cfg.backend.extra.get("system", "cu"))
    splits = build_default_benchmark_splits(
        oracle,
        seed_backend,
        system=system,
        seed=cfg.loop.seed,
        min_distance_ang=cfg.data.min_interatomic_distance_ang,
        hash_decimals=cfg.data.geom_hash_decimals,
    )

    def _load_backend(ckpt_path: Path) -> MACEBackend:
        return MACEBackend(
            model_name_or_path=ckpt_path,
            device=cfg.backend.device,
            default_dtype=cfg.backend.default_dtype,
        )

    result = run_al_vs_random_benchmark(
        work_dir=work_dir,
        splits=splits,
        sampler=sampler,
        window_fps_selector=al_selector,
        random_selector=random_selector,
        oracle=oracle,
        trainer=trainer,
        evaluator=evaluator,
        backend_loader=_load_backend,
        uq_factory=QbCUncertainty,
        budget_per_round=cfg.selector.budget_per_round,
        n_rounds=cfg.loop.n_rounds,
        geom_hash_decimals=cfg.data.geom_hash_decimals,
        min_distance_ang=cfg.data.min_interatomic_distance_ang,
    )

    summary = json.loads(result.summary_json.read_text(encoding="utf-8"))
    print(f"Benchmark complete. Summary: {result.summary_json}")
    print(f"Learning curve plot: {result.plot_path}")
    print(
        f"WindowFPS final Force RMSE: {summary['window_fps_final']['force_rmse_mev_ang']:.2f} meV/Ang | "
        f"Random final Force RMSE: {summary['random_final']['force_rmse_mev_ang']:.2f} meV/Ang | "
        f"Relative reduction: {summary['force_rmse_reduction_vs_random_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
