"""Controlled AL (WindowFPS) vs. Random experiment builders, runner, and plotting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ase import Atoms

from umlip_al_bench.contracts import (
    BenchmarkEvaluator,
    DataLeakageError,
    FrameSelector,
    ModelTrainer,
    PotentialBackend,
    ReferenceOracle,
    StructureSampler,
    UncertaintyEstimator,
    check_split_leakage,
    write_extxyz,
)
from umlip_al_bench.loop.runner import ActiveLearningLoop, LoopResult
from umlip_al_bench.samplers import (
    MDStressSampler,
    make_fcc111_slab_seed,
    make_fcc_bulk_seed,
    make_mgo_seed_suite,
    make_sic_seed_suite,
    make_silicon_seed_suite,
    make_vacancy_seed,
)
from umlip_al_bench.uq import QbCUncertainty


@dataclass(slots=True)
class BenchmarkSplits:
    """Shared frozen splits and seed prototypes established before branching AL vs Random."""

    init_train: list[Atoms]
    val: list[Atoms]
    frozen_test: list[Atoms]
    seed_structures: list[Atoms]


@dataclass(slots=True)
class ComparisonResult:
    """Side-by-side result bundle of WindowFPS vs Random under equal labeling budgets."""

    al_result: LoopResult
    random_result: LoopResult
    summary_json: Path
    plot_path: Path | None


def validate_benchmark_splits(
    splits: BenchmarkSplits,
    *,
    decimals: int = 4,
) -> None:
    """Verify zero 3-level data leakage across init_train, val, and frozen_test."""
    if not splits.init_train:
        raise ValueError("BenchmarkSplits.init_train must be non-empty.")
    if not splits.val:
        raise ValueError("BenchmarkSplits.val must be non-empty.")
    if not splits.frozen_test:
        raise ValueError("BenchmarkSplits.frozen_test must be non-empty.")
    if not splits.seed_structures:
        raise ValueError("BenchmarkSplits.seed_structures must be non-empty.")

    violations = check_split_leakage(
        {
            "init_train": splits.init_train,
            "val": splits.val,
            "frozen_test": splits.frozen_test,
        },
        decimals=decimals,
    )
    if violations:
        raise DataLeakageError("; ".join(violations))


def _subsample_per_config_type(
    frames: Sequence[Atoms],
    max_per_type: int,
    *,
    split_tag: str,
) -> list[Atoms]:
    """Take up to `max_per_type` frames per `config_type` and namespace provenance tags."""
    counts: dict[str, int] = {}
    selected: list[Atoms] = []
    for idx, frame in enumerate(frames):
        cfg_type = str(frame.info.get("config_type", "unknown"))
        if counts.get(cfg_type, 0) >= max_per_type:
            continue
        counts[cfg_type] = counts.get(cfg_type, 0) + 1
        out = frame.copy()
        orig_fid = str(out.info.get("frame_id", f"frame_{idx:04d}"))
        orig_sg = str(out.info.get("split_group", f"{cfg_type}"))
        out.info["frame_id"] = f"{split_tag}:{orig_fid}"
        out.info["split_group"] = f"{split_tag}:{orig_sg}"
        selected.append(out)
    return selected


def build_default_benchmark_splits(
    oracle: ReferenceOracle,
    seed_backend: PotentialBackend,
    *,
    system: str = "cu",
    element: str = "Cu",
    seed: int = 42,
    n_init_per_seed: int = 2,
    n_val_per_seed: int = 2,
    n_test_per_seed: int | None = None,
    min_distance_ang: float = 0.8,
    hash_decimals: int = 4,
) -> BenchmarkSplits:
    """Build non-overlapping init_train, val, and OOD frozen_test splits for Cu, Si, SiC, or MgO."""
    sys_key = system.strip().lower()
    if sys_key == "cu":
        seeds = [
            make_fcc_bulk_seed(symbol=element),
            make_fcc111_slab_seed(symbol=element),
            make_vacancy_seed(symbol=element),
        ]
        init_temps, init_strains = (300.0,), (0.0,)
        val_temps, val_strains = (450.0,), (0.02,)
        test_temps, test_strains = (700.0, 950.0), (-0.04, 0.04)
        n_test = n_test_per_seed if n_test_per_seed is not None else 4
    elif sys_key == "si":
        seeds = make_silicon_seed_suite()
        init_temps, init_strains = (300.0,), (0.0,)
        val_temps, val_strains = (600.0,), (0.02,)
        test_temps, test_strains = (1100.0, 1900.0), (-0.06, 0.06)
        n_test = n_test_per_seed if n_test_per_seed is not None else 3
    elif sys_key == "sic":
        seeds = make_sic_seed_suite()
        init_temps, init_strains = (300.0,), (0.0,)
        val_temps, val_strains = (700.0,), (0.02,)
        test_temps, test_strains = (1200.0, 2200.0), (-0.06, 0.06)
        n_test = n_test_per_seed if n_test_per_seed is not None else 3
    elif sys_key == "mgo":
        seeds = make_mgo_seed_suite()
        init_temps, init_strains = (300.0,), (0.0,)
        val_temps, val_strains = (800.0,), (0.02,)
        test_temps, test_strains = (1400.0, 2600.0), (-0.06, 0.06)
        n_test = n_test_per_seed if n_test_per_seed is not None else 3
    else:
        raise ValueError(
            f"Unsupported benchmark system {system!r}; expected 'cu', 'si', 'sic', or 'mgo'."
        )

    init_sampler = MDStressSampler(
        temperatures_k=init_temps,
        strains=init_strains,
        steps_per_trajectory=max(20, 10 * n_init_per_seed),
        stride=10,
        seed=seed,
        min_distance_ang=min_distance_ang,
        hash_decimals=hash_decimals,
    )
    val_sampler = MDStressSampler(
        temperatures_k=val_temps,
        strains=val_strains,
        steps_per_trajectory=max(20, 10 * n_val_per_seed),
        stride=10,
        seed=seed + 101,
        min_distance_ang=min_distance_ang,
        hash_decimals=hash_decimals,
    )
    test_sampler = MDStressSampler(
        temperatures_k=test_temps,
        strains=test_strains,
        steps_per_trajectory=max(20, 10 * max(1, (n_test + 1) // 2)),
        stride=10,
        seed=seed + 202,
        min_distance_ang=min_distance_ang,
        hash_decimals=hash_decimals,
    )

    raw_init = _subsample_per_config_type(
        init_sampler.sample(seeds, seed_backend, al_round=0),
        n_init_per_seed,
        split_tag="init_train",
    )
    raw_val = _subsample_per_config_type(
        val_sampler.sample(seeds, seed_backend, al_round=0),
        n_val_per_seed,
        split_tag="val",
    )
    raw_test = _subsample_per_config_type(
        test_sampler.sample(seeds, seed_backend, al_round=0),
        n_test,
        split_tag="frozen_test",
    )

    splits = BenchmarkSplits(
        init_train=oracle.label(raw_init),
        val=oracle.label(raw_val),
        frozen_test=oracle.label(raw_test),
        seed_structures=[s.copy() for s in seeds],
    )
    validate_benchmark_splits(splits, decimals=hash_decimals)
    return splits


def plot_learning_curves(
    al_records: Sequence[Mapping[str, Any]],
    random_records: Sequence[Mapping[str, Any]],
    output_path: Path | str,
    *,
    title: str = "Active Learning (WindowFPS) vs. Random Baseline",
) -> Path:
    """Plot Force RMSE, Energy MAE (and UQ Spearman rho when present) vs labeled frames."""
    if not al_records or not random_records:
        raise ValueError("Both al_records and random_records must be non-empty.")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    al_x = [int(r["n_labeled_total"]) for r in al_records]
    rnd_x = [int(r["n_labeled_total"]) for r in random_records]

    has_rho = any(r.get("uq_spearman_rho") is not None for r in list(al_records) + list(random_records))
    n_panels = 3 if has_rho else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.2 * n_panels, 4.2), dpi=150)

    # Panel 1: Force RMSE (meV/Ang)
    ax0 = axes[0]
    ax0.plot(al_x, [float(r["force_rmse_mev_ang"]) for r in al_records], marker="o", linewidth=2, label="WindowFPS (AL)")
    ax0.plot(rnd_x, [float(r["force_rmse_mev_ang"]) for r in random_records], marker="s", linestyle="--", linewidth=2, label="Random")
    ax0.set_xlabel("Total Labeled Training Frames")
    ax0.set_ylabel("Force RMSE (meV/Ang)")
    ax0.set_title("OOD Force Accuracy")
    ax0.grid(True, alpha=0.3)
    ax0.legend()

    # Panel 2: Energy MAE (meV/atom)
    ax1 = axes[1]
    ax1.plot(al_x, [float(r["energy_mae_mev_atom"]) for r in al_records], marker="o", linewidth=2, label="WindowFPS (AL)")
    ax1.plot(rnd_x, [float(r["energy_mae_mev_atom"]) for r in random_records], marker="s", linestyle="--", linewidth=2, label="Random")
    ax1.set_xlabel("Total Labeled Training Frames")
    ax1.set_ylabel("Energy MAE (meV/atom)")
    ax1.set_title("OOD Energy Accuracy")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Optional Panel 3: UQ Spearman rho
    if has_rho:
        ax2 = axes[2]
        al_rho_pts = [(int(r["n_labeled_total"]), float(r["uq_spearman_rho"])) for r in al_records if r.get("uq_spearman_rho") is not None]
        rnd_rho_pts = [(int(r["n_labeled_total"]), float(r["uq_spearman_rho"])) for r in random_records if r.get("uq_spearman_rho") is not None]
        if al_rho_pts:
            ax2.plot([p[0] for p in al_rho_pts], [p[1] for p in al_rho_pts], marker="o", linewidth=2, label="WindowFPS (AL)")
        if rnd_rho_pts:
            ax2.plot([p[0] for p in rnd_rho_pts], [p[1] for p in rnd_rho_pts], marker="s", linestyle="--", linewidth=2, label="Random")
        ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1)
        ax2.set_xlabel("Total Labeled Training Frames")
        ax2.set_ylabel("Spearman rho (UQ vs Force Err)")
        ax2.set_title("UQ Calibration")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def run_al_vs_random_benchmark(
    *,
    work_dir: Path | str,
    splits: BenchmarkSplits,
    sampler: StructureSampler,
    window_fps_selector: FrameSelector,
    random_selector: FrameSelector,
    oracle: ReferenceOracle,
    trainer: ModelTrainer,
    evaluator: BenchmarkEvaluator,
    backend_loader: Callable[[Path], PotentialBackend],
    uq_factory: Callable[[Sequence[PotentialBackend]], UncertaintyEstimator] = QbCUncertainty,
    budget_per_round: int = 20,
    n_rounds: int = 5,
    geom_hash_decimals: int = 4,
    min_distance_ang: float | None = 0.8,
    warm_start: bool = False,
    init_checkpoints: Sequence[Path | str] | None = None,
    make_plot: bool = True,
) -> ComparisonResult:
    """Run controlled WindowFPS vs. Random loops from an identical Round 0 starting point."""
    validate_benchmark_splits(splits, decimals=geom_hash_decimals)

    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # Establish shared Round 0 checkpoints ONCE before branching so both tracks share Round 0
    if init_checkpoints is not None:
        shared_checkpoints = [Path(p) for p in init_checkpoints]
    else:
        r0_dir = root / "shared_round0"
        r0_train_path = write_extxyz(
            r0_dir / "init_train.extxyz",
            splits.init_train,
            validate=True,
            require_labels=True,
            require_provenance=False,
            min_distance_ang=min_distance_ang,
        )
        r0_val_path = write_extxyz(
            r0_dir / "val.extxyz",
            splits.val,
            validate=True,
            require_labels=True,
            require_provenance=False,
            min_distance_ang=min_distance_ang,
        )
        r0_res = trainer.train(
            train_path=r0_train_path,
            val_path=r0_val_path,
            output_dir=r0_dir / "train",
            init_checkpoint=None,
            replay_path=None,
            al_round=0,
        )
        shared_checkpoints = list(r0_res.checkpoint_paths)

    al_loop = ActiveLearningLoop(
        sampler=sampler,
        selector=window_fps_selector,
        oracle=oracle,
        trainer=trainer,
        evaluator=evaluator,
        backend_loader=backend_loader,
        uq_factory=uq_factory,
        budget_per_round=budget_per_round,
        n_rounds=n_rounds,
        geom_hash_decimals=geom_hash_decimals,
        min_distance_ang=min_distance_ang,
        warm_start=warm_start,
        strategy_name="window_fps",
    )
    al_result = al_loop.run(
        work_dir=root / "window_fps",
        init_train=splits.init_train,
        val_frames=splits.val,
        test_frames=splits.frozen_test,
        seed_structures=splits.seed_structures,
        init_checkpoints=shared_checkpoints,
    )

    random_loop = ActiveLearningLoop(
        sampler=sampler,
        selector=random_selector,
        oracle=oracle,
        trainer=trainer,
        evaluator=evaluator,
        backend_loader=backend_loader,
        uq_factory=uq_factory,
        budget_per_round=budget_per_round,
        n_rounds=n_rounds,
        geom_hash_decimals=geom_hash_decimals,
        min_distance_ang=min_distance_ang,
        warm_start=warm_start,
        strategy_name="random",
    )
    random_result = random_loop.run(
        work_dir=root / "random",
        init_train=splits.init_train,
        val_frames=splits.val,
        test_frames=splits.frozen_test,
        seed_structures=splits.seed_structures,
        init_checkpoints=shared_checkpoints,
    )

    al_final = al_result.learning_curve_records[-1]
    rnd_final = random_result.learning_curve_records[-1]
    al_f = float(al_final["force_rmse_mev_ang"])
    rnd_f = float(rnd_final["force_rmse_mev_ang"])
    rel_gain_pct = ((rnd_f - al_f) / rnd_f * 100.0) if rnd_f > 0.0 else 0.0

    summary = {
        "n_rounds": int(n_rounds),
        "budget_per_round": int(budget_per_round),
        "n_init_train": len(splits.init_train),
        "n_val": len(splits.val),
        "n_frozen_test": len(splits.frozen_test),
        "shared_round0_checkpoints": [str(p) for p in shared_checkpoints],
        "window_fps_final": al_final,
        "random_final": rnd_final,
        "force_rmse_reduction_vs_random_pct": rel_gain_pct,
        "window_fps_rounds": [asdict(r) for r in al_result.round_reports],
        "random_rounds": [asdict(r) for r in random_result.round_reports],
    }
    summary_path = root / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    plot_path: Path | None = None
    if make_plot:
        plot_path = plot_learning_curves(
            al_result.learning_curve_records,
            random_result.learning_curve_records,
            root / "al_vs_random_learning_curve.png",
        )

    return ComparisonResult(
        al_result=al_result,
        random_result=random_result,
        summary_json=summary_path,
        plot_path=plot_path,
    )
