"""Benchmark evaluator implementing BenchmarkEvaluator plus learning-curve exporters."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from ase import Atoms

from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    DataContractConfig,
    EvalMetrics,
    PotentialBackend,
    UQConfig,
    UQScore,
)
from umlip_al_bench.eval.metrics import (
    compute_error_metrics,
    compute_uq_spearman_rho,
)


class StandardBenchmarkEvaluator:
    """Evaluates a PotentialBackend on held-out .extxyz frames with per-config breakdown."""

    def __init__(
        self,
        *,
        split_name: str = "test",
        energy_key: str = REF_ENERGY_KEY,
        forces_key: str = REF_FORCES_KEY,
        stress_key: str = REF_STRESS_KEY,
        aggregation: str = "max_force_std",
        evaluator_name: str = "standard_evaluator",
    ) -> None:
        if aggregation not in {"max_force_std", "mean_force_std"}:
            raise ValueError(
                f"aggregation must be 'max_force_std' or 'mean_force_std', got {aggregation!r}."
            )
        self._split_name = split_name
        self._energy_key = energy_key
        self._forces_key = forces_key
        self._stress_key = stress_key
        self._aggregation = aggregation
        self._name = evaluator_name

    @classmethod
    def from_config(
        cls,
        data_cfg: DataContractConfig | None = None,
        uq_cfg: UQConfig | None = None,
        *,
        split_name: str = "test",
    ) -> StandardBenchmarkEvaluator:
        """Instantiate StandardBenchmarkEvaluator from validated config objects."""
        energy_key = data_cfg.energy_key if data_cfg is not None else REF_ENERGY_KEY
        forces_key = data_cfg.forces_key if data_cfg is not None else REF_FORCES_KEY
        stress_key = data_cfg.stress_key if data_cfg is not None else REF_STRESS_KEY
        aggregation = uq_cfg.aggregation if uq_cfg is not None else "max_force_std"
        return cls(
            split_name=split_name,
            energy_key=energy_key,
            forces_key=forces_key,
            stress_key=stress_key,
            aggregation=aggregation,
        )

    @property
    def name(self) -> str:
        return self._name

    def evaluate(
        self,
        backend: PotentialBackend,
        test_frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore] | None = None,
    ) -> EvalMetrics:
        """Evaluate `backend` against canonical REF_* labels in `test_frames`."""
        if len(test_frames) == 0:
            raise ValueError("Cannot evaluate on an empty test_frames sequence.")
        if uq_scores is not None and len(uq_scores) != len(test_frames):
            raise ValueError(
                f"Length mismatch: got {len(test_frames)} test frames and "
                f"{len(uq_scores)} UQ scores."
            )

        predictions = backend.predict_batch(test_frames)
        overall = compute_error_metrics(
            test_frames,
            predictions,
            energy_key=self._energy_key,
            forces_key=self._forces_key,
            stress_key=self._stress_key,
        )

        rho: float | None = None
        if uq_scores is not None:
            rho = compute_uq_spearman_rho(
                test_frames,
                predictions,
                uq_scores,
                forces_key=self._forces_key,
                aggregation=self._aggregation,
            )

        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for idx, frame in enumerate(test_frames):
            cfg_type = str(frame.info.get("config_type", "unknown"))
            grouped_indices[cfg_type].append(idx)

        per_config_type: dict[str, dict[str, float]] = {}
        for cfg_type in sorted(grouped_indices.keys()):
            idxs = grouped_indices[cfg_type]
            sub_frames = [test_frames[i] for i in idxs]
            sub_preds = [predictions[i] for i in idxs]
            sub_metrics = compute_error_metrics(
                sub_frames,
                sub_preds,
                energy_key=self._energy_key,
                forces_key=self._forces_key,
                stress_key=self._stress_key,
            )
            bucket: dict[str, float] = {"n_frames": float(len(idxs))}
            for k, v in sub_metrics.items():
                if v is not None:
                    bucket[k] = float(v)
            per_config_type[cfg_type] = bucket

        stress_mae = overall["stress_mae_gpa"]
        return EvalMetrics(
            split_name=self._split_name,
            n_frames=len(test_frames),
            energy_mae_mev_atom=float(overall["energy_mae_mev_atom"]),
            energy_rmse_mev_atom=float(overall["energy_rmse_mev_atom"]),
            force_mae_mev_ang=float(overall["force_mae_mev_ang"]),
            force_rmse_mev_ang=float(overall["force_rmse_mev_ang"]),
            stress_mae_gpa=float(stress_mae) if stress_mae is not None else None,
            uq_spearman_rho=rho,
            per_config_type=per_config_type,
        )


def eval_metrics_to_dict(
    metrics: EvalMetrics,
    *,
    al_round: int | None = None,
    n_labeled_total: int | None = None,
) -> dict[str, Any]:
    """Serialize an EvalMetrics dataclass into a JSON/CSV-ready dictionary."""
    record = asdict(metrics)
    if al_round is not None:
        record["al_round"] = int(al_round)
    if n_labeled_total is not None:
        record["n_labeled_total"] = int(n_labeled_total)
    return record


def save_learning_curve(
    records: Sequence[Mapping[str, Any]],
    output_dir: Path | str,
    *,
    prefix: str = "learning_curve",
) -> tuple[Path, Path]:
    """Write evaluation trajectory records to `{prefix}.json` and flat `{prefix}.csv`."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / f"{prefix}.json"
    json_path.write_text(
        json.dumps(list(records), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    csv_path = out_dir / f"{prefix}.csv"
    fieldnames = [
        "al_round",
        "n_labeled_total",
        "split_name",
        "n_frames",
        "energy_mae_mev_atom",
        "energy_rmse_mev_atom",
        "force_mae_mev_ang",
        "force_rmse_mev_ang",
        "stress_mae_gpa",
        "uq_spearman_rho",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            row = {k: rec.get(k, "") for k in fieldnames}
            writer.writerow(row)

    return json_path, csv_path
