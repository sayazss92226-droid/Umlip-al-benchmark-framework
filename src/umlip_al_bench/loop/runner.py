"""Single-track closed-loop Active Learning orchestrator and state manager."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, Protocol

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from umlip_al_bench.contracts import (
    BenchmarkEvaluator,
    DataLeakageError,
    EvalMetrics,
    FrameSelector,
    ModelTrainer,
    PotentialBackend,
    PredictionResult,
    ReferenceOracle,
    SelectionResult,
    StructureSampler,
    TrainResult,
    UQScore,
    UncertaintyEstimator,
    check_split_leakage,
    compute_geometry_hash,
    write_extxyz,
)
from umlip_al_bench.eval import eval_metrics_to_dict, save_learning_curve
from umlip_al_bench.selectors import compute_frame_embeddings
from umlip_al_bench.uq import QbCUncertainty


@dataclass(slots=True)
class RoundReport:
    """Structured per-round summary of sampling, selection, labeling, training, and eval."""

    al_round: int
    strategy: str
    n_candidates_raw: int
    n_candidates_clean: int
    n_candidates_dropped_leakage: int
    n_selected: int
    n_rejected_too_low: int
    n_rejected_too_high: int
    n_newly_labeled: int
    n_labeled_total: int
    checkpoint_paths: list[str] = field(default_factory=list)
    train_metrics: dict[str, float] = field(default_factory=dict)
    eval_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class LoopResult:
    """Artifacts and learning curve produced by a full multi-round closed-loop run."""

    strategy: str
    work_dir: Path
    round_reports: list[RoundReport]
    learning_curve_records: list[dict[str, Any]]
    learning_curve_json: Path
    learning_curve_csv: Path
    final_labeled_pool_path: Path
    final_checkpoint_paths: list[Path]


class CommitteeMeanBackend:
    """PotentialBackend adapter that averages predictions across a committee of backends."""

    def __init__(self, members: Sequence[PotentialBackend]) -> None:
        if len(members) == 0:
            raise ValueError("CommitteeMeanBackend requires at least 1 member backend.")
        self._members = tuple(members)
        self._name = f"committee_mean({len(self._members)})"

    @property
    def name(self) -> str:
        return self._name

    @property
    def members(self) -> tuple[PotentialBackend, ...]:
        return self._members

    @staticmethod
    def _average_predictions(member_preds: Sequence[PredictionResult]) -> PredictionResult:
        mean_energy = float(np.mean([p.energy for p in member_preds]))
        mean_forces = np.mean([np.asarray(p.forces, dtype=np.float64) for p in member_preds], axis=0)

        mean_stress: np.ndarray | None = None
        if all(p.stress is not None for p in member_preds):
            mean_stress = np.mean(
                [np.asarray(p.stress, dtype=np.float64) for p in member_preds],
                axis=0,
            )

        mean_atom_e: np.ndarray | None = None
        if all(p.per_atom_energies is not None for p in member_preds):
            mean_atom_e = np.mean(
                [np.asarray(p.per_atom_energies, dtype=np.float64) for p in member_preds],
                axis=0,
            )

        return PredictionResult(
            energy=mean_energy,
            forces=np.asarray(mean_forces, dtype=np.float64),
            stress=np.asarray(mean_stress, dtype=np.float64) if mean_stress is not None else None,
            per_atom_energies=(
                np.asarray(mean_atom_e, dtype=np.float64) if mean_atom_e is not None else None
            ),
        )

    def predict(self, atoms: Atoms) -> PredictionResult:
        """Evaluate mean energy, forces, and optional stress across all members."""
        return self._average_predictions([m.predict(atoms) for m in self._members])

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        """Evaluate mean predictions in batch across all committee members."""
        if len(frames) == 0:
            return []
        per_member = [m.predict_batch(frames) for m in self._members]
        return [
            self._average_predictions([per_member[m_idx][f_idx] for m_idx in range(len(self._members))])
            for f_idx in range(len(frames))
        ]

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        """Delegate per-atom descriptor extraction to the first committee member."""
        return self._members[0].get_descriptors(atoms)

    def as_ase_calculator(self) -> Calculator:
        """Delegate ASE calculator creation to the first committee member."""
        return self._members[0].as_ase_calculator()


def filter_leaking_candidates(
    candidates: Sequence[Atoms],
    protected_splits: Mapping[str, Sequence[Atoms]],
    *,
    decimals: int = 4,
) -> tuple[list[Atoms], list[int]]:
    """Filter out candidate frames that collide with protected splits across 3 leakage levels."""
    protected_frame_ids=set()
    protected_geom_hashes=set()
    protected_split_groups=set()
    dropped_indices: list[int] = []
    clean_candidates: list[Atoms] = []
    for frames in protected_splits.values():
        for frame in frames:
            fid = frame.info.get("frame_id")
            if fid is not None and str(fid) != "":
                protected_frame_ids.add(str(fid))
            sgroup = frame.info.get("split_group")
            if sgroup is not None and str(sgroup) != "":
                protected_split_groups.add(str(sgroup))
            ghash = frame.info.get("geom_hash")
            if ghash is not None and str(ghash) != "":
                protected_geom_hashes.add(str(ghash))
            else:
                protected_geom_hashes.add(compute_geometry_hash(frame, decimals=decimals))
    for idx, cand in enumerate(candidates):
        fid_raw = cand.info.get("frame_id")
        fid = str(fid_raw) if fid_raw is not None and str(fid_raw) != "" else None

        sg_raw = cand.info.get("split_group")
        split_group = str(sg_raw) if sg_raw is not None and str(sg_raw) != "" else None

        gh_raw = cand.info.get("geom_hash")
        geo_hash = (
            str(gh_raw)
            if gh_raw is not None and str(gh_raw) != ""
            else compute_geometry_hash(cand, decimals=decimals)
        )

        if (
                (fid is not None and fid in protected_frame_ids)
                or (split_group is not None and split_group in protected_split_groups)
                or (geo_hash in protected_geom_hashes)
        ):
            dropped_indices.append(idx)
        else:
            clean_candidates.append(cand.copy())
    return clean_candidates, dropped_indices







class ActiveLearningLoop:
    """Closed-loop multi-round active learning (or random baseline) runner."""

    def __init__(
        self,
        *,
        sampler: StructureSampler,
        selector: FrameSelector,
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
        strategy_name: str | None = None,
    ) -> None:
        if budget_per_round < 1:
            raise ValueError(f"budget_per_round must be >= 1, got {budget_per_round}.")
        if n_rounds < 1:
            raise ValueError(f"n_rounds must be >= 1, got {n_rounds}.")
        self._sampler = sampler
        self._selector = selector
        self._oracle = oracle
        self._trainer = trainer
        self._evaluator = evaluator
        self._backend_loader = backend_loader
        self._uq_factory = uq_factory
        self._budget_per_round = int(budget_per_round)
        self._n_rounds = int(n_rounds)
        self._geom_hash_decimals = int(geom_hash_decimals)
        self._min_distance_ang = min_distance_ang
        self._warm_start = bool(warm_start)
        self._strategy_name = strategy_name or selector.name

    @property
    def strategy_name(self) -> str:
        return self._strategy_name

    def _score_uq(
        self,
        committee: Sequence[PotentialBackend],
        frames: Sequence[Atoms],
    ) -> list[UQScore]:
        if len(frames) == 0:
            return []
        if len(committee) >= 2:
            return self._uq_factory(committee).score(frames)
        return [
            UQScore(
                frame_id=str(frame.info.get("frame_id", f"frame_{idx:05d}")),
                force_std_max=0.0,
                force_std_mean=0.0,
                energy_std_per_atom=0.0,
            )
            for idx, frame in enumerate(frames)
        ]

    @staticmethod
    def _extract_descriptors(
        backend: PotentialBackend,
        frames: Sequence[Atoms],
    ) -> np.ndarray | None:
        if len(frames) == 0:
            return None
        try:
            return compute_frame_embeddings(frames, backend)
        except NotImplementedError:
            return None

    def _evaluate_committee(
        self,
        committee: Sequence[PotentialBackend],
        test_frames: Sequence[Atoms],
        *,
        al_round: int,
        n_labeled_total: int,
    ) -> tuple[EvalMetrics, dict[str, Any]]:
        mean_backend = CommitteeMeanBackend(committee)
        test_uq = self._score_uq(committee, test_frames) if len(committee) >= 2 else None
        metrics = self._evaluator.evaluate(mean_backend, test_frames, uq_scores=test_uq)
        record = eval_metrics_to_dict(
            metrics,
            al_round=al_round,
            n_labeled_total=n_labeled_total,
        )
        record["strategy"] = self._strategy_name
        return metrics, record

    def _reload_committee(self, checkpoint_paths: Sequence[Path | str]) -> list[PotentialBackend]:
        if len(checkpoint_paths) == 0:
            raise ValueError("Trainer returned zero checkpoints; cannot construct committee.")
        return [self._backend_loader(Path(p)) for p in checkpoint_paths]

    @staticmethod
    def _release_backends(backends: Sequence[PotentialBackend]) -> None:
        del backends
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    def _write_round_extxyz(
        self,
        path: Path,
        frames: Sequence[Atoms],
        *,
        require_labels: bool,
    ) -> Path:
        return write_extxyz(
            path,
            frames,
            validate=True,
            require_labels=require_labels,
            require_provenance=False,
            min_distance_ang=self._min_distance_ang,
        )

    def run_single_round(
        self,
        al_round: int,
        *,
        round_dir: Path,
        committee: Sequence[PotentialBackend],
        labeled_pool: Sequence[Atoms],
        val_frames: Sequence[Atoms],
        test_frames: Sequence[Atoms],
        seed_structures: Sequence[Atoms],
        init_checkpoint: Path | None = None,
    ) -> tuple[RoundReport, list[PotentialBackend], list[Atoms]]:
        """Execute ONE closed-loop round: Sample -> Filter -> UQ/Select -> Oracle -> Train -> Eval."""
        if al_round < 1 or len(committee) < 1 or len(seed_structures) < 1:
            raise ValueError("input param error")
        round_dir.mkdir(parents=True, exist_ok=True)
        raw_candidates = self._sampler.sample(seed_structures, committee[0], al_round=al_round)
        clean_candidates, dropped_idx = filter_leaking_candidates(raw_candidates,
                                                                  {"val": val_frames, "test": test_frames},
                                                                  decimals=self._geom_hash_decimals)
        if not clean_candidates:
            raise RuntimeError("no clean candidate found")
        self._write_round_extxyz(round_dir / "candidates.extxyz",clean_candidates, require_labels=False)
        uq_scores = self._score_uq(committee, clean_candidates)
        descriptors = self._extract_descriptors(committee[0], clean_candidates)
        existing_descriptors = (
            self._extract_descriptors(committee[0], labeled_pool)
            if descriptors is not None and labeled_pool
            else None
        )
        selection = self._selector.select(
            clean_candidates,
            uq_scores,
            budget=self._budget_per_round,
            existing_pool=labeled_pool,
            descriptors=descriptors,
            existing_descriptors=existing_descriptors,
        )
        chosen = [clean_candidates[i] for i in selection.selected_indices]
        newly_labeled = self._oracle.label(chosen) if chosen else []
        updated_pool = [f.copy() for f in labeled_pool] + [f.copy() for f in newly_labeled]
        violations = check_split_leakage({"train": updated_pool, "val": val_frames, "test": test_frames},
                                         decimals=self._geom_hash_decimals)
        if violations:
            raise DataLeakageError(f"overlap data: {'; '.join(violations)}")
        if newly_labeled:
            train_path = self._write_round_extxyz(round_dir / "newly_labeled.extxyz", newly_labeled,
                                                  require_labels=True)
            val_path = self._write_round_extxyz(round_dir / "val.extxyz", val_frames, require_labels=True)
            replay_path = (
                self._write_round_extxyz(round_dir / "replay_pool.extxyz", labeled_pool, require_labels=True)
                if labeled_pool
                else None
            )
            train_result = self._trainer.train(train_path=train_path, val_path=val_path, output_dir=round_dir / "train",
                                               init_checkpoint=init_checkpoint, replay_path=replay_path,
                                               al_round=al_round)
            next_committee = self._reload_committee(train_result.checkpoint_paths)
            ckpt_strs = [str(p) for p in train_result.checkpoint_paths]
            train_metrics = dict(train_result.metrics)
        else:
            next_committee = list(committee)
            ckpt_strs = []
            train_metrics = {}
        if updated_pool:
            self._write_round_extxyz(round_dir / "labeled_pool.extxyz", updated_pool ,require_labels=True)
        _, eval_dict = self._evaluate_committee(next_committee, test_frames, al_round=al_round,
                                                n_labeled_total=len(updated_pool))
        report=RoundReport(al_round=al_round,strategy=self._strategy_name,n_candidates_raw=len(raw_candidates),n_candidates_clean=len(clean_candidates),
                           n_candidates_dropped_leakage=len(dropped_idx), n_selected=len(selection.selected_indices), n_rejected_too_low=len(selection.rejected_too_low),
                           n_rejected_too_high=len(selection.rejected_too_high),n_newly_labeled=len(newly_labeled),n_labeled_total=len(updated_pool),
                           checkpoint_paths=ckpt_strs, train_metrics=train_metrics, eval_metrics=eval_dict)
        return report, next_committee, updated_pool






    def run(
        self,
        *,
        work_dir: Path | str,
        init_train: Sequence[Atoms],
        val_frames: Sequence[Atoms],
        test_frames: Sequence[Atoms],
        seed_structures: Sequence[Atoms],
        init_committee: Sequence[PotentialBackend] | None = None,
        init_checkpoints: Sequence[Path | str] | None = None,
    ) -> LoopResult:
        """Run Round 0 baseline plus `n_rounds` closed-loop AL iterations with full persistence."""
        if len(init_train) == 0:
            raise ValueError("init_train must contain at least 1 labeled frame.")
        if len(val_frames) == 0:
            raise ValueError("val_frames must contain at least 1 labeled frame.")
        if len(test_frames) == 0:
            raise ValueError("test_frames must contain at least 1 labeled frame.")
        if len(seed_structures) == 0:
            raise ValueError("seed_structures must contain at least 1 seed structure.")

        violations = check_split_leakage(
            {"train": init_train, "val": val_frames, "test": test_frames},
            decimals=self._geom_hash_decimals,
        )
        if violations:
            raise DataLeakageError("; ".join(violations))

        root = Path(work_dir).resolve()
        splits_dir = root / "splits"
        splits_dir.mkdir(parents=True, exist_ok=True)
        init_train_path = self._write_round_extxyz(
            splits_dir / "init_train.extxyz", init_train, require_labels=True
        )
        val_path = self._write_round_extxyz(
            splits_dir / "val.extxyz", val_frames, require_labels=True
        )
        self._write_round_extxyz(
            splits_dir / "frozen_test.extxyz", test_frames, require_labels=True
        )

        # Round 0 starting point
        round0_train_metrics: dict[str, float] = {}
        current_checkpoints: list[Path] = [Path(p) for p in init_checkpoints] if init_checkpoints else []
        if init_committee is not None:
            if len(init_committee) == 0:
                raise ValueError("init_committee must not be empty when provided.")
            current_committee = list(init_committee)
        elif current_checkpoints:
            current_committee = self._reload_committee(current_checkpoints)
        else:
            r0_train = self._trainer.train(
                train_path=init_train_path,
                val_path=val_path,
                output_dir=root / "round_00" / "train",
                init_checkpoint=None,
                replay_path=None,
                al_round=0,
            )
            current_checkpoints = [Path(p) for p in r0_train.checkpoint_paths]
            round0_train_metrics = dict(r0_train.metrics)
            current_committee = self._reload_committee(current_checkpoints)

        labeled_pool = [f.copy() for f in init_train]
        _, r0_eval_dict = self._evaluate_committee(
            current_committee,
            test_frames,
            al_round=0,
            n_labeled_total=len(labeled_pool),
        )
        r0_report = RoundReport(
            al_round=0,
            strategy=self._strategy_name,
            n_candidates_raw=0,
            n_candidates_clean=0,
            n_candidates_dropped_leakage=0,
            n_selected=0,
            n_rejected_too_low=0,
            n_rejected_too_high=0,
            n_newly_labeled=len(init_train),
            n_labeled_total=len(labeled_pool),
            checkpoint_paths=[str(p) for p in current_checkpoints],
            train_metrics=round0_train_metrics,
            eval_metrics=r0_eval_dict,
        )

        round_reports: list[RoundReport] = [r0_report]
        curve_records: list[dict[str, Any]] = [r0_eval_dict]
        lc_json, lc_csv = save_learning_curve(curve_records, root)
        (root / "round_reports.json").write_text(
            json.dumps([asdict(r) for r in round_reports], indent=2, sort_keys=True),
            encoding="utf-8",
        )

        for al_round in range(1, self._n_rounds + 1):
            round_dir = root / f"round_{al_round:02d}"
            init_ckpt = (
                current_checkpoints[0]
                if self._warm_start and current_checkpoints
                else None
            )
            report, next_committee, updated_pool = self.run_single_round(
                al_round,
                round_dir=round_dir,
                committee=current_committee,
                labeled_pool=labeled_pool,
                val_frames=val_frames,
                test_frames=test_frames,
                seed_structures=seed_structures,
                init_checkpoint=init_ckpt,
            )

            if next_committee is not current_committee:
                self._release_backends(current_committee)
                current_committee = next_committee
            labeled_pool = updated_pool
            if report.checkpoint_paths:
                current_checkpoints = [Path(p) for p in report.checkpoint_paths]

            round_reports.append(report)
            curve_records.append(report.eval_metrics)
            lc_json, lc_csv = save_learning_curve(curve_records, root)
            (root / "round_reports.json").write_text(
                json.dumps([asdict(r) for r in round_reports], indent=2, sort_keys=True),
                encoding="utf-8",
            )

        final_pool_path = self._write_round_extxyz(
            root / "final_labeled_pool.extxyz", labeled_pool, require_labels=True
        )
        return LoopResult(
            strategy=self._strategy_name,
            work_dir=root,
            round_reports=round_reports,
            learning_curve_records=curve_records,
            learning_curve_json=lc_json,
            learning_curve_csv=lc_csv,
            final_labeled_pool_path=final_pool_path,
            final_checkpoint_paths=current_checkpoints,
        )
