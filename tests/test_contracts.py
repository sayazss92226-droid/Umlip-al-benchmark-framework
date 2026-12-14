"""Unit tests for runtime Protocols and Pydantic v2 YAML schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT
from pydantic import ValidationError

from umlip_al_bench.contracts import (
    BenchmarkEvaluator,
    EvalMetrics,
    FrameSelector,
    ModelTrainer,
    PotentialBackend,
    PredictionResult,
    ReferenceOracle,
    RunConfig,
    SelectionResult,
    SelectorConfig,
    StructureSampler,
    TrainResult,
    UQScore,
    UncertaintyEstimator,
)


class _DummyBackend:
    @property
    def name(self) -> str:
        return "dummy_backend"

    def predict(self, atoms: Atoms) -> PredictionResult:
        return PredictionResult(energy=0.0, forces=np.zeros((len(atoms), 3)))

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        return [self.predict(f) for f in frames]

    def as_ase_calculator(self) -> Calculator:
        return EMT()

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        return np.zeros((len(atoms), 4), dtype=np.float32)


class _DummySampler:
    @property
    def name(self) -> str:
        return "dummy_sampler"

    def sample(
        self,
        seed_structures: Sequence[Atoms],
        backend: PotentialBackend,
        al_round: int,
    ) -> list[Atoms]:
        return [s.copy() for s in seed_structures]


class _DummyUQ:
    @property
    def name(self) -> str:
        return "dummy_uq"

    def score(self, frames: Sequence[Atoms]) -> list[UQScore]:
        return [
            UQScore(frame_id=f"f_{i}", force_std_max=0.1, force_std_mean=0.05)
            for i in range(len(frames))
        ]


class _DummySelector:
    @property
    def name(self) -> str:
        return "dummy_selector"

    def select(
        self,
        frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore],
        budget: int,
        existing_pool: Sequence[Atoms] | None = None,
        descriptors: np.ndarray | None = None,
        existing_descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        return SelectionResult(selected_indices=list(range(min(budget, len(frames)))))


class _DummyOracle:
    @property
    def name(self) -> str:
        return "dummy_oracle"

    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        return [f.copy() for f in frames]


class _DummyTrainer:
    @property
    def name(self) -> str:
        return "dummy_trainer"

    def train(
        self,
        train_path: Path,
        val_path: Path,
        output_dir: Path,
        init_checkpoint: Path | None = None,
        replay_path: Path | None = None,
        al_round: int = 0,
    ) -> TrainResult:
        return TrainResult(checkpoint_paths=[output_dir / "model.pt"], best_val_loss=0.01)


class _DummyEvaluator:
    @property
    def name(self) -> str:
        return "dummy_evaluator"

    def evaluate(
        self,
        backend: PotentialBackend,
        test_frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore] | None = None,
    ) -> EvalMetrics:
        return EvalMetrics(
            split_name="test",
            n_frames=len(test_frames),
            energy_mae_mev_atom=1.0,
            energy_rmse_mev_atom=1.5,
            force_mae_mev_ang=10.0,
            force_rmse_mev_ang=15.0,
        )


def test_all_seven_protocols_support_runtime_structural_subtyping() -> None:
    assert isinstance(_DummyBackend(), PotentialBackend)
    assert isinstance(_DummySampler(), StructureSampler)
    assert isinstance(_DummyUQ(), UncertaintyEstimator)
    assert isinstance(_DummySelector(), FrameSelector)
    assert isinstance(_DummyOracle(), ReferenceOracle)
    assert isinstance(_DummyTrainer(), ModelTrainer)
    assert isinstance(_DummyEvaluator(), BenchmarkEvaluator)

    cu = bulk("Cu", "fcc", a=3.6)
    pred = _DummyBackend().predict(cu)
    assert pred.forces.shape == (1, 3)


def test_load_default_yaml_config() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = RunConfig.from_yaml(repo_root / "configs" / "default.yaml")

    assert cfg.experiment_name == "mace_al_vs_random_v01"
    assert cfg.data.energy_key == "REF_energy"
    assert cfg.data.forces_key == "REF_forces"
    assert cfg.data.stress_key == "REF_stress"
    assert cfg.backend.kind == "mace"
    assert cfg.uq.committee_size == 4
    assert cfg.selector.kind == "window_fps"
    assert cfg.selector.low_threshold_ev_ang == pytest.approx(0.05)
    assert cfg.selector.high_threshold_ev_ang == pytest.approx(0.80)
    assert cfg.oracle.kind == "teacher_mlip"
    assert cfg.trainer.replay_ratio == pytest.approx(0.25)
    assert cfg.loop.n_rounds == 5


def test_run_config_rejects_unknown_keys_and_invalid_selector_window(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(
        "experiment_name: typo_test\nunknown_top_level_key: 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        RunConfig.from_yaml(bad_yaml)

    with pytest.raises(ValidationError):
        SelectorConfig(low_threshold_ev_ang=0.5, high_threshold_ev_ang=0.5)

    with pytest.raises(ValidationError):
        SelectorConfig(low_threshold_ev_ang=0.9, high_threshold_ev_ang=0.4)
