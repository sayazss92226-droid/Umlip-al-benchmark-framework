"""Structural subtyping protocols defining the 7 pluggable component boundaries."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator

from umlip_al_bench.contracts.schema import (
    EvalMetrics,
    PredictionResult,
    SelectionResult,
    TrainResult,
    UQScore,
)


@runtime_checkable
class PotentialBackend(Protocol):
    """Adapter around a trainable or pretrained interatomic potential (e.g., MACE, CHGNet)."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this backend."""
        ...

    def predict(self, atoms: Atoms) -> PredictionResult:
        """Evaluate energy, forces, and optional stress for a single structure."""
        ...

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        """Evaluate a sequence of structures (batched on GPU when supported)."""
        ...

    def as_ase_calculator(self) -> Calculator:
        """Return an ASE Calculator wrapping this backend for MD/relaxation."""
        ...

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        """Extract fixed-length structural or per-atom descriptor vectors for FPS/diversity."""
        ...


@runtime_checkable
class StructureSampler(Protocol):
    """Stress-testing explorer generating unlabeled candidate geometries."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this sampler."""
        ...

    def sample(
        self,
        seed_structures: Sequence[Atoms],
        backend: PotentialBackend,
        al_round: int,
    ) -> list[Atoms]:
        """Generate candidate structures without mutating input seeds or attaching labels."""
        ...


@runtime_checkable
class UncertaintyEstimator(Protocol):
    """Estimates per-frame predictive uncertainty (QbC committee or single-model UQ)."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this UQ estimator."""
        ...

    def score(self, frames: Sequence[Atoms]) -> list[UQScore]:
        """Return one UQScore per input frame in matching order."""
        ...


@runtime_checkable
class FrameSelector(Protocol):
    """Selects up to `budget` candidate structures for oracle labeling."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this selection strategy."""
        ...

    def select(
        self,
        frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore],
        budget: int,
        existing_pool: Sequence[Atoms] | None = None,
        descriptors: np.ndarray | None = None,
        existing_descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        """Choose indices from `frames` given UQ scores, budget, and optional pool/descriptors."""
        ...


@runtime_checkable
class ReferenceOracle(Protocol):
    """Ground-truth labeler (Teacher uMLIP or DFT code such as Quantum ESPRESSO)."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this oracle."""
        ...

    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        """Return sanitized copies populated with canonical REF_* labels and provenance."""
        ...


@runtime_checkable
class ModelTrainer(Protocol):
    """Fine-tunes a potential checkpoint on labeled .extxyz datasets with optional replay."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this trainer."""
        ...

    def train(
        self,
        train_path: Path,
        val_path: Path,
        output_dir: Path,
        init_checkpoint: Path | None = None,
        replay_path: Path | None = None,
        al_round: int = 0,
    ) -> TrainResult:
        """Run training/fine-tuning and return saved checkpoint path(s) and metrics."""
        ...


@runtime_checkable
class BenchmarkEvaluator(Protocol):
    """Computes accuracy and UQ calibration metrics on held-out benchmark splits."""

    @property
    def name(self) -> str:
        """Human-readable identifier of this evaluator."""
        ...

    def evaluate(
        self,
        backend: PotentialBackend,
        test_frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore] | None = None,
    ) -> EvalMetrics:
        """Evaluate `backend` against canonical REF_* labels in `test_frames`."""
        ...
