"""Runtime data-transfer objects and strict Pydantic v2 YAML configuration schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


# ---------------------------------------------------------------------------
# Runtime Data-Transfer Objects (passed between protocol layers in memory)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class PredictionResult:
    """Single-frame potential evaluation output in ASE units (eV, eV/Ang)."""

    energy: float
    forces: np.ndarray  # shape (N, 3)
    stress: np.ndarray | None = None  # shape (6,) Voigt [xx, yy, zz, yz, xz, xy]
    per_atom_energies: np.ndarray | None = None  # shape (N,)


@dataclass(slots=True)
class UQScore:
    """Uncertainty quantification score for one candidate structure."""

    frame_id: str
    force_std_max: float
    force_std_mean: float
    energy_std_per_atom: float | None = None
    atom_force_std: np.ndarray | None = None  # shape (N,)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SelectionResult:
    """Indices selected from a candidate pool plus diagnostic rejection buckets."""

    selected_indices: list[int]
    rejected_too_low: list[int] = field(default_factory=list)
    rejected_too_high: list[int] = field(default_factory=list)
    strategy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TrainResult:
    """Artifacts and summary metrics returned by a ModelTrainer."""

    checkpoint_paths: list[Path]
    best_val_loss: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class EvalMetrics:
    """Out-of-distribution accuracy and UQ calibration metrics on a benchmark split."""

    split_name: str
    n_frames: int
    energy_mae_mev_atom: float
    energy_rmse_mev_atom: float
    force_mae_mev_ang: float
    force_rmse_mev_ang: float
    stress_mae_gpa: float | None = None
    uq_spearman_rho: float | None = None
    per_config_type: dict[str, dict[str, float]] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Strict YAML Configuration Schemas
# ---------------------------------------------------------------------------


class DataContractConfig(BaseModel):
    """Canonical .extxyz label keys and physical/anti-leakage validation rules."""

    model_config = ConfigDict(extra="forbid")

    energy_key: str = "REF_energy"
    forces_key: str = "REF_forces"
    stress_key: str = "REF_stress"
    min_interatomic_distance_ang: float = Field(default=0.8, gt=0.0)
    geom_hash_decimals: int = Field(default=4, ge=1, le=8)


class BackendConfig(BaseModel):
    """Configuration for the PotentialBackend student model."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "mace"
    model_name_or_path: str = "small"
    device: str = "cuda"
    default_dtype: str = "float32"
    extra: dict[str, Any] = Field(default_factory=dict)


class SamplerConfig(BaseModel):
    """Configuration for stress-testing structure generation."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "md_stress"
    temperatures_k: list[float] = Field(default_factory=lambda: [300.0, 600.0, 900.0])
    strains: list[float] = Field(default_factory=lambda: [-0.04, 0.0, 0.04])
    steps_per_trajectory: int = Field(default=200, ge=1)
    stride: int = Field(default=10, ge=1)
    timestep_fs: float = Field(default=1.0, gt=0.0)
    seed: int = 42


class UQConfig(BaseModel):
    """Configuration for uncertainty quantification."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "qbc_committee"
    committee_size: int = Field(default=4, ge=2)
    aggregation: str = "max_force_std"


class SelectorConfig(BaseModel):
    """Configuration for candidate selection (Random vs. Dual-Threshold + FPS)."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "window_fps"
    budget_per_round: int = Field(default=20, ge=1)
    low_threshold_ev_ang: float = Field(default=0.05, ge=0.0)
    high_threshold_ev_ang: float = Field(default=0.80, gt=0.0)
    top_uq_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    max_group_fraction: float | None = Field(default=None, gt=0.0, le=1.0)
    seed: int = 42

    @model_validator(mode="after")
    def _validate_threshold_window(self) -> SelectorConfig:
        if not (0.0 <= self.low_threshold_ev_ang < self.high_threshold_ev_ang):
            raise ValueError(
                "SelectorConfig requires 0 <= low_threshold_ev_ang < high_threshold_ev_ang; "
                f"got low={self.low_threshold_ev_ang}, high={self.high_threshold_ev_ang}"
            )
        return self


class OracleConfig(BaseModel):
    """Configuration for reference labeling oracle (Teacher MLIP or QE DFT)."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "teacher_mlip"
    model_name_or_path: str = "large"
    device: str = "cuda"
    qe_command: str | None = None
    qe_pseudo_dir: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class TrainerConfig(BaseModel):
    """Configuration for fine-tuning and experience replay."""

    model_config = ConfigDict(extra="forbid")

    kind: str = "mace_finetune"
    max_epochs: int = Field(default=30, ge=1)
    learning_rate: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=4, ge=1)
    replay_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    seed: int = 42


class LoopConfig(BaseModel):
    """Configuration for the outer active-learning / baseline loop."""

    model_config = ConfigDict(extra="forbid")

    n_rounds: int = Field(default=5, ge=1)
    work_dir: str = "runs/default"
    seed: int = 42


class RunConfig(BaseModel):
    """Top-level experiment configuration loaded from YAML."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str
    data: DataContractConfig = Field(default_factory=DataContractConfig)
    backend: BackendConfig = Field(default_factory=BackendConfig)
    sampler: SamplerConfig = Field(default_factory=SamplerConfig)
    uq: UQConfig = Field(default_factory=UQConfig)
    selector: SelectorConfig = Field(default_factory=SelectorConfig)
    oracle: OracleConfig = Field(default_factory=OracleConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    loop: LoopConfig = Field(default_factory=LoopConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> RunConfig:
        """Load and strictly validate a RunConfig from a YAML file."""
        yaml_path = Path(path)
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if raw is None:
            raw = {}
        return cls.model_validate(raw)
