"""Query-by-Committee (QbC) uncertainty quantification implementing UncertaintyEstimator."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from ase import Atoms

from umlip_al_bench.contracts import (
    PotentialBackend,
    PredictionResult,
    UQConfig,
    UQScore,
)


def compute_qbc_frame_uncertainty(
    member_predictions: Sequence[PredictionResult],
    *,
    frame_id: str,
    ddof: int = 0,
) -> UQScore:
    """Compute SO(3)-invariant QbC force and energy uncertainty for one structure.

    Requirements:
    1. Validate `len(member_predictions) >= 2` and `0 <= ddof < len(member_predictions)`
       (raise `ValueError` otherwise).
    2. Stack member force predictions into a `float64` array `forces` of shape `(M, N, 3)`
       and verify `N >= 1`.
    3. Compute the committee mean forces `mean_f = np.mean(forces, axis=0, keepdims=True)`
       of shape `(1, N, 3)`.
    4. Compute the SO(3)-rotation-invariant per-atom Euclidean force standard deviation:
       `sq_dev = np.sum((forces - mean_f) ** 2, axis=-1)` -> `(M, N)`
       `atom_force_std = np.sqrt(np.sum(sq_dev, axis=0) / (M - ddof))` -> `(N,)`
       (Notice: vector L2 norm is strictly invariant under global 3D rotations!).
    5. Aggregate frame-level scores:
       `force_std_max = float(np.max(atom_force_std))`
       `force_std_mean = float(np.mean(atom_force_std))`
    6. Compute per-atom energy std across committee members:
       `energies_per_atom = np.array([float(p.energy) / N for p in member_predictions], dtype=np.float64)`
       `energy_std_per_atom = float(np.std(energies_per_atom, ddof=ddof))`
    7. Return `UQScore(frame_id=frame_id, force_std_max=force_std_max, force_std_mean=force_std_mean, energy_std_per_atom=energy_std_per_atom, atom_force_std=atom_force_std, metadata={"committee_size": M, "ddof": ddof})`.
    """
    if len(member_predictions) < 2 or not (0 <= ddof < len(member_predictions)):
        raise ValueError("member_predictions must contain at least 2 committee members or ddof invalid")
    forces_list = [item.forces for item in member_predictions]
    forces = np.stack([item.forces for item in member_predictions], axis=0).astype(np.float64)
    if np.shape(forces_list)[1] < 1:
        raise ValueError("forces in PredictionResult is empty")
    mean_f = np.mean(forces, axis = 0, keepdims = True)
    sq_dev = np.sum((forces - mean_f) ** 2, axis = -1)
    atom_force_std = np.sqrt(np.sum(sq_dev, axis = 0) / (np.shape(sq_dev)[0] - ddof))
    force_std_max = float(np.max(atom_force_std))
    force_std_mean = float(np.mean(atom_force_std))
    energies_per_atom = np.array([float(p.energy) / np.shape(sq_dev)[1] for p in member_predictions], dtype = np.float64)
    energy_std_per_atom = float(np.std(energies_per_atom, ddof=ddof))
    return UQScore(frame_id=frame_id, force_std_max=force_std_max, force_std_mean=force_std_mean, energy_std_per_atom=energy_std_per_atom, atom_force_std=atom_force_std, metadata={"committee_size": np.shape(sq_dev)[0], "ddof": ddof})



class QbCUncertainty:
    """UncertaintyEstimator backed by an ensemble (committee) of PotentialBackends."""

    def __init__(
        self,
        members: Sequence[PotentialBackend],
        *,
        ddof: int = 0,
        estimator_name: str = "qbc_committee",
    ) -> None:
        if len(members) < 2:
            raise ValueError(
                f"QbCUncertainty requires at least 2 committee members, got {len(members)}."
            )
        if ddof < 0 or ddof >= len(members):
            raise ValueError(
                f"Require 0 <= ddof < len(members) ({len(members)}), got ddof={ddof}."
            )
        self._members = tuple(members)
        self._ddof = int(ddof)
        self._name = estimator_name

    @classmethod
    def from_members(
        cls,
        members: Sequence[PotentialBackend],
        uq_cfg: UQConfig,
    ) -> QbCUncertainty:
        """Instantiate QbCUncertainty from committee members and validated UQConfig."""
        if uq_cfg.kind != "qbc_committee":
            raise ValueError(
                f"QbCUncertainty requires uq_cfg.kind == 'qbc_committee', got {uq_cfg.kind!r}."
            )
        if len(members) != uq_cfg.committee_size:
            raise ValueError(
                f"Expected {uq_cfg.committee_size} committee members from config, got {len(members)}."
            )
        return cls(members=members)

    @property
    def name(self) -> str:
        return self._name

    @property
    def committee_size(self) -> int:
        return len(self._members)

    def score(self, frames: Sequence[Atoms]) -> list[UQScore]:
        """Score a sequence of candidate frames using the committee of models."""
        if len(frames) == 0:
            return []

        member_preds = [member.predict_batch(frames) for member in self._members]
        scores: list[UQScore] = []
        for idx, frame in enumerate(frames):
            frame_id = str(frame.info.get("frame_id", f"frame_{idx:05d}"))
            preds_for_frame = [preds[idx] for preds in member_preds]
            scores.append(
                compute_qbc_frame_uncertainty(
                    preds_for_frame,
                    frame_id=frame_id,
                    ddof=self._ddof,
                )
            )
        return scores
