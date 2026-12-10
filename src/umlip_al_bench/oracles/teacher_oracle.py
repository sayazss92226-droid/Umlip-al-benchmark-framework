"""Teacher uMLIP oracle adapter implementing ReferenceOracle for fast local AL loops."""

from __future__ import annotations

from typing import Sequence

from ase import Atoms

from umlip_al_bench.backends.mace_backend import MACEBackend
from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,  # noqa: F401 - used in label TODO
    REF_FORCES_KEY,  # noqa: F401 - used in label TODO
    REF_STRESS_KEY,  # noqa: F401 - used in label TODO
    DataContractConfig,
    DataContractError,  # noqa: F401 - used in label TODO
    OracleConfig,
    PotentialBackend,
    compute_min_interatomic_distance,  # noqa: F401 - used in label TODO
    sanitize_atoms_for_storage,  # noqa: F401 - used in label TODO
    validate_frame,  # noqa: F401 - used in label TODO
)


class TeacherMLIPOracle:
    """ReferenceOracle backed by a higher-accuracy Teacher MLIP for rapid local benchmarking."""

    def __init__(
        self,
        backend: PotentialBackend,
        *,
        oracle_name: str | None = None,
        min_distance_ang: float | None = 0.8,
        hash_decimals: int = 4,
    ) -> None:
        self._backend = backend
        self._name = oracle_name or f"teacher:{backend.name}"
        self._min_distance_ang = min_distance_ang
        self._hash_decimals = hash_decimals

    @classmethod
    def from_config(
        cls,
        oracle_cfg: OracleConfig,
        data_cfg: DataContractConfig | None = None,
    ) -> TeacherMLIPOracle:
        """Build a TeacherMLIPOracle from validated OracleConfig and DataContractConfig."""
        if oracle_cfg.kind != "teacher_mlip":
            raise ValueError(
                f"TeacherMLIPOracle requires oracle_cfg.kind == 'teacher_mlip', "
                f"got {oracle_cfg.kind!r}."
            )
        default_dtype = str(oracle_cfg.extra.get("default_dtype", "float64"))
        dispersion = bool(oracle_cfg.extra.get("dispersion", False))
        backend = MACEBackend(
            model_name_or_path=oracle_cfg.model_name_or_path,
            device=oracle_cfg.device,
            default_dtype=default_dtype,
            dispersion=dispersion,
        )
        min_dist = data_cfg.min_interatomic_distance_ang if data_cfg is not None else 0.8
        hash_dec = data_cfg.geom_hash_decimals if data_cfg is not None else 4
        return cls(
            backend=backend,
            min_distance_ang=min_dist,
            hash_decimals=hash_dec,
        )

    @property
    def name(self) -> str:
        return self._name

    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        """Label candidate frames using the Teacher backend and enforce the .extxyz contract.

        Requirements:
        1. Return `[]` immediately if `len(frames) == 0`.
        2. Pre-flight physical sanity check BEFORE calling `self._backend.predict_batch`:
           if `self._min_distance_ang is not None`, check every frame with
           `compute_min_interatomic_distance(frame)` and raise `DataContractError` if
           any distance is `< self._min_distance_ang` (never waste oracle compute on
           collapsed/unphysical geometries).
        3. Call `preds = self._backend.predict_batch(frames)`.
        4. For each `(frame, pred)` pair:
           - Copy `frame` so caller's objects are NEVER mutated.
           - Set `copy.info[REF_ENERGY_KEY] = pred.energy` and
             `copy.arrays[REF_FORCES_KEY] = pred.forces`.
           - If `pred.stress is not None`: set `copy.info[REF_STRESS_KEY] = pred.stress`;
             otherwise `copy.info.pop(REF_STRESS_KEY, None)` (so stale stress never lingers).
           - Sanitize via `sanitize_atoms_for_storage(copy, oracle_name=self.name, attach_geom_hash=True, hash_decimals=self._hash_decimals)`.
           - Validate via `validate_frame(clean, require_labels=True, require_provenance=False, min_distance_ang=self._min_distance_ang)`.
        5. Return the list of sanitized `Atoms`.
        """

        labeled: list[Atoms] = []
        if len(frames) == 0:
            return []
        if self._min_distance_ang is not None:
            for frame in frames:
                if compute_min_interatomic_distance(frame) < self._min_distance_ang:
                    raise DataContractError("compute_min_interatomic_distance is less than min_distance_ang")
        preds = self._backend.predict_batch(frames)
        for frame, pred in zip(frames, preds, strict=True):
            out = frame.copy()
            out.info[REF_ENERGY_KEY] = pred.energy
            out.arrays[REF_FORCES_KEY] = pred.forces
            if pred.stress is not None:
                out.info[REF_STRESS_KEY] = pred.stress
            else:
                out.info.pop(REF_STRESS_KEY, None)
            clean=sanitize_atoms_for_storage(out, oracle_name=self.name, attach_geom_hash=True,
                                           hash_decimals=self._hash_decimals)
            validate_frame(clean, require_labels=True, require_provenance=False,
                               min_distance_ang=self._min_distance_ang)
            labeled.append(clean)
        return labeled


                



