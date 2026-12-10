"""MACE potential backend implementing the PotentialBackend protocol."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms, stress
from ase.calculators.calculator import Calculator, all_changes  # noqa: F401 - used in predict TODO
from ase.stress import full_3x3_to_voigt_6_stress  # noqa: F401 - used in predict TODO

from umlip_al_bench.contracts import BackendConfig, PredictionResult

PRETRAINED_MACE_MP_MODELS = frozenset(
    {
        "small",
        "medium",
        "large",
        "small-0b",
        "medium-0b",
        "small-0b2",
        "medium-0b2",
        "large-0b2",
        "medium-0b3",
        "medium-mpa-0",
        "medium-omat-0",
    }
)


def _load_mace_calculator(
    model_name_or_path: str | Path,
    *,
    device: str,
    default_dtype: str,
    dispersion: bool,
) -> Calculator:
    """Load a local MACE checkpoint file or a named MACE-MP pretrained model."""
    from mace.calculators import MACECalculator, mace_mp

    model_path = Path(model_name_or_path)
    if model_path.is_file():
        return MACECalculator(
            model_paths=str(model_path),
            device=device,
            default_dtype=default_dtype,
        )

    spec = str(model_name_or_path)
    if spec not in PRETRAINED_MACE_MP_MODELS and not model_path.exists():
        raise FileNotFoundError(
            f"MACE model path '{spec}' does not exist and is not a recognized "
            f"MACE-MP alias ({sorted(PRETRAINED_MACE_MP_MODELS)})."
        )

    return mace_mp(
        model=spec,
        device=device,
        default_dtype=default_dtype,
        dispersion=dispersion,
    )


class MACEBackend:
    """PotentialBackend adapter around MACECalculator / mace_mp."""

    def __init__(
        self,
        model_name_or_path: str | Path = "small",
        *,
        device: str = "cuda",
        default_dtype: str = "float32",
        dispersion: bool = False,
        calculator: Calculator | None = None,
        backend_name: str | None = None,
    ) -> None:
        self._model_spec = str(model_name_or_path)
        self._device = device
        self._default_dtype = default_dtype
        self._name = backend_name or f"mace:{self._model_spec}"

        if calculator is not None:
            self._calc = calculator
        else:
            self._calc = _load_mace_calculator(
                model_name_or_path,
                device=device,
                default_dtype=default_dtype,
                dispersion=dispersion,
            )

    @classmethod
    def from_config(cls, cfg: BackendConfig) -> MACEBackend:
        """Instantiate a MACEBackend from a validated BackendConfig."""
        if cfg.kind != "mace":
            raise ValueError(f"MACEBackend requires cfg.kind == 'mace', got {cfg.kind!r}.")
        dispersion = bool(cfg.extra.get("dispersion", False))
        return cls(
            model_name_or_path=cfg.model_name_or_path,
            device=cfg.device,
            default_dtype=cfg.default_dtype,
            dispersion=dispersion,
        )

    @property
    def name(self) -> str:
        return self._name

    @staticmethod
    def _strip_to_geometry(atoms: Atoms) -> Atoms:
        """Create a minimal geometry-only copy (numbers, positions, cell, pbc).

        Why:
        1. Prevents mutating the caller's `Atoms` object or attaching `calc` state.
        2. Avoids a `mace-torch 0.3.17` bug in `check_state` where NumPy arrays in
           `atoms.info` (such as `adsorbate_info` or `REF_stress`) trigger a
           `ValueError: The truth value of an array with more than one element is ambiguous`.
        """
        return Atoms(
            numbers=atoms.numbers.copy(),
            positions=atoms.positions.copy(),
            cell=atoms.cell.array.copy(),
            pbc=atoms.pbc.copy(),
        )

    def as_ase_calculator(self) -> Calculator:
        """Return the underlying ASE Calculator for MD / geometry optimization."""
        return self._calc

    def predict(self, atoms: Atoms) -> PredictionResult:
        """Evaluate energy, forces, and physical 3D bulk stress for one structure.

        Requirements:
        1. Strip `atoms` via `clean = self._strip_to_geometry(atoms)` so caller's
           object is never mutated and `atoms.info` arrays cannot crash MACE.
        2. Determine whether 3D bulk stress is physically well-defined:
           `use_stress = bool(np.all(clean.pbc)) and abs(float(np.linalg.det(np.asarray(clean.cell.array, dtype=np.float64)))) > 1e-8`.
           For 2D slabs (`pbc=(T, T, F)`) and 0D clusters, `stress` MUST be `None`.
        3. Call `self._calc.calculate(clean, properties=..., system_changes=all_changes)`
           with `["energy", "forces", "stress"]` when `use_stress` else `["energy", "forces"]`.
        4. Extract `energy = float(self._calc.results["energy"])` and a `float64` copy
           of `forces` `(N, 3)`.
        5. When `use_stress` is True and `"stress"` is present and not `None`, convert
           `(3, 3)` via `full_3x3_to_voigt_6_stress` if needed and return a `float64`
           copy of shape `(6,)`; otherwise set `stress = None`.
        6. Optionally extract `per_atom_energies` if `"energies"` is in
           `self._calc.results` and not `None`, as a `float64` copy; else `None`.
        7. Return `PredictionResult(...)`.
        """

        clean = self._strip_to_geometry(atoms)
        use_stress = bool(np.all(clean.pbc)) and abs(
            float(np.linalg.det(np.asarray(clean.cell.array, dtype=np.float64)))) > 1e-8
        if use_stress:
            self._calc.calculate(clean, properties=["energy", "forces", "stress"], system_changes=all_changes)
        else:
            self._calc.calculate(clean, properties=["energy", "forces"], system_changes=all_changes)
        energy = float(self._calc.results["energy"])
        forces = np.array(self._calc.results["forces"],dtype=np.float64,copy=True)
        if use_stress and self._calc.results.get("stress") is not None:
            r_stress=np.array(self._calc.results["stress"],dtype=np.float64, copy=True)
            if r_stress.shape == (3, 3):
                r_stress = np.asarray(full_3x3_to_voigt_6_stress(r_stress), dtype=np.float64)
        else : r_stress= None
        if self._calc.results.get("energies") is not None:
            per_atom_energies = np.array(self._calc.results["energies"],dtype=np.float64,copy=True)
        else:
            per_atom_energies = None
        return PredictionResult(energy=energy, forces=forces, stress=r_stress, per_atom_energies=per_atom_energies)




    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        """Evaluate a sequence of structures and return matching PredictionResults."""
        return [self.predict(frame) for frame in frames]

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        """Extract rotation/translation-invariant per-atom descriptors `(N, D)`."""
        if not hasattr(self._calc, "get_descriptors"):
            raise NotImplementedError(
                f"Calculator {type(self._calc).__name__} does not expose get_descriptors()."
            )
        clean = self._strip_to_geometry(atoms)
        desc = self._calc.get_descriptors(clean, invariants_only=True)
        arr = np.asarray(desc, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(clean):
            raise ValueError(
                f"Expected descriptor array of shape ({len(clean)}, D), got {arr.shape}."
            )
        return arr.copy()
