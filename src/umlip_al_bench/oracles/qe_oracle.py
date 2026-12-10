"""Quantum ESPRESSO DFT oracle adapter implementing ReferenceOracle."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.espresso import Espresso, EspressoProfile
from ase.stress import full_3x3_to_voigt_6_stress

from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    DataContractConfig,
    DataContractError,
    OracleConfig,
    compute_min_interatomic_distance,
    sanitize_atoms_for_storage,
    validate_frame,
)


class QEOracle:
    """ReferenceOracle wrapping ASE's Espresso calculator for single-point DFT SCF."""

    def __init__(
        self,
        command: str,
        pseudo_dir: str | Path,
        pseudopotentials: Mapping[str, str],
        *,
        ecutwfc_ry: float = 40.0,
        ecutrho_ry: float = 320.0,
        kpts: tuple[int, int, int] = (4, 4, 4),
        smearing_ry: float = 0.02,
        conv_thr: float = 1.0e-6,
        work_dir: str | Path = "runs/qe_work",
        oracle_name: str = "qe_pbe",
        min_distance_ang: float | None = 0.8,
        hash_decimals: int = 4,
        calculator_factory: Callable[
            [Path, dict[str, Any], tuple[int, int, int]], Calculator
        ]
        | None = None,
    ) -> None:
        if not command or not command.strip():
            raise ValueError("QEOracle requires a non-empty pw.x execution command.")
        if not pseudopotentials:
            raise ValueError("QEOracle requires a non-empty pseudopotentials mapping.")
        if ecutwfc_ry <= 0.0:
            raise ValueError(f"ecutwfc_ry must be positive, got {ecutwfc_ry}.")
        if ecutrho_ry < 4.0 * ecutwfc_ry:
            raise ValueError(
                f"ecutrho_ry ({ecutrho_ry}) must be >= 4 * ecutwfc_ry ({4.0 * ecutwfc_ry})."
            )
        if len(kpts) != 3 or any(int(k) < 1 for k in kpts):
            raise ValueError(f"kpts must be a 3-tuple of positive integers, got {kpts!r}.")

        self._command = command.strip()
        self._pseudo_dir = Path(pseudo_dir)
        self._pseudopotentials = dict(pseudopotentials)
        self._ecutwfc_ry = float(ecutwfc_ry)
        self._ecutrho_ry = float(ecutrho_ry)
        self._kpts = (int(kpts[0]), int(kpts[1]), int(kpts[2]))
        self._smearing_ry = float(smearing_ry)
        self._conv_thr = float(conv_thr)
        self._work_dir = Path(work_dir)
        self._name = oracle_name
        self._min_distance_ang = min_distance_ang
        self._hash_decimals = hash_decimals
        self._calculator_factory = calculator_factory

    @classmethod
    def from_config(
        cls,
        oracle_cfg: OracleConfig,
        data_cfg: DataContractConfig | None = None,
    ) -> QEOracle:
        """Instantiate QEOracle from validated OracleConfig and DataContractConfig."""
        if oracle_cfg.kind != "qe":
            raise ValueError(
                f"QEOracle requires oracle_cfg.kind == 'qe', got {oracle_cfg.kind!r}."
            )
        if not oracle_cfg.qe_command or not oracle_cfg.qe_pseudo_dir:
            raise ValueError(
                "QEOracle.from_config requires both 'qe_command' and 'qe_pseudo_dir'."
            )
        pseudos = oracle_cfg.extra.get("pseudopotentials")
        if not isinstance(pseudos, Mapping) or not pseudos:
            raise ValueError(
                "QEOracle.from_config requires oracle_cfg.extra['pseudopotentials']."
            )

        raw_kpts = oracle_cfg.extra.get("kpts", (4, 4, 4))
        kpts = (int(raw_kpts[0]), int(raw_kpts[1]), int(raw_kpts[2]))
        min_dist = data_cfg.min_interatomic_distance_ang if data_cfg is not None else 0.8
        hash_dec = data_cfg.geom_hash_decimals if data_cfg is not None else 4

        return cls(
            command=oracle_cfg.qe_command,
            pseudo_dir=oracle_cfg.qe_pseudo_dir,
            pseudopotentials=pseudos,
            ecutwfc_ry=float(oracle_cfg.extra.get("ecutwfc_ry", 40.0)),
            ecutrho_ry=float(oracle_cfg.extra.get("ecutrho_ry", 320.0)),
            kpts=kpts,
            smearing_ry=float(oracle_cfg.extra.get("smearing_ry", 0.02)),
            conv_thr=float(oracle_cfg.extra.get("conv_thr", 1.0e-6)),
            work_dir=oracle_cfg.extra.get("work_dir", "runs/qe_work"),
            oracle_name=str(oracle_cfg.extra.get("oracle_name", "qe_pbe")),
            min_distance_ang=min_dist,
            hash_decimals=hash_dec,
        )

    @property
    def name(self) -> str:
        return self._name

    def _validate_species(self, atoms: Atoms) -> None:
        missing = sorted(set(atoms.get_chemical_symbols()) - set(self._pseudopotentials.keys()))
        if missing:
            raise DataContractError(
                f"Missing pseudopotential entries for species: {missing}."
            )

    def _make_calculator(
        self,
        frame_dir: Path,
        input_data: dict[str, Any],
        kpts: tuple[int, int, int],
    ) -> Calculator:
        if self._calculator_factory is not None:
            return self._calculator_factory(frame_dir, input_data, kpts)
        profile = EspressoProfile(
            command=self._command,
            pseudo_dir=str(self._pseudo_dir),
        )
        return Espresso(
            profile=profile,
            directory=str(frame_dir),
            input_data=input_data,
            pseudopotentials=dict(self._pseudopotentials),
            kpts=kpts,
        )

    def build_scf_spec(self, atoms: Atoms) -> tuple[dict[str, Any], tuple[int, int, int]]:
        """Construct Quantum ESPRESSO `input_data` namelists and PBC-aware k-point grid.

        Requirements:
        1. Return `(input_data, resolved_kpts)`.
        2. `input_data` must contain the 3 QE namelist dictionaries:
           - `"control"`:
             `{"calculation": "scf", "tprnfor": True, "tstress": bool(np.all(atoms.pbc))}`
           - `"system"`:
             `{"ecutwfc": self._ecutwfc_ry, "ecutrho": self._ecutrho_ry, "occupations": "smearing", "smearing": "mv", "degauss": self._smearing_ry}`
           - `"electrons"`:
             `{"conv_thr": self._conv_thr, "mixing_beta": 0.7}`
        3. `resolved_kpts`: a 3-tuple of ints `(kx, ky, kz)` where axis `axis` uses
           `self._kpts[axis]` if `bool(atoms.pbc[axis])` is True, otherwise `1`
           (no reciprocal-space k-point dispersion along non-periodic / vacuum axes!).
        """
        input_data: dict[str, Any]= {
            "control":{"calculation": "scf", "tprnfor": True, "tstress": bool(np.all(atoms.pbc))},
            "system":{"ecutwfc": self._ecutwfc_ry, "ecutrho": self._ecutrho_ry, "occupations": "smearing", "smearing": "mv", "degauss": self._smearing_ry},
            "electrons":{"conv_thr": self._conv_thr, "mixing_beta": 0.7}
        }
        kpts: tuple=(self._kpts[0] if bool(atoms.pbc[0]) else 1,
                     self._kpts[1] if bool(atoms.pbc[1]) else 1,
                     self._kpts[2] if bool(atoms.pbc[2]) else 1)
        return input_data,kpts


    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        """Run single-point QE SCF calculations and return sanitized REF_* frames."""
        if len(frames) == 0:
            return []

        for idx, frame in enumerate(frames):
            self._validate_species(frame)
            if self._min_distance_ang is not None:
                d_min = compute_min_interatomic_distance(frame)
                if d_min < self._min_distance_ang:
                    raise DataContractError(
                        f"Frame {idx} failed minimum distance check before QE SCF: "
                        f"{d_min:.4f} < {self._min_distance_ang:.4f} Ang."
                    )

        labeled: list[Atoms] = []
        for idx, frame in enumerate(frames):
            raw_id = str(frame.info.get("frame_id", f"idx_{idx}"))
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id)
            frame_dir = self._work_dir / f"frame_{idx:04d}_{safe_id}"
            frame_dir.mkdir(parents=True, exist_ok=True)

            input_data, resolved_kpts = self.build_scf_spec(frame)
            calc = self._make_calculator(frame_dir, input_data, resolved_kpts)

            geom = Atoms(
                numbers=frame.numbers.copy(),
                positions=frame.positions.copy(),
                cell=frame.cell.array.copy(),
                pbc=frame.pbc.copy(),
            )
            use_stress = bool(np.all(geom.pbc)) and (
                abs(float(np.linalg.det(np.asarray(geom.cell.array, dtype=np.float64)))) > 1e-8
            )
            props = ["energy", "forces", "stress"] if use_stress else ["energy", "forces"]
            calc.calculate(geom, properties=props, system_changes=all_changes)

            out = frame.copy()
            out.info[REF_ENERGY_KEY] = float(calc.results["energy"])
            out.arrays[REF_FORCES_KEY] = np.asarray(
                calc.results["forces"], dtype=np.float64
            ).copy()

            if use_stress and "stress" in calc.results and calc.results["stress"] is not None:
                stress = np.asarray(calc.results["stress"], dtype=np.float64)
                if stress.shape == (3, 3):
                    stress = np.asarray(full_3x3_to_voigt_6_stress(stress), dtype=np.float64)
                out.info[REF_STRESS_KEY] = stress.copy()
            else:
                out.info.pop(REF_STRESS_KEY, None)

            clean = sanitize_atoms_for_storage(
                out,
                oracle_name=self.name,
                attach_geom_hash=True,
                hash_decimals=self._hash_decimals,
            )
            validate_frame(
                clean,
                require_labels=True,
                require_provenance=False,
                min_distance_ang=self._min_distance_ang,
            )
            labeled.append(clean)

        return labeled
