"""Stress-testing Langevin MD + strain explorer implementing StructureSampler."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from ase import Atoms, units  # noqa: F401 - used in run_md_trajectory TODO
from ase.calculators.calculator import Calculator
from ase.md.langevin import Langevin  # noqa: F401 - used in run_md_trajectory TODO
from ase.md.velocitydistribution import (  # noqa: F401 - used in run_md_trajectory TODO
    MaxwellBoltzmannDistribution,
    Stationary,
    ZeroRotation,
)

from umlip_al_bench.contracts import (
    DataContractConfig,
    PotentialBackend,
    SamplerConfig,
    compute_min_interatomic_distance,  # noqa: F401 - used in run_md_trajectory TODO
    sanitize_atoms_for_storage,
    validate_frame,
)


def _format_strain_tag(strain: float) -> str:
    """Format a fractional strain into a compact, whitespace-free identifier token."""
    per_mille = int(round(float(strain) * 1000.0))
    if per_mille == 0:
        return "000"
    if per_mille < 0:
        return f"m{abs(per_mille):03d}"
    return f"p{per_mille:03d}"


def apply_strain(atoms: Atoms, strain: float) -> Atoms:
    """Apply an affine isotropic strain along periodic axes only.

    Requirements:
    1. Validate `strain > -0.5` (raise `ValueError` otherwise to prevent cell inversion).
    2. Copy `atoms` (`out = atoms.copy()`) so the caller's seed is never mutated.
    3. If `not np.any(out.pbc)` (0D cluster/molecule), return `out` unchanged.
    4. Copy the 3x3 cell matrix: `new_cell = np.array(out.cell.array, dtype=np.float64, copy=True)`.
    5. Scale ONLY periodic lattice vectors: for `k in range(3)`, if `bool(out.pbc[k])`,
       multiply `new_cell[k] *= (1.0 + float(strain))`. For 2D slabs (`pbc=(True, True, False)`),
       this preserves the vacuum length and atomic z-coordinates!
    6. Call `out.set_cell(new_cell, scale_atoms=True)` so fractional atomic positions deform
       affinely with the periodic vectors even in hexagonal or triclinic cells.
    7. Return `out`.
    """
    if strain<=-0.5:
        raise ValueError("strain value is illegal")
    out = atoms.copy()
    if not np.any(out.pbc):
        return out
    else:
        new_cell = np.array(out.cell.array, dtype=np.float64, copy=True)
        for k in range(3):
            if bool(out.pbc[k]):
                new_cell[k] *= 1.0 + float(strain)
        out.set_cell(new_cell, scale_atoms=True)
        return out



def run_md_trajectory(
    atoms: Atoms,
    calculator: Calculator,
    *,
    temperature_k: float,
    steps: int,
    stride: int,
    timestep_fs: float,
    friction_per_fs: float = 0.01,
    min_distance_ang: float | None = 0.8,
    rng: np.random.Generator | None = None,
) -> list[tuple[int, Atoms]]:
    """Run an NVT Langevin trajectory and collect sanitized, unlabeled snapshots.

    Requirements:
    1. Build a clean geometry-only working copy:
       `work = Atoms(numbers=atoms.numbers.copy(), positions=atoms.positions.copy(), cell=atoms.cell.array.copy(), pbc=atoms.pbc.copy())`
       (never mutate `atoms`; also immunizes `mace-torch 0.3.17` against `atoms.info` array bugs).
    2. Pre-check initial geometry: if `min_distance_ang is not None` and
       `compute_min_interatomic_distance(work) < min_distance_ang`, return `[]` immediately.
    3. Attach `work.calc = calculator`.
    4. Initialize velocities using `rng = rng if rng is not None else np.random.default_rng()`:
       - `MaxwellBoltzmannDistribution(work, temperature_K=temperature_k, rng=rng)`
       - `Stationary(work, preserve_temperature=True)`
       - If `not np.any(work.pbc)` (0D cluster): `ZeroRotation(work, preserve_temperature=True)`.
    5. Create the thermostat:
       `dyn = Langevin(work, timestep=timestep_fs * units.fs, temperature_K=temperature_k, friction=friction_per_fs / units.fs, rng=rng, fixcm=True)`.
    6. Advance in chunks of `stride` steps (`n_chunks = steps // stride`, `for chunk_idx in range(1, n_chunks + 1):`):
       - Call `dyn.run(stride)` and compute `step = chunk_idx * stride`.
       - If `not np.all(np.isfinite(work.positions))`: `break` immediately.
       - If `min_distance_ang is not None` and `compute_min_interatomic_distance(work) < min_distance_ang`:
         `break` immediately (do NOT append the collapsed/exploded frame!).
       - Take a clean unlabeled snapshot via `snap = sanitize_atoms_for_storage(work)`
         (strips `calc`, `energy`, `forces`) and append `(step, snap)`.
    7. Return `snapshots`.
    """
    snapshots: list[tuple[int, Atoms]] = []
    work = Atoms(numbers=atoms.numbers.copy(), positions=atoms.positions.copy(), cell=atoms.cell.array.copy(),
                 pbc=atoms.pbc.copy())
    if min_distance_ang is not None and compute_min_interatomic_distance(work) < min_distance_ang:
        return []
    work.calc = calculator
    rng = rng if rng is not None else np.random.default_rng()
    MaxwellBoltzmannDistribution(work, temperature_K=temperature_k, rng=rng)
    Stationary(work, preserve_temperature=True)
    if not np.any(work.pbc):
        ZeroRotation(work, preserve_temperature=True)
    dyn = Langevin(work, timestep=timestep_fs * units.fs, temperature_K=temperature_k,
                   friction=friction_per_fs / units.fs, rng=rng, fixcm=True)
    for chunk_idx in range(1, steps // stride + 1):
        dyn.run(stride)
        step = chunk_idx * stride
        if not np.all(np.isfinite(work.positions)):
            break
        if min_distance_ang is not None and compute_min_interatomic_distance(work) < min_distance_ang:
            break
        snap=sanitize_atoms_for_storage(work)
        snapshots.append((step, snap))
    return snapshots





class MDStressSampler:
    """StructureSampler running multi-temperature, multi-strain Langevin MD."""

    def __init__(
        self,
        *,
        temperatures_k: Sequence[float] = (300.0, 600.0, 900.0),
        strains: Sequence[float] = (-0.04, 0.0, 0.04),
        steps_per_trajectory: int = 200,
        stride: int = 10,
        timestep_fs: float = 1.0,
        friction_per_fs: float = 0.01,
        seed: int = 42,
        min_distance_ang: float | None = 0.8,
        hash_decimals: int = 4,
        sampler_name: str = "md_stress",
    ) -> None:
        if not temperatures_k:
            raise ValueError("temperatures_k must be non-empty.")
        if any(float(t) <= 0.0 for t in temperatures_k):
            raise ValueError(f"All temperatures_k must be > 0, got {list(temperatures_k)}.")
        if not strains:
            raise ValueError("strains must be non-empty.")
        if any(float(s) <= -0.5 for s in strains):
            raise ValueError(f"All strains must be > -0.5, got {list(strains)}.")
        if stride < 1 or steps_per_trajectory < stride:
            raise ValueError(
                f"Require steps_per_trajectory >= stride >= 1, got "
                f"steps={steps_per_trajectory}, stride={stride}."
            )
        if timestep_fs <= 0.0 or friction_per_fs <= 0.0:
            raise ValueError("timestep_fs and friction_per_fs must be positive.")

        self._temperatures_k = tuple(float(t) for t in temperatures_k)
        self._strains = tuple(float(s) for s in strains)
        self._steps_per_trajectory = int(steps_per_trajectory)
        self._stride = int(stride)
        self._timestep_fs = float(timestep_fs)
        self._friction_per_fs = float(friction_per_fs)
        self._seed = int(seed)
        self._min_distance_ang = min_distance_ang
        self._hash_decimals = int(hash_decimals)
        self._name = sampler_name

    @classmethod
    def from_config(
        cls,
        sampler_cfg: SamplerConfig,
        data_cfg: DataContractConfig | None = None,
    ) -> MDStressSampler:
        """Instantiate MDStressSampler from validated SamplerConfig and DataContractConfig."""
        if sampler_cfg.kind != "md_stress":
            raise ValueError(
                f"MDStressSampler requires sampler_cfg.kind == 'md_stress', "
                f"got {sampler_cfg.kind!r}."
            )
        min_dist = data_cfg.min_interatomic_distance_ang if data_cfg is not None else 0.8
        hash_dec = data_cfg.geom_hash_decimals if data_cfg is not None else 4
        return cls(
            temperatures_k=sampler_cfg.temperatures_k,
            strains=sampler_cfg.strains,
            steps_per_trajectory=sampler_cfg.steps_per_trajectory,
            stride=sampler_cfg.stride,
            timestep_fs=sampler_cfg.timestep_fs,
            seed=sampler_cfg.seed,
            min_distance_ang=min_dist,
            hash_decimals=hash_dec,
        )

    @property
    def name(self) -> str:
        return self._name

    def sample(
        self,
        seed_structures: Sequence[Atoms],
        backend: PotentialBackend,
        al_round: int,
    ) -> list[Atoms]:
        """Generate unlabeled, provenance-tagged candidate structures via strained NVT MD."""
        if isinstance(al_round, bool) or al_round < 0:
            raise ValueError(f"al_round must be a non-negative integer, got {al_round!r}.")
        if len(seed_structures) == 0:
            return []

        calc = backend.as_ase_calculator()
        candidates: list[Atoms] = []

        for seed_idx, seed in enumerate(seed_structures):
            raw_tag = str(seed.info.get("config_type") or seed.get_chemical_formula())
            seed_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_tag).strip("_") or "seed"

            for t_idx, temp_k in enumerate(self._temperatures_k):
                for s_idx, strain in enumerate(self._strains):
                    traj_rng = np.random.default_rng(
                        np.random.SeedSequence([self._seed, al_round, seed_idx, t_idx, s_idx])
                    )
                    split_group = (
                        f"r{al_round}_s{seed_idx}_{seed_tag}_"
                        f"T{int(round(temp_k))}_eps{_format_strain_tag(strain)}"
                    )
                    config_type = f"{seed_tag}_md_T{int(round(temp_k))}"

                    strained = apply_strain(seed, strain)
                    snaps = run_md_trajectory(
                        strained,
                        calc,
                        temperature_k=temp_k,
                        steps=self._steps_per_trajectory,
                        stride=self._stride,
                        timestep_fs=self._timestep_fs,
                        friction_per_fs=self._friction_per_fs,
                        min_distance_ang=self._min_distance_ang,
                        rng=traj_rng,
                    )

                    for step, snap in snaps:
                        frame_id = f"{split_group}_step{step:05d}"
                        clean = sanitize_atoms_for_storage(
                            snap,
                            frame_id=frame_id,
                            config_type=config_type,
                            split_group=split_group,
                            al_round=al_round,
                            attach_geom_hash=True,
                            hash_decimals=self._hash_decimals,
                        )
                        clean.info["temperature_K"] = float(temp_k)
                        clean.info["strain"] = float(strain)
                        clean.info["md_step"] = int(step)
                        validate_frame(
                            clean,
                            require_labels=False,
                            require_provenance=True,
                            min_distance_ang=self._min_distance_ang,
                        )
                        candidates.append(clean)

        return candidates
