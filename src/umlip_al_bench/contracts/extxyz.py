"""Canonical .extxyz I/O, physical sanity checks, and anti-leakage data contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Mapping, Sequence
from itertools import combinations

import numpy as np
from ase import Atoms
from ase.geometry import get_distances  # noqa: F401 - helpful for Milestone 0 TODOs
from ase.io import read as ase_read
from ase.io import write as ase_write
from ase.stress import full_3x3_to_voigt_6_stress

# Canonical ground-truth keys used across all .extxyz datasets.
REF_ENERGY_KEY = "REF_energy"
REF_FORCES_KEY = "REF_forces"
REF_STRESS_KEY = "REF_stress"

# Student/ASE calculator keys that MUST NEVER leak into stored reference datasets.
FORBIDDEN_STUDENT_INFO_KEYS = frozenset({"energy", "free_energy", "stress", "virial"})
FORBIDDEN_STUDENT_ARRAY_KEYS = frozenset({"forces"})

# Required provenance keys on every stored dataset frame.
REQUIRED_PROVENANCE_KEYS = ("frame_id", "config_type", "split_group", "al_round")


class DataContractError(ValueError):
    """Raised when an Atoms frame or .extxyz file violates the canonical data contract."""


class DataLeakageError(DataContractError):
    """Raised when train/val/test splits share frames, geometries, or split groups."""


def sanitize_atoms_for_storage(
    atoms: Atoms,
    *,
    frame_id: str | None = None,
    config_type: str | None = None,
    split_group: str | None = None,
    al_round: int | None = None,
    oracle_name: str | None = None,
    attach_geom_hash: bool = False,
    hash_decimals: int = 4,
) -> Atoms:
    """Return a clean copy of `atoms` safe for .extxyz persistence.

    - Never mutates the caller's `atoms` object.
    - Detaches any attached ASE Calculator (`calc = None`).
    - Removes forbidden student/calculator prediction keys (`energy`, `forces`, etc.).
    - Normalizes `REF_energy` (float), `REF_forces` (float64 (N, 3)), and
      `REF_stress` (3x3 -> Voigt 6 float64) if present.
    - Populates provided provenance metadata and optionally attaches `geom_hash`.
    """
    clean = atoms.copy()
    clean.calc = None

    for key in FORBIDDEN_STUDENT_INFO_KEYS:
        clean.info.pop(key, None)
    for key in FORBIDDEN_STUDENT_ARRAY_KEYS:
        clean.arrays.pop(key, None)

    if REF_ENERGY_KEY in clean.info:
        clean.info[REF_ENERGY_KEY] = float(clean.info[REF_ENERGY_KEY])

    if REF_FORCES_KEY in clean.arrays:
        clean.arrays[REF_FORCES_KEY] = np.asarray(
            clean.arrays[REF_FORCES_KEY], dtype=np.float64
        )

    if REF_STRESS_KEY in clean.info:
        stress = np.asarray(clean.info[REF_STRESS_KEY], dtype=np.float64)
        if stress.shape == (3, 3):
            stress = np.asarray(full_3x3_to_voigt_6_stress(stress), dtype=np.float64)
        clean.info[REF_STRESS_KEY] = stress

    if frame_id is not None:
        clean.info["frame_id"] = frame_id
    if config_type is not None:
        clean.info["config_type"] = config_type
    if split_group is not None:
        clean.info["split_group"] = split_group
    if al_round is not None:
        if isinstance(al_round, bool) or not isinstance(al_round, (int, np.integer)):
            raise DataContractError(f"al_round must be an int, got {type(al_round).__name__}")
        clean.info["al_round"] = int(al_round)
    if oracle_name is not None:
        clean.info["oracle_name"] = oracle_name

    if attach_geom_hash:
        clean.info["geom_hash"] = compute_geometry_hash(clean, decimals=hash_decimals)

    return clean


def validate_frame(
    atoms: Atoms,
    *,
    require_labels: bool = True,
    require_provenance: bool = True,
    min_distance_ang: float | None = None,
) -> None:
    """Validate a single `Atoms` object against the umlip-al-bench data contract."""
    if len(atoms) == 0:
        raise DataContractError("Frame has 0 atoms.")

    positions = np.asarray(atoms.get_positions())
    if positions.shape != (len(atoms), 3) or not np.all(np.isfinite(positions)):
        raise DataContractError("Atomic positions must be finite with shape (N, 3).")

    if atoms.calc is not None:
        raise DataContractError(
            "Frame still has an attached ASE calculator; detach via sanitize_atoms_for_storage()."
        )

    bad_info = FORBIDDEN_STUDENT_INFO_KEYS.intersection(atoms.info.keys())
    if bad_info:
        raise DataContractError(
            f"Forbidden student info keys present: {sorted(bad_info)}. Use REF_* keys instead."
        )

    bad_arrays = FORBIDDEN_STUDENT_ARRAY_KEYS.intersection(atoms.arrays.keys())
    if bad_arrays:
        raise DataContractError(
            f"Forbidden student array keys present: {sorted(bad_arrays)}. Use REF_forces instead."
        )

    cell_mat = np.asarray(atoms.cell, dtype=np.float64)
    pbc = np.asarray(atoms.pbc, dtype=bool)
    for axis in range(3):
        if pbc[axis] and np.linalg.norm(cell_mat[axis]) <= 1e-8:
            raise DataContractError(
                f"Periodic axis {axis} has a near-zero cell vector."
            )
    if bool(np.all(pbc)) and abs(float(np.linalg.det(cell_mat))) <= 1e-8:
        raise DataContractError("3D periodic frame has a singular simulation cell.")

    if require_provenance:
        for key in REQUIRED_PROVENANCE_KEYS:
            if key not in atoms.info:
                raise DataContractError(f"Missing required provenance key: '{key}'.")
        for str_key in ("frame_id", "config_type", "split_group"):
            val = atoms.info[str_key]
            if not isinstance(val, str) or not val or any(ch.isspace() for ch in val):
                raise DataContractError(
                    f"Provenance key '{str_key}' must be a non-empty string without whitespace, "
                    f"got {val!r}."
                )
        al_round = atoms.info["al_round"]
        if isinstance(al_round, bool) or not isinstance(al_round, (int, np.integer)):
            raise DataContractError(
                f"Provenance key 'al_round' must be an int (not bool), got {al_round!r}."
            )

    if require_labels:
        if REF_ENERGY_KEY not in atoms.info:
            raise DataContractError(f"Missing required label '{REF_ENERGY_KEY}' in info.")
        energy = atoms.info[REF_ENERGY_KEY]
        if (
            isinstance(energy, bool)
            or not isinstance(energy, (int, float, np.integer, np.floating))
            or not np.isfinite(float(energy))
        ):
            raise DataContractError(
                f"'{REF_ENERGY_KEY}' must be a finite scalar, got {energy!r}."
            )

        if REF_FORCES_KEY not in atoms.arrays:
            raise DataContractError(f"Missing required label '{REF_FORCES_KEY}' in arrays.")
        forces = np.asarray(atoms.arrays[REF_FORCES_KEY])
        if forces.shape != (len(atoms), 3) or not np.all(np.isfinite(forces)):
            raise DataContractError(
                f"'{REF_FORCES_KEY}' must be finite with shape ({len(atoms)}, 3), "
                f"got {forces.shape}."
            )

        if REF_STRESS_KEY in atoms.info:
            stress = np.asarray(atoms.info[REF_STRESS_KEY])
            if stress.shape != (6,) or not np.all(np.isfinite(stress)):
                raise DataContractError(
                    f"'{REF_STRESS_KEY}' must be a finite 6-component Voigt vector, "
                    f"got shape {stress.shape}."
                )

    if min_distance_ang is not None:
        d_min = compute_min_interatomic_distance(atoms)
        if d_min < min_distance_ang:
            raise DataContractError(
                f"Minimum interatomic distance {d_min:.4f} Ang is below threshold "
                f"{min_distance_ang:.4f} Ang."
            )


def write_extxyz(
    path: Path | str,
    frames: Sequence[Atoms],
    *,
    validate: bool = True,
    require_labels: bool = True,
    require_provenance: bool = True,
    min_distance_ang: float | None = None,
) -> Path:
    """Validate (optional) and write a sequence of `Atoms` frames to an `.extxyz` file."""
    if len(frames) == 0:
        raise DataContractError("Cannot write an empty sequence of frames to .extxyz.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prepared: list[Atoms] = []
    for idx, frame in enumerate(frames):
        if validate:
            try:
                validate_frame(
                    frame,
                    require_labels=require_labels,
                    require_provenance=require_provenance,
                    min_distance_ang=min_distance_ang,
                )
            except DataContractError as exc:
                raise DataContractError(f"Frame {idx} failed contract validation: {exc}") from exc
        copy = frame.copy()
        copy.calc = None
        prepared.append(copy)

    ase_write(str(out_path), prepared, format="extxyz")
    return out_path


def read_extxyz(
    path: Path | str,
    *,
    validate: bool = True,
    require_labels: bool = True,
    require_provenance: bool = True,
    min_distance_ang: float | None = None,
) -> list[Atoms]:
    """Read an `.extxyz` trajectory and optionally validate every frame."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f".extxyz file not found: {in_path}")

    loaded = ase_read(str(in_path), index=":", format="extxyz")
    frames = [loaded] if isinstance(loaded, Atoms) else list(loaded)
    if len(frames) == 0:
        raise DataContractError(f".extxyz file contains 0 frames: {in_path}")

    if validate:
        for idx, frame in enumerate(frames):
            try:
                validate_frame(
                    frame,
                    require_labels=require_labels,
                    require_provenance=require_provenance,
                    min_distance_ang=min_distance_ang,
                )
            except DataContractError as exc:
                raise DataContractError(
                    f"Frame {idx} in {in_path.name} failed contract validation: {exc}"
                ) from exc

    return frames

def compute_min_interatomic_distance(atoms: Atoms) -> float:
    """Return the minimum pairwise interatomic distance (in Angstrom) under PBC."""
    if len(atoms) >= 2:
        dist_matrix = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dist_matrix, np.inf)
        return float(np.min(dist_matrix))
    else:
        return float("inf")




def compute_geometry_hash(atoms: Atoms, decimals: int = 4) -> str:
    """Compute a deterministic SHA-256 hex digest of an atomic structure."""
    coords = np.array(atoms.get_positions(), dtype=np.float64, copy=True)
    if np.any(atoms.pbc):
        frac= atoms.get_scaled_positions(wrap=False)
        for k in range(3):

            if atoms.pbc[k]:
                col = np.mod(frac[:, k], 1.0)
                col = np.round(col, decimals=decimals)
                col = np.mod(col, 1.0)
                col[col == 0.0] = 0.0
                coords[:, k] = col
            else:
                col = np.round(coords[:,k], decimals=decimals)
                col[col == 0.0] = 0.0
                coords[:, k] = col
    else:
        coords =np.round(coords, decimals=decimals)
        coords[coords == 0.0] = 0.0

    cell = np.array(atoms.cell.array, dtype=np.float64, copy=True)
    cell=np.round(cell, decimals=decimals)
    cell[cell == 0.0] = 0.0



    def hash_matrices(*matrices):
        hasher = hashlib.sha256()

        for mat in matrices:
            mat_contiguous = np.ascontiguousarray(mat)

            hasher.update(str(mat_contiguous.shape).encode('utf-8'))
            hasher.update(str(mat_contiguous.dtype).encode('utf-8'))

            hasher.update(mat_contiguous.tobytes())

        return hasher.hexdigest()

    return hash_matrices(np.asarray(atoms.pbc, dtype=bool),cell,coords,np.asarray(atoms.get_atomic_numbers(), dtype=np.int64))



def check_split_leakage(
    splits: Mapping[str, Sequence[Atoms]],
    *,
    decimals: int = 4,
) -> list[str]:
    """Detect data leakage across dataset splits (e.g., train / val / test)."""
    error_list: list[str] = []
    frame_ids: dict[str, set[str]] = {}
    geom_hashes: dict[str, set[str]] = {}
    split_groups: dict[str, set[str]] = {}

    for name, frames in splits.items():
        frame_ids[name] = {
            fid for frame in frames
            if (fid := frame.info.get("frame_id")) is not None
        }
        split_groups[name] = {
            grp for frame in frames
            if (grp := frame.info.get("split_group")) is not None
        }
        geom_hashes[name] = {
            frame.info.get("geom_hash") or compute_geometry_hash(frame, decimals=decimals)
            for frame in frames
        }
    for split_a, split_b in combinations(splits.keys(), 2):
        result_frame_ids = sorted(frame_ids[split_a] & frame_ids[split_b])
        result_split_groups = sorted(split_groups[split_a] & split_groups[split_b])
        result_geom_hashes = sorted(geom_hashes[split_a] & geom_hashes[split_b])
        if result_frame_ids:
            error_list.append(f"overlap frame_ids of {split_a} and {split_b}: {result_frame_ids}")
        if result_split_groups:
            error_list.append(f"overlap split_groups of {split_a} and {split_b}: {result_split_groups}")
        if result_geom_hashes:
            error_list.append(f"overlap geom_hashes of {split_a} and {split_b}: {result_geom_hashes}")
    return error_list





