"""Deterministic unlabeled seed structure builders for stress-testing exploration."""

from __future__ import annotations

from ase import Atoms
from ase.build import bulk, fcc111


def make_fcc_bulk_seed(
    symbol: str = "Cu",
    a: float = 3.6,
    supercell: tuple[int, int, int] = (2, 2, 2),
) -> Atoms:
    """Create an unlabeled 3D periodic FCC bulk supercell seed."""
    atoms = bulk(symbol, "fcc", a=a).repeat(supercell)
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_bulk"
    return atoms


def make_fcc111_slab_seed(
    symbol: str = "Cu",
    a: float = 3.6,
    size: tuple[int, int, int] = (2, 2, 3),
    vacuum: float = 8.0,
) -> Atoms:
    """Create an unlabeled 2D periodic FCC(111) slab seed with pbc=(T, T, F)."""
    atoms = fcc111(symbol, size=size, a=a, vacuum=vacuum)
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_slab111"
    return atoms


def make_vacancy_seed(
    symbol: str = "Cu",
    a: float = 3.6,
    supercell: tuple[int, int, int] = (2, 2, 2),
    remove_index: int = 0,
) -> Atoms:
    """Create an unlabeled 3D periodic FCC supercell with a single monovacancy."""
    atoms = bulk(symbol, "fcc", a=a).repeat(supercell)
    if len(atoms) < 2:
        raise ValueError("Supercell must contain at least 2 atoms before creating a vacancy.")
    del atoms[remove_index]
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_vacancy"
    return atoms
