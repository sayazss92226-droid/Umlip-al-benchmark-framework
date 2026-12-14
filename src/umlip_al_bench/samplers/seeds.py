"""Deterministic unlabeled seed structure builders for stress-testing exploration."""

from __future__ import annotations

import numpy as np
from ase import Atom, Atoms
from ase.build import bulk, diamond100, fcc111, surface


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


def make_diamond_bulk_seed(
    symbol: str = "Si",
    a: float = 5.43,
    supercell: tuple[int, int, int] = (2, 2, 2),
) -> Atoms:
    """Create an unlabeled 3D periodic diamond-cubic bulk supercell seed."""
    atoms = bulk(symbol, "diamond", a=a).repeat(supercell)
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_diamond_bulk"
    return atoms


def make_diamond100_slab_seed(
    symbol: str = "Si",
    a: float = 5.43,
    size: tuple[int, int, int] = (2, 2, 4),
    vacuum: float = 8.0,
) -> Atoms:
    """Create an unlabeled 2D periodic diamond(100) slab seed with pbc=(T, T, F)."""
    atoms = diamond100(symbol, size=size, a=a, vacuum=vacuum)
    atoms.info.pop("adsorbate_info", None)
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_slab100"
    return atoms


def make_diamond_vacancy_seed(
    symbol: str = "Si",
    a: float = 5.43,
    supercell: tuple[int, int, int] = (2, 2, 2),
    remove_index: int = 0,
) -> Atoms:
    """Create an unlabeled 3D periodic diamond supercell with a single monovacancy."""
    atoms = bulk(symbol, "diamond", a=a).repeat(supercell)
    if len(atoms) < 2:
        raise ValueError("Supercell must contain at least 2 atoms before creating a vacancy.")
    del atoms[remove_index]
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_vacancy"
    return atoms


def make_diamond_interstitial_seed(
    symbol: str = "Si",
    a: float = 5.43,
    supercell: tuple[int, int, int] = (2, 2, 2),
) -> Atoms:
    """Create an unlabeled 3D periodic diamond supercell with a tetrahedral interstitial atom."""
    unit = bulk(symbol, "diamond", a=a)
    atoms = unit.repeat(supercell)
    t_pos = np.dot(np.array([0.5, 0.5, 0.5], dtype=np.float64), unit.cell.array)
    atoms.append(Atom(symbol, position=t_pos))
    atoms.calc = None
    atoms.info["config_type"] = f"{symbol.lower()}_interstitial"
    return atoms


def make_silicon_seed_suite(a: float = 5.43) -> list[Atoms]:
    """Build the 4-structure Si covalent benchmark seed suite (bulk/slab100/vacancy/interstitial)."""
    return [
        make_diamond_bulk_seed("Si", a=a),
        make_diamond100_slab_seed("Si", a=a),
        make_diamond_vacancy_seed("Si", a=a),
        make_diamond_interstitial_seed("Si", a=a),
    ]


def make_zincblende_bulk_seed(
    formula: str = "SiC",
    a: float = 4.36,
    supercell: tuple[int, int, int] = (2, 2, 2),
) -> Atoms:
    """Create an unlabeled 3D periodic zincblende binary bulk supercell seed."""
    atoms = bulk(formula, "zincblende", a=a).repeat(supercell)
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_bulk"
    return atoms


def make_zincblende110_slab_seed(
    formula: str = "SiC",
    a: float = 4.36,
    layers: int = 3,
    vacuum: float = 8.0,
) -> Atoms:
    """Create a stoichiometric non-polar 2D periodic zincblende(110) slab seed."""
    unit = bulk(formula, "zincblende", a=a, cubic=True)
    atoms = surface(unit, (1, 1, 0), layers=layers, vacuum=vacuum)
    atoms.pbc = (True, True, False)
    atoms.info.pop("adsorbate_info", None)
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_slab110"
    return atoms


def make_zincblende_vacancy_seed(
    formula: str = "SiC",
    a: float = 4.36,
    supercell: tuple[int, int, int] = (2, 2, 2),
    remove_symbol: str = "Si",
) -> Atoms:
    """Create a 3D periodic zincblende supercell with one vacancy of `remove_symbol`."""
    atoms = bulk(formula, "zincblende", a=a).repeat(supercell)
    symbols = atoms.get_chemical_symbols()
    try:
        idx = next(i for i, sym in enumerate(symbols) if sym == remove_symbol)
    except StopIteration as exc:
        raise ValueError(
            f"Species {remove_symbol!r} not found in {formula} supercell: {sorted(set(symbols))}."
        ) from exc
    if len(atoms) < 2:
        raise ValueError("Supercell must contain at least 2 atoms before creating a vacancy.")
    del atoms[idx]
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_v_{remove_symbol.lower()}"
    return atoms


def make_sic_seed_suite(a: float = 4.36) -> list[Atoms]:
    """Build the 4-structure 3C-SiC polar-covalent seed suite (bulk/slab110/v_si/v_c)."""
    return [
        make_zincblende_bulk_seed("SiC", a=a),
        make_zincblende110_slab_seed("SiC", a=a),
        make_zincblende_vacancy_seed("SiC", a=a, remove_symbol="Si"),
        make_zincblende_vacancy_seed("SiC", a=a, remove_symbol="C"),
    ]


def make_rocksalt_bulk_seed(
    formula: str = "MgO",
    a: float = 4.212,
    supercell: tuple[int, int, int] = (2, 2, 2),
) -> Atoms:
    """Create an unlabeled 3D periodic rock-salt binary bulk supercell seed."""
    atoms = bulk(formula, "rocksalt", a=a).repeat(supercell)
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_bulk"
    return atoms


def make_rocksalt100_slab_seed(
    formula: str = "MgO",
    a: float = 4.212,
    layers: int = 3,
    vacuum: float = 8.0,
) -> Atoms:
    """Create a stoichiometric non-polar Tasker Type 1 rock-salt(100) slab seed."""
    unit = bulk(formula, "rocksalt", a=a, cubic=True)
    atoms = surface(unit, (1, 0, 0), layers=layers, vacuum=vacuum)
    atoms.pbc = (True, True, False)
    atoms.info.pop("adsorbate_info", None)
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_slab100"
    return atoms


def make_rocksalt_vacancy_seed(
    formula: str = "MgO",
    a: float = 4.212,
    supercell: tuple[int, int, int] = (2, 2, 2),
    remove_symbol: str = "O",
) -> Atoms:
    """Create a 3D periodic rock-salt supercell with one vacancy of `remove_symbol`."""
    atoms = bulk(formula, "rocksalt", a=a).repeat(supercell)
    symbols = atoms.get_chemical_symbols()
    try:
        idx = next(i for i, sym in enumerate(symbols) if sym == remove_symbol)
    except StopIteration as exc:
        raise ValueError(
            f"Species {remove_symbol!r} not found in {formula} supercell: {sorted(set(symbols))}."
        ) from exc
    if len(atoms) < 2:
        raise ValueError("Supercell must contain at least 2 atoms before creating a vacancy.")
    del atoms[idx]
    atoms.calc = None
    atoms.info["config_type"] = f"{formula.lower()}_v_{remove_symbol.lower()}"
    return atoms


def make_mgo_seed_suite(a: float = 4.212) -> list[Atoms]:
    """Build the 4-structure MgO ionic benchmark seed suite (bulk/slab100/v_o/v_mg)."""
    return [
        make_rocksalt_bulk_seed("MgO", a=a),
        make_rocksalt100_slab_seed("MgO", a=a),
        make_rocksalt_vacancy_seed("MgO", a=a, remove_symbol="O"),
        make_rocksalt_vacancy_seed("MgO", a=a, remove_symbol="Mg"),
    ]
