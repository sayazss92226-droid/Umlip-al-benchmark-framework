"""Unit tests for the canonical .extxyz contract, sanity checks, and anti-leakage rules."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.emt import EMT

from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    DataContractError,
    check_split_leakage,
    compute_geometry_hash,
    compute_min_interatomic_distance,
    read_extxyz,
    sanitize_atoms_for_storage,
    validate_frame,
    write_extxyz,
)


def _make_labeled_cu_supercell(
    *,
    frame_id: str = "cu_001",
    config_type: str = "bulk_md",
    split_group: str = "traj_01",
    al_round: int = 0,
    strain: float = 0.0,
) -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6 * (1.0 + strain)).repeat((2, 2, 2))
    atoms.info[REF_ENERGY_KEY] = -28.5
    atoms.arrays[REF_FORCES_KEY] = np.linspace(-0.2, 0.2, len(atoms) * 3).reshape(len(atoms), 3)
    atoms.info[REF_STRESS_KEY] = np.array([0.01, 0.02, 0.03, 0.0, 0.0, 0.0], dtype=np.float64)
    atoms.info["frame_id"] = frame_id
    atoms.info["config_type"] = config_type
    atoms.info["split_group"] = split_group
    atoms.info["al_round"] = al_round
    return atoms


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_sanitize_strips_calculator_and_student_keys_without_mutating_input() -> None:
    raw = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    raw.calc = EMT()
    _ = raw.get_potential_energy()
    raw.info["energy"] = -1.23
    raw.info["free_energy"] = -1.23
    raw.info["stress"] = np.zeros(6)
    raw.info["virial"] = np.zeros(9)
    raw.arrays["forces"] = np.ones((len(raw), 3))
    raw.info[REF_ENERGY_KEY] = -30.0
    raw.arrays[REF_FORCES_KEY] = np.zeros((len(raw), 3))

    clean = sanitize_atoms_for_storage(
        raw,
        frame_id="cu_clean_1",
        config_type="bulk",
        split_group="seed_bulk",
        al_round=0,
        oracle_name="teacher_mace",
    )

    # Original input must remain untouched
    assert raw.calc is not None
    assert "energy" in raw.info
    assert "forces" in raw.arrays

    # Sanitized copy must be clean and pass validation
    assert clean.calc is None
    for forbidden in ("energy", "free_energy", "stress", "virial"):
        assert forbidden not in clean.info
    assert "forces" not in clean.arrays
    assert clean.info["oracle_name"] == "teacher_mace"
    validate_frame(clean, require_labels=True, require_provenance=True)


def test_sanitize_converts_3x3_stress_to_voigt6() -> None:
    raw = bulk("Cu", "fcc", a=3.6)
    raw.info[REF_ENERGY_KEY] = -3.7
    raw.arrays[REF_FORCES_KEY] = np.zeros((1, 3))
    raw.info[REF_STRESS_KEY] = np.array(
        [
            [1.0, 0.6, 0.5],
            [0.6, 2.0, 0.4],
            [0.5, 0.4, 3.0],
        ],
        dtype=np.float64,
    )

    clean = sanitize_atoms_for_storage(
        raw,
        frame_id="cu_stress",
        config_type="bulk",
        split_group="g0",
        al_round=0,
    )
    assert clean.info[REF_STRESS_KEY].shape == (6,)
    np.testing.assert_allclose(clean.info[REF_STRESS_KEY], [1.0, 2.0, 3.0, 0.4, 0.5, 0.6])


def test_extxyz_roundtrip_preserves_ref_labels_and_provenance(tmp_path: Path) -> None:
    f1 = _make_labeled_cu_supercell(frame_id="cu_001", al_round=0)
    f2 = _make_labeled_cu_supercell(frame_id="cu_002", al_round=1, strain=0.02)

    out_file = write_extxyz(tmp_path / "dataset" / "pool.extxyz", [f1, f2])
    loaded = read_extxyz(out_file)

    assert len(loaded) == 2
    for orig, got in zip([f1, f2], loaded, strict=True):
        assert got.calc is None
        assert got.info["frame_id"] == orig.info["frame_id"]
        assert got.info["config_type"] == orig.info["config_type"]
        assert got.info["split_group"] == orig.info["split_group"]
        assert got.info["al_round"] == orig.info["al_round"]
        assert got.info[REF_ENERGY_KEY] == pytest.approx(orig.info[REF_ENERGY_KEY])
        np.testing.assert_allclose(
            got.arrays[REF_FORCES_KEY], orig.arrays[REF_FORCES_KEY], rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            got.info[REF_STRESS_KEY], orig.info[REF_STRESS_KEY], rtol=1e-6, atol=1e-7
        )


def test_validate_frame_rejects_missing_or_nan_labels() -> None:
    f_no_e = _make_labeled_cu_supercell()
    del f_no_e.info[REF_ENERGY_KEY]
    with pytest.raises(DataContractError, match="REF_energy"):
        validate_frame(f_no_e)

    f_nan_f = _make_labeled_cu_supercell()
    f_nan_f.arrays[REF_FORCES_KEY][0, 1] = np.nan
    with pytest.raises(DataContractError, match="REF_forces"):
        validate_frame(f_nan_f)

    f_bad_stress = _make_labeled_cu_supercell()
    f_bad_stress.info[REF_STRESS_KEY] = np.zeros((3, 3))
    with pytest.raises(DataContractError, match="REF_stress"):
        validate_frame(f_bad_stress)


def test_validate_frame_rejects_attached_calculator_or_student_keys() -> None:
    f_calc = _make_labeled_cu_supercell()
    f_calc.calc = EMT()
    with pytest.raises(DataContractError, match="calculator"):
        validate_frame(f_calc)

    f_student_e = _make_labeled_cu_supercell()
    f_student_e.info["energy"] = -1.0
    with pytest.raises(DataContractError, match="Forbidden student info keys"):
        validate_frame(f_student_e)

    f_student_f = _make_labeled_cu_supercell()
    f_student_f.arrays["forces"] = np.zeros((len(f_student_f), 3))
    with pytest.raises(DataContractError, match="Forbidden student array keys"):
        validate_frame(f_student_f)


def test_validate_frame_rejects_bad_provenance() -> None:
    f_missing = _make_labeled_cu_supercell()
    del f_missing.info["split_group"]
    with pytest.raises(DataContractError, match="split_group"):
        validate_frame(f_missing)

    f_space = _make_labeled_cu_supercell(frame_id="bad id with spaces")
    with pytest.raises(DataContractError, match="frame_id"):
        validate_frame(f_space)

    f_bool_round = _make_labeled_cu_supercell()
    f_bool_round.info["al_round"] = True
    with pytest.raises(DataContractError, match="al_round"):
        validate_frame(f_bool_round)


# ---------------------------------------------------------------------------
# Milestone 0 User # TODO Tests (must fail with NotImplementedError initially)
# ---------------------------------------------------------------------------


@pytest.mark.milestone0_todo
def test_min_distance_orthogonal_pbc_mic() -> None:
    box = Atoms(
        symbols="Cu2",
        positions=[[0.1, 5.0, 5.0], [9.6, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    assert compute_min_interatomic_distance(box) == pytest.approx(0.5, abs=1e-6)


@pytest.mark.milestone0_todo
def test_min_distance_triclinic_and_slab_pbc() -> None:
    # Sheared triclinic 3D cell: atom 1 sits near (a + b) corner, true MIC distance is 0.6 Ang
    cell = np.array(
        [
            [10.0, 0.0, 0.0],
            [4.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ]
    )
    triclinic = Atoms(
        symbols="Cu2",
        positions=[[0.1, 0.0, 5.0], [13.5, 10.0, 5.0]],
        cell=cell,
        pbc=True,
    )
    assert compute_min_interatomic_distance(triclinic) == pytest.approx(0.6, abs=1e-6)

    # 2D slab: pbc=(True, True, False) -> NO wrapping across z!
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    z_coords = slab.positions[:, 2]
    z_span = float(z_coords.max() - z_coords.min())
    # Place two atoms only along z separated by z_span; z must NOT wrap across vacuum
    slab_pair = Atoms(
        symbols="Cu2",
        positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0 + z_span]],
        cell=[10.0, 10.0, z_span + 1.2],
        pbc=(True, True, False),
    )
    assert compute_min_interatomic_distance(slab_pair) == pytest.approx(z_span, abs=1e-6)


@pytest.mark.milestone0_todo
def test_min_distance_single_atom_is_inf() -> None:
    single = bulk("Cu", "fcc", a=3.6)
    assert compute_min_interatomic_distance(single) == float("inf")


@pytest.mark.milestone0_todo
def test_validate_frame_rejects_atomic_overlap() -> None:
    overlapped = Atoms(
        symbols="Cu2",
        positions=[[0.0, 0.0, 0.0], [0.45, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    overlapped.info[REF_ENERGY_KEY] = -2.0
    overlapped.arrays[REF_FORCES_KEY] = np.zeros((2, 3))
    overlapped.info["frame_id"] = "overlap_1"
    overlapped.info["config_type"] = "md"
    overlapped.info["split_group"] = "traj_bad"
    overlapped.info["al_round"] = 1

    with pytest.raises(DataContractError, match="Minimum interatomic distance"):
        validate_frame(overlapped, min_distance_ang=0.8)


@pytest.mark.milestone0_todo
def test_geometry_hash_pbc_wrap_and_boundary_invariance() -> None:
    a = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    # Shift one atom by a full lattice vector -> physically identical crystal
    b = a.copy()
    b.positions[0] += b.cell[0] - 2.0 * b.cell[1]

    hash_a = compute_geometry_hash(a, decimals=4)
    hash_b = compute_geometry_hash(b, decimals=4)
    assert isinstance(hash_a, str) and len(hash_a) == 64
    assert hash_a == hash_b

    # Boundary wrap check: fractional 0.99999 vs -0.00001 both snap to 0.0 at decimals=4
    c1 = Atoms("Cu", scaled_positions=[[0.99999, 0.5, -0.0]], cell=[5.0, 5.0, 5.0], pbc=True)
    c2 = Atoms("Cu", scaled_positions=[[-0.00001, 0.5, 0.0]], cell=[5.0, 5.0, 5.0], pbc=True)
    assert compute_geometry_hash(c1, decimals=4) == compute_geometry_hash(c2, decimals=4)


@pytest.mark.milestone0_todo
def test_geometry_hash_distinguishes_species_and_strain() -> None:
    cu = bulk("Cu", "fcc", a=3.6)
    cu_strained = bulk("Cu", "fcc", a=3.75)
    ag = bulk("Ag", "fcc", a=3.6)

    assert compute_geometry_hash(cu) != compute_geometry_hash(cu_strained)
    assert compute_geometry_hash(cu) != compute_geometry_hash(ag)


@pytest.mark.milestone0_todo
def test_check_split_leakage_detects_all_three_levels() -> None:
    train_frame = _make_labeled_cu_supercell(
        frame_id="train_01", split_group="group_train", strain=0.0
    )

    # 1. frame_id collision (different geometry and split_group)
    test_same_id = _make_labeled_cu_supercell(
        frame_id="train_01", split_group="group_test_a", strain=0.05
    )
    errs_id = check_split_leakage({"train": [train_frame], "test": [test_same_id]})
    assert any("frame_id" in err for err in errs_id)

    # 2. geom_hash collision (different frame_id and split_group, identical wrapped geometry)
    test_same_geom = _make_labeled_cu_supercell(
        frame_id="test_02", split_group="group_test_b", strain=0.0
    )
    test_same_geom.positions[0] += test_same_geom.cell[0]
    errs_geom = check_split_leakage({"train": [train_frame], "val": [test_same_geom]})
    assert any("geom_hash" in err for err in errs_geom)

    # 3. split_group collision (different frame_id and geometry, shared trajectory group)
    test_same_group = _make_labeled_cu_supercell(
        frame_id="test_03", split_group="group_train", strain=0.04
    )
    errs_group = check_split_leakage({"train": [train_frame], "test": [test_same_group]})
    assert any("split_group" in err for err in errs_group)


@pytest.mark.milestone0_todo
def test_check_split_leakage_passes_clean_splits() -> None:
    f_train = _make_labeled_cu_supercell(
        frame_id="tr_1", split_group="grp_tr", strain=0.00
    )
    f_val = _make_labeled_cu_supercell(
        frame_id="va_1", split_group="grp_va", strain=0.03
    )
    f_test = _make_labeled_cu_supercell(
        frame_id="te_1", split_group="grp_te", strain=-0.03
    )

    violations = check_split_leakage({"train": [f_train], "val": [f_val], "test": [f_test]})
    assert violations == []

