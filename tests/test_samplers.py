"""Unit and RTX 5080 integration tests for Milestone 2 structure samplers."""

from __future__ import annotations

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    PotentialBackend,
    SamplerConfig,
    StructureSampler,
    check_split_leakage,
    compute_min_interatomic_distance,
    validate_frame,
)
from umlip_al_bench.samplers import (
    MDStressSampler,
    apply_strain,
    make_diamond100_slab_seed,
    make_diamond_bulk_seed,
    make_diamond_interstitial_seed,
    make_diamond_vacancy_seed,
    make_fcc111_slab_seed,
    make_fcc_bulk_seed,
    make_mgo_seed_suite,
    make_rocksalt100_slab_seed,
    make_rocksalt_bulk_seed,
    make_rocksalt_vacancy_seed,
    make_sic_seed_suite,
    make_silicon_seed_suite,
    make_vacancy_seed,
    make_zincblende110_slab_seed,
    make_zincblende_bulk_seed,
    make_zincblende_vacancy_seed,
    run_md_trajectory,
)
from umlip_al_bench.samplers.md_stress import _format_strain_tag


class _CollapsingPairCalculator(Calculator):
    """Test calculator applying strong attractive forces to trigger MD collapse."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, attraction_ev_ang: float = 1500.0) -> None:
        super().__init__()
        self.call_count = 0
        self.attraction = float(attraction_ev_ang)

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] = ["energy"],
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        self.call_count += 1
        vec = atoms.positions[1] - atoms.positions[0]
        dist = float(np.linalg.norm(vec))
        unit = vec / max(dist, 1e-8)
        forces = np.zeros((len(atoms), 3), dtype=np.float64)
        forces[0] = self.attraction * unit
        forces[1] = -self.attraction * unit
        self.results = {"energy": -self.attraction * dist, "forces": forces}


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_md_stress_sampler_protocol_conformance_and_from_config() -> None:
    sampler = MDStressSampler()
    assert isinstance(sampler, StructureSampler)
    assert sampler.name == "md_stress"

    cfg = SamplerConfig(
        kind="md_stress",
        temperatures_k=[300.0, 600.0],
        strains=[-0.03, 0.03],
        steps_per_trajectory=40,
        stride=10,
        timestep_fs=1.0,
        seed=7,
    )
    from_cfg = MDStressSampler.from_config(cfg)
    assert isinstance(from_cfg, StructureSampler)

    with pytest.raises(ValueError, match="md_stress"):
        MDStressSampler.from_config(SamplerConfig(kind="random_walk"))


def test_seed_builders_produce_valid_unlabeled_geometries() -> None:
    bulk_seed = make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2))
    slab_seed = make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0)
    vac_seed = make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2))

    assert len(bulk_seed) == 8
    assert len(slab_seed) == 12
    assert len(vac_seed) == 7
    assert tuple(bool(x) for x in slab_seed.pbc) == (True, True, False)

    for seed in (bulk_seed, slab_seed, vac_seed):
        validate_frame(seed, require_labels=False, require_provenance=False, min_distance_ang=0.8)


def test_silicon_diamond_seed_builders_produce_valid_unlabeled_geometries() -> None:
    suite = make_silicon_seed_suite(a=5.43)
    assert len(suite) == 4
    expected_lengths = [16, 16, 15, 17]
    expected_types = [
        "si_diamond_bulk",
        "si_slab100",
        "si_vacancy",
        "si_interstitial",
    ]
    expected_pbcs = [
        (True, True, True),
        (True, True, False),
        (True, True, True),
        (True, True, True),
    ]
    for seed, n_atoms, cfg_type, pbc in zip(
        suite, expected_lengths, expected_types, expected_pbcs, strict=True
    ):
        assert len(seed) == n_atoms
        assert seed.info["config_type"] == cfg_type
        assert tuple(bool(x) for x in seed.pbc) == pbc
        assert seed.calc is None
        assert "adsorbate_info" not in seed.info
        assert compute_min_interatomic_distance(seed) == pytest.approx(2.35126, abs=1e-3)
        validate_frame(seed, require_labels=False, require_provenance=False, min_distance_ang=0.8)

    slab = suite[1]
    strained_slab = apply_strain(slab, 0.06)
    assert strained_slab.cell.lengths()[2] == pytest.approx(slab.cell.lengths()[2], abs=1e-8)

    # Direct constructor parity check
    assert len(make_diamond_bulk_seed()) == 16
    assert len(make_diamond100_slab_seed()) == 16
    assert len(make_diamond_vacancy_seed()) == 15
    assert len(make_diamond_interstitial_seed()) == 17


def test_sic_zincblende_seed_builders_produce_valid_binary_geometries() -> None:
    suite = make_sic_seed_suite(a=4.36)
    assert len(suite) == 4
    expected_counts = [16, 24, 15, 15]
    expected_si_c = [(8, 8), (12, 12), (7, 8), (8, 7)]
    expected_types = ["sic_bulk", "sic_slab110", "sic_v_si", "sic_v_c"]
    expected_pbcs = [
        (True, True, True),
        (True, True, False),
        (True, True, True),
        (True, True, True),
    ]
    for seed, n_atoms, (n_si, n_c), cfg_type, pbc in zip(
        suite, expected_counts, expected_si_c, expected_types, expected_pbcs, strict=True
    ):
        syms = seed.get_chemical_symbols()
        assert len(seed) == n_atoms
        assert (syms.count("Si"), syms.count("C")) == (n_si, n_c)
        assert seed.info["config_type"] == cfg_type
        assert tuple(bool(x) for x in seed.pbc) == pbc
        assert seed.calc is None
        assert "adsorbate_info" not in seed.info
        assert compute_min_interatomic_distance(seed) == pytest.approx(1.8879, abs=1e-3)
        validate_frame(seed, require_labels=False, require_provenance=False, min_distance_ang=0.8)

    slab = suite[1]
    strained_slab = apply_strain(slab, 0.06)
    assert strained_slab.cell.lengths()[2] == pytest.approx(slab.cell.lengths()[2], abs=1e-8)

    assert len(make_zincblende_bulk_seed()) == 16
    assert len(make_zincblende110_slab_seed()) == 24
    assert len(make_zincblende_vacancy_seed(remove_symbol="C")) == 15
    with pytest.raises(ValueError, match="not found"):
        make_zincblende_vacancy_seed(remove_symbol="Cu")


def test_mgo_rocksalt_seed_builders_produce_valid_ionic_geometries() -> None:
    suite = make_mgo_seed_suite(a=4.212)
    assert len(suite) == 4
    expected_counts = [16, 24, 15, 15]
    expected_mg_o = [(8, 8), (12, 12), (8, 7), (7, 8)]
    expected_types = ["mgo_bulk", "mgo_slab100", "mgo_v_o", "mgo_v_mg"]
    expected_pbcs = [
        (True, True, True),
        (True, True, False),
        (True, True, True),
        (True, True, True),
    ]
    for seed, n_atoms, (n_mg, n_o), cfg_type, pbc in zip(
        suite, expected_counts, expected_mg_o, expected_types, expected_pbcs, strict=True
    ):
        syms = seed.get_chemical_symbols()
        assert len(seed) == n_atoms
        assert (syms.count("Mg"), syms.count("O")) == (n_mg, n_o)
        assert seed.info["config_type"] == cfg_type
        assert tuple(bool(x) for x in seed.pbc) == pbc
        assert seed.calc is None
        assert "adsorbate_info" not in seed.info
        assert compute_min_interatomic_distance(seed) == pytest.approx(2.106, abs=1e-3)
        validate_frame(seed, require_labels=False, require_provenance=False, min_distance_ang=0.8)

    slab = suite[1]
    strained_slab = apply_strain(slab, 0.06)
    assert strained_slab.cell.lengths()[2] == pytest.approx(slab.cell.lengths()[2], abs=1e-8)

    assert len(make_rocksalt_bulk_seed()) == 16
    assert len(make_rocksalt100_slab_seed()) == 24
    assert len(make_rocksalt_vacancy_seed(remove_symbol="Mg")) == 15
    with pytest.raises(ValueError, match="not found"):
        make_rocksalt_vacancy_seed(remove_symbol="Cu")


def test_strain_tag_formatting_is_whitespace_free() -> None:
    assert _format_strain_tag(-0.04) == "m040"
    assert _format_strain_tag(0.0) == "000"
    assert _format_strain_tag(0.04) == "p040"
    assert not any(ch.isspace() for ch in _format_strain_tag(-0.025))


# ---------------------------------------------------------------------------
# Strain, MD Trajectory, and Sampler Integration Tests
# ---------------------------------------------------------------------------


def test_apply_strain_bulk_slab_and_cluster_invariants() -> None:
    cu_bulk = make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2))
    orig_cell = cu_bulk.cell.array.copy()
    strained_bulk = apply_strain(cu_bulk, 0.05)

    # Caller input must not be mutated
    np.testing.assert_allclose(cu_bulk.cell.array, orig_cell)
    np.testing.assert_allclose(strained_bulk.cell.array, orig_cell * 1.05)
    np.testing.assert_allclose(
        strained_bulk.get_scaled_positions(wrap=False),
        cu_bulk.get_scaled_positions(wrap=False),
        atol=1e-12,
    )

    # 2D slab: ONLY in-plane (x, y) vectors scale; vacuum z vector & z coords stay unchanged!
    slab = make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0)
    strained_slab = apply_strain(slab, -0.04)
    np.testing.assert_allclose(strained_slab.cell.array[:2], slab.cell.array[:2] * 0.96)
    np.testing.assert_allclose(strained_slab.cell.array[2], slab.cell.array[2])
    np.testing.assert_allclose(strained_slab.positions[:, 2], slab.positions[:, 2], atol=1e-12)

    # 0D cluster: unchanged
    dimer = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], pbc=False)
    strained_dimer = apply_strain(dimer, 0.10)
    np.testing.assert_allclose(strained_dimer.positions, dimer.positions)

    with pytest.raises(ValueError):
        apply_strain(cu_bulk, -0.6)


def test_run_md_trajectory_advances_geometry_and_is_reproducible() -> None:
    cu = make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2))
    orig_pos = cu.positions.copy()
    calc = EMT()

    snaps_a = run_md_trajectory(
        cu,
        calc,
        temperature_k=600.0,
        steps=20,
        stride=5,
        timestep_fs=1.0,
        min_distance_ang=0.8,
        rng=np.random.default_rng(123),
    )
    snaps_b = run_md_trajectory(
        cu,
        calc,
        temperature_k=600.0,
        steps=20,
        stride=5,
        timestep_fs=1.0,
        min_distance_ang=0.8,
        rng=np.random.default_rng(123),
    )

    # Original seed untouched
    np.testing.assert_allclose(cu.positions, orig_pos)
    assert [step for step, _ in snaps_a] == [5, 10, 15, 20]
    assert len(snaps_b) == 4

    for (_, snap_a), (_, snap_b) in zip(snaps_a, snaps_b, strict=True):
        assert snap_a.calc is None
        assert "energy" not in snap_a.info and "forces" not in snap_a.arrays
        np.testing.assert_allclose(snap_a.positions, snap_b.positions, atol=1e-12)

    assert np.linalg.norm(snaps_a[-1][1].positions - orig_pos) > 1e-3


def test_run_md_trajectory_aborts_early_on_atomic_collapse() -> None:
    # 1. Already collapsed input -> immediate abort without invoking calculator
    collapsed = Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calc_pre = _CollapsingPairCalculator()
    assert (
        run_md_trajectory(
            collapsed,
            calc_pre,
            temperature_k=300.0,
            steps=10,
            stride=1,
            timestep_fs=1.0,
            min_distance_ang=0.8,
            rng=np.random.default_rng(0),
        )
        == []
    )
    assert calc_pre.call_count == 0

    # 2. Initially valid pair pulled into collapse mid-run -> early abort before 30 steps
    pair = Atoms(
        "Cu2",
        positions=[[4.0, 5.0, 5.0], [6.2, 5.0, 5.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    calc_mid = _CollapsingPairCalculator(attraction_ev_ang=1500.0)
    snaps = run_md_trajectory(
        pair,
        calc_mid,
        temperature_k=50.0,
        steps=30,
        stride=1,
        timestep_fs=1.0,
        min_distance_ang=0.8,
        rng=np.random.default_rng(1),
    )
    assert 1 <= len(snaps) < 30
    for _, snap in snaps:
        assert compute_min_interatomic_distance(snap) >= 0.8


def test_md_stress_sampler_end_to_end_with_emt_and_anti_leakage() -> None:
    backend = MACEBackend("emt_mock", calculator=EMT(), backend_name="emt")
    assert isinstance(backend, PotentialBackend)

    sampler = MDStressSampler(
        temperatures_k=(300.0, 800.0),
        strains=(-0.03, 0.03),
        steps_per_trajectory=20,
        stride=10,
        timestep_fs=1.0,
        seed=42,
        min_distance_ang=0.8,
    )
    seeds = [
        make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2)),
        make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0),
    ]

    frames_r0 = sampler.sample(seeds, backend, al_round=0)
    frames_r1 = sampler.sample(seeds, backend, al_round=1)

    # 2 seeds * 2 temps * 2 strains * (20 // 10) snapshots = 16 frames per round
    assert len(frames_r0) == 16
    assert len(frames_r1) == 16

    for frame in frames_r0:
        validate_frame(frame, require_labels=False, require_provenance=True, min_distance_ang=0.8)
        assert REF_ENERGY_KEY not in frame.info
        assert REF_FORCES_KEY not in frame.arrays
        assert frame.info["al_round"] == 0

    # Round 0 vs Round 1 candidates must have zero frame_id/geom_hash/split_group leakage
    assert check_split_leakage({"round0": frames_r0, "round1": frames_r1}) == []


@pytest.mark.gpu
def test_md_stress_sampler_real_rtx5080_mace_small() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = MACEBackend("small", device=device, default_dtype="float32")
    sampler = MDStressSampler(
        temperatures_k=(600.0,),
        strains=(-0.04, 0.04),
        steps_per_trajectory=12,
        stride=6,
        timestep_fs=1.0,
        seed=99,
        min_distance_ang=0.8,
    )
    seeds = [
        make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2)),
        make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0),
    ]
    candidates = sampler.sample(seeds, backend, al_round=0)
    assert len(candidates) == 8
    for frame in candidates:
        validate_frame(frame, require_labels=False, require_provenance=True, min_distance_ang=0.8)

