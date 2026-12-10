"""Unit and RTX 5080 integration tests for Milestone 1 backends and oracles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, fcc111
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.emt import EMT

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    BackendConfig,
    DataContractError,
    OracleConfig,
    PotentialBackend,
    ReferenceOracle,
    read_extxyz,
    validate_frame,
    write_extxyz,
)
from umlip_al_bench.oracles import QEOracle, TeacherMLIPOracle


class _FakeCalculator(Calculator):
    """Lightweight deterministic Calculator mimicking MACE / QE outputs for fast tests."""

    implemented_properties = ["energy", "forces", "stress", "energies"]

    def __init__(self, *, return_3x3_stress: bool = False) -> None:
        super().__init__()
        self.call_count = 0
        self.last_properties: list[str] = []
        self.return_3x3_stress = return_3x3_stress

    def calculate(
        self,
        atoms: Atoms | None = None,
        properties: list[str] = ["energy"],
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert atoms is not None
        self.call_count += 1
        self.last_properties = list(properties)

        n = len(atoms)
        per_atom = np.full(n, -3.5, dtype=np.float64)
        forces = np.arange(n * 3, dtype=np.float64).reshape(n, 3) * 0.01
        self.results = {
            "energy": float(per_atom.sum()),
            "energies": per_atom,
            "forces": forces,
        }
        if "stress" in properties:
            if self.return_3x3_stress:
                self.results["stress"] = np.array(
                    [
                        [0.10, 0.06, 0.05],
                        [0.06, 0.20, 0.04],
                        [0.05, 0.04, 0.30],
                    ],
                    dtype=np.float64,
                )
            else:
                self.results["stress"] = np.array(
                    [0.10, 0.20, 0.30, 0.04, 0.05, 0.06], dtype=np.float64
                )

    def get_descriptors(
        self, atoms: Atoms | None = None, invariants_only: bool = True
    ) -> np.ndarray:
        assert atoms is not None
        return np.ones((len(atoms), 8), dtype=np.float32)


@pytest.fixture(scope="module")
def real_mace_small_backend() -> MACEBackend:
    """Load locally cached MACE-MP small once on RTX 5080 (zero network downloads)."""
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return MACEBackend("small", device=device, default_dtype="float32")


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_mace_backend_protocol_conformance_and_config_validation() -> None:
    backend = MACEBackend(
        "mock_small", calculator=_FakeCalculator(), backend_name="mace:mock"
    )
    assert isinstance(backend, PotentialBackend)
    assert backend.name == "mace:mock"

    with pytest.raises(ValueError, match="kind == 'mace'"):
        MACEBackend.from_config(BackendConfig(kind="chgnet"))

    with pytest.raises(FileNotFoundError, match="does not exist"):
        MACEBackend("/nonexistent/path/to/model.model", device="cpu")


def test_mace_backend_strip_to_geometry_isolates_info_and_calc() -> None:
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.calc = EMT()
    slab.info["REF_stress"] = np.zeros(6)
    slab.arrays["REF_forces"] = np.ones((len(slab), 3))

    stripped = MACEBackend._strip_to_geometry(slab)
    assert stripped.calc is None
    assert stripped.info == {}
    assert set(stripped.arrays.keys()) == {"numbers", "positions"}
    np.testing.assert_allclose(stripped.positions, slab.positions)
    np.testing.assert_allclose(stripped.cell.array, slab.cell.array)
    np.testing.assert_array_equal(stripped.pbc, slab.pbc)


def test_mace_backend_real_gpu_descriptors_and_calculator(
    real_mace_small_backend: MACEBackend,
) -> None:
    assert isinstance(real_mace_small_backend, PotentialBackend)
    assert real_mace_small_backend.as_ase_calculator() is not None

    cu_bulk = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    d_bulk = real_mace_small_backend.get_descriptors(cu_bulk)
    assert d_bulk.shape == (8, 256)
    assert d_bulk.dtype == np.float32
    assert np.all(np.isfinite(d_bulk))

    # Cu(111) slab carries numpy array in atoms.info['adsorbate_info']; stripping prevents MACE crash
    cu_slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    d_slab = real_mace_small_backend.get_descriptors(cu_slab)
    assert d_slab.shape == (12, 256)
    assert np.all(np.isfinite(d_slab))


def test_teacher_oracle_protocol_conformance() -> None:
    backend = MACEBackend("mock", calculator=_FakeCalculator())
    oracle = TeacherMLIPOracle(backend)
    assert isinstance(oracle, ReferenceOracle)
    assert oracle.name == "teacher:mace:mock"

    with pytest.raises(ValueError, match="teacher_mlip"):
        TeacherMLIPOracle.from_config(OracleConfig(kind="qe"))


def test_qe_oracle_protocol_conformance_and_validation(tmp_path: Path) -> None:
    oracle = QEOracle(
        command="pw.x -in espresso.pwi > espresso.pwo",
        pseudo_dir=tmp_path,
        pseudopotentials={"Cu": "Cu.pbe-dn-kjpaw_psl.1.0.0.UPF"},
        work_dir=tmp_path / "qe_work",
    )
    assert isinstance(oracle, ReferenceOracle)
    assert oracle.name == "qe_pbe"

    with pytest.raises(ValueError, match="ecutrho_ry"):
        QEOracle(
            command="pw.x",
            pseudo_dir=tmp_path,
            pseudopotentials={"Cu": "Cu.UPF"},
            ecutwfc_ry=50.0,
            ecutrho_ry=150.0,
        )

    al = bulk("Al", "fcc", a=4.05)
    with pytest.raises(DataContractError, match="Missing pseudopotential"):
        oracle.label([al])

    cfg = OracleConfig(
        kind="qe",
        qe_command="mpirun -np 4 pw.x -in espresso.pwi > espresso.pwo",
        qe_pseudo_dir=str(tmp_path),
        extra={"pseudopotentials": {"Cu": "Cu.UPF"}, "kpts": [3, 3, 3]},
    )
    loaded = QEOracle.from_config(cfg)
    assert isinstance(loaded, ReferenceOracle)


# ---------------------------------------------------------------------------
# Milestone 1 User # TODO Tests (must fail with NotImplementedError initially)
# ---------------------------------------------------------------------------


@pytest.mark.milestone1_todo
def test_mace_backend_predict_bulk_slab_dimer_with_mock() -> None:
    calc = _FakeCalculator(return_3x3_stress=True)
    backend = MACEBackend("mock", calculator=calc)

    cu_bulk = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu_bulk.info["REF_stress"] = np.zeros(6)
    pred_bulk = backend.predict(cu_bulk)
    assert pred_bulk.energy == pytest.approx(-3.5 * 8)
    assert pred_bulk.forces.shape == (8, 3)
    assert pred_bulk.forces.dtype == np.float64
    assert pred_bulk.stress is not None and pred_bulk.stress.shape == (6,)
    np.testing.assert_allclose(pred_bulk.stress, [0.10, 0.20, 0.30, 0.04, 0.05, 0.06])
    assert pred_bulk.per_atom_energies is not None and pred_bulk.per_atom_energies.shape == (8,)

    cu_slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    pred_slab = backend.predict(cu_slab)
    assert pred_slab.stress is None
    assert "stress" not in calc.last_properties

    dimer = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], pbc=False)
    pred_dimer = backend.predict(dimer)
    assert pred_dimer.stress is None
    assert pred_dimer.forces.shape == (2, 3)


@pytest.mark.milestone1_todo
def test_mace_backend_predict_real_rtx5080_mace_small(
    real_mace_small_backend: MACEBackend,
) -> None:
    cu_bulk = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu_slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)

    preds = real_mace_small_backend.predict_batch([cu_bulk, cu_slab])
    assert len(preds) == 2

    bulk_pred, slab_pred = preds
    assert np.isfinite(bulk_pred.energy) and bulk_pred.energy < 0.0
    assert bulk_pred.forces.shape == (8, 3)
    assert bulk_pred.stress is not None and bulk_pred.stress.shape == (6,)

    assert np.isfinite(slab_pred.energy) and slab_pred.energy < 0.0
    assert slab_pred.forces.shape == (12, 3)
    assert slab_pred.stress is None


@pytest.mark.milestone1_todo
def test_teacher_oracle_labels_and_sanitizes_without_mutating_inputs() -> None:
    calc = _FakeCalculator()
    backend = MACEBackend("mock", calculator=calc)
    oracle = TeacherMLIPOracle(backend, min_distance_ang=0.8)

    assert oracle.label([]) == []

    cu_bulk = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu_bulk.calc = EMT()
    cu_bulk.info["energy"] = 999.0
    cu_bulk.arrays["forces"] = np.ones((8, 3))
    cu_bulk.info["frame_id"] = "cu_bulk_0"
    cu_bulk.info["config_type"] = "bulk"
    cu_bulk.info["split_group"] = "grp_0"
    cu_bulk.info["al_round"] = 0

    cu_slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    cu_slab.info[REF_STRESS_KEY] = np.ones(6)  # stale stress must be cleared for slab
    cu_slab.info["frame_id"] = "cu_slab_0"
    cu_slab.info["config_type"] = "slab"
    cu_slab.info["split_group"] = "grp_1"
    cu_slab.info["al_round"] = 0

    labeled = oracle.label([cu_bulk, cu_slab])
    assert len(labeled) == 2

    # Inputs untouched
    assert cu_bulk.calc is not None
    assert REF_ENERGY_KEY not in cu_bulk.info

    bulk_lbl, slab_lbl = labeled
    validate_frame(bulk_lbl, require_labels=True, require_provenance=True, min_distance_ang=0.8)
    validate_frame(slab_lbl, require_labels=True, require_provenance=True, min_distance_ang=0.8)
    assert REF_STRESS_KEY in bulk_lbl.info
    assert REF_STRESS_KEY not in slab_lbl.info
    assert "geom_hash" in bulk_lbl.info and len(bulk_lbl.info["geom_hash"]) == 64
    assert bulk_lbl.info["oracle_name"] == oracle.name


@pytest.mark.milestone1_todo
def test_teacher_oracle_rejects_atomic_overlap_before_calling_backend() -> None:
    calc = _FakeCalculator()
    backend = MACEBackend("mock", calculator=calc)
    oracle = TeacherMLIPOracle(backend, min_distance_ang=0.8)

    collapsed = Atoms(
        symbols="Cu2",
        positions=[[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=True,
    )
    with pytest.raises(DataContractError, match="distance"):
        oracle.label([collapsed])
    assert calc.call_count == 0


@pytest.mark.milestone1_todo
def test_teacher_oracle_real_mace_small_roundtrip_extxyz(
    real_mace_small_backend: MACEBackend, tmp_path: Path
) -> None:
    oracle = TeacherMLIPOracle(real_mace_small_backend, min_distance_ang=0.8)

    cu = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu.positions[0, 0] += 0.12
    cu.info["frame_id"] = "cu_rtx_01"
    cu.info["config_type"] = "bulk_perturbed"
    cu.info["split_group"] = "seed_cu"
    cu.info["al_round"] = 0

    labeled = oracle.label([cu])
    out_file = write_extxyz(tmp_path / "labeled_pool.extxyz", labeled, min_distance_ang=0.8)
    reloaded = read_extxyz(out_file, min_distance_ang=0.8)
    assert len(reloaded) == 1
    assert np.linalg.norm(reloaded[0].arrays[REF_FORCES_KEY][0]) > 1e-3


@pytest.mark.milestone1_todo
def test_qe_oracle_build_scf_spec_bulk_slab_cluster(tmp_path: Path) -> None:
    oracle = QEOracle(
        command="pw.x",
        pseudo_dir=tmp_path,
        pseudopotentials={"Cu": "Cu.UPF"},
        ecutwfc_ry=45.0,
        ecutrho_ry=360.0,
        kpts=(6, 6, 4),
        smearing_ry=0.015,
        conv_thr=1e-7,
    )

    cu_bulk = bulk("Cu", "fcc", a=3.6)
    inp_bulk, k_bulk = oracle.build_scf_spec(cu_bulk)
    assert inp_bulk["control"]["calculation"] == "scf"
    assert inp_bulk["control"]["tprnfor"] is True
    assert inp_bulk["control"]["tstress"] is True
    assert inp_bulk["system"]["ecutwfc"] == pytest.approx(45.0)
    assert inp_bulk["system"]["ecutrho"] == pytest.approx(360.0)
    assert inp_bulk["electrons"]["conv_thr"] == pytest.approx(1e-7)
    assert k_bulk == (6, 6, 4)

    cu_slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    inp_slab, k_slab = oracle.build_scf_spec(cu_slab)
    assert inp_slab["control"]["tstress"] is False
    assert k_slab == (6, 6, 1)

    dimer = Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], pbc=False)
    inp_dimer, k_dimer = oracle.build_scf_spec(dimer)
    assert inp_dimer["control"]["tstress"] is False
    assert k_dimer == (1, 1, 1)


@pytest.mark.milestone1_todo
def test_qe_oracle_label_end_to_end_with_mock_calculator(tmp_path: Path) -> None:
    seen_specs: list[tuple[Path, dict[str, Any], tuple[int, int, int]]] = []

    def _factory(
        frame_dir: Path, input_data: dict[str, Any], kpts: tuple[int, int, int]
    ) -> Calculator:
        seen_specs.append((frame_dir, input_data, kpts))
        return _FakeCalculator()

    oracle = QEOracle(
        command="pw.x",
        pseudo_dir=tmp_path,
        pseudopotentials={"Cu": "Cu.UPF"},
        kpts=(4, 4, 4),
        work_dir=tmp_path / "qe_runs",
        calculator_factory=_factory,
    )

    cu_bulk = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    cu_bulk.info["frame_id"] = "qe_bulk_0"
    cu_bulk.info["config_type"] = "bulk"
    cu_bulk.info["split_group"] = "qe_grp"
    cu_bulk.info["al_round"] = 1

    labeled = oracle.label([cu_bulk])
    assert len(labeled) == 1
    assert len(seen_specs) == 1
    assert seen_specs[0][0].is_dir()
    assert seen_specs[0][2] == (4, 4, 4)
    validate_frame(labeled[0], require_labels=True, require_provenance=True, min_distance_ang=0.8)
    assert labeled[0].info["oracle_name"] == "qe_pbe"
    assert REF_STRESS_KEY in labeled[0].info
