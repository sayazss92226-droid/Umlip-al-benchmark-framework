"""Unit and RTX 5080 integration tests for Milestone 5 benchmark evaluator and metrics."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from ase import Atoms, units
from ase.build import bulk, fcc111
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    BenchmarkEvaluator,
    DataContractConfig,
    EvalMetrics,
    PredictionResult,
    UQConfig,
    UQScore,
)
from umlip_al_bench.eval import (
    StandardBenchmarkEvaluator,
    compute_error_metrics,
    compute_uq_spearman_rho,
    eval_metrics_to_dict,
    save_learning_curve,
)
from umlip_al_bench.oracles import TeacherMLIPOracle
from umlip_al_bench.samplers import (
    make_fcc111_slab_seed,
    make_fcc_bulk_seed,
    make_vacancy_seed,
)


class _MappingStubBackend:
    """Deterministic PotentialBackend returning pre-registered PredictionResults by frame_id."""

    def __init__(self, predictions_by_id: dict[str, PredictionResult]) -> None:
        self._preds = predictions_by_id

    @property
    def name(self) -> str:
        return "mapping_stub"

    def predict(self, atoms: Atoms) -> PredictionResult:
        fid = str(atoms.info["frame_id"])
        return self._preds[fid]

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        return [self.predict(f) for f in frames]

    def as_ase_calculator(self) -> Calculator:
        return EMT()

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        return np.ones((len(atoms), 4), dtype=np.float32)


def _make_ref_bulk(
    frame_id: str,
    *,
    energy: float = -8.0,
    forces: np.ndarray | None = None,
    stress: np.ndarray | None = None,
    config_type: str = "cu_bulk",
) -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6).repeat((1, 1, 2))  # 2 atoms
    atoms.info[REF_ENERGY_KEY] = energy
    atoms.arrays[REF_FORCES_KEY] = (
        forces.copy() if forces is not None else np.zeros((len(atoms), 3), dtype=np.float64)
    )
    if stress is not None:
        atoms.info[REF_STRESS_KEY] = stress.copy()
    atoms.info["frame_id"] = frame_id
    atoms.info["config_type"] = config_type
    atoms.info["split_group"] = f"grp_{frame_id}"
    atoms.info["al_round"] = 0
    return atoms


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_evaluator_protocol_conformance_and_from_config() -> None:
    evaluator = StandardBenchmarkEvaluator.from_config(
        DataContractConfig(),
        UQConfig(kind="qbc_committee", committee_size=4, aggregation="mean_force_std"),
        split_name="ood_test",
    )
    assert isinstance(evaluator, BenchmarkEvaluator)
    assert evaluator.name == "standard_evaluator"

    with pytest.raises(ValueError, match="aggregation"):
        StandardBenchmarkEvaluator(aggregation="invalid_mode")


def test_eval_metrics_to_dict_and_save_learning_curve_json_csv(tmp_path: Path) -> None:
    m0 = EvalMetrics(
        split_name="ood_test",
        n_frames=20,
        energy_mae_mev_atom=4.2,
        energy_rmse_mev_atom=5.5,
        force_mae_mev_ang=35.0,
        force_rmse_mev_ang=48.0,
        stress_mae_gpa=0.31,
        uq_spearman_rho=0.72,
        per_config_type={"cu_bulk": {"n_frames": 10.0, "force_rmse_mev_ang": 25.0}},
    )
    m1 = EvalMetrics(
        split_name="ood_test",
        n_frames=20,
        energy_mae_mev_atom=2.1,
        energy_rmse_mev_atom=2.8,
        force_mae_mev_ang=18.0,
        force_rmse_mev_ang=24.0,
        stress_mae_gpa=None,
        uq_spearman_rho=0.78,
        per_config_type={"cu_bulk": {"n_frames": 10.0, "force_rmse_mev_ang": 14.0}},
    )
    records = [
        eval_metrics_to_dict(m0, al_round=0, n_labeled_total=20),
        eval_metrics_to_dict(m1, al_round=1, n_labeled_total=40),
    ]
    json_path, csv_path = save_learning_curve(records, tmp_path / "reports", prefix="al_curve")

    loaded_json = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(loaded_json) == 2
    assert loaded_json[0]["per_config_type"]["cu_bulk"]["force_rmse_mev_ang"] == pytest.approx(25.0)

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["al_round"] == "0"
    assert rows[1]["n_labeled_total"] == "40"
    assert float(rows[1]["force_rmse_mev_ang"]) == pytest.approx(24.0)


def test_evaluator_rejects_empty_frames_or_mismatched_uq() -> None:
    evaluator = StandardBenchmarkEvaluator()
    backend = _MappingStubBackend({})
    with pytest.raises(ValueError, match="empty"):
        evaluator.evaluate(backend, [])

    frame = _make_ref_bulk("f0")
    with pytest.raises(ValueError, match="Length mismatch"):
        evaluator.evaluate(backend, [frame], uq_scores=[])


# ---------------------------------------------------------------------------
# Milestone 5 User # TODO Tests (must fail with NotImplementedError initially)
# ---------------------------------------------------------------------------


@pytest.mark.milestone5_todo
def test_compute_error_metrics_exact_mev_and_gpa_units() -> None:
    # Frame 0 (2 atoms): E_err = +0.02 eV (+10 meV/atom); F_err = +0.1 eV/Ang (+100 meV/Ang); S_err = +2 GPa
    f0 = _make_ref_bulk(
        "f0",
        energy=-8.00,
        forces=np.zeros((2, 3)),
        stress=np.zeros(6),
    )
    p0 = PredictionResult(
        energy=-7.98,
        forces=np.full((2, 3), 0.10, dtype=np.float64),
        stress=np.full(6, 2.0 * units.GPa, dtype=np.float64),
    )

    # Frame 1 (2 atoms): E_err = -0.06 eV (-30 meV/atom); F_err = -0.3 eV/Ang (-300 meV/Ang); S_err = 4 GPa
    f1 = _make_ref_bulk(
        "f1",
        energy=-8.00,
        forces=np.zeros((2, 3)),
        stress=np.zeros(6),
    )
    p1 = PredictionResult(
        energy=-8.06,
        forces=np.full((2, 3), -0.30, dtype=np.float64),
        stress=np.full(6, -4.0 * units.GPa, dtype=np.float64),
    )

    m = compute_error_metrics([f0, f1], [p0, p1])
    assert m["energy_mae_mev_atom"] == pytest.approx(20.0, abs=1e-9)
    assert m["energy_rmse_mev_atom"] == pytest.approx(np.sqrt((10.0**2 + 30.0**2) / 2.0), abs=1e-9)
    assert m["force_mae_mev_ang"] == pytest.approx(200.0, abs=1e-9)
    assert m["force_rmse_mev_ang"] == pytest.approx(np.sqrt((100.0**2 + 300.0**2) / 2.0), abs=1e-9)
    assert m["stress_mae_gpa"] == pytest.approx(3.0, abs=1e-6)

    # Slab without stress -> stress_mae_gpa must be None
    slab = fcc111("Cu", size=(2, 2, 3), vacuum=8.0)
    slab.info[REF_ENERGY_KEY] = -40.0
    slab.arrays[REF_FORCES_KEY] = np.zeros((len(slab), 3))
    p_slab = PredictionResult(energy=-40.0, forces=np.zeros((len(slab), 3)), stress=None)
    m_slab = compute_error_metrics([slab], [p_slab])
    assert m_slab["stress_mae_gpa"] is None


@pytest.mark.milestone5_todo
def test_compute_uq_spearman_rho_monotonic_inverted_constant_and_rotation() -> None:
    rng = np.random.default_rng(11)
    err_norms = [0.05, 0.15, 0.40, 0.90]
    frames = []
    preds = []
    for idx, mag in enumerate(err_norms):
        f = _make_ref_bulk(f"u_{idx}", forces=np.zeros((2, 3)))
        p_forces = np.array([[mag, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
        frames.append(f)
        preds.append(PredictionResult(energy=-8.0, forces=p_forces))

    # 1. Monotonic increasing UQ -> rho == +1.0
    uq_pos = [
        UQScore(frame_id=f"u_{i}", force_std_max=0.1 * (i + 1), force_std_mean=0.05 * (i + 1))
        for i in range(4)
    ]
    assert compute_uq_spearman_rho(frames, preds, uq_pos) == pytest.approx(1.0, abs=1e-12)

    # 2. Monotonic decreasing UQ -> rho == -1.0
    uq_neg = [
        UQScore(frame_id=f"u_{i}", force_std_max=1.0 - 0.1 * i, force_std_mean=0.5 - 0.05 * i)
        for i in range(4)
    ]
    assert compute_uq_spearman_rho(frames, preds, uq_neg) == pytest.approx(-1.0, abs=1e-12)

    # 3. Constant UQ or single frame -> None
    uq_const = [UQScore(frame_id=f"u_{i}", force_std_max=0.2, force_std_mean=0.1) for i in range(4)]
    assert compute_uq_spearman_rho(frames, preds, uq_const) is None
    assert compute_uq_spearman_rho(frames[:1], preds[:1], uq_pos[:1]) is None

    # 4. SO(3) rotation invariance
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rot_frames = []
    rot_preds = []
    for f, p in zip(frames, preds, strict=True):
        fc = f.copy()
        fc.arrays[REF_FORCES_KEY] = fc.arrays[REF_FORCES_KEY] @ q.T
        rot_frames.append(fc)
        rot_preds.append(PredictionResult(energy=p.energy, forces=p.forces @ q.T))
    assert compute_uq_spearman_rho(rot_frames, rot_preds, uq_pos) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.milestone5_todo
def test_standard_evaluator_stratifies_per_config_type() -> None:
    bulk_f = _make_ref_bulk("b0", config_type="cu_bulk", stress=np.zeros(6))
    slab_f = fcc111("Cu", size=(2, 2, 2), vacuum=8.0)
    slab_f.info[REF_ENERGY_KEY] = -20.0
    slab_f.arrays[REF_FORCES_KEY] = np.zeros((len(slab_f), 3))
    slab_f.info["frame_id"] = "s0"
    slab_f.info["config_type"] = "cu_slab111"
    slab_f.info["split_group"] = "grp_s0"
    slab_f.info["al_round"] = 0

    backend = _MappingStubBackend(
        {
            "b0": PredictionResult(
                energy=-8.0,
                forces=np.full((len(bulk_f), 3), 0.02),
                stress=np.full(6, 0.5 * units.GPa),
            ),
            "s0": PredictionResult(
                energy=-20.0,
                forces=np.full((len(slab_f), 3), 0.20),
                stress=None,
            ),
        }
    )

    metrics = StandardBenchmarkEvaluator(split_name="ood").evaluate(backend, [bulk_f, slab_f])
    assert metrics.split_name == "ood"
    assert metrics.n_frames == 2
    assert set(metrics.per_config_type.keys()) == {"cu_bulk", "cu_slab111"}
    assert metrics.per_config_type["cu_bulk"]["force_rmse_mev_ang"] == pytest.approx(20.0)
    assert metrics.per_config_type["cu_slab111"]["force_rmse_mev_ang"] == pytest.approx(200.0)
    assert "stress_mae_gpa" in metrics.per_config_type["cu_bulk"]
    assert "stress_mae_gpa" not in metrics.per_config_type["cu_slab111"]


@pytest.mark.milestone5_todo
def test_standard_evaluator_with_uq_scores_end_to_end() -> None:
    frames = [
        _make_ref_bulk("e0"),
        _make_ref_bulk("e1"),
        _make_ref_bulk("e2"),
    ]
    preds = {
        "e0": PredictionResult(energy=-8.0, forces=np.array([[0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        "e1": PredictionResult(energy=-8.0, forces=np.array([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0]])),
        "e2": PredictionResult(energy=-8.0, forces=np.array([[0.30, 0.0, 0.0], [0.0, 0.0, 0.0]])),
    }
    uq_scores = [
        UQScore(frame_id="e0", force_std_max=0.04, force_std_mean=0.02),
        UQScore(frame_id="e1", force_std_max=0.12, force_std_mean=0.06),
        UQScore(frame_id="e2", force_std_max=0.28, force_std_mean=0.14),
    ]
    metrics = StandardBenchmarkEvaluator().evaluate(
        _MappingStubBackend(preds), frames, uq_scores=uq_scores
    )
    assert metrics.uq_spearman_rho == pytest.approx(1.0, abs=1e-12)


@pytest.mark.milestone5_todo
def test_standard_evaluator_real_rtx5080_mace_small_self_consistency() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = MACEBackend("small", device=device, default_dtype="float32")
    oracle = TeacherMLIPOracle(backend, min_distance_ang=0.8)

    b = make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2))
    b.positions[0, 0] += 0.08
    b.info["frame_id"] = "rtx_b"
    b.info["split_group"] = "g_b"
    b.info["al_round"] = 0

    v = make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2))
    v.info["frame_id"] = "rtx_v"
    v.info["split_group"] = "g_v"
    v.info["al_round"] = 0

    s = make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0)
    s.info["frame_id"] = "rtx_s"
    s.info["split_group"] = "g_s"
    s.info["al_round"] = 0

    test_frames = oracle.label([b, v, s])
    metrics = StandardBenchmarkEvaluator(split_name="self_check").evaluate(backend, test_frames)
    assert metrics.energy_rmse_mev_atom < 1e-3
    assert metrics.force_rmse_mev_ang < 1e-3
    assert metrics.stress_mae_gpa is not None and metrics.stress_mae_gpa < 1e-4
    assert set(metrics.per_config_type.keys()) == {"cu_bulk", "cu_vacancy", "cu_slab111"}
