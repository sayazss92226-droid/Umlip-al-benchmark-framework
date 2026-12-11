"""Tests for Milestone 6 closed-loop orchestrator and AL vs Random comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from umlip_al_bench.contracts import (
    DataLeakageError,
    PotentialBackend,
    PredictionResult,
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    TrainResult,
    read_extxyz,
    sanitize_atoms_for_storage,
)
from umlip_al_bench.eval import StandardBenchmarkEvaluator
from umlip_al_bench.loop import (
    ActiveLearningLoop,
    BenchmarkSplits,
    CommitteeMeanBackend,
    filter_leaking_candidates,
    plot_learning_curves,
    run_al_vs_random_benchmark,
    validate_benchmark_splits,
)
from umlip_al_bench.selectors import RandomSelector, WindowFPSSelector


# ---------------------------------------------------------------------------
# Fast self-contained mock components implementing M1-M5 Protocols
# ---------------------------------------------------------------------------


def _make_cu_frame(
    *,
    displacement: np.ndarray,
    config_type: str = "cu_bulk",
    frame_id: str = "f0",
    split_group: str = "sg0",
    strain: float = 0.0,
) -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6 * (1.0 + strain)).repeat((2, 2, 2))
    atoms.positions = atoms.positions + displacement
    atoms.calc = None
    atoms.info["config_type"] = config_type
    atoms.info["frame_id"] = frame_id
    atoms.info["split_group"] = split_group
    return atoms


def _true_force_energy(atoms: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
    """Smooth analytical target energy/forces/stress around ideal Cu lattice."""
    ideal = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    disp = np.asarray(atoms.positions, dtype=np.float64) - np.asarray(ideal.positions, dtype=np.float64)
    k = np.array([1.2, 0.8, 0.5], dtype=np.float64)
    forces = -k[None, :] * disp
    energy = float(0.5 * np.sum(k[None, :] * disp * disp))
    stress = np.array([0.01, 0.01, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)
    return energy, forces, stress


class _MockCommitteeBackend:
    """Linear-in-error mock backend whose disagreement scales with local force magnitude."""

    def __init__(self, gain: float, bias_vec: np.ndarray, name: str = "mock") -> None:
        self._gain = float(gain)
        self._bias_vec = np.asarray(bias_vec, dtype=np.float64)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def predict(self, atoms: Atoms) -> PredictionResult:
        e_true, f_true, stress = _true_force_energy(atoms)
        f_mag = np.linalg.norm(f_true, axis=1, keepdims=True)
        residual = self._gain * (f_true + self._bias_vec[None, :] * f_mag)
        return PredictionResult(
            energy=e_true + 0.05 * self._gain * len(atoms),
            forces=np.asarray(f_true + residual, dtype=np.float64),
            stress=stress,
            per_atom_energies=np.full(len(atoms), e_true / len(atoms), dtype=np.float64),
        )

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        return [self.predict(f) for f in frames]

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        pos = np.asarray(atoms.positions, dtype=np.float64)
        cell_norm = np.linalg.norm(atoms.cell.array)
        extra = np.full((len(atoms), 1), cell_norm, dtype=np.float64)
        return np.hstack([pos, extra])

    def as_ase_calculator(self) -> EMT:
        return EMT()


class _MockOracle:
    def __init__(self, *, inject_leaking_split_group: str | None = None) -> None:
        self._inject_leaking_split_group = inject_leaking_split_group

    @property
    def name(self) -> str:
        return "mock_oracle"

    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        out: list[Atoms] = []
        for idx, frame in enumerate(frames):
            e, f, s = _true_force_energy(frame)
            copy = frame.copy()
            copy.info[REF_ENERGY_KEY] = e
            copy.arrays[REF_FORCES_KEY] = f
            copy.info[REF_STRESS_KEY] = s
            if self._inject_leaking_split_group is not None and idx == 0:
                copy.info["split_group"] = self._inject_leaking_split_group
            clean = sanitize_atoms_for_storage(
                copy,
                oracle_name=self.name,
                attach_geom_hash=True,
                hash_decimals=4,
            )
            out.append(clean)
        return out


class _MockSampler:
    """Produces candidate pools mixing already-known mild frames and informative strained frames."""

    def __init__(self, n_candidates: int = 10, n_informative: int = 4) -> None:
        self._n_candidates = n_candidates
        self._n_informative = n_informative

    @property
    def name(self) -> str:
        return "mock_sampler"

    def sample(
        self,
        seed_structures: Sequence[Atoms],
        backend: PotentialBackend,
        al_round: int,
    ) -> list[Atoms]:
        rng = np.random.default_rng(1000 + al_round)
        frames: list[Atoms] = []
        n_mild = max(0, self._n_candidates - self._n_informative)
        for idx in range(self._n_candidates):
            is_info = idx >= n_mild
            scale = 0.45 if is_info else 0.015
            strain = 0.04 if is_info else 0.0
            cfg = "cu_vacancy" if is_info else "cu_bulk"
            disp = rng.normal(scale=scale, size=(len(seed_structures[0]), 3))
            frame = _make_cu_frame(
                displacement=disp,
                config_type=cfg,
                frame_id=f"cand_r{al_round}_{idx:02d}",
                split_group=f"traj_r{al_round}",
                strain=strain,
            )
            frames.append(frame)
        return frames


class _MockCommitteeTrainer:
    """Writes JSON mock checkpoints whose error drops faster when strained frames are added."""

    def __init__(self, *, committee_size: int = 2) -> None:
        self._committee_size = committee_size

    @property
    def name(self) -> str:
        return "mock_trainer"

    def train(
        self,
        train_path: Path,
        val_path: Path,
        output_dir: Path,
        init_checkpoint: Path | None = None,
        replay_path: Path | None = None,
        al_round: int = 0,
    ) -> TrainResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        new_frames = read_extxyz(train_path, validate=True, require_labels=True, require_provenance=False)
        replay_frames = (
            read_extxyz(replay_path, validate=True, require_labels=True, require_provenance=False)
            if replay_path is not None
            else []
        )
        all_seen = list(new_frames) + list(replay_frames)
        ideal_len = float(bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2)).cell.lengths()[0])
        high_info_count = sum(1 for f in all_seen if abs(float(f.cell.lengths()[0]) - ideal_len) > 0.05)
        base_gain = max(0.05, 0.55 / (1.0 + 0.08 * len(all_seen) + 0.50 * high_info_count))

        ckpts: list[Path] = []
        for m_idx in range(self._committee_size):
            ckpt_path = output_dir / f"mock_member_{m_idx:02d}.json"
            sign = 1.0 if m_idx % 2 == 0 else -1.0
            payload = {
                "gain": base_gain * (1.0 + 0.25 * m_idx),
                "bias_vec": [sign * 0.6, -sign * 0.4, sign * 0.3],
                "name": f"mock_r{al_round}_m{m_idx}",
            }
            ckpt_path.write_text(json.dumps(payload), encoding="utf-8")
            ckpts.append(ckpt_path)

        return TrainResult(
            checkpoint_paths=ckpts,
            best_val_loss=base_gain,
            metrics={"mean_best_val_loss": base_gain, "n_train_seen": float(len(all_seen))},
        )


def _mock_backend_loader(ckpt_path: Path) -> _MockCommitteeBackend:
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    return _MockCommitteeBackend(
        gain=float(data["gain"]),
        bias_vec=np.asarray(data["bias_vec"], dtype=np.float64),
        name=str(data["name"]),
    )


def _build_mock_splits() -> BenchmarkSplits:
    oracle = _MockOracle()
    rng = np.random.default_rng(7)
    base_seed = _make_cu_frame(
        displacement=np.zeros((8, 3)),
        config_type="cu_bulk",
        frame_id="seed_0",
        split_group="seed_0",
    )
    init_raw = [
        _make_cu_frame(
            displacement=rng.normal(scale=0.015, size=(8, 3)),
            config_type="cu_bulk",
            frame_id=f"init_{i}",
            split_group=f"init_sg_{i}",
        )
        for i in range(2)
    ]
    val_raw = [
        _make_cu_frame(
            displacement=rng.normal(scale=0.06, size=(8, 3)),
            config_type="cu_bulk",
            frame_id=f"val_{i}",
            split_group=f"val_sg_{i}",
            strain=0.02,
        )
        for i in range(2)
    ]
    test_raw = [
        _make_cu_frame(
            displacement=rng.normal(scale=0.35, size=(8, 3)),
            config_type="cu_vacancy" if i % 2 else "cu_bulk",
            frame_id=f"test_{i}",
            split_group=f"test_sg_{i}",
            strain=0.04,
        )
        for i in range(4)
    ]
    return BenchmarkSplits(
        init_train=oracle.label(init_raw),
        val=oracle.label(val_raw),
        frozen_test=oracle.label(test_raw),
        seed_structures=[base_seed],
    )


# ---------------------------------------------------------------------------
# Immediate scaffold tests (should pass before user implements TODOs)
# ---------------------------------------------------------------------------


def test_committee_mean_backend_protocol_and_averaging() -> None:
    m1 = _MockCommitteeBackend(gain=0.2, bias_vec=np.array([1.0, 0.0, 0.0]), name="m1")
    m2 = _MockCommitteeBackend(gain=0.2, bias_vec=np.array([-1.0, 0.0, 0.0]), name="m2")
    mean_backend = CommitteeMeanBackend([m1, m2])
    assert isinstance(mean_backend, PotentialBackend)
    assert mean_backend.name == "committee_mean(2)"

    frame = _make_cu_frame(displacement=np.full((8, 3), 0.1))
    pred = mean_backend.predict(frame)
    p1 = m1.predict(frame)
    p2 = m2.predict(frame)

    assert pred.energy == pytest.approx(0.5 * (p1.energy + p2.energy))
    np.testing.assert_allclose(pred.forces, 0.5 * (p1.forces + p2.forces))
    assert pred.stress is not None
    np.testing.assert_allclose(pred.stress, 0.5 * (p1.stress + p2.stress))

    batch = mean_backend.predict_batch([frame, frame])
    assert len(batch) == 2
    np.testing.assert_allclose(batch[0].forces, pred.forces)


def test_validate_benchmark_splits_blocks_leakage_and_accepts_clean() -> None:
    splits = _build_mock_splits()
    validate_benchmark_splits(splits, decimals=4)

    leaking_test = [f.copy() for f in splits.frozen_test]
    leaking_test[0].info["split_group"] = splits.init_train[0].info["split_group"]
    bad_splits = BenchmarkSplits(
        init_train=splits.init_train,
        val=splits.val,
        frozen_test=leaking_test,
        seed_structures=splits.seed_structures,
    )
    with pytest.raises(DataLeakageError, match="split_group"):
        validate_benchmark_splits(bad_splits, decimals=4)


def test_plot_learning_curves_generates_png(tmp_path: Path) -> None:
    al_records = [
        {"n_labeled_total": 4, "force_rmse_mev_ang": 120.0, "energy_mae_mev_atom": 15.0, "uq_spearman_rho": 0.65},
        {"n_labeled_total": 10, "force_rmse_mev_ang": 75.0, "energy_mae_mev_atom": 9.0, "uq_spearman_rho": 0.78},
    ]
    rnd_records = [
        {"n_labeled_total": 4, "force_rmse_mev_ang": 120.0, "energy_mae_mev_atom": 15.0, "uq_spearman_rho": 0.65},
        {"n_labeled_total": 10, "force_rmse_mev_ang": 98.0, "energy_mae_mev_atom": 12.0, "uq_spearman_rho": 0.60},
    ]
    out_png = plot_learning_curves(al_records, rnd_records, tmp_path / "curve.png")
    assert out_png.is_file()
    assert out_png.stat().st_size > 1000


# ---------------------------------------------------------------------------
# Milestone 6 TODO tests (implemented by the user in loop/runner.py)
# ---------------------------------------------------------------------------


@pytest.mark.milestone6_todo
def test_filter_leaking_candidates_catches_all_three_levels_and_keeps_same_new_trajectory() -> None:
    val_frame = _make_cu_frame(
        displacement=np.full((8, 3), 0.05),
        frame_id="val_0",
        split_group="val_traj",
    )
    test_frame = _make_cu_frame(
        displacement=np.full((8, 3), 0.25),
        frame_id="test_0",
        split_group="test_traj",
        strain=0.04,
    )
    protected = {"val": [val_frame], "test": [test_frame]}

    hit_fid = _make_cu_frame(displacement=np.full((8, 3), 0.11), frame_id="val_0", split_group="new_traj_a")
    hit_geom = _make_cu_frame(displacement=np.full((8, 3), 0.25), frame_id="fresh_1", split_group="new_traj_b", strain=0.04)
    hit_sg = _make_cu_frame(displacement=np.full((8, 3), 0.17), frame_id="fresh_2", split_group="test_traj")
    clean_a = _make_cu_frame(displacement=np.full((8, 3), 0.31), frame_id="fresh_3", split_group="new_traj_shared")
    clean_b = _make_cu_frame(displacement=np.full((8, 3), 0.39), frame_id="fresh_4", split_group="new_traj_shared")

    clean, dropped = filter_leaking_candidates(
        [hit_fid, hit_geom, hit_sg, clean_a, clean_b],
        protected,
        decimals=4,
    )
    assert dropped == [0, 1, 2]
    assert [f.info["frame_id"] for f in clean] == ["fresh_3", "fresh_4"]


@pytest.mark.milestone6_todo
def test_active_learning_loop_single_round_end_to_end_and_zero_selected_fallback(
    tmp_path: Path,
) -> None:
    splits = _build_mock_splits()
    oracle = _MockOracle()
    sampler = _MockSampler(n_candidates=6, n_informative=4)
    trainer = _MockCommitteeTrainer(committee_size=2)
    evaluator = StandardBenchmarkEvaluator(split_name="frozen_test")

    loop = ActiveLearningLoop(
        sampler=sampler,
        selector=WindowFPSSelector(low_threshold_ev_ang=0.0, high_threshold_ev_ang=10.0),
        oracle=oracle,
        trainer=trainer,
        evaluator=evaluator,
        backend_loader=_mock_backend_loader,
        budget_per_round=3,
        n_rounds=1,
    )
    init_committee = [
        _MockCommitteeBackend(0.5, np.array([0.6, -0.4, 0.3]), name="init_m0"),
        _MockCommitteeBackend(0.5, np.array([-0.6, 0.4, -0.3]), name="init_m1"),
    ]
    report, next_committee, updated_pool = loop.run_single_round(
        1,
        round_dir=tmp_path / "round_01",
        committee=init_committee,
        labeled_pool=splits.init_train,
        val_frames=splits.val,
        test_frames=splits.frozen_test,
        seed_structures=splits.seed_structures,
    )
    assert report.al_round == 1
    assert report.n_candidates_raw == 6
    assert report.n_candidates_clean == 6
    assert report.n_selected == 3
    assert report.n_newly_labeled == 3
    assert report.n_labeled_total == len(splits.init_train) + 3
    assert len(next_committee) == 2
    assert len(updated_pool) == len(splits.init_train) + 3
    assert (tmp_path / "round_01" / "candidates.extxyz").is_file()
    assert (tmp_path / "round_01" / "labeled_pool.extxyz").is_file()
    assert "force_rmse_mev_ang" in report.eval_metrics

    # Zero-selected fallback (impossibly high UQ floor rejects everything)
    strict_loop = ActiveLearningLoop(
        sampler=sampler,
        selector=WindowFPSSelector(low_threshold_ev_ang=999.0, high_threshold_ev_ang=1000.0),
        oracle=oracle,
        trainer=trainer,
        evaluator=evaluator,
        backend_loader=_mock_backend_loader,
        budget_per_round=3,
        n_rounds=1,
    )
    empty_report, kept_committee, kept_pool = strict_loop.run_single_round(
        1,
        round_dir=tmp_path / "round_01_empty",
        committee=init_committee,
        labeled_pool=splits.init_train,
        val_frames=splits.val,
        test_frames=splits.frozen_test,
        seed_structures=splits.seed_structures,
    )
    assert empty_report.n_selected == 0
    assert empty_report.n_newly_labeled == 0
    assert empty_report.checkpoint_paths == []
    assert len(kept_pool) == len(splits.init_train)
    assert len(kept_committee) == len(init_committee)


@pytest.mark.milestone6_todo
def test_active_learning_loop_blocks_oracle_leakage_into_frozen_test(
    tmp_path: Path,
) -> None:
    splits = _build_mock_splits()
    bad_oracle = _MockOracle(
        inject_leaking_split_group=str(splits.frozen_test[0].info["split_group"])
    )
    loop = ActiveLearningLoop(
        sampler=_MockSampler(n_candidates=4, n_informative=2),
        selector=RandomSelector(seed=42),
        oracle=bad_oracle,
        trainer=_MockCommitteeTrainer(committee_size=2),
        evaluator=StandardBenchmarkEvaluator(split_name="frozen_test"),
        backend_loader=_mock_backend_loader,
        budget_per_round=2,
        n_rounds=1,
    )
    init_committee = [
        _MockCommitteeBackend(0.5, np.array([0.6, -0.4, 0.3]), name="init_m0"),
        _MockCommitteeBackend(0.5, np.array([-0.6, 0.4, -0.3]), name="init_m1"),
    ]
    with pytest.raises(DataLeakageError, match="split_group"):
        loop.run_single_round(
            1,
            round_dir=tmp_path / "round_leak",
            committee=init_committee,
            labeled_pool=splits.init_train,
            val_frames=splits.val,
            test_frames=splits.frozen_test,
            seed_structures=splits.seed_structures,
        )


@pytest.mark.milestone6_todo
def test_run_al_vs_random_benchmark_end_to_end_controlled_comparison(
    tmp_path: Path,
) -> None:
    splits = _build_mock_splits()
    comp = run_al_vs_random_benchmark(
        work_dir=tmp_path / "exp",
        splits=splits,
        sampler=_MockSampler(n_candidates=12, n_informative=3),
        window_fps_selector=WindowFPSSelector(low_threshold_ev_ang=0.05, high_threshold_ev_ang=5.0),
        random_selector=RandomSelector(seed=42),
        oracle=_MockOracle(),
        trainer=_MockCommitteeTrainer(committee_size=2),
        evaluator=StandardBenchmarkEvaluator(split_name="frozen_test"),
        backend_loader=_mock_backend_loader,
        budget_per_round=3,
        n_rounds=2,
        make_plot=True,
    )
    assert comp.summary_json.is_file()
    assert comp.plot_path is not None and comp.plot_path.is_file()
    assert comp.al_result.learning_curve_csv.is_file()
    assert comp.random_result.learning_curve_csv.is_file()

    al_curve = comp.al_result.learning_curve_records
    rnd_curve = comp.random_result.learning_curve_records
    assert len(al_curve) == 3  # Round 0, Round 1, Round 2
    assert len(rnd_curve) == 3
    assert al_curve[0]["force_rmse_mev_ang"] == pytest.approx(rnd_curve[0]["force_rmse_mev_ang"])
    assert [r["n_labeled_total"] for r in al_curve] == [r["n_labeled_total"] for r in rnd_curve]
    assert al_curve[-1]["force_rmse_mev_ang"] < rnd_curve[-1]["force_rmse_mev_ang"]
