"""Fast CPU-only mock closed-loop demo (< 5s, zero GPU/MACE weights required).

Demonstrates the full 9-layer protocol-driven architecture end-to-end:
  Splits & anti-leakage check -> Shared Round 0 -> StratifiedQuantileFPS vs Random
  -> Oracle labeling -> Replay training -> OOD frozen evaluation -> Summary & PNG.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
from ase import Atoms
from ase.build import bulk
from ase.calculators.emt import EMT

from umlip_al_bench.contracts import (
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
from umlip_al_bench.loop import BenchmarkSplits, run_al_vs_random_benchmark
from umlip_al_bench.selectors import RandomSelector, StratifiedQuantileFPSSelector


def _make_demo_frame(
    *,
    displacement: np.ndarray,
    config_type: str,
    frame_id: str,
    split_group: str,
    strain: float = 0.0,
) -> Atoms:
    atoms = bulk("Cu", "fcc", a=3.6 * (1.0 + strain)).repeat((2, 2, 2))
    atoms.positions = atoms.positions + displacement
    atoms.calc = None
    atoms.info["config_type"] = config_type
    atoms.info["frame_id"] = frame_id
    atoms.info["split_group"] = split_group
    return atoms


def _analytical_reference(atoms: Atoms) -> tuple[float, np.ndarray, np.ndarray]:
    ideal = bulk("Cu", "fcc", a=3.6).repeat((2, 2, 2))
    disp = np.asarray(atoms.positions, dtype=np.float64) - np.asarray(
        ideal.positions, dtype=np.float64
    )
    k = np.array([1.2, 0.9, 0.6], dtype=np.float64)
    forces = -k[None, :] * disp
    energy = float(0.5 * np.sum(k[None, :] * disp * disp))
    stress = np.array([0.01, 0.01, 0.01, 0.0, 0.0, 0.0], dtype=np.float64)
    return energy, forces, stress


class _MockPotentialBackend:
    """Analytical surrogate potential whose residual & committee disagreement shrink with informative data."""

    def __init__(self, gain: float, bias_vec: np.ndarray, name: str) -> None:
        self._gain = float(gain)
        self._bias_vec = np.asarray(bias_vec, dtype=np.float64)
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def predict(self, atoms: Atoms) -> PredictionResult:
        e_true, f_true, stress = _analytical_reference(atoms)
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
        strain_feat = np.full((len(atoms), 1), float(np.linalg.norm(atoms.cell.array)), dtype=np.float64)
        return np.hstack([pos, strain_feat])

    def as_ase_calculator(self) -> EMT:
        return EMT()


class _MockStressSampler:
    """Generates a mixed candidate pool across bulk, slab, and high-strain defect families."""

    @property
    def name(self) -> str:
        return "mock_stress_sampler"

    def sample(
        self,
        seed_structures: Sequence[Atoms],
        backend: PotentialBackend,
        al_round: int,
    ) -> list[Atoms]:
        rng = np.random.default_rng(2026 + al_round)
        n_atoms = len(seed_structures[0])
        specs = [
            ("demo_bulk", 0.02, 0.00, 12),
            ("demo_slab", 0.14, 0.02, 12),
            ("demo_defect", 0.35, 0.05, 12),
        ]
        frames: list[Atoms] = []
        idx = 0
        for cfg_prefix, scale, strain, count in specs:
            for _ in range(count):
                disp = rng.normal(scale=scale, size=(n_atoms, 3))
                frames.append(
                    _make_demo_frame(
                        displacement=disp,
                        config_type=f"{cfg_prefix}_md_T600",
                        frame_id=f"cand_r{al_round}_{idx:02d}",
                        split_group=f"traj_r{al_round}_{cfg_prefix}",
                        strain=strain,
                    )
                )
                idx += 1
        return frames


class _MockReferenceOracle:
    @property
    def name(self) -> str:
        return "mock_analytical_oracle"

    def label(self, frames: Sequence[Atoms]) -> list[Atoms]:
        out: list[Atoms] = []
        for frame in frames:
            e, f, s = _analytical_reference(frame)
            copy = frame.copy()
            copy.info[REF_ENERGY_KEY] = e
            copy.arrays[REF_FORCES_KEY] = f
            copy.info[REF_STRESS_KEY] = s
            out.append(
                sanitize_atoms_for_storage(
                    copy,
                    oracle_name=self.name,
                    attach_geom_hash=True,
                    hash_decimals=4,
                )
            )
        return out


class _MockCommitteeTrainer:
    """Writes lightweight JSON checkpoints improving fastest when diverse high-distortion frames are labeled."""

    def __init__(self, committee_size: int = 3) -> None:
        self._committee_size = committee_size

    @property
    def name(self) -> str:
        return "mock_committee_trainer"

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
        high_info = sum(
            1 for f in all_seen if abs(float(f.cell.lengths()[0]) - ideal_len) > 0.05
        )
        base_gain = max(0.04, 0.55 / (1.0 + 0.05 * len(all_seen) + 0.45 * high_info))

        ckpts: list[Path] = []
        biases = [
            [0.6, -0.4, 0.3],
            [-0.5, 0.5, -0.2],
            [0.1, 0.3, -0.6],
        ]
        for m_idx in range(self._committee_size):
            ckpt_path = output_dir / f"mock_member_{m_idx:02d}.json"
            payload = {
                "gain": base_gain * (1.0 + 0.20 * m_idx),
                "bias_vec": biases[m_idx % len(biases)],
                "name": f"mock_r{al_round}_m{m_idx}",
            }
            ckpt_path.write_text(json.dumps(payload), encoding="utf-8")
            ckpts.append(ckpt_path)

        return TrainResult(
            checkpoint_paths=ckpts,
            best_val_loss=base_gain,
            metrics={"mean_best_val_loss": base_gain, "n_train_seen": float(len(all_seen))},
        )


def _load_mock_backend(ckpt_path: Path) -> _MockPotentialBackend:
    data = json.loads(ckpt_path.read_text(encoding="utf-8"))
    return _MockPotentialBackend(
        gain=float(data["gain"]),
        bias_vec=np.asarray(data["bias_vec"], dtype=np.float64),
        name=str(data["name"]),
    )


def _build_demo_splits(oracle: _MockReferenceOracle) -> BenchmarkSplits:
    rng = np.random.default_rng(7)
    seed_frame = _make_demo_frame(
        displacement=np.zeros((8, 3)),
        config_type="demo_bulk",
        frame_id="seed_0",
        split_group="seed_0",
    )
    init_raw = [
        _make_demo_frame(
            displacement=rng.normal(scale=0.02, size=(8, 3)),
            config_type="demo_bulk",
            frame_id=f"init_{i}",
            split_group=f"init_sg_{i}",
        )
        for i in range(4)
    ]
    val_raw = [
        _make_demo_frame(
            displacement=rng.normal(scale=0.08, size=(8, 3)),
            config_type="demo_slab",
            frame_id=f"val_{i}",
            split_group=f"val_sg_{i}",
            strain=0.02,
        )
        for i in range(4)
    ]
    test_specs = [("demo_bulk", 0.05, 0.0), ("demo_slab", 0.16, 0.02), ("demo_defect", 0.35, 0.05)]
    test_raw = []
    for cfg_name, scale, strain in test_specs:
        for i in range(4):
            test_raw.append(
                _make_demo_frame(
                    displacement=rng.normal(scale=scale, size=(8, 3)),
                    config_type=cfg_name,
                    frame_id=f"test_{cfg_name}_{i}",
                    split_group=f"test_sg_{cfg_name}_{i}",
                    strain=strain,
                )
            )
    return BenchmarkSplits(
        init_train=oracle.label(init_raw),
        val=oracle.label(val_raw),
        frozen_test=oracle.label(test_raw),
        seed_structures=[seed_frame],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a fast CPU-only mock closed-loop AL vs Random demo."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/mock_demo"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--budget", type=int, default=6)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    oracle = _MockReferenceOracle()
    splits = _build_demo_splits(oracle)

    al_selector = StratifiedQuantileFPSSelector(
        top_uq_fraction=0.35,
        max_group_fraction=0.50,
        low_threshold_ev_ang=0.005,
        high_threshold_ev_ang=5.0,
        aggregation="mean_force_std",
    )
    random_selector = RandomSelector(seed=42)

    comp = run_al_vs_random_benchmark(
        work_dir=args.output_dir,
        splits=splits,
        sampler=_MockStressSampler(),
        window_fps_selector=al_selector,
        random_selector=random_selector,
        oracle=oracle,
        trainer=_MockCommitteeTrainer(committee_size=3),
        evaluator=StandardBenchmarkEvaluator(split_name="frozen_test"),
        backend_loader=_load_mock_backend,
        budget_per_round=args.budget,
        n_rounds=args.rounds,
        make_plot=True,
    )

    summary = json.loads(comp.summary_json.read_text(encoding="utf-8"))
    al_f = summary["window_fps_final"]["force_rmse_mev_ang"]
    rnd_f = summary["random_final"]["force_rmse_mev_ang"]
    red_pct = summary["force_rmse_reduction_vs_random_pct"]
    print(f"CPU mock demo complete. Summary: {comp.summary_json}")
    print(f"Learning curve plot: {comp.plot_path}")
    print(
        f"StratifiedQuantileFPS final Force RMSE: {al_f:.2f} meV/Ang | "
        f"Random final Force RMSE: {rnd_f:.2f} meV/Ang | "
        f"Reduction vs Random: {red_pct:.1f}%"
    )


if __name__ == "__main__":
    main()
