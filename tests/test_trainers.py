"""Unit and RTX 5080 closed-loop tests for Milestone 4 trainers and Experience Replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    BackendConfig,
    DataContractConfig,
    DataLeakageError,
    ModelTrainer,
    PotentialBackend,
    TrainerConfig,
    UQConfig,
    write_extxyz,
)
from umlip_al_bench.oracles import TeacherMLIPOracle
from umlip_al_bench.samplers import apply_strain, make_fcc_bulk_seed, make_vacancy_seed
from umlip_al_bench.trainers import (
    MACEFinetuneTrainer,
    build_mace_train_command,
    build_replay_training_set,
    parse_mace_val_metrics,
)
from umlip_al_bench.trainers.mace_trainer import _locate_finetuned_model


def _make_labeled_frame(
    *,
    frame_id: str,
    split_group: str,
    a: float = 3.6,
    disp: float = 0.0,
    al_round: int = 0,
) -> Atoms:
    atoms = bulk("Cu", "fcc", a=a).repeat((2, 2, 2))
    atoms.positions[0, 0] += disp
    atoms.info[REF_ENERGY_KEY] = -28.0 + disp
    atoms.arrays[REF_FORCES_KEY] = np.full((len(atoms), 3), 0.01 * (1.0 + disp), dtype=np.float64)
    atoms.info["frame_id"] = frame_id
    atoms.info["config_type"] = "cu_bulk"
    atoms.info["split_group"] = split_group
    atoms.info["al_round"] = al_round
    return atoms


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_mace_trainer_protocol_conformance_and_from_config() -> None:
    trainer = MACEFinetuneTrainer.from_config(
        TrainerConfig(kind="mace_finetune", max_epochs=5, batch_size=2, replay_ratio=0.3),
        BackendConfig(kind="mace", model_name_or_path="small", device="cpu"),
        UQConfig(kind="qbc_committee", committee_size=3),
        DataContractConfig(),
    )
    assert isinstance(trainer, ModelTrainer)
    assert trainer.name == "mace_finetune"

    with pytest.raises(ValueError, match="kind == 'mace_finetune'"):
        MACEFinetuneTrainer.from_config(TrainerConfig(kind="chgnet_trainer"))


def test_locate_finetuned_model_prefers_swa_and_exact_match(tmp_path: Path) -> None:
    mdir = tmp_path / "models"
    mdir.mkdir()
    with pytest.raises(FileNotFoundError, match="No fine-tuned"):
        _locate_finetuned_model(mdir, "run0")

    compiled = mdir / "run0_compiled.model"
    exact = mdir / "run0.model"
    swa = mdir / "run0_swa.model"
    compiled.write_text("compiled", encoding="utf-8")
    exact.write_text("exact", encoding="utf-8")
    assert _locate_finetuned_model(mdir, "run0") == exact

    swa.write_text("swa", encoding="utf-8")
    assert _locate_finetuned_model(mdir, "run0") == swa


def test_mace_trainer_rejects_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError, match="committee_size"):
        MACEFinetuneTrainer(committee_size=0)
    with pytest.raises(ValueError, match="max_epochs"):
        MACEFinetuneTrainer(max_epochs=0)
    with pytest.raises(ValueError, match="replay_ratio"):
        MACEFinetuneTrainer(replay_ratio=1.5)


# ---------------------------------------------------------------------------
# Milestone 4 User # TODO Tests (must fail with NotImplementedError initially)
# ---------------------------------------------------------------------------


@pytest.mark.milestone4_todo
def test_build_replay_training_set_ratios_dedup_and_reproducibility() -> None:
    new_frames = [
        _make_labeled_frame(frame_id=f"new_{i}", split_group="grp_new", a=3.60 + 0.02 * i)
        for i in range(3)
    ]
    # Include 1 duplicate geometry matching new_0 and 4 distinct replay frames
    replay_frames = [
        _make_labeled_frame(frame_id="hist_dup", split_group="grp_old", a=3.60),
        *[
            _make_labeled_frame(frame_id=f"hist_{j}", split_group="grp_old", a=3.70 + 0.02 * j)
            for j in range(4)
        ],
    ]

    # replay_ratio=0.0 -> only new_frames
    only_new = build_replay_training_set(new_frames, replay_frames, replay_ratio=0.0)
    assert len(only_new) == 3

    # replay_ratio=0.25 with 3 new frames -> round(3 * 0.25 / 0.75) = 1 replay frame -> 4 total
    mix_a = build_replay_training_set(
        new_frames, replay_frames, replay_ratio=0.25, rng=np.random.default_rng(7)
    )
    mix_b = build_replay_training_set(
        new_frames, replay_frames, replay_ratio=0.25, rng=np.random.default_rng(7)
    )
    assert len(mix_a) == 4
    assert [f.info["frame_id"] for f in mix_a] == [f.info["frame_id"] for f in mix_b]
    assert "hist_dup" not in {f.info["frame_id"] for f in mix_a}


@pytest.mark.milestone4_todo
def test_build_replay_training_set_blocks_train_val_leakage() -> None:
    new_frames = [_make_labeled_frame(frame_id="tr_0", split_group="shared_grp", a=3.6)]
    val_frames = [_make_labeled_frame(frame_id="va_0", split_group="shared_grp", a=3.8)]

    with pytest.raises(DataLeakageError, match="split_group"):
        build_replay_training_set(new_frames, None, val_frames=val_frames, replay_ratio=0.25)


@pytest.mark.milestone4_todo
def test_build_mace_train_command_contains_required_flags(tmp_path: Path) -> None:
    cmd = build_mace_train_command(
        mace_bin="/usr/bin/mace_run_train",
        run_name="al_r01_m00",
        train_file=tmp_path / "train.extxyz",
        valid_file=tmp_path / "val.extxyz",
        work_dir=tmp_path / "work",
        foundation_model="small",
        max_epochs=10,
        learning_rate=5e-4,
        batch_size=4,
        seed=1042,
        device="cuda",
        default_dtype="float32",
    )
    assert cmd[0] == "/usr/bin/mace_run_train"
    joined = " ".join(cmd)
    for flag in (
        "--name al_r01_m00",
        "--foundation_model small",
        "--multiheads_finetuning=False",
        "--energy_key REF_energy",
        "--forces_key REF_forces",
        "--E0s average",
        "--max_num_epochs 10",
        "--seed 1042",
    ):
        assert flag in joined

    with pytest.raises(ValueError):
        build_mace_train_command(
            mace_bin="mace_run_train",
            run_name="bad",
            train_file=tmp_path / "t.extxyz",
            valid_file=tmp_path / "v.extxyz",
            work_dir=tmp_path,
            foundation_model="small",
            max_epochs=0,
            learning_rate=1e-3,
            batch_size=2,
            seed=1,
        )


@pytest.mark.milestone4_todo
def test_parse_mace_val_metrics_selects_lowest_val_loss_epoch(tmp_path: Path) -> None:
    assert parse_mace_val_metrics(tmp_path, "missing_run") == {}

    log_file = tmp_path / "al_r00_m00_run-42_train.txt"
    records = [
        {"mode": "train", "epoch": 0, "loss": 0.50},
        {"mode": "eval", "epoch": 0, "loss": 0.40, "rmse_e_per_atom": 0.020, "rmse_f": 0.150},
        {"mode": "eval", "epoch": 1, "loss": 0.18, "rmse_e_per_atom": 0.008, "rmse_f": 0.075},
        {"mode": "eval", "epoch": 2, "loss": 0.22, "rmse_e_per_atom": 0.010, "rmse_f": 0.090},
    ]
    log_file.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n{broken json line\n",
        encoding="utf-8",
    )

    metrics = parse_mace_val_metrics(tmp_path, "al_r00_m00")
    assert metrics["best_val_loss"] == pytest.approx(0.18)
    assert metrics["best_epoch"] == pytest.approx(1.0)
    assert metrics["best_val_rmse_e_mev_atom"] == pytest.approx(8.0)
    assert metrics["best_val_rmse_f_mev_ang"] == pytest.approx(75.0)


@pytest.mark.milestone4_todo
def test_mace_finetune_trainer_committee_end_to_end_with_mock_runner(tmp_path: Path) -> None:
    train_frames = [
        _make_labeled_frame(frame_id=f"new_{i}", split_group=f"g_new_{i}", a=3.55 + 0.02 * i)
        for i in range(4)
    ]
    replay_frames = [
        _make_labeled_frame(frame_id=f"rep_{i}", split_group=f"g_rep_{i}", a=3.70 + 0.02 * i)
        for i in range(4)
    ]
    val_frames = [
        _make_labeled_frame(frame_id=f"val_{i}", split_group=f"g_val_{i}", a=3.85 + 0.02 * i)
        for i in range(2)
    ]

    train_path = write_extxyz(tmp_path / "new.extxyz", train_frames)
    replay_path = write_extxyz(tmp_path / "replay.extxyz", replay_frames)
    val_path = write_extxyz(tmp_path / "val.extxyz", val_frames)

    seen_seeds: list[str] = []

    def _fake_runner(cmd: Sequence[str], work_dir: Path) -> None:
        cmd_list = list(cmd)
        run_name = cmd_list[cmd_list.index("--name") + 1]
        seed_val = cmd_list[cmd_list.index("--seed") + 1]
        seen_seeds.append(seed_val)
        (work_dir / "models" / f"{run_name}.model").write_text("dummy", encoding="utf-8")
        (work_dir / "results" / f"{run_name}_train.txt").write_text(
            json.dumps({"mode": "eval", "epoch": 0, "loss": 0.12, "rmse_e_per_atom": 0.005, "rmse_f": 0.04})
            + "\n",
            encoding="utf-8",
        )

    trainer = MACEFinetuneTrainer(
        foundation_model="small",
        committee_size=3,
        max_epochs=2,
        batch_size=2,
        replay_ratio=0.33,
        seed=42,
        mace_bin="mock_mace_run_train",
        command_runner=_fake_runner,
    )
    res = trainer.train(
        train_path=train_path,
        val_path=val_path,
        output_dir=tmp_path / "round_1",
        replay_path=replay_path,
        al_round=1,
    )
    assert len(res.checkpoint_paths) == 3
    assert all(p.is_file() for p in res.checkpoint_paths)
    assert len(set(seen_seeds)) == 3
    assert res.best_val_loss == pytest.approx(0.12)
    assert res.metrics["committee_size"] == pytest.approx(3.0)


@pytest.mark.milestone4_todo
def test_mace_finetune_trainer_real_rtx5080_2epoch_closed_loop(tmp_path: Path) -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    teacher_backend = MACEBackend("small", device=device, default_dtype="float32")
    oracle = TeacherMLIPOracle(teacher_backend, min_distance_ang=0.8)

    # Disjoint split_groups and distinct geometries for train vs val
    raw_train = []
    for i, eps in enumerate((-0.03, -0.01, 0.01, 0.03)):
        f = apply_strain(make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2)), eps)
        f.positions[0, 0] += 0.05 * (i + 1)
        f.info["frame_id"] = f"ft_tr_{i}"
        f.info["config_type"] = "cu_bulk"
        f.info["split_group"] = f"grp_tr_{i}"
        f.info["al_round"] = 0
        raw_train.append(f)

    raw_val = []
    for j, eps in enumerate((-0.02, 0.02)):
        v = apply_strain(make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2)), eps)
        v.positions[1, 1] += 0.04 * (j + 1)
        v.info["frame_id"] = f"ft_va_{j}"
        v.info["config_type"] = "cu_vacancy"
        v.info["split_group"] = f"grp_va_{j}"
        v.info["al_round"] = 0
        raw_val.append(v)

    train_path = write_extxyz(tmp_path / "train.extxyz", oracle.label(raw_train))
    val_path = write_extxyz(tmp_path / "val.extxyz", oracle.label(raw_val))

    trainer = MACEFinetuneTrainer(
        foundation_model="small",
        committee_size=1,
        max_epochs=2,
        learning_rate=1e-3,
        batch_size=2,
        replay_ratio=0.0,
        device=device,
        default_dtype="float32",
        seed=42,
    )
    res = trainer.train(
        train_path=train_path,
        val_path=val_path,
        output_dir=tmp_path / "ft_out",
        al_round=0,
    )
    assert len(res.checkpoint_paths) == 1
    ckpt = res.checkpoint_paths[0]
    assert ckpt.is_file()
    assert res.best_val_loss is not None and np.isfinite(res.best_val_loss)

    # Verify M4 -> M1 closed-loop: fine-tuned checkpoint loads cleanly into MACEBackend
    student_next = MACEBackend(ckpt, device=device, default_dtype="float32")
    assert isinstance(student_next, PotentialBackend)
    pred = student_next.predict(raw_val[0])
    assert np.isfinite(pred.energy)
    assert pred.forces.shape == (len(raw_val[0]), 3)
