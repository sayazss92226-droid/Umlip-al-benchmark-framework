"""MACE foundation-model fine-tuning trainer implementing ModelTrainer."""

from __future__ import annotations

import json  # noqa: F401 - used in parse_mace_val_metrics TODO
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    BackendConfig,
    DataContractConfig,
    TrainResult,
    TrainerConfig,
    UQConfig,
    read_extxyz,
    write_extxyz,
)
from umlip_al_bench.trainers.replay import build_replay_training_set


def _resolve_mace_run_train(mace_bin: str | Path | None = None) -> str:
    """Locate the `mace_run_train` executable in the active Python environment."""
    if mace_bin is not None:
        return str(mace_bin)
    sibling = Path(sys.executable).parent / "mace_run_train"
    if sibling.exists():
        return str(sibling)
    found = shutil.which("mace_run_train")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate 'mace_run_train' executable in active environment or PATH."
    )


def _locate_finetuned_model(model_dir: Path, run_name: str) -> Path:
    """Locate the primary saved `.model` artifact produced by `mace_run_train`."""
    for pattern in (
        f"{run_name}*_stagetwo.model",
        f"{run_name}*_swa.model",
    ):
        matches = sorted(model_dir.glob(pattern))
        if matches:
            return matches[-1]

    exact = model_dir / f"{run_name}.model"
    if exact.exists():
        return exact

    non_compiled = [
        p
        for p in sorted(model_dir.glob("*.model"), key=lambda p: p.stat().st_mtime)
        if not p.name.endswith("_compiled.model")
    ]
    if non_compiled:
        return non_compiled[-1]

    any_models = sorted(model_dir.glob("*.model"), key=lambda p: p.stat().st_mtime)
    if any_models:
        return any_models[-1]

    raise FileNotFoundError(f"No fine-tuned .model artifact found in {model_dir}.")


def build_mace_train_command(
    *,
    mace_bin: str,
    run_name: str,
    train_file: Path,
    valid_file: Path,
    work_dir: Path,
    foundation_model: str | Path,
    max_epochs: int,
    learning_rate: float,
    batch_size: int,
    seed: int,
    device: str = "cuda",
    default_dtype: str = "float32",
    energy_key: str = REF_ENERGY_KEY,
    forces_key: str = REF_FORCES_KEY,
    energy_weight: float = 10.0,
    forces_weight: float = 100.0,
) -> list[str]:
    """Build the CLI argument list for single-head `mace_run_train` fine-tuning."""
    if max_epochs < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("one of `max_epochs`, `batch_size`, `learning_rate` can be invalid")
    return [
        str(mace_bin),
        "--name", run_name,
        "--foundation_model", str(foundation_model),
        "--multiheads_finetuning=False",
        "--train_file", str(train_file),
        "--valid_file", str(valid_file),
        "--energy_key", energy_key,
        "--forces_key", forces_key,
        "--E0s", "average",
        "--device", device,
        "--default_dtype", default_dtype,
        "--max_num_epochs", str(int(max_epochs)),
        "--batch_size", str(int(batch_size)),
        "--valid_batch_size", str(int(batch_size)),
        "--lr",str(float(learning_rate)),
        "--energy_weight", str(float(energy_weight)),
        "--forces_weight", str(float(forces_weight)),
        "--eval_interval", "1",
        "--seed", str(int(seed)),
        "--work_dir", str(work_dir),
        "--model_dir", str(work_dir / "models"),
        "--checkpoints_dir", str(work_dir / "checkpoints"),
        "--results_dir", str(work_dir / "results"),
        "--log_dir", str(work_dir / "logs")
    ]



def parse_mace_val_metrics(results_dir: Path, run_name: str) -> dict[str, float]:
    """Parse MACE JSONL `*_train.txt` logs and return the best validation epoch metrics."""
    matches = sorted(results_dir.glob(f"{run_name}*_train.txt"))
    if not matches:
        matches = sorted(results_dir.glob("*_train.txt"))
    if not matches:
        return {}
    eval_records: list[dict] = []
    with matches[0].open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()  # 去掉末尾的 \n 和首尾空格
            if not line:  # 空行跳过
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("mode") == "eval" and rec.get("loss") is not None:
                eval_records.append(rec)
    if not eval_records:
        return {}
    best = min(eval_records, key=lambda r: float(r["loss"]))
    return {
        "best_val_loss": float(best["loss"]),
        "best_epoch": float(best.get("epoch", 0)),
        "best_val_rmse_e_mev_atom": float(best.get("rmse_e_per_atom", 0.0)) * 1000.0,
        "best_val_rmse_f_mev_ang": float(best.get("rmse_f", 0.0)) * 1000.0,
    }



class MACEFinetuneTrainer:
    """ModelTrainer fine-tuning single or committee MACE potentials with Experience Replay."""

    def __init__(
        self,
        *,
        foundation_model: str | Path = "small",
        committee_size: int = 1,
        max_epochs: int = 30,
        learning_rate: float = 1e-3,
        batch_size: int = 4,
        replay_ratio: float = 0.25,
        energy_weight: float = 10.0,
        forces_weight: float = 100.0,
        device: str = "cuda",
        default_dtype: str = "float32",
        energy_key: str = REF_ENERGY_KEY,
        forces_key: str = REF_FORCES_KEY,
        seed: int = 42,
        min_distance_ang: float | None = 0.8,
        hash_decimals: int = 4,
        mace_bin: str | Path | None = None,
        command_runner: Callable[[Sequence[str], Path], None] | None = None,
        trainer_name: str = "mace_finetune",
    ) -> None:
        if committee_size < 1:
            raise ValueError(f"committee_size must be >= 1, got {committee_size}.")
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be >= 1, got {max_epochs}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if learning_rate <= 0.0:
            raise ValueError(f"learning_rate must be > 0, got {learning_rate}.")
        if not (0.0 <= replay_ratio <= 1.0):
            raise ValueError(f"replay_ratio must be in [0, 1], got {replay_ratio}.")

        self._foundation_model = str(foundation_model)
        self._committee_size = int(committee_size)
        self._max_epochs = int(max_epochs)
        self._learning_rate = float(learning_rate)
        self._batch_size = int(batch_size)
        self._replay_ratio = float(replay_ratio)
        self._energy_weight = float(energy_weight)
        self._forces_weight = float(forces_weight)
        self._device = device
        self._default_dtype = default_dtype
        self._energy_key = energy_key
        self._forces_key = forces_key
        self._seed = int(seed)
        self._min_distance_ang = min_distance_ang
        self._hash_decimals = int(hash_decimals)
        self._mace_bin = mace_bin
        self._command_runner = command_runner
        self._name = trainer_name

    @classmethod
    def from_config(
        cls,
        trainer_cfg: TrainerConfig,
        backend_cfg: BackendConfig | None = None,
        uq_cfg: UQConfig | None = None,
        data_cfg: DataContractConfig | None = None,
    ) -> MACEFinetuneTrainer:
        """Instantiate MACEFinetuneTrainer from validated configuration objects."""
        if trainer_cfg.kind != "mace_finetune":
            raise ValueError(
                f"MACEFinetuneTrainer requires trainer_cfg.kind == 'mace_finetune', "
                f"got {trainer_cfg.kind!r}."
            )
        foundation = backend_cfg.model_name_or_path if backend_cfg is not None else "small"
        device = backend_cfg.device if backend_cfg is not None else "cuda"
        dtype = backend_cfg.default_dtype if backend_cfg is not None else "float32"
        committee_size = uq_cfg.committee_size if uq_cfg is not None else 1
        energy_key = data_cfg.energy_key if data_cfg is not None else REF_ENERGY_KEY
        forces_key = data_cfg.forces_key if data_cfg is not None else REF_FORCES_KEY
        min_dist = data_cfg.min_interatomic_distance_ang if data_cfg is not None else 0.8
        hash_dec = data_cfg.geom_hash_decimals if data_cfg is not None else 4

        return cls(
            foundation_model=foundation,
            committee_size=committee_size,
            max_epochs=trainer_cfg.max_epochs,
            learning_rate=trainer_cfg.learning_rate,
            batch_size=trainer_cfg.batch_size,
            replay_ratio=trainer_cfg.replay_ratio,
            device=device,
            default_dtype=dtype,
            energy_key=energy_key,
            forces_key=forces_key,
            seed=trainer_cfg.seed,
            min_distance_ang=min_dist,
            hash_decimals=hash_dec,
        )

    @property
    def name(self) -> str:
        return self._name

    def _run_command(self, cmd: Sequence[str], work_dir: Path) -> None:
        if self._command_runner is not None:
            self._command_runner(cmd, work_dir)
            return
        subprocess.run(list(cmd), cwd=str(work_dir), check=True)

    def train(
        self,
        train_path: Path,
        val_path: Path,
        output_dir: Path,
        init_checkpoint: Path | None = None,
        replay_path: Path | None = None,
        al_round: int = 0,
    ) -> TrainResult:
        """Fine-tune all committee members with Experience Replay and anti-leakage checks."""
        if isinstance(al_round, bool) or al_round < 0:
            raise ValueError(f"al_round must be a non-negative integer, got {al_round!r}.")

        new_frames = read_extxyz(
            train_path,
            validate=True,
            require_labels=True,
            require_provenance=False,
            min_distance_ang=self._min_distance_ang,
        )
        val_frames = read_extxyz(
            val_path,
            validate=True,
            require_labels=True,
            require_provenance=False,
            min_distance_ang=self._min_distance_ang,
        )
        replay_frames = (
            read_extxyz(
                replay_path,
                validate=True,
                require_labels=True,
                require_provenance=False,
                min_distance_ang=self._min_distance_ang,
            )
            if replay_path is not None
            else None
        )

        mace_exe = _resolve_mace_run_train(self._mace_bin)
        foundation = (
            str(Path(init_checkpoint).resolve())
            if init_checkpoint is not None
            else self._foundation_model
        )
        out_root = Path(output_dir).resolve()
        resolved_val_path = Path(val_path).resolve()
        out_root.mkdir(parents=True, exist_ok=True)

        checkpoints: list[Path] = []
        member_losses: list[float] = []
        member_e_rmse: list[float] = []
        member_f_rmse: list[float] = []

        for member_idx in range(self._committee_size):
            member_dir = out_root / f"member_{member_idx:02d}"
            for sub in ("models", "checkpoints", "results", "logs"):
                (member_dir / sub).mkdir(parents=True, exist_ok=True)

            member_seed = self._seed + 1000 * al_round + member_idx
            member_rng = np.random.default_rng(
                np.random.SeedSequence([self._seed, al_round, member_idx])
            )
            mixed_frames = build_replay_training_set(
                new_frames,
                replay_frames,
                val_frames=val_frames,
                replay_ratio=self._replay_ratio,
                rng=member_rng,
                hash_decimals=self._hash_decimals,
            )
            mixed_train_path = write_extxyz(
                member_dir / "train_mixed.extxyz",
                mixed_frames,
                validate=True,
                require_labels=True,
                require_provenance=False,
                min_distance_ang=self._min_distance_ang,
            )

            run_name = f"al_r{al_round:02d}_m{member_idx:02d}"
            effective_bs = min(self._batch_size, len(mixed_frames))
            cmd = build_mace_train_command(
                mace_bin=mace_exe,
                run_name=run_name,
                train_file=mixed_train_path,
                valid_file=resolved_val_path,
                work_dir=member_dir,
                foundation_model=foundation,
                max_epochs=self._max_epochs,
                learning_rate=self._learning_rate,
                batch_size=effective_bs,
                seed=member_seed,
                device=self._device,
                default_dtype=self._default_dtype,
                energy_key=self._energy_key,
                forces_key=self._forces_key,
                energy_weight=self._energy_weight,
                forces_weight=self._forces_weight,
            )
            self._run_command(cmd, member_dir)

            ckpt = _locate_finetuned_model(member_dir / "models", run_name)
            checkpoints.append(ckpt)

            parsed: dict[str, Any] = parse_mace_val_metrics(member_dir / "results", run_name)
            if "best_val_loss" in parsed:
                member_losses.append(float(parsed["best_val_loss"]))
            if "best_val_rmse_e_mev_atom" in parsed:
                member_e_rmse.append(float(parsed["best_val_rmse_e_mev_atom"]))
            if "best_val_rmse_f_mev_ang" in parsed:
                member_f_rmse.append(float(parsed["best_val_rmse_f_mev_ang"]))

        best_val_loss = float(min(member_losses)) if member_losses else None
        metrics: dict[str, float] = {
            "al_round": float(al_round),
            "committee_size": float(self._committee_size),
        }
        if member_losses:
            metrics["mean_val_loss"] = float(np.mean(member_losses))
        if member_e_rmse:
            metrics["mean_val_rmse_e_mev_atom"] = float(np.mean(member_e_rmse))
        if member_f_rmse:
            metrics["mean_val_rmse_f_mev_ang"] = float(np.mean(member_f_rmse))

        return TrainResult(
            checkpoint_paths=checkpoints,
            best_val_loss=best_val_loss,
            metrics=metrics,
        )
