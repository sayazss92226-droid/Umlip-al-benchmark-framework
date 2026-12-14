"""Accuracy metrics and UQ calibration statistics for benchmark evaluation."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from ase import Atoms, units  # noqa: F401 - units.GPa used in compute_error_metrics TODO
from scipy.stats import spearmanr  # noqa: F401 - used in compute_uq_spearman_rho TODO

from umlip_al_bench.contracts import (
    REF_ENERGY_KEY,
    REF_FORCES_KEY,
    REF_STRESS_KEY,
    PredictionResult,
    UQScore,
)


def compute_error_metrics(
    frames: Sequence[Atoms],
    predictions: Sequence[PredictionResult],
    *,
    energy_key: str = REF_ENERGY_KEY,
    forces_key: str = REF_FORCES_KEY,
    stress_key: str = REF_STRESS_KEY,
) -> dict[str, float | None]:
    """Compute energy (meV/atom), force (meV/Ang), and 3D stress (GPa) error metrics."""
    e_err: list[float] =[]
    s_err_: list =[]
    f_err_: list =[]
    if len(frames) <= 0 or len(frames) != len(predictions):
        raise ValueError("len(frames) must equal len(predictions) or more than 0")
    for frame, pred in zip(frames, predictions):
        n_atoms = len(frame)
        e_err.append ((float(pred.energy) / n_atoms - float(frame.info[energy_key]) / n_atoms) * 1000.0)
        f_ref = np.asarray(frame.arrays[forces_key], dtype=np.float64)
        f_pred = np.asarray(pred.forces, dtype=np.float64)
        if np.shape(f_ref)==(n_atoms, 3) and np.shape(f_pred)==(n_atoms, 3):
            f_err_.append((f_pred - f_ref).reshape(-1) * 1000.0)
        else:
            raise ValueError("force_matrix has wrong dims")
        if stress_key in frame.info and frame.info[stress_key] is not None and pred.stress is not None:
            s_ref=np.asarray(frame.info[stress_key], dtype=np.float64)
            s_pred=np.asarray(pred.stress, dtype=np.float64)
            if np.shape(s_ref)==(6,) and np.shape(s_pred)==(6,):
                s_err_.append( np.abs(s_pred - s_ref) / units.GPa)
            else: raise ValueError("stress_key has wrong dims")
    f_err=np.concatenate(f_err_, axis=0)
    if s_err_:
        s_err=np.concatenate(s_err_, axis=0)
    else:
        s_err=None

    return {
           "energy_mae_mev_atom": float(np.mean(np.abs(e_err))),
           "energy_rmse_mev_atom": float(np.sqrt(np.mean(np.square(e_err)))),
           "force_mae_mev_ang": float(np.mean(np.abs(f_err))),
           "force_rmse_mev_ang": float(np.sqrt(np.mean(f_err ** 2))),
           "stress_mae_gpa": float(np.mean(np.abs(s_err))) if s_err_ else None,
       }









def compute_uq_spearman_rho(
    frames: Sequence[Atoms],
    predictions: Sequence[PredictionResult],
    uq_scores: Sequence[UQScore],
    *,
    forces_key: str = REF_FORCES_KEY,
    aggregation: str = "max_force_std",
) -> float | None:
    """Compute Spearman rank correlation between predicted UQ and true force error."""
    u_list:list [float] = []
    e_list:list [float] = []
    if len(frames) != len(predictions) or len(frames) != len(uq_scores) or len(predictions) != len(uq_scores) or aggregation not in {"max_force_std", "mean_force_std"}:
        raise ValueError("frames and predictions and uq_scores must have same length, or aggregation error")
    if len(frames) < 2:
        return None
    for frame, prediction, uq_score in zip(frames, predictions, uq_scores):
        f_ref = np.asarray(frame.arrays[forces_key], dtype=np.float64)
        f_pred = np.asarray(prediction.forces, dtype=np.float64)
        n_atoms = len(frame)
        if np.shape(f_ref)!=(n_atoms, 3) or np.shape(f_pred)!=(n_atoms, 3):
            raise ValueError("force_matrix has wrong dims")
        atom_err = np.linalg.norm(f_pred - f_ref, axis=1)
        if aggregation == "max_force_std":
            u_val = float(uq_score.force_std_max)
            e_val = float(np.max(atom_err))
        else:
            u_val = float(uq_score.force_std_mean)
            e_val = float(np.mean(np.abs(atom_err)))
        u_list.append(u_val)
        e_list.append(e_val)
    u_arr = np.asarray(u_list, dtype=np.float64)
    e_arr = np.asarray(e_list, dtype=np.float64)
    if np.std(u_arr) <= 1e-15 or np.std(e_arr) <= 1e-15:
        return None
    else:
        rho = float(spearmanr(u_arr, e_arr).statistic)
        return rho



