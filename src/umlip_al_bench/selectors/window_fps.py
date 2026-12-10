"""Dual-threshold uncertainty window + Farthest Point Sampling (FPS) frame selector."""

from __future__ import annotations

from typing import Sequence, Protocol

import numpy as np
from ase import Atoms
from ase.geometry import get_distances

from umlip_al_bench.contracts import (
    PotentialBackend,
    SelectionResult,
    SelectorConfig,
    UQConfig,
    UQScore,
)


def normalize_frame_descriptors(descriptors: np.ndarray) -> np.ndarray:
    """Validate `(M, D)` frame descriptor matrix and L2-normalize every row."""
    arr = np.asarray(descriptors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(
            f"Expected non-empty 2D descriptor matrix (M, D), got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Descriptor matrix contains NaN or Inf values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return arr / norms


def compute_frame_embeddings(
    frames: Sequence[Atoms],
    backend: PotentialBackend,
) -> np.ndarray:
    """Mean-pool per-atom backend descriptors into L2-normalized `(M, D)` frame vectors."""
    if len(frames) == 0:
        raise ValueError("Cannot compute frame embeddings for an empty frame sequence.")
    pooled = []
    for frame in frames:
        atom_desc = np.asarray(backend.get_descriptors(frame), dtype=np.float64)
        if atom_desc.ndim != 2 or atom_desc.shape[0] != len(frame):
            raise ValueError(
                f"Expected per-atom descriptors ({len(frame)}, D), got {atom_desc.shape}."
            )
        pooled.append(np.mean(atom_desc, axis=0))
    return normalize_frame_descriptors(np.vstack(pooled))


def _fallback_geometry_embeddings(frames: Sequence[Atoms]) -> np.ndarray:
    """Deterministic 8-D geometric summary embeddings when external descriptors are omitted."""
    rows: list[list[float]] = []
    for atoms in frames:
        n = len(atoms)
        if n >= 2:
            _, dist_mat = get_distances(
                atoms.positions, cell=atoms.cell, pbc=atoms.pbc
            )
            np.fill_diagonal(dist_mat, np.inf)
            nn_dists = np.min(dist_mat, axis=1)
            d_min = float(np.min(nn_dists))
            d_mean = float(np.mean(nn_dists))
            d_max = float(np.max(nn_dists))
            d_std = float(np.std(nn_dists))
        else:
            d_min = d_mean = d_max = 0.0
            d_std = 0.0

        vol = abs(float(np.linalg.det(np.asarray(atoms.cell.array, dtype=np.float64))))
        log_vol_atom = float(np.log1p(vol / max(n, 1)))
        mean_z = float(np.mean(atoms.get_atomic_numbers())) / 100.0
        n_pbc = float(np.sum(atoms.pbc)) / 3.0
        rows.append([d_min, d_mean, d_max, d_std, log_vol_atom, mean_z, n_pbc, float(n) / 100.0])

    return normalize_frame_descriptors(np.asarray(rows, dtype=np.float64))


def farthest_point_sampling(
    embeddings: np.ndarray,
    n_select: int,
    *,
    initial_index: int = 0,
    existing_embeddings: np.ndarray | None = None,
) -> list[int]:
    """Greedy Max-Min Farthest Point Sampling in normalized descriptor space.

    Requirements:
    1. Validate `embeddings.ndim == 2` and `n_select >= 0` (raise `ValueError` otherwise).
       If `len(embeddings) == 0` or `n_select == 0`, return `[]`.
    2. Set `target = min(int(n_select), len(embeddings))` and `emb = np.asarray(embeddings, dtype=np.float64)`.
    3. Initialize the running minimum distance vector `min_dist` of shape `(K,)`:
       - If `existing_embeddings is not None and len(existing_embeddings) > 0`:
         validate `existing_embeddings.ndim == 2` and matching feature dim `D`,
         compute the distance from every candidate in `emb` to its nearest neighbor
         in `existing_embeddings`, and choose `first = int(np.argmax(min_dist))`.
       - Otherwise: validate `0 <= initial_index < len(emb)`, set `first = int(initial_index)`,
         and initialize `min_dist = np.full(len(emb), np.inf, dtype=np.float64)`.
    4. Iteratively grow `selected = [first]` until `len(selected) == target`:
       - Update `min_dist = np.minimum(min_dist, np.linalg.norm(emb - emb[selected[-1]], axis=1))`.
       - Mask every index already in `selected` to `-np.inf` in `min_dist` so no index
         can ever be chosen twice (even when duplicate embeddings exist!).
       - Pick `next_idx = int(np.argmax(min_dist))` and append it to `selected`.
    5. Return `selected`.
    """
    if embeddings.ndim != 2 or n_select < 0:
        raise ValueError("param n_select must be >= 0 and embedding dim must be 2")
    if len(embeddings) == 0 or n_select == 0:
        return []
    target = min(int(n_select), len(embeddings))
    emb = np.asarray(embeddings, dtype=np.float64)
    if existing_embeddings is not None and len(existing_embeddings) > 0:
        if existing_embeddings.ndim !=2 or np.shape(existing_embeddings)[1] != np.shape(emb)[1]:
            raise ValueError("existing embeddings have different dimension as embeddings or dim error")
        else:
            diff = emb[:, None, :] - existing_embeddings[None, :, :]
            min_dist = np.min(np.linalg.norm(diff, axis=-1), axis=1)
            first = int(np.argmax(min_dist))
    elif 0 <= initial_index < len(emb):
        first = int(initial_index)
        min_dist = np.full(len(emb), np.inf, dtype=np.float64)
    else:
        raise ValueError("initial_index must bu smaller than K")
    selected = [first]
    while len(selected) < target:
        min_dist = np.minimum(min_dist, np.linalg.norm(emb - emb[selected[-1]], axis=1))
        min_dist[selected] = -np.inf
        next_idx = int(np.argmax(min_dist))
        selected.append(next_idx)
    return selected





class WindowFPSSelector:
    """Two-stage Active Learning selector: dual-threshold UQ window + FPS deduplication."""

    def __init__(
        self,
        *,
        low_threshold_ev_ang: float = 0.05,
        high_threshold_ev_ang: float = 0.80,
        aggregation: str = "max_force_std",
        selector_name: str = "window_fps",
    ) -> None:
        if not (0.0 <= low_threshold_ev_ang < high_threshold_ev_ang):
            raise ValueError(
                f"Require 0 <= low_threshold < high_threshold, got "
                f"low={low_threshold_ev_ang}, high={high_threshold_ev_ang}."
            )
        if aggregation not in {"max_force_std", "mean_force_std"}:
            raise ValueError(
                f"aggregation must be 'max_force_std' or 'mean_force_std', got {aggregation!r}."
            )
        self._low = float(low_threshold_ev_ang)
        self._high = float(high_threshold_ev_ang)
        self._aggregation = aggregation
        self._name = selector_name

    @classmethod
    def from_config(
        cls,
        selector_cfg: SelectorConfig,
        uq_cfg: UQConfig | None = None,
    ) -> WindowFPSSelector:
        """Instantiate WindowFPSSelector from validated SelectorConfig and optional UQConfig."""
        if selector_cfg.kind != "window_fps":
            raise ValueError(
                f"WindowFPSSelector requires selector_cfg.kind == 'window_fps', "
                f"got {selector_cfg.kind!r}."
            )
        aggregation = uq_cfg.aggregation if uq_cfg is not None else "max_force_std"
        return cls(
            low_threshold_ev_ang=selector_cfg.low_threshold_ev_ang,
            high_threshold_ev_ang=selector_cfg.high_threshold_ev_ang,
            aggregation=aggregation,
        )

    @property
    def name(self) -> str:
        return self._name

    def _get_scalar_uq(self, score: UQScore) -> float:
        if self._aggregation == "max_force_std":
            return float(score.force_std_max)
        return float(score.force_std_mean)

    def _prepare_embeddings(
        self,
        frames: Sequence[Atoms],
        descriptors: np.ndarray | None,
    ) -> np.ndarray:
        if descriptors is not None:
            if len(descriptors) != len(frames):
                raise ValueError(
                    f"Descriptor row count ({len(descriptors)}) does not match "
                    f"number of frames ({len(frames)})."
                )
            return normalize_frame_descriptors(descriptors)
        return _fallback_geometry_embeddings(frames)

    def select(
        self,
        frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore],
        budget: int,
        existing_pool: Sequence[Atoms] | None = None,
        descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        """Filter candidates by [low, high] UQ window, then diversify via FPS.

        Requirements:
        1. Validate `len(frames) == len(uq_scores)` and `budget >= 0`.
           If `len(frames) == 0` or `budget == 0`, return an empty `SelectionResult(selected_indices=[], strategy=self.name)`.
        2. Partition all candidate indices `0..len(frames)-1` using `val = self._get_scalar_uq(uq_scores[i])`:
           - `val < self._low`  -> `rejected_too_low`
           - `val > self._high` -> `rejected_too_high`
           - `self._low <= val <= self._high` -> `eligible`
        3. If `not eligible`: return `SelectionResult` with `selected_indices=[]` and the two
           rejection lists populated.
        4. If `len(eligible) <= budget`: sort `eligible` descending by scalar UQ score and
           return `SelectionResult` directly (no need for FPS truncation).
        5. Otherwise (`len(eligible) > budget`):
           - Compute `all_emb = self._prepare_embeddings(frames, descriptors)` and slice
             `elig_emb = all_emb[eligible]`.
           - Find the highest-UQ local index inside `eligible`:
             `init_local = int(np.argmax([self._get_scalar_uq(uq_scores[i]) for i in eligible]))`.
           - If `existing_pool` is non-empty and `descriptors is None`, compute
             `existing_emb = _fallback_geometry_embeddings(existing_pool)`; else `existing_emb = None`.
           - Run `local_picks = farthest_point_sampling(elig_emb, budget, initial_index=init_local, existing_embeddings=existing_emb)`.
           - Map local indices back to original candidate indices:
             `selected_indices = [eligible[j] for j in local_picks]`.
           - Return `SelectionResult(selected_indices=selected_indices, rejected_too_low=rejected_too_low, rejected_too_high=rejected_too_high, strategy=self.name, metadata={"n_eligible": len(eligible), "low": self._low, "high": self._high})`.
        """
        eligible: list[int]=[]
        rejected_too_low: list[int]=[]
        rejected_too_high: list[int]=[]

        if (len(frames) != len(uq_scores)) or budget < 0:
            raise ValueError("frames and uq_scores must have the same length or budget must no less than 0")
        if len(frames) == 0 or budget == 0:
            return SelectionResult(selected_indices=[], strategy=self.name)
        for i in range(len(frames)):
            val = self._get_scalar_uq(uq_scores[i])
            if val < self._low:
                rejected_too_low.append(i)
            if val > self._high:
                rejected_too_high.append(i)
            if self._low <= val <= self._high:
                eligible.append(i)
        if not eligible:
            return SelectionResult(selected_indices=[], rejected_too_low=rejected_too_low, rejected_too_high=rejected_too_high,strategy=self.name)
        if len(eligible) <= budget:
            sorted_eligible = sorted(
                eligible,
                key=lambda idx: self._get_scalar_uq(uq_scores[idx]),
                reverse=True,
            )
            return SelectionResult(selected_indices=sorted_eligible, rejected_too_low=rejected_too_low, rejected_too_high=rejected_too_high,strategy=self.name)
        else:
            all_emb = self._prepare_embeddings(frames, descriptors)
            elig_emb = all_emb[eligible]
            init_local = int(np.argmax([self._get_scalar_uq(uq_scores[i]) for i in eligible]))
            if existing_pool and descriptors is None:
                existing_emb = _fallback_geometry_embeddings(existing_pool)
            else:
                existing_emb = None
            local_picks = farthest_point_sampling(elig_emb, budget, initial_index=init_local,
                                                  existing_embeddings=existing_emb)
            selected_indices = [eligible[j] for j in local_picks]
            return SelectionResult(selected_indices=selected_indices, rejected_too_low=rejected_too_low, rejected_too_high=rejected_too_high,
                                   strategy=self.name, metadata={"n_eligible": len(eligible), "low": self._low, "high": self._high})


