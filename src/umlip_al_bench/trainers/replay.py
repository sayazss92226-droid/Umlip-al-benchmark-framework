"""Experience Replay dataset mixing and anti-leakage verification."""

from __future__ import annotations

import copy
from typing import Sequence

import numpy as np
from ase import Atoms

from umlip_al_bench.contracts import (
    DataLeakageError,  # noqa: F401 - used in build_replay_training_set TODO
    check_split_leakage,  # noqa: F401 - used in build_replay_training_set TODO
    compute_geometry_hash,  # noqa: F401 - used in build_replay_training_set TODO
)


def build_replay_training_set(
    new_frames: Sequence[Atoms],
    replay_frames: Sequence[Atoms] | None,
    *,
    val_frames: Sequence[Atoms] | None = None,
    replay_ratio: float = 0.25,
    rng: np.random.Generator | None = None,
    hash_decimals: int = 4,
) -> list[Atoms]:
    """Mix newly labeled AL frames with an Experience Replay sample from history."""
    if len(new_frames) <= 0 or replay_ratio < 0.0 or replay_ratio > 1.0:
        raise ValueError("replay_ratio must be between 0.0 and 1.0, or new frames must be over 0")
    mixed = [f.copy() for f in new_frames]
    seen_hashes: set[str] = set()
    for f in mixed:
        if f.info.get("geom_hash") is not None:
            seen_hashes.add(f.info.get("geom_hash"))
        else:
            seen_hashes.add(compute_geometry_hash(f, decimals=hash_decimals))
    if replay_frames and replay_ratio > 0.0:
        if replay_frames is None or len(replay_frames) <= 0:
            raise ValueError("replay_frames must be non-empty and more than 0")
        unique_replay: list[Atoms] = []
        for f in replay_frames:
            h = compute_geometry_hash(f, decimals=hash_decimals)
            if h not in seen_hashes:
                unique_replay.append(f)
                seen_hashes.add(h)
        if unique_replay:
            if replay_ratio >= 1.0:
                n_replay = len(unique_replay)
            else:
                n_replay = min(len(unique_replay), int(round(len(new_frames) * replay_ratio / (1.0 - replay_ratio))))
            if n_replay > 0:
                rng = rng if rng is not None else np.random.default_rng()
                chosen_indices = rng.choice(len(unique_replay), size=n_replay, replace=False)
                for idx in chosen_indices:
                    mixed.append(unique_replay[int(idx)].copy())
    if val_frames is not None:
        violations = check_split_leakage({"train": mixed, "val": val_frames}, decimals=hash_decimals)
        if violations:
            raise DataLeakageError("; ".join(violations))
    return mixed













