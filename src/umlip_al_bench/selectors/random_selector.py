"""Uniform random baseline frame selector implementing FrameSelector."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from ase import Atoms

from umlip_al_bench.contracts import (
    SelectionResult,
    SelectorConfig,
    UQScore,
)


class RandomSelector:
    """Controlled Random baseline implementing the FrameSelector protocol."""

    def __init__(
        self,
        *,
        seed: int = 42,
        selector_name: str = "random",
    ) -> None:
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed)
        self._name = selector_name

    @classmethod
    def from_config(cls, cfg: SelectorConfig) -> RandomSelector:
        """Instantiate RandomSelector from a validated SelectorConfig."""
        if cfg.kind != "random":
            raise ValueError(
                f"RandomSelector requires cfg.kind == 'random', got {cfg.kind!r}."
            )
        return cls(seed=cfg.seed)

    @property
    def name(self) -> str:
        return self._name

    def select(
        self,
        frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore],
        budget: int,
        existing_pool: Sequence[Atoms] | None = None,
        descriptors: np.ndarray | None = None,
        existing_descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        """Uniformly sample up to `budget` frames without replacement."""
        if budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}.")
        if len(uq_scores) > 0 and len(uq_scores) != len(frames):
            raise ValueError(
                f"Length mismatch: got {len(frames)} frames and {len(uq_scores)} UQ scores."
            )
        if len(frames) == 0 or budget == 0:
            return SelectionResult(
                selected_indices=[],
                strategy=self._name,
                metadata={"seed": self._seed, "n_candidates": len(frames)},
            )

        k = min(int(budget), len(frames))
        chosen = self._rng.choice(len(frames), size=k, replace=False)
        return SelectionResult(
            selected_indices=[int(i) for i in chosen],
            strategy=self._name,
            metadata={"seed": self._seed, "n_candidates": len(frames)},
        )
