"""Adaptive quantile-gated UQ + Farthest Point Sampling frame selector."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from ase import Atoms

from umlip_al_bench.contracts import SelectionResult, SelectorConfig, UQConfig, UQScore
from umlip_al_bench.selectors.window_fps import (
    _fallback_geometry_embeddings,
    farthest_point_sampling,
    normalize_frame_descriptors,
    prepare_existing_embeddings,
)


class QuantileFPSSelector:
    """Adaptive FrameSelector combining high-UQ quantile gating with FPS deduplication.

    Instead of relying solely on a fixed absolute low-UQ floor (which can under-filter
    when an OOD system has much larger errors than the calibration system), this
    selector keeps only the top `top_uq_fraction` slice of valid non-collapsed
    candidates before running FPS diversity selection.
    """

    def __init__(
        self,
        *,
        top_uq_fraction: float = 0.25,
        low_threshold_ev_ang: float = 0.0,
        high_threshold_ev_ang: float = 3.0,
        min_pool_multiplier: float = 2.0,
        aggregation: str = "max_force_std",
        selector_name: str = "quantile_fps",
    ) -> None:
        if not (0.0 < top_uq_fraction <= 1.0):
            raise ValueError(f"top_uq_fraction must be in (0, 1], got {top_uq_fraction}.")
        if not (0.0 <= low_threshold_ev_ang < high_threshold_ev_ang):
            raise ValueError(
                f"Require 0 <= low_threshold < high_threshold, got "
                f"low={low_threshold_ev_ang}, high={high_threshold_ev_ang}."
            )
        if min_pool_multiplier < 1.0:
            raise ValueError(f"min_pool_multiplier must be >= 1.0, got {min_pool_multiplier}.")
        if aggregation not in {"max_force_std", "mean_force_std"}:
            raise ValueError(
                f"aggregation must be 'max_force_std' or 'mean_force_std', got {aggregation!r}."
            )
        self._top_uq_fraction = float(top_uq_fraction)
        self._low = float(low_threshold_ev_ang)
        self._high = float(high_threshold_ev_ang)
        self._min_pool_multiplier = float(min_pool_multiplier)
        self._aggregation = aggregation
        self._name = selector_name

    @classmethod
    def from_config(
        cls,
        selector_cfg: SelectorConfig,
        uq_cfg: UQConfig | None = None,
    ) -> QuantileFPSSelector:
        """Instantiate QuantileFPSSelector from validated SelectorConfig and UQConfig."""
        if selector_cfg.kind != "quantile_fps":
            raise ValueError(
                f"QuantileFPSSelector requires selector_cfg.kind == 'quantile_fps', "
                f"got {selector_cfg.kind!r}."
            )
        aggregation = uq_cfg.aggregation if uq_cfg is not None else "max_force_std"
        top_frac = selector_cfg.top_uq_fraction if selector_cfg.top_uq_fraction is not None else 0.25
        return cls(
            top_uq_fraction=top_frac,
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
        existing_descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        """Gate to the top-UQ quantile within [low, high], then diversify via FPS."""
        if len(frames) != len(uq_scores) or budget < 0:
            raise ValueError(
                "frames and uq_scores must have equal length and budget must be >= 0."
            )
        if len(frames) == 0 or budget == 0:
            return SelectionResult(selected_indices=[], strategy=self.name)

        rejected_too_low: list[int] = []
        rejected_too_high: list[int] = []
        valid: list[int] = []
        for idx in range(len(frames)):
            val = self._get_scalar_uq(uq_scores[idx])
            if val < self._low:
                rejected_too_low.append(idx)
            elif val > self._high:
                rejected_too_high.append(idx)
            else:
                valid.append(idx)

        if not valid:
            return SelectionResult(
                selected_indices=[],
                rejected_too_low=rejected_too_low,
                rejected_too_high=rejected_too_high,
                strategy=self.name,
            )

        sorted_valid = sorted(valid, key=lambda i: self._get_scalar_uq(uq_scores[i]), reverse=True)
        k_pool = min(
            len(sorted_valid),
            max(
                math.ceil(self._top_uq_fraction * len(sorted_valid)),
                math.ceil(self._min_pool_multiplier * budget),
            ),
        )
        eligible = sorted_valid[:k_pool]
        rejected_too_low.extend(sorted_valid[k_pool:])
        effective_low = self._get_scalar_uq(uq_scores[eligible[-1]])

        if len(eligible) <= budget:
            return SelectionResult(
                selected_indices=eligible,
                rejected_too_low=rejected_too_low,
                rejected_too_high=rejected_too_high,
                strategy=self.name,
                metadata={
                    "n_eligible": len(eligible),
                    "effective_low": effective_low,
                    "top_uq_fraction": self._top_uq_fraction,
                    "low": self._low,
                    "high": self._high,
                },
            )

        all_emb = self._prepare_embeddings(frames, descriptors)
        elig_emb = all_emb[eligible]
        existing_emb = prepare_existing_embeddings(
            existing_pool, descriptors, existing_descriptors
        )
        # eligible[0] is guaranteed to have the highest UQ score in the gated slice
        local_picks = farthest_point_sampling(
            elig_emb,
            budget,
            initial_index=0,
            existing_embeddings=existing_emb,
        )
        selected_indices = [eligible[j] for j in local_picks]
        return SelectionResult(
            selected_indices=selected_indices,
            rejected_too_low=rejected_too_low,
            rejected_too_high=rejected_too_high,
            strategy=self.name,
            metadata={
                "n_eligible": len(eligible),
                "effective_low": effective_low,
                "top_uq_fraction": self._top_uq_fraction,
                "low": self._low,
                "high": self._high,
            },
        )
