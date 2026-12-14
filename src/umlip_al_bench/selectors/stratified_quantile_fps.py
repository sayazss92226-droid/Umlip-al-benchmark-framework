"""Stratified quantile-gated UQ + Farthest Point Sampling frame selector."""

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


def extract_config_group(frame: Atoms) -> str:
    """Extract seed configuration family key for stratified quota allocation."""
    ct = str(frame.info.get("config_type", "")).strip()
    if ct:
        if "_md_" in ct:
            prefix = ct.split("_md_", 1)[0].strip()
            if prefix:
                return prefix
        return ct
    return str(frame.get_chemical_formula())


class StratifiedQuantileFPSSelector:
    """Stratified FrameSelector preventing single-manifold UQ monopoly while focusing on hard buckets.

    Groups non-collapsed candidates inside ``[low, high]`` by configuration family
    (via :func:`extract_config_group`), allocates the round budget using floor + cap +
    D'Hondt highest-averages on each bucket's top-UQ score, and applies per-bucket
    quantile gating followed by FPS deduplication with cross-round historical avoidance.
    """

    def __init__(
        self,
        *,
        top_uq_fraction: float = 0.25,
        max_group_fraction: float = 0.40,
        low_threshold_ev_ang: float = 0.0,
        high_threshold_ev_ang: float = 3.0,
        min_pool_multiplier: float = 2.0,
        aggregation: str = "max_force_std",
        selector_name: str = "stratified_quantile_fps",
    ) -> None:
        if not (0.0 < top_uq_fraction <= 1.0):
            raise ValueError(f"top_uq_fraction must be in (0, 1], got {top_uq_fraction}.")
        if not (0.0 < max_group_fraction <= 1.0):
            raise ValueError(
                f"max_group_fraction must be in (0, 1], got {max_group_fraction}."
            )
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
        self._max_group_fraction = float(max_group_fraction)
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
    ) -> StratifiedQuantileFPSSelector:
        """Instantiate StratifiedQuantileFPSSelector from validated SelectorConfig and UQConfig."""
        if selector_cfg.kind != "stratified_quantile_fps":
            raise ValueError(
                f"StratifiedQuantileFPSSelector requires selector_cfg.kind == "
                f"'stratified_quantile_fps', got {selector_cfg.kind!r}."
            )
        aggregation = uq_cfg.aggregation if uq_cfg is not None else "max_force_std"
        top_frac = selector_cfg.top_uq_fraction if selector_cfg.top_uq_fraction is not None else 0.25
        max_grp = (
            selector_cfg.max_group_fraction
            if selector_cfg.max_group_fraction is not None
            else 0.40
        )
        return cls(
            top_uq_fraction=top_frac,
            max_group_fraction=max_grp,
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

    def _allocate_group_quotas(
        self,
        buckets: dict[str, list[int]],
        group_scores: dict[str, float],
        budget: int,
    ) -> dict[str, int]:
        """Allocate per-group budgets via floor=1, cap=ceil(max_group_fraction*budget), and D'Hondt."""
        alloc = {g: 0 for g in buckets}
        caps = {
            g: min(len(idxs), max(1, math.ceil(self._max_group_fraction * budget)))
            for g, idxs in buckets.items()
        }

        if budget >= len(buckets):
            for g in buckets:
                alloc[g] = 1
            rem = budget - len(buckets)
        else:
            top_groups = sorted(
                buckets,
                key=lambda k: (group_scores[k], k),
                reverse=True,
            )[:budget]
            for g in top_groups:
                alloc[g] = 1
            rem = 0

        full_caps = {g: len(idxs) for g, idxs in buckets.items()}
        for limit_map in (caps, full_caps):
            while rem > 0:
                eligible_groups = [g for g in buckets if alloc[g] < limit_map[g]]
                if not eligible_groups:
                    break
                best_g = max(
                    eligible_groups,
                    key=lambda g: (group_scores[g] / (alloc[g] + 1), group_scores[g], g),
                )
                alloc[best_g] += 1
                rem -= 1

        return alloc

    def select(
        self,
        frames: Sequence[Atoms],
        uq_scores: Sequence[UQScore],
        budget: int,
        existing_pool: Sequence[Atoms] | None = None,
        descriptors: np.ndarray | None = None,
        existing_descriptors: np.ndarray | None = None,
    ) -> SelectionResult:
        """Bucket by config family, allocate balanced UQ quotas, gate quantile, and run FPS."""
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

        if len(valid) <= budget:
            sorted_valid = sorted(
                valid,
                key=lambda i: (self._get_scalar_uq(uq_scores[i]), -i),
                reverse=True,
            )
            return SelectionResult(
                selected_indices=sorted_valid,
                rejected_too_low=rejected_too_low,
                rejected_too_high=rejected_too_high,
                strategy=self.name,
                metadata={
                    "n_eligible": len(sorted_valid),
                    "top_uq_fraction": self._top_uq_fraction,
                    "max_group_fraction": self._max_group_fraction,
                    "low": self._low,
                    "high": self._high,
                },
            )

        raw_buckets: dict[str, list[int]] = {}
        for idx in valid:
            grp = extract_config_group(frames[idx])
            raw_buckets.setdefault(grp, []).append(idx)

        buckets: dict[str, list[int]] = {
            grp: sorted(
                idxs,
                key=lambda i: (self._get_scalar_uq(uq_scores[i]), -i),
                reverse=True,
            )
            for grp, idxs in raw_buckets.items()
        }

        group_scores: dict[str, float] = {}
        for grp, sorted_idxs in buckets.items():
            k_top = max(1, math.ceil(self._top_uq_fraction * len(sorted_idxs)))
            group_scores[grp] = float(
                np.mean([self._get_scalar_uq(uq_scores[i]) for i in sorted_idxs[:k_top]])
            )

        alloc = self._allocate_group_quotas(buckets, group_scores, budget)

        all_emb = self._prepare_embeddings(frames, descriptors)
        existing_emb = prepare_existing_embeddings(
            existing_pool, descriptors, existing_descriptors
        )

        selected_indices: list[int] = []
        n_eligible_total = 0
        group_order = sorted(
            buckets,
            key=lambda k: (group_scores[k], k),
            reverse=True,
        )
        for grp in group_order:
            b_g = alloc[grp]
            sorted_g = buckets[grp]
            if b_g == 0:
                rejected_too_low.extend(sorted_g)
                continue
            k_g = min(
                len(sorted_g),
                max(
                    math.ceil(self._top_uq_fraction * len(sorted_g)),
                    math.ceil(self._min_pool_multiplier * b_g),
                ),
            )
            eligible_g = sorted_g[:k_g]
            rejected_too_low.extend(sorted_g[k_g:])
            n_eligible_total += len(eligible_g)

            if len(eligible_g) <= b_g:
                selected_indices.extend(eligible_g)
            else:
                elig_emb = all_emb[eligible_g]
                local_picks = farthest_point_sampling(
                    elig_emb,
                    b_g,
                    initial_index=0,
                    existing_embeddings=existing_emb,
                )
                selected_indices.extend(eligible_g[j] for j in local_picks)

        return SelectionResult(
            selected_indices=selected_indices,
            rejected_too_low=rejected_too_low,
            rejected_too_high=rejected_too_high,
            strategy=self.name,
            metadata={
                "n_eligible": n_eligible_total,
                "n_groups": len(buckets),
                "per_group_valid": {g: len(buckets[g]) for g in group_order},
                "per_group_alloc": {g: alloc[g] for g in group_order},
                "per_group_score": {g: group_scores[g] for g in group_order},
                "max_group_fraction": self._max_group_fraction,
                "top_uq_fraction": self._top_uq_fraction,
                "low": self._low,
                "high": self._high,
            },
        )
