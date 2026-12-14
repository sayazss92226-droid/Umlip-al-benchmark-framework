"""Unit and RTX 5080 integration tests for Milestone 3 UQ and selectors."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.calculators.emt import EMT

from umlip_al_bench.backends import MACEBackend
from umlip_al_bench.contracts import (
    FrameSelector,
    PotentialBackend,
    PredictionResult,
    SelectorConfig,
    UQConfig,
    UQScore,
    UncertaintyEstimator,
)
from umlip_al_bench.samplers import (
    apply_strain,
    make_fcc111_slab_seed,
    make_fcc_bulk_seed,
    make_vacancy_seed,
)
from umlip_al_bench.selectors import (
    QuantileFPSSelector,
    RandomSelector,
    StratifiedQuantileFPSSelector,
    WindowFPSSelector,
    compute_frame_embeddings,
    extract_config_group,
    farthest_point_sampling,
)
from umlip_al_bench.uq import QbCUncertainty, compute_qbc_frame_uncertainty


class _StubCommitteeMember:
    """Lightweight PotentialBackend returning deterministic perturbed predictions."""

    def __init__(self, member_name: str, energy_offset: float, force_scale: float) -> None:
        self._name = member_name
        self._energy_offset = energy_offset
        self._force_scale = force_scale

    @property
    def name(self) -> str:
        return self._name

    def predict(self, atoms: Atoms) -> PredictionResult:
        n = len(atoms)
        forces = np.zeros((n, 3), dtype=np.float64)
        forces[0, 0] = self._force_scale
        return PredictionResult(
            energy=-3.0 * n + self._energy_offset,
            forces=forces,
        )

    def predict_batch(self, frames: Sequence[Atoms]) -> list[PredictionResult]:
        return [self.predict(f) for f in frames]

    def as_ase_calculator(self) -> Calculator:
        return EMT()

    def get_descriptors(self, atoms: Atoms) -> np.ndarray:
        return np.ones((len(atoms), 4), dtype=np.float32)


# ---------------------------------------------------------------------------
# Scaffold tests (must PASS immediately)
# ---------------------------------------------------------------------------


def test_qbc_and_selectors_protocol_conformance_and_config_loading() -> None:
    members = [_StubCommitteeMember(f"m{i}", float(i), 0.1 * i) for i in range(4)]
    qbc = QbCUncertainty.from_members(members, UQConfig(kind="qbc_committee", committee_size=4))
    assert isinstance(qbc, UncertaintyEstimator)
    assert qbc.committee_size == 4

    rand_sel = RandomSelector.from_config(SelectorConfig(kind="random", seed=7))
    win_sel = WindowFPSSelector.from_config(
        SelectorConfig(kind="window_fps", low_threshold_ev_ang=0.05, high_threshold_ev_ang=0.8),
        UQConfig(kind="qbc_committee", committee_size=4, aggregation="max_force_std"),
    )
    assert isinstance(rand_sel, FrameSelector)
    assert isinstance(win_sel, FrameSelector)

    with pytest.raises(ValueError, match="at least 2"):
        QbCUncertainty([members[0]])
    with pytest.raises(ValueError, match="kind == 'random'"):
        RandomSelector.from_config(SelectorConfig(kind="window_fps"))
    with pytest.raises(ValueError, match="kind == 'window_fps'"):
        WindowFPSSelector.from_config(SelectorConfig(kind="random"))


def test_random_selector_respects_budget_and_is_reproducible() -> None:
    frames = [make_fcc_bulk_seed("Cu") for _ in range(10)]
    scores = [
        UQScore(frame_id=f"f_{i}", force_std_max=0.1 * i, force_std_mean=0.05 * i)
        for i in range(10)
    ]

    sel_a = RandomSelector(seed=123)
    sel_b = RandomSelector(seed=123)
    res_a = sel_a.select(frames, scores, budget=4)
    res_b = sel_b.select(frames, scores, budget=4)

    assert res_a.selected_indices == res_b.selected_indices
    assert len(res_a.selected_indices) == 4
    assert len(set(res_a.selected_indices)) == 4
    assert sel_a.select(frames, scores, budget=0).selected_indices == []
    assert sel_a.select([], [], budget=4).selected_indices == []


@pytest.mark.gpu
def test_compute_frame_embeddings_real_rtx5080_mace_small() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = MACEBackend("small", device=device, default_dtype="float32")
    assert isinstance(backend, PotentialBackend)

    frames = [
        make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2)),
        make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2)),
        make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0),
    ]
    emb = compute_frame_embeddings(frames, backend)
    assert emb.shape == (3, 256)
    assert emb.dtype == np.float64
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), np.ones(3), atol=1e-12)


# ---------------------------------------------------------------------------
# QbC Uncertainty & Selector Integration Tests
# ---------------------------------------------------------------------------


def test_qbc_zero_disagreement_and_analytical_force_std() -> None:
    identical = [
        PredictionResult(
            energy=-10.0,
            forces=np.array([[0.3, -0.2, 0.1], [0.0, 0.4, -0.5]], dtype=np.float64),
        )
        for _ in range(3)
    ]
    zero_uq = compute_qbc_frame_uncertainty(identical, frame_id="same")
    assert zero_uq.frame_id == "same"
    assert zero_uq.force_std_max == pytest.approx(0.0, abs=1e-12)
    assert zero_uq.force_std_mean == pytest.approx(0.0, abs=1e-12)
    assert zero_uq.energy_std_per_atom == pytest.approx(0.0, abs=1e-12)

    # Analytical check: 2 members differ on atom 0 along x by +-1.0 -> std=1.0, atom 1 -> std=0.0
    p0 = PredictionResult(energy=-4.0, forces=np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    p1 = PredictionResult(energy=-6.0, forces=np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    uq = compute_qbc_frame_uncertainty([p0, p1], frame_id="pair", ddof=0)
    assert uq.atom_force_std is not None
    np.testing.assert_allclose(uq.atom_force_std, [1.0, 0.0], atol=1e-12)
    assert uq.force_std_max == pytest.approx(1.0, abs=1e-12)
    assert uq.force_std_mean == pytest.approx(0.5, abs=1e-12)
    assert uq.energy_std_per_atom == pytest.approx(0.5, abs=1e-12)


def test_qbc_force_std_is_so3_rotation_invariant() -> None:
    rng = np.random.default_rng(7)
    base_forces = [rng.normal(size=(5, 3)) for _ in range(4)]
    preds = [PredictionResult(energy=-15.0 + 0.2 * i, forces=f) for i, f in enumerate(base_forces)]

    # Arbitrary proper 3D rotation matrix via QR decomposition
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    rot_preds = [
        PredictionResult(energy=p.energy, forces=p.forces @ q.T) for p in preds
    ]

    uq_orig = compute_qbc_frame_uncertainty(preds, frame_id="orig")
    uq_rot = compute_qbc_frame_uncertainty(rot_preds, frame_id="rot")

    assert uq_orig.atom_force_std is not None and uq_rot.atom_force_std is not None
    np.testing.assert_allclose(uq_orig.atom_force_std, uq_rot.atom_force_std, atol=1e-12)
    assert uq_orig.force_std_max == pytest.approx(uq_rot.force_std_max, abs=1e-12)
    assert uq_orig.force_std_mean == pytest.approx(uq_rot.force_std_mean, abs=1e-12)


def test_qbc_uncertainty_score_with_committee_backends() -> None:
    members = [
        _StubCommitteeMember("m0", 0.0, -0.3),
        _StubCommitteeMember("m1", 0.4, 0.3),
        _StubCommitteeMember("m2", -0.4, 0.0),
    ]
    qbc = QbCUncertainty(members)
    frames = []
    for i in range(3):
        f = make_fcc_bulk_seed("Cu")
        f.info["frame_id"] = f"cand_{i}"
        frames.append(f)

    scores = qbc.score(frames)
    assert [s.frame_id for s in scores] == ["cand_0", "cand_1", "cand_2"]
    for s in scores:
        assert s.force_std_max > 0.0
        assert s.force_std_mean > 0.0


def test_farthest_point_sampling_spreads_across_clusters_and_respects_existing_pool() -> None:
    # 3 well-separated clusters on the unit sphere (2 points per cluster)
    emb = np.array(
        [
            [1.00, 0.00, 0.00],  # cluster A
            [0.99, 0.14, 0.00],  # cluster A
            [0.00, 1.00, 0.00],  # cluster B
            [0.10, 0.99, 0.00],  # cluster B
            [0.00, 0.00, 1.00],  # cluster C
            [0.00, 0.12, 0.99],  # cluster C
        ],
        dtype=np.float64,
    )
    picks = farthest_point_sampling(emb, n_select=3, initial_index=0)
    assert len(picks) == 3 and len(set(picks)) == 3
    clusters_hit = {p // 2 for p in picks}
    assert clusters_hit == {0, 1, 2}

    # With clusters A and B already in existing_pool, FPS must select from cluster C first
    existing = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pick_new = farthest_point_sampling(emb, n_select=1, existing_embeddings=existing)
    assert pick_new[0] // 2 == 2

    # Duplicate rows must never yield duplicate indices
    dup = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    all_picks = farthest_point_sampling(dup, n_select=3, initial_index=0)
    assert sorted(all_picks) == [0, 1, 2]


def test_window_fps_selector_filters_buckets_and_deduplicates_clusters() -> None:
    frames = [make_fcc_bulk_seed("Cu") for _ in range(8)]
    # 0,1 too low (<0.05); 2,3,4,5 inside [0.05, 0.80]; 6,7 too high (>0.80)
    vals = [0.01, 0.02, 0.40, 0.35, 0.30, 0.15, 1.10, 2.50]
    scores = [
        UQScore(frame_id=f"f_{i}", force_std_max=v, force_std_mean=v * 0.5)
        for i, v in enumerate(vals)
    ]
    # Eligible frames: 2,3,4 sit in cluster A; frame 5 sits far away in cluster B
    descriptors = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],   # eligible idx 2 (highest UQ = 0.40, cluster A)
            [0.99, 0.05, 0.0], # eligible idx 3 (UQ = 0.35, cluster A)
            [0.98, 0.10, 0.0], # eligible idx 4 (UQ = 0.30, cluster A)
            [0.0, 1.0, 0.0],   # eligible idx 5 (UQ = 0.15, cluster B)
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    selector = WindowFPSSelector(low_threshold_ev_ang=0.05, high_threshold_ev_ang=0.80)
    res = selector.select(frames, scores, budget=2, descriptors=descriptors)
    assert res.rejected_too_low == [0, 1]
    assert res.rejected_too_high == [6, 7]
    # First pick = highest UQ in window (2); second pick = farthest point in cluster B (5)!
    assert res.selected_indices == [2, 5]

    # When eligible <= budget, return all eligible sorted descending by UQ
    res_all = selector.select(frames, scores, budget=10, descriptors=descriptors)
    assert res_all.selected_indices == [2, 3, 4, 5]


@pytest.mark.gpu
def test_window_fps_end_to_end_with_rtx5080_mace_embeddings() -> None:
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = MACEBackend("small", device=device, default_dtype="float32")

    bulk0 = make_fcc_bulk_seed("Cu", a=3.6, supercell=(2, 2, 2))
    bulk_stretched = apply_strain(bulk0, 0.06)
    vac0 = make_vacancy_seed("Cu", a=3.6, supercell=(2, 2, 2))
    slab0 = make_fcc111_slab_seed("Cu", a=3.6, size=(2, 2, 3), vacuum=8.0)

    frames = [bulk0, bulk_stretched, vac0, slab0]
    emb = compute_frame_embeddings(frames, backend)
    scores = [
        UQScore(frame_id="bulk", force_std_max=0.01, force_std_mean=0.01),      # too low
        UQScore(frame_id="stretched", force_std_max=0.25, force_std_mean=0.15), # eligible
        UQScore(frame_id="vac", force_std_max=0.22, force_std_mean=0.14),       # eligible
        UQScore(frame_id="slab", force_std_max=0.18, force_std_mean=0.10),      # eligible
    ]
    selector = WindowFPSSelector(low_threshold_ev_ang=0.05, high_threshold_ev_ang=0.80)
    res = selector.select(frames, scores, budget=2, descriptors=emb)
    assert res.rejected_too_low == [0]
    assert len(res.selected_indices) == 2
    assert 0 not in res.selected_indices
    assert res.selected_indices[0] == 1  # highest UQ in window



def test_quantile_fps_selector_protocol_and_prunes_low_uq_tail() -> None:
    cfg = SelectorConfig(
        kind="quantile_fps",
        budget_per_round=2,
        low_threshold_ev_ang=0.01,
        high_threshold_ev_ang=1.00,
        top_uq_fraction=0.25,
    )
    selector = QuantileFPSSelector.from_config(cfg)
    assert isinstance(selector, FrameSelector)
    assert selector.name == "quantile_fps"

    frames = [make_fcc_bulk_seed("Cu") for _ in range(10)]
    vals = [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.50, 0.45, 0.40, 2.50]
    scores = [
        UQScore(frame_id=f"f{i}", force_std_max=v, force_std_mean=v)
        for i, v in enumerate(vals)
    ]
    descriptors = np.array(
        [
            [-1.0, 0.0, 0.0],
            [-0.9, 0.1, 0.0],
            [-0.8, 0.2, 0.0],
            [0.0, -1.0, 0.0],
            [0.1, -0.9, 0.0],
            [0.2, -0.8, 0.0],
            [1.0, 0.0, 0.0],
            [0.98, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    q_sel = QuantileFPSSelector(
        top_uq_fraction=0.25,
        low_threshold_ev_ang=0.01,
        high_threshold_ev_ang=1.00,
        min_pool_multiplier=1.5,
    )
    res = q_sel.select(frames, scores, budget=2, descriptors=descriptors)
    assert res.rejected_too_high == [9]
    assert set(res.rejected_too_low) == {0, 1, 2, 3, 4, 5}
    assert res.selected_indices == [6, 8]
    assert res.metadata["effective_low"] == pytest.approx(0.40)


def test_stratified_quantile_fps_selector_quota_allocation_and_overflow() -> None:
    cfg = SelectorConfig(
        kind="stratified_quantile_fps",
        budget_per_round=10,
        low_threshold_ev_ang=0.005,
        high_threshold_ev_ang=3.00,
        top_uq_fraction=0.25,
        max_group_fraction=0.40,
    )
    uq_cfg = UQConfig(kind="qbc_committee", committee_size=3, aggregation="mean_force_std")
    selector = StratifiedQuantileFPSSelector.from_config(cfg, uq_cfg)
    assert isinstance(selector, FrameSelector)
    assert selector.name == "stratified_quantile_fps"

    f_md = make_fcc_bulk_seed("Cu")
    f_md.info["config_type"] = "sic_v_si_md_T2400"
    assert extract_config_group(f_md) == "sic_v_si"

    f_plain = make_fcc_bulk_seed("Cu")
    f_plain.info["config_type"] = "sic_bulk"
    assert extract_config_group(f_plain) == "sic_bulk"

    f_nofield = Atoms("Si4C4", positions=np.zeros((8, 3)), cell=np.eye(3) * 4.3, pbc=True)
    assert extract_config_group(f_nofield) == "C4Si4"

    # Build 4 families x 8 candidates (32 valid total) with clear UQ separation
    group_specs = [
        ("sic_v_si", 0.60),
        ("sic_v_c", 0.22),
        ("sic_slab110", 0.16),
        ("sic_bulk", 0.12),
    ]
    frames: list[Atoms] = []
    scores: list[UQScore] = []
    rng = np.random.default_rng(123)
    emb_rows = []
    for grp, base_uq in group_specs:
        for j in range(8):
            f = make_fcc_bulk_seed("Cu")
            f.info["config_type"] = f"{grp}_md_T{(j % 4 + 1) * 600}"
            frames.append(f)
            u = base_uq + 0.005 - 0.01 * j  # j=0,1 top-2 mean equals base_uq
            scores.append(UQScore(frame_id=f"{grp}_{j}", force_std_max=u * 1.5, force_std_mean=u))
            vec = rng.normal(size=6)
            emb_rows.append(vec)
    descriptors = np.vstack(emb_rows)

    res = selector.select(frames, scores, budget=10, descriptors=descriptors)
    assert len(res.selected_indices) == 10
    assert len(set(res.selected_indices)) == 10
    alloc = res.metadata["per_group_alloc"]
    assert sum(alloc.values()) == 10
    assert max(alloc.values()) <= 4  # cap at ceil(0.40 * 10) = 4 (prevents monopoly)
    assert min(alloc.values()) >= 1  # floor=1 prevents starvation
    assert alloc == {"sic_v_si": 4, "sic_v_c": 3, "sic_slab110": 2, "sic_bulk": 1}

    # Every selected frame must come from the high-UQ gated slice of its bucket
    for idx in res.selected_indices:
        grp = extract_config_group(frames[idx])
        grp_all = sorted(
            [i for i, f in enumerate(frames) if extract_config_group(f) == grp],
            key=lambda i: scores[i].force_std_mean,
            reverse=True,
        )
        b_g = alloc[grp]
        k_g = min(len(grp_all), max(2, 2 * b_g))
        assert idx in grp_all[:k_g]

    # Overflow test: G=2, budget=10, max_group_fraction=0.40 (cap=4 -> sum=8 < 10 -> relaxes cleanly)
    two_frames: list[Atoms] = []
    two_scores: list[UQScore] = []
    for grp, base_uq in [("grp_a", 0.40), ("grp_b", 0.20)]:
        for j in range(8):
            f = make_fcc_bulk_seed("Cu")
            f.info["config_type"] = f"{grp}_md_T300"
            two_frames.append(f)
            u = base_uq + 0.005 * (7 - j)
            two_scores.append(UQScore(frame_id=f"{grp}_{j}", force_std_max=u, force_std_mean=u))
    res_overflow = selector.select(
        two_frames,
        two_scores,
        budget=10,
        descriptors=rng.normal(size=(16, 4)),
    )
    assert len(res_overflow.selected_indices) == 10
    assert sum(res_overflow.metadata["per_group_alloc"].values()) == 10


def test_existing_descriptors_cross_round_avoidance_across_fps_selectors() -> None:
    frames: list[Atoms] = []
    scores: list[UQScore] = []
    for i in range(4):
        f = make_fcc_bulk_seed("Cu")
        f.info["config_type"] = "cu_bulk_md_T300"
        frames.append(f)
        # Make cluster A (indices 0, 1) have slightly higher UQ than cluster B (2, 3)
        u = 0.50 - 0.02 * i
        scores.append(UQScore(frame_id=f"f{i}", force_std_max=u, force_std_mean=u))

    descriptors = np.array(
        [
            [1.0, 0.0, 0.0],   # cluster A
            [0.99, 0.05, 0.0], # cluster A
            [0.0, 1.0, 0.0],   # cluster B (farthest from existing [1, 0, 0])
            [0.0, 0.99, 0.05], # cluster B
        ],
        dtype=np.float64,
    )
    existing_descriptors = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    existing_pool = [make_fcc_bulk_seed("Cu")]

    for sel in (
        WindowFPSSelector(low_threshold_ev_ang=0.01, high_threshold_ev_ang=1.0),
        QuantileFPSSelector(
            top_uq_fraction=1.0,
            low_threshold_ev_ang=0.01,
            high_threshold_ev_ang=1.0,
        ),
        StratifiedQuantileFPSSelector(
            top_uq_fraction=1.0,
            max_group_fraction=1.0,
            low_threshold_ev_ang=0.01,
            high_threshold_ev_ang=1.0,
        ),
    ):
        res = sel.select(
            frames,
            scores,
            budget=1,
            existing_pool=existing_pool,
            descriptors=descriptors,
            existing_descriptors=existing_descriptors,
        )
        assert res.selected_indices == [2]
