"""Tests for v0.5b vendor-neutral EPLB straggler, rank-skew, and static xPyD sizing helpers."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from infrarig.library.research import (
    EPStragglerProfile,
    StaticPDRatioCandidate,
    StaticPDSizingResult,
    derive_ep_straggler_profile,
    derive_rank_skew_ns,
    estimate_static_pd_sizing,
)


def test_eplb_hierarchical_matches_published_12_expert_example():
    loads = [90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86]
    profile = derive_ep_straggler_profile(
        loads,
        num_ranks=8,
        num_nodes=2,
        num_redundant_experts=4,
        policy="hierarchical",
        num_groups=4,
    )
    assert isinstance(profile, EPStragglerProfile)
    assert profile.num_experts == 12
    assert profile.num_ranks == 8
    assert profile.num_nodes == 2
    assert profile.num_redundant_experts == 4
    assert profile.policy == "hierarchical"

    # Replicated hot experts match published EPLB example: {1, 4, 5, 10} get 2 replicas.
    expected_replicas = tuple(2 if e in {1, 4, 5, 10} else 1 for e in range(12))
    assert profile.replica_counts == expected_replicas
    assert sum(profile.replica_counts) == 16

    # Exact load conservation and strict reduction over contiguous static EP partitioning.
    assert sum(profile.rank_loads) == Fraction(sum(loads))
    assert all(len(slot) == 2 for slot in profile.rank_assignments)
    assert profile.balanced_straggler_factor < profile.raw_straggler_factor
    assert isinstance(profile.raw_straggler_factor, Fraction)
    assert isinstance(profile.balanced_straggler_factor, Fraction)
    assert isinstance(profile.inter_node_traffic_scale, Fraction)
    # Hierarchical keeps each expert confined to its single assigned node.
    assert profile.inter_node_traffic_scale == Fraction(1)

    # Strict JSON-safe serialization.
    serialized = json.dumps(profile.to_dict(), sort_keys=True, allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["num_experts"] == 12
    assert decoded["replica_counts"] == list(expected_replicas)


def test_eplb_none_and_global_policies_and_exact_conservation():
    loads = [100, 10, 10, 10]
    none_prof = derive_ep_straggler_profile(loads, num_ranks=4, policy="none")
    assert none_prof.raw_straggler_factor == Fraction(100, Fraction(130, 4))
    assert none_prof.balanced_straggler_factor == none_prof.raw_straggler_factor
    assert none_prof.replica_counts == (1, 1, 1, 1)
    assert none_prof.rank_assignments == ((0,), (1,), (2,), (3,))
    assert none_prof.inter_node_traffic_scale == Fraction(0)

    # Single-rank case always yields straggler factor 1 and inter-node scale 0.
    single_prof = derive_ep_straggler_profile(loads, num_ranks=1, num_nodes=1, policy="global")
    assert single_prof.raw_straggler_factor == Fraction(1)
    assert single_prof.balanced_straggler_factor == Fraction(1)
    assert single_prof.inter_node_traffic_scale == Fraction(0)

    # Global replication with 4 redundant experts across 4 ranks doubles hot expert load splitting.
    glob_prof = derive_ep_straggler_profile(
        loads,
        num_ranks=4,
        num_nodes=2,
        num_redundant_experts=4,
        policy="global",
    )
    assert sum(glob_prof.replica_counts) == 8
    assert glob_prof.replica_counts[0] >= 3
    assert sum(glob_prof.rank_loads) == Fraction(130)
    assert glob_prof.balanced_straggler_factor < glob_prof.raw_straggler_factor
    # Cross-node replication of hot expert 0 strictly lowers inter-node traffic scale.
    assert Fraction(0) <= glob_prof.inter_node_traffic_scale < Fraction(1)


def test_eplb_tie_break_smallest_expert_id():
    # Identical loads force deterministic tie-break to smallest expert ID.
    prof = derive_ep_straggler_profile(
        [10, 10, 10, 10],
        num_ranks=2,
        num_redundant_experts=2,
        policy="global",
    )
    assert prof.replica_counts == (2, 2, 1, 1)


def test_inter_node_traffic_scale_exact_boundaries():
    loads = [200, 10, 10, 10]
    # Single node -> always 0.
    assert (
        derive_ep_straggler_profile(
            loads, num_ranks=4, num_nodes=1, num_redundant_experts=0, policy="global"
        ).inter_node_traffic_scale
        == Fraction(0)
    )
    # Multi-node with zero redundant experts -> always Fraction(1) regardless of skew.
    assert (
        derive_ep_straggler_profile(
            loads, num_ranks=4, num_nodes=2, num_redundant_experts=0, policy="global"
        ).inter_node_traffic_scale
        == Fraction(1)
    )
    assert (
        derive_ep_straggler_profile(
            loads, num_ranks=4, num_nodes=2, num_redundant_experts=0, policy="none"
        ).inter_node_traffic_scale
        == Fraction(1)
    )
    # Replicating the hot expert across both nodes reduces inter-node traffic scale below 1.
    prof_2node = derive_ep_straggler_profile(
        [200, 10, 10, 10],
        num_ranks=4,
        num_nodes=2,
        num_redundant_experts=4,
        policy="global",
    )
    assert prof_2node.inter_node_traffic_scale < Fraction(1)

    # Exact formula check for known 2-node, 2-expert, 2-redundant-expert case:
    # loads = [100, 100], num_ranks=4? Need E >= R, so use 4 experts [100, 0, 0, 0].
    # With 4 redundant experts -> expert 0 gets all 5 replicas spread over both nodes => f_local(0)=1.
    # Since all load is on expert 0, p_inter = 0 => inter_node_traffic_scale = Fraction(0).
    all_hot = derive_ep_straggler_profile(
        [100, 0, 0, 0],
        num_ranks=4,
        num_nodes=2,
        num_redundant_experts=4,
        policy="global",
    )
    assert all_hot.inter_node_traffic_scale == Fraction(0)


def test_eplb_divisibility_and_input_validation_errors():
    # Empty loads or zero total load.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([], num_ranks=1)
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([0, 0], num_ranks=2)
    # Negative, bool, or float load.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, -1], num_ranks=2)
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([True, 10], num_ranks=2)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10.5, 10.5], num_ranks=2)  # type: ignore[list-item]
    # policy == "none" rejects nonzero num_redundant_experts and implies E % num_ranks == 0.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=2, num_redundant_experts=2, policy="none")
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=4, policy="none")
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20, 30], num_ranks=2, policy="none")
    # Global policy allows E < num_ranks when (E + num_redundant_experts) % num_ranks == 0.
    small_e = derive_ep_straggler_profile([30, 10], num_ranks=4, num_redundant_experts=2, policy="global")
    assert small_e.replica_counts == (3, 1)
    assert small_e.raw_straggler_factor == Fraction(30, 10)
    assert small_e.balanced_straggler_factor == Fraction(1)
    # num_ranks % num_nodes != 0.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20, 30, 40], num_ranks=4, num_nodes=3)
    # (E + num_redundant_experts) % num_ranks != 0.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20, 30, 40], num_ranks=4, num_redundant_experts=3)
    # Hierarchical divisibility constraints.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile(
            [10] * 12, num_ranks=4, num_nodes=2, num_redundant_experts=4, policy="hierarchical", num_groups=5
        )
    with pytest.raises(ValueError):
        derive_ep_straggler_profile(
            [10] * 12, num_ranks=4, num_nodes=2, num_redundant_experts=4, policy="hierarchical", num_groups=3
        )
    with pytest.raises(ValueError):
        derive_ep_straggler_profile(
            [10] * 8, num_ranks=4, num_nodes=2, num_redundant_experts=1, policy="hierarchical", num_groups=2
        )
    # Unknown policy or bad integer params.
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=2, policy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=0)
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=2, num_nodes=0)
    with pytest.raises(ValueError):
        derive_ep_straggler_profile([10, 20], num_ranks=2, num_redundant_experts=-1)


def test_derive_rank_skew_ns_scaling_and_validation():
    assert derive_rank_skew_ns(500, 1) == 0
    assert derive_rank_skew_ns(0, 144) == 0

    skew_32 = derive_rank_skew_ns(500, 32)
    skew_144 = derive_rank_skew_ns(500, 144)
    assert skew_32 == int(math.floor(500.0 * math.sqrt(2.0 * math.log(32))))
    assert skew_144 == int(math.floor(500.0 * math.sqrt(2.0 * math.log(144))))
    assert 0 < skew_32 < skew_144

    # Validation errors.
    with pytest.raises(ValueError):
        derive_rank_skew_ns(-1, 8)
    with pytest.raises(ValueError):
        derive_rank_skew_ns(float("nan"), 8)
    with pytest.raises(ValueError):
        derive_rank_skew_ns(float("inf"), 8)
    with pytest.raises(ValueError):
        derive_rank_skew_ns(True, 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        derive_rank_skew_ns(100, 0)
    with pytest.raises(ValueError):
        derive_rank_skew_ns(100, True)  # type: ignore[arg-type]


def test_estimate_static_pd_sizing_matches_pd_bench_anchor():
    res = estimate_static_pd_sizing(
        3.632,
        1.778,
        input_len=102400,
        output_len=1024,
        p_gpus_per_node=8,
        d_gpus_per_node=8,
        discount=0.90,
        max_nodes_per_side=16,
    )
    assert isinstance(res, StaticPDSizingResult)
    rec = res.recommended
    assert isinstance(rec, StaticPDRatioCandidate)
    assert rec.ratio_label == "1P2D"
    assert rec.num_p_nodes == 1
    assert rec.num_d_nodes == 2
    assert rec.total_gpus == 24
    assert rec.bottleneck == "D"
    assert math.isclose(rec.headroom_pct, (3.632 - 3.556) / 3.632 * 100.0, rel_tol=1e-9)
    assert 2.0 <= rec.headroom_pct <= 2.2
    assert math.isclose(rec.qps_ceiling, 3.556, rel_tol=1e-9)
    assert math.isclose(rec.qps_conservative, 3.556 * 0.90, rel_tol=1e-9)
    assert math.isclose(rec.output_tps_per_gpu_conservative, 136.5504, abs_tol=0.1)

    # All candidates are coprime and sorted by descending balance_score.
    for cand in res.candidates:
        assert math.gcd(cand.num_p_nodes, cand.num_d_nodes) == 1
        assert cand.balance_score <= rec.balance_score + 1e-12

    # Strict JSON-safe serialization.
    serialized = json.dumps(res.to_dict(), sort_keys=True, allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["recommended"]["ratio_label"] == "1P2D"
    assert decoded["recommended"]["total_gpus"] == 24


def test_estimate_static_pd_sizing_extreme_ratios_and_validation():
    # Extreme ratio still yields valid clamped candidate.
    extreme = estimate_static_pd_sizing(
        50.0,
        1.0,
        input_len=1024,
        output_len=128,
        max_nodes_per_side=8,
    )
    assert extreme.recommended.num_p_nodes == 1
    assert extreme.recommended.num_d_nodes == 8
    assert extreme.recommended.bottleneck == "D"

    # Symmetric ratio yields balanced 1P1D.
    sym = estimate_static_pd_sizing(2.0, 2.0, input_len=1024, output_len=1024)
    assert sym.recommended.ratio_label == "1P1D"
    assert sym.recommended.bottleneck == "balanced"
    assert sym.recommended.headroom_pct == 0.0

    # Validation errors.
    for bad_qps in (0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            estimate_static_pd_sizing(bad_qps, 1.0, input_len=128, output_len=64)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            estimate_static_pd_sizing(1.0, bad_qps, input_len=128, output_len=64)  # type: ignore[arg-type]
    for bad_disc in (0.0, -0.5, 1.01, float("nan"), True):
        with pytest.raises(ValueError):
            estimate_static_pd_sizing(
                1.0, 1.0, input_len=128, output_len=64, discount=bad_disc  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError):
        estimate_static_pd_sizing(1.0, 1.0, input_len=0, output_len=64)
    with pytest.raises(ValueError):
        estimate_static_pd_sizing(1.0, 1.0, input_len=128, output_len=0)
    with pytest.raises(ValueError):
        estimate_static_pd_sizing(1.0, 1.0, input_len=128, output_len=64, max_nodes_per_side=0)
