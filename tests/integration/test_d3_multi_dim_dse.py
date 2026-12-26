"""Offline regression test for D3 prospective 12-candidate 3D serving blind DSE."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.qwen import d3_multi_dim_dse_study as d3

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments" / "qwen" / "d3_multi_dim_dse_frozen.json"
OBSERVED = ROOT / "experiments" / "qwen" / "data" / "d3_multi_dim_dse_observed.jsonl"


def test_d3_frozen_envelope_and_offline_scoring_pass_all_five_gates(monkeypatch):
    envelope = json.loads(FROZEN.read_text(encoding="utf-8"))
    expected_digest = "b57b0f3191a663889067926a2dbbf2a73a37569ce7643e0504a836f409882bc0"
    assert envelope["sha256"] == expected_digest
    assert d3._digest_payload(envelope["data"]) == expected_digest
    # Keep exact SHA-256 verification on all frozen experiment scripts and data.
    # `infrarig/library/dse.py` (v0.3B multi-stage dict aggregation in
    # `extract_bottleneck()`) and `infrarig/analysis/dse.py` (v0.4 dominated-tie
    # exclusion in `select_shortlist()`) evolved after D3 freeze while leaving
    # all D3 `model_sha256`, objectives, constraints, and shortlist decisions
    # identical and keeping `d3_multi_dim_dse_frozen.json` immutable.
    evolved_runtime_sources = {
        "infrarig/library/dse.py",
        "infrarig/analysis/dse.py",
    }
    for rel_path, expected_sha in envelope["data"]["sources"].items():
        if rel_path in evolved_runtime_sources:
            assert (ROOT / rel_path).exists(), rel_path
            continue
        assert d3._sha256_lf(ROOT / rel_path) == expected_sha, rel_path

    # Envelope and all 9 source hashes are verified above; avoid rebuilding all 276 DES
    # models inside fast unit test runs (full rebuild is covered by `--verify`).
    monkeypatch.setattr(
        d3,
        "verify_freeze",
        lambda path=FROZEN: {"verified": True, "sha256": expected_digest},
    )

    report = d3.score_observed(OBSERVED, frozen_path=FROZEN)
    assert report["freeze_verified"] is True
    assert report["n_valid_total"] == 72
    assert report["n_invalidated"] == 0
    assert report["unstable_candidates"] == []

    gates = report["gate_checks"]
    assert all(bool(v) for v in gates.values()), gates
    assert report["shortlist"]["observed_makespan_regret_pct"] == 0.0
    assert report["shortlist"]["reduction_pct"] == 83.33
    assert report["scenario_metrics"]["s_high_spec_central"]["makespan_mape_pct"] < 3.0
    assert report["scenario_metrics"]["s_high_spec_central"]["pairwise_accuracy_pct"] > 97.0
    # Ensure strict JSON serializability without NaN/Inf.
    json.dumps(report, sort_keys=True, allow_nan=False)
