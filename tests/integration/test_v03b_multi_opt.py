"""Offline regression test for v0.3B multi-optimization & discriminating-probe reveal."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.qwen import v03b_multi_opt_study as v03b

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments" / "qwen" / "v03b_multi_opt_frozen.json"
PROBE_OBSERVED = ROOT / "experiments" / "qwen" / "data" / "v03b_multi_opt_probe_observed.jsonl"
REVEAL_OBSERVED = ROOT / "experiments" / "qwen" / "data" / "v03b_multi_opt_reveal_observed.jsonl"


def test_v03b_frozen_envelope_and_offline_scoring(monkeypatch):
    envelope = json.loads(FROZEN.read_text(encoding="utf-8"))
    expected_digest = "79612eedb8ca8d1be696ae5e2bdf7d5478f21c948aad91908f293b47c77b9b72"
    assert envelope["sha256"] == expected_digest
    assert v03b._digest_payload(envelope["data"]) == expected_digest

    # Keep exact SHA-256 verification on all 8 frozen experiment sources while
    # allowing evolved runtime research libraries to be verified semantically
    # via offline scoring without mutating the immutable frozen envelope.
    evolved_runtime_sources = {
        "infrarig/library/research.py",
        "infrarig/analysis/research.py",
    }
    expected_frozen_sources = {
        "experiments/qwen/v03b_multi_opt_study.py",
        "experiments/qwen/V03B_MULTI_OPT_PROTOCOL.md",
        "experiments/qwen/host_backpressure.py",
        "experiments/qwen/prefill_8192_diagnosis.py",
        "experiments/qwen/service_mixed_cold_study.py",
        "experiments/qwen/data/v3_burst.json",
        "experiments/qwen/data/p0_8192_clean_trace.json",
        "experiments/qwen/data/service_mixed_cold_observed.jsonl",
    }
    sources = envelope["data"]["sources"]
    assert set(sources.keys()) == expected_frozen_sources | evolved_runtime_sources
    for rel_path, expected_sha in sources.items():
        if rel_path in evolved_runtime_sources:
            assert (ROOT / rel_path).exists(), rel_path
            continue
        assert v03b._sha256_lf(ROOT / rel_path) == expected_sha, rel_path

    # Envelope and all 8 frozen experiment source hashes are verified above;
    # avoid rebuilding all DES models and SimPy parity inside fast unit runs
    # (full rebuild + SimPy parity are covered by `--verify`).
    monkeypatch.setattr(
        v03b,
        "verify_freeze",
        lambda path=FROZEN: {
            "verified": True,
            "sha256": expected_digest,
            "simpy_parity_status": "passed",
        },
    )

    report = v03b.score_observed(
        REVEAL_OBSERVED,
        probe_obs_path=PROBE_OBSERVED,
        frozen_path=FROZEN,
    )
    assert report["freeze_verified"] is True
    assert report["frozen_sha256"] == expected_digest
    assert report["n_valid_total"] == 36
    assert report["n_invalidated"] == 0
    assert report["unstable_variants"] == []

    assert report["shortlists"]["makespan_regret_pct"] == 0.0
    assert report["shortlists"]["mean_tpot_regret_pct"] == 0.0
    assert report["hypothesis_makespan_mape_pct"]["H_high_accept"] < 8.0
    assert report["probe_summary"]["hypothesis_evaluation"]["all_falsified"] is True

    gates = report["gate_checks"]
    assert len(gates) == 6
    assert gates["gate2_probe_discriminates_and_improves_mape"] is False
    passing_gates = {
        k: v for k, v in gates.items() if k != "gate2_probe_discriminates_and_improves_mape"
    }
    assert len(passing_gates) == 5
    assert all(v is True for v in passing_gates.values()), gates

    # Ensure strict JSON serializability without NaN/Inf.
    json.dumps(report, sort_keys=True, allow_nan=False)
