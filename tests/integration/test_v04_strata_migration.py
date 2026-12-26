"""Offline regression test for the v0.4 live Strata cross-engine migration & Blind Agent reveal."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.strata import v04_strata_migration_study as v04

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments" / "strata" / "v04_strata_migration_frozen.json"
EXPECTED_SHA256 = "20020db9413306d748e6466229f6356e44168af88505c7310ae37c28aa9d28c3"


def test_v04_strata_frozen_integrity_and_dual_scoring():
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert frozen["frozen_envelope_sha256"] == EXPECTED_SHA256

    # All 4 frozen static inputs (including Blind Agent's unmodified predictions) must match SHA-256.
    cur_sources = v04._source_hashes()
    assert len(frozen["sources"]) == 4
    for rel, exp_sha in frozen["sources"].items():
        assert cur_sources[rel] == exp_sha, f"frozen source changed: {rel}"

    score = v04.score_study()
    assert score["frozen_envelope_sha256"] == EXPECTED_SHA256
    assert score["gates_total"] == 4
    assert score["gates_passed"] == 1

    # Gate 1 (VRAM capacity & accuracy) passes for both Reference and Blind External Agent.
    g1 = score["gates"]["gate1_vram"]
    assert g1["pass"] is True
    assert g1["class_correct"] == 7
    assert g1["class_total"] == 7
    assert g1["feasible_vram_mape_pct"] < 5.0

    # Gates 2-4 honestly fail due to unmodeled Windows unpinned mmap (~1.3 GB/s) & c256 decode win.
    assert score["gates"]["gate2_envelope"]["pass"] is False
    assert score["gates"]["gate3_ranking"]["pass"] is False
    assert score["gates"]["gate3_ranking"]["total_regret_pct"] == 0.0
    assert score["gates"]["gate4_accuracy"]["pass"] is False
    assert score["gates"]["gate4_accuracy"]["simpy_parity"] == "passed"
    assert score["gates"]["gate4_accuracy"]["max_rel_mad_pct"] < 5.0

    # Blind External Agent side-by-side metrics.
    blind = score["blind_agent_score"]
    assert blind["vram_class_correct"] == 7
    assert blind["vram_class_total"] == 7
    assert blind["feasible_vram_mape_pct"] < 5.0
    assert blind["shortlist_total_regret_pct"] == 0.0
    assert blind["pairwise_total"]["correct"] == 9
    assert blind["pairwise_total"]["decidable"] == 13
    assert blind["simpy_parity"] == "passed"

    json.dumps(score, sort_keys=True, allow_nan=False)
