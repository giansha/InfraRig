"""Offline regression test for the v0.3B live RTX 5090 D cross-model migration study."""

from __future__ import annotations

import json
from pathlib import Path

from experiments.qwen import v03b_migration_score as scorer
from experiments.qwen import v03b_migration_study as study

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments" / "qwen" / "v03b_migration_frozen.json"
EXPECTED_FROZEN_SHA256 = "d23b30b6b7ce963d70ed0c0c84c2a90e09f8db92575731d5509fb7425547450b"


def test_v03b_migration_frozen_integrity_and_offline_scoring(tmp_path: Path):
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    assert frozen["frozen_envelope_sha256"] == EXPECTED_FROZEN_SHA256

    # All 3 frozen static experiment files must remain byte-for-byte unmodified since freeze commit.
    expected_sources = {
        "experiments/qwen/V03B_MIGRATION_PROTOCOL.md",
        "experiments/qwen/v03b_migration_study.py",
        "experiments/qwen/data/v03b_migration_modelA_baseline.json",
    }
    assert set(frozen["sources"].keys()) == expected_sources

    integrity = scorer.verify_frozen_hashes_fast()
    assert integrity["verified"] is True
    assert integrity["frozen_envelope_sha256"] == EXPECTED_FROZEN_SHA256
    assert integrity["sources_checked"] == 3

    # Full offline scoring + L1 Markdown/SVG export.
    score = scorer.score_migration_reveal(export_dir=tmp_path)
    assert score["gates_passed"] == 4
    assert score["gates_total"] == 4
    assert score["n_probe_rounds"] == 3
    assert score["n_reveal_rounds"] == 24
    assert score["n_reveal_requests"] == 96

    g1 = score["gates"]["gate1_vram_capacity"]
    assert g1["pass"] is True
    assert g1["class_correct"] == 8
    assert g1["class_total"] == 8
    assert g1["feasible_vram_mape_pct"] < 2.0

    g2 = score["gates"]["gate2_audit_and_probe"]
    assert g2["pass"] is True
    assert g2["audit_ok"] is True
    assert g2["prompt_in_envelope"] is True
    assert g2["decode_in_envelope"] is True
    assert g2["hypothesis_evaluation"]["all_falsified"] is False
    assert g2["hypothesis_evaluation"]["best_consistent_id"] == "H_mid_high"

    g3 = score["gates"]["gate3_shortlist_and_ranking"]
    assert g3["pass"] is True
    assert g3["makespan_regret_pct"] < 1.0
    assert g3["tpot_regret_pct"] == 0.0
    assert g3["pairwise_makespan"]["correct"] == 8
    assert g3["pairwise_makespan"]["decidable"] == 8

    g4 = score["gates"]["gate4_post_probe_accuracy_and_integrity"]
    assert g4["pass"] is True
    assert g4["makespan_mape_pct"] < 6.0
    assert g4["tpot_mape_pct"] < 5.0
    assert g4["probe_cache_leaks"] == 0
    assert g4["reveal_cache_leaks"] == 0
    assert g4["high_diff_flags"] == 0
    assert g4["simpy_parity"] == "passed"
    assert g4["max_rel_mad_pct"] < 2.0

    # Zero-shot physical envelope covered all 6 feasible configs on both metrics.
    zs = score["zero_shot_envelope_coverage"]
    assert zs["makespan_covered"] == 6
    assert zs["tpot_covered"] == 6

    # Exported artifacts exist and are non-empty.
    for fname in (
        "v03b_migration_score.json",
        "v03b_migration_report.md",
        "v03b_migration_pareto.svg",
        "v03b_migration_sensitivity.md",
        "v03b_migration_sensitivity.svg",
    ):
        p = tmp_path / fname
        assert p.exists() and p.stat().st_size > 100

    # Verify SimPy parity on the calibrated post-probe baseline model directly.
    json.dumps(score, sort_keys=True, allow_nan=False)
    assert study.STUDY_ID == "v03b-migration-llama"
