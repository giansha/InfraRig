"""Regression tests for v0.3B offline controlled benchmarks."""

from __future__ import annotations

import json
import subprocess
import sys

from experiments.validation.research_v03b_benchmarks import run_all_benchmarks


def test_offline_v03b_benchmarks_reproducible(tmp_path):
    report = run_all_benchmarks()
    assert report["schema"] == 1

    # Strict JSON determinism and finite numeric check.
    encoded = json.dumps(report, sort_keys=True, allow_nan=False)
    roundtrip = json.loads(encoded)
    assert roundtrip["schema"] == 1

    # 1. Probe efficiency vs exact random permutation baseline.
    pb = report["probe_benchmark"]
    assert pb["voi_mean_probes_to_resolve"] <= pb["random_mean_probes_to_resolve"]
    assert pb["voi_mean_probes_to_resolve"] <= pb["fixed_mean_probes_to_resolve"]
    assert set(pb["scenarios"]) == {
        "qwen_service_mixed_cold_spill",
        "qwen_d3_spec_and_spill",
        "coloc_qos_cliff",
    }

    # 2. Migration audit negative-transfer detection and honest config_source tagging.
    mb = report["migration_benchmark"]
    assert mb["high_risk_recall"] == 1.0
    assert mb["cases"]["qwen4_to_dense_32b_bf16"]["config_source"] == "public_spec_fixture"
    assert mb["cases"]["qwen4_to_full_attn_moe_120b_a12b"]["config_source"] == "public_spec_fixture"
    assert mb["cases"]["qwen4_to_full_attn_moe_120b_a12b"]["attn_indexer_tier"] == "unseen_operator_family"
    assert mb["cases"]["exact_v_to_fp4_pv"]["gqa_attention_tier"] == "quant_or_backend_changed"

    # 3. Structural model_diff defect recall and legitimate @subsystem refine precision.
    db = report["model_diff_benchmark"]
    assert db["defects_injected"] == 6
    assert db["defects_detected"] == 6
    assert db["recall"] == 1.0
    assert db["false_positive_rate"] == 0.0

    # CLI end-to-end check writing --out JSON.
    out_path = tmp_path / "v03b_bench.json"
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.validation.research_v03b_benchmarks", "--out", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written["schema"] == 1
    assert written["model_diff_benchmark"]["recall"] == 1.0
    assert written["migration_benchmark"]["high_risk_recall"] == 1.0
