"""Offline reproducibility and integrity tests for V2-new-shapes reveal scoring."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.grouped import v2_shapes_reveal as reveal
from experiments.grouped.v2_shapes_study import FROZEN_PATH, ROOT, _digest

OBSERVED_PATH = ROOT / "v2_shapes_observed.json"


def test_locked_sources_and_frozen_digest_match() -> None:
    doc = reveal.load_frozen(FROZEN_PATH)
    checked = reveal.verify_locked_sources(doc)
    assert set(checked) == {
        "benchmark.cu",
        "V2_SHAPES_PROTOCOL.md",
        "v2_shapes_study.py",
        "infrarig/library/subcore.py",
    }
    assert doc["sha256"] == "6c6b03af6df1f722172a84f6652a4b39ae6625c9ee79cc14b8fe2ca633c191c1"


def test_verify_locked_sources_rejects_tampered_digest() -> None:
    doc = reveal.load_frozen(FROZEN_PATH)
    bad = json.loads(json.dumps(doc))
    bad["data"]["bounds"]["tie_percent"] = 99
    assert bad["sha256"] != _digest(bad["data"])
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reveal.verify_locked_sources(bad)


def test_offline_score_reproducible_from_archived_observed() -> None:
    doc = reveal.load_frozen(FROZEN_PATH)
    raw = json.loads(OBSERVED_PATH.read_text(encoding="utf-8"))
    report_a = reveal.score_observed(doc, raw)
    report_b = reveal.score_observed(doc, raw)
    assert report_a == report_b
    assert report_a["forecast_sha256"] == doc["sha256"]
    assert raw["cpu_reference"] == "exact"
    assert raw["device"] == doc["data"]["device"]
    assert set(report_a["models"]) == {
        "subcore_des_ns",
        "physical_central_clock_ns",
        "pipeline_central_clock_ns",
    }
    for case in ("v2_graded", "v2_extreme"):
        assert len(raw["samples_ns"][case]["4"]) == 21
        assert len(raw["samples_ns"][case]["8"]) == 21
        assert len(raw["samples_ns"][case]["16"]) == 21
        assert case in report_a["canonical_subcore_score"]["cases"]
    # Canonical v2_shapes_study.score must agree exactly on MAPE and pair counts.
    canon = report_a["canonical_subcore_score"]
    subcore = report_a["models"]["subcore_des_ns"]
    assert subcore["overall_mape_pct"] == pytest.approx(canon["overall_mape_pct"])
    assert subcore["direction_correct"] == canon["direction_correct"]
    assert subcore["direction_decidable"] == canon["direction_decidable"]


def test_score_rejects_mismatched_forecast_hash() -> None:
    doc = reveal.load_frozen(FROZEN_PATH)
    raw = json.loads(OBSERVED_PATH.read_text(encoding="utf-8"))
    bad_raw = dict(raw, forecast="0" * 64)
    with pytest.raises(ValueError, match="forecast digest mismatch"):
        reveal.score_observed(doc, bad_raw)


def test_cli_offline_score_matches_api() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [sys.executable, "-m", "experiments.grouped.v2_shapes_reveal", "--score"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    cli_report = json.loads(proc.stdout)
    api_report = reveal.score_observed(
        reveal.load_frozen(FROZEN_PATH),
        json.loads(OBSERVED_PATH.read_text(encoding="utf-8")),
    )
    assert cli_report == api_report
