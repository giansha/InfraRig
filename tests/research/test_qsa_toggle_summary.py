"""Check interleaved scoring and rejection of incomplete measurements."""

import json

import pytest

from review.qsa_toggle_summary import summarize
from review.qsa_toggle_repeat_summary import summarize as summarize_repeats


def make_row(offset, mode, ttft):
    return {
        "offset": offset,
        "mode": mode,
        "ttft_s": ttft,
        "wall_s": ttft + 0.1,
        "cached_tokens": 0,
        "output_ids": list(range(16)),
        "clock_before": None,
        "clock_after": None,
    }


def test_interleaved_summary_keeps_paired_order(tmp_path):
    path = tmp_path / "records.jsonl"
    rows = [
        make_row(1, "candidate", 0.5),
        make_row(1, "baseline", 0.6),
        make_row(2, "baseline", 0.8),
        make_row(2, "candidate", 0.7),
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    result = summarize(path)
    assert result["baseline_first"] == result["candidate_first"] == 1
    assert result["all_output_ids_match"]
    assert result["median_paired_delta_s"] == pytest.approx(-0.1)
    rows[0]["cached_tokens"] = 1
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    with pytest.raises(ValueError, match="invalid request"):
        summarize(path)


def test_repeat_reports_variation_within_each_mode(tmp_path):
    path = tmp_path / "repeats.jsonl"
    rows = [make_row(2200, mode, 1.0) for mode in ("baseline", "candidate") * 2]
    rows[2]["output_ids"][4] = 100
    rows[3]["output_ids"][4] = 100
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    result = summarize_repeats(path)
    assert len(result["modes"]["baseline"]) == 2
    assert result["modes"]["baseline"] == result["modes"]["candidate"]
