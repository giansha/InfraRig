"""Validate that serving comparisons require cold and matched requests."""

import pytest

from review.p0_serving_score import compare


def row(budget, wall, offset=500, cached=0):
    return {
        "budget": budget,
        "block": 1,
        "load": "long",
        "rep": 0,
        "wall_s": wall,
        "requests": [
            {
                "offset": offset,
                "ttft_s": wall - 0.31,
                "wall_s": wall,
                "last": {
                    "meta_info": {
                        "prompt_tokens": 131072,
                        "cached_tokens": cached,
                        "completion_tokens": 32,
                        "spec_accept_length": 2.0,
                    },
                    "output_ids": [7] * 32,
                    "text": "not part of the sanitized slice",
                },
            }
        ],
    }


def test_supplied_cold_pair_roundtrips_without_output_ids():
    report = compare([row(8192, 5.0), row(4096, 5.2)])
    pair = report["paired"]["long"]["pairs"][0]
    assert pair["wall_delta_ms"] == pytest.approx(-200)
    assert pair["matched_output_ids"] == 1
    assert not pair["within_3pct"]
    assert report["conditions"]["long"][8192]["tpot_proxy_s_median"] == pytest.approx(0.01)
    assert "last" not in report["observations"][0]["requests"][0]
    assert compare(report["observations"]) == report


def test_invalid_or_mismatched_rows_do_not_make_a_pair():
    a = row(4096, 5.2)
    assert compare([a, row(8192, 5.0, offset=501)])["paired"]["long"]["n"] == 0
    assert compare([a, row(8192, 5.0, cached=64)])["paired"]["long"]["n"] == 0
    ruled_out = compare([a, row(8192, 5.0)], {(4096, 1, "long", 0): "overlapping request"})
    assert ruled_out["observations"][0]["excluded"] == ["overlapping request"]
    assert ruled_out["unmatched_or_excluded"] == [(1, "long", 0)]
