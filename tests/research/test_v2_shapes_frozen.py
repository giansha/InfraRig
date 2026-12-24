"""Regression tests for the frozen V2-new-shapes holdout blind test."""

import json

from experiments.grouped import v2_shapes_study as v2
from experiments.grouped.forecast import LOADS as T6_LOADS


def test_v2_shapes_frozen_matches_des_rebuild():
    saved = json.loads(v2.FROZEN_PATH.read_text(encoding="utf-8"))
    rebuilt = v2.build_frozen()
    assert saved == rebuilt
    assert saved["data"]["candidate_id"] == "V2-new-shapes"
    assert saved["data"]["status"] == "frozen_awaiting_reveal"


def test_v2_shapes_isolated_from_disclosed_t6():
    for rows in v2.V2_LOADS.values():
        assert sum(rows) == 300
        assert len(rows) == 4
        assert rows not in T6_LOADS.values()


def test_v2_shapes_scoring_enforces_stability_and_tie_rules():
    frozen = json.loads(v2.FROZEN_PATH.read_text(encoding="utf-8"))
    # Synthetic perfect-match observation should yield 0% MAPE and full direction accuracy.
    perfect = {}
    for case in v2.V2_LOADS:
        central = frozen["data"]["forecasts"][case]["central"]
        actual = {m: central[m]["subcore_des_ns"] for m in ("4", "8", "16")}
        mad = {"4": 0.002, "8": 0.002, "16": 0.002}
        perfect[case] = (actual, mad)
    scored = v2.score(frozen, perfect)
    assert scored["overall_mape_pct"] < 1e-9
    assert scored["direction_correct"] == scored["direction_decidable"]
    for case in v2.V2_LOADS:
        assert scored["cases"][case]["stable"] is True

    # Unstable MAD (>10%) must abstain and skip decidable direction counts.
    unstable = {
        case: (actual, {"4": 0.15, "8": 0.01, "16": 0.01}) for case, (actual, _) in perfect.items()
    }
    scored_unstable = v2.score(frozen, unstable)
    assert scored_unstable["direction_decidable"] == 0
    for case in v2.V2_LOADS:
        assert scored_unstable["cases"][case]["stable"] is False
        assert scored_unstable["cases"][case]["choice"] is None
