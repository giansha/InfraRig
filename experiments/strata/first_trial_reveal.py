"""Score the frozen Strata campaign without feeding observations into forecasts."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median

POLICIES = ("off", "one", "two")


def score(raw, rows):
    frozen = json.loads(raw)
    digest = sha256(raw).hexdigest()
    order = [
        (block, state, budget)
        for block, cases in enumerate(frozen["run_order"])
        for state, budget in cases
    ]
    observed = [(r["block"], r["state"], r["budget"]) for r in rows]
    if order != observed or any(row["freeze_sha256"] != digest for row in rows):
        raise ValueError("incomplete measurement, wrong order or freeze mismatch")
    for row in rows:
        if not isfinite(row["ms_per_token"]) or row["ms_per_token"] <= 0:
            raise ValueError("decode timings must be positive")
        if row["steps"] != len(frozen["workload"]["continuation"]):
            raise ValueError("decode token counts differ")
        if row["argmax"] != rows[0]["argmax"] or any(
            abs(a - b) > 1e-4
            for a, b in zip(row["target_logit"], rows[0]["target_logit"], strict=True)
        ):
            raise ValueError("reported logits do not match")
    report = {}
    for state, comparisons in frozen["comparison"].items():
        measurements = {
            p: [r for r in rows if r["state"] == state and r["budget"] == budget]
            for budget, p in enumerate(POLICIES)
        }
        centers = {
            p: median(r["ms_per_token"] for r in values) for p, values in measurements.items()
        }
        mad = {
            p: median(abs(r["ms_per_token"] - centers[p]) for r in values) / centers[p]
            for p, values in measurements.items()
        }
        stable = max(mad.values()) <= frozen["relative_mad_limit_percent"] / 100
        best = min(centers, key=centers.get)
        tie = [
            p
            for p, value in centers.items()
            if value
            <= centers[best] * (1 + max(frozen["tie_percent"] / 100, 2 * max(mad[best], mad[p])))
        ]
        report[state] = {
            "median_ms_per_token": centers,
            "relative_mad_percent": {p: 100 * value for p, value in mad.items()},
            "median_prefetch_used": {
                p: median(r["used"] for r in values) for p, values in measurements.items()
            },
            "median_prefetch_issued": {
                p: median(r["issued"] for r in values) for p, values in measurements.items()
            },
            "measured_tie_set": tie if stable else None,
            "comparison": {
                method: {
                    "choice": settings["first_trial"],
                    "regret_percent": (
                        None
                        if settings["first_trial"] is None or not stable
                        else 100 * (centers[settings["first_trial"]] / centers[best] - 1)
                    ),
                }
                for method, settings in comparisons.items()
            },
        }
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--freeze", type=Path, required=True)
    cli.add_argument("--measurements", type=Path, required=True)
    args = cli.parse_args()
    raw = args.freeze.read_bytes()
    rows = [json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(score(raw, rows), indent=2))


if __name__ == "__main__":
    main()
