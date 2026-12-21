"""Score matched, cold-prefix SGLang serving requests with client timestamps.

Mathematical Model:
    TTFT is elapsed time to the first SSE event. Approximate TPOT is
    (response wall - TTFT) / 31 for 32 output tokens. Goodput is the count
    meeting TTFT <= 2 s (burst) or 8 s (long) and TPOT <= 0.020 s, divided
    by workload wall. Pair by workload, shared input seed block, repetition
    and request offsets. Ratio is wall(8192) / wall(4096); the 3% diagnostic
    band uses max(wall) / min(wall) <= 1.03.
Reference(s): docs/zh/SUFFICIENCY.md and review/p0_serving_block.py.
Applicability:
    Fixed 4096/8192 chunk settings, cold 4x10240 or 1x131072 input,
    32 output tokens, matching synthetic inputs within each pair.
Simplifications & Omissions:
    TPOT includes response tail and client overhead. Pair ranges are
    descriptive. A matching token digest checks repeatability of observed
    output, not quality or equivalence in other conditions.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median


LOADS = {"burst": (10240, 4, 2), "long": (131072, 1, 8)}
ENGINE_TIMINGS = ("queue_time", "first_token_latency", "prefill_latency", "e2e_latency")


def identify(row):
    return (row["budget"], row["block"], row["load"], row["rep"])


def request_summary(request):
    if "last" not in request:
        return dict(request)
    final = request["last"] or {}
    meta = final.get("meta_info") or {}
    ids = final.get("output_ids")
    digest = (
        hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        if isinstance(ids, list) and len(ids) == 32
        else None
    )
    return {
        "offset": request["offset"],
        "ttft_s": request["ttft_s"],
        "wall_s": request["wall_s"],
        "prompt_tokens": meta.get("prompt_tokens"),
        "cached_tokens": meta.get("cached_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_verify_ct": meta.get("spec_verify_ct"),
        "engine_timings_s": {key: meta[key] for key in ENGINE_TIMINGS if key in meta},
        "output_ids_sha256": digest,
    }


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def normalize(row, exclusions):
    budget, block, load, rep = identify(row)
    if budget not in (4096, 8192) or load not in LOADS:
        raise ValueError(f"unexpected experimental condition {identify(row)}")
    length, count, limit = LOADS[load]
    requests = sorted(map(request_summary, row["requests"]), key=lambda request: request["offset"])
    reasons = set(row.get("excluded", ()))
    if identify(row) in exclusions:
        reasons.add(exclusions[identify(row)])
    if len(requests) != count or len({r["offset"] for r in requests}) != count:
        reasons.add("unexpected request count or duplicate inputs")
    if not positive(row["wall_s"]):
        reasons.add("invalid workload wall")
    passed = 0
    for request in requests:
        if request["prompt_tokens"] != length or request["completion_tokens"] != 32:
            reasons.add("unexpected prompt or output token count")
        if request["cached_tokens"] != 0:
            reasons.add("cold prefix not confirmed")
        first, wall = request["ttft_s"], request["wall_s"]
        request["tpot_proxy_s"] = None
        if not positive(first) or not positive(wall) or wall < first:
            reasons.add("invalid request timing")
        else:
            tpot = (wall - first) / 31
            request["tpot_proxy_s"] = tpot
            passed += first <= limit and tpot <= 0.020
    return {
        "budget": budget,
        "block": block,
        "load": load,
        "rep": rep,
        "requests": requests,
        "wall_s": row["wall_s"],
        "goodput_proxy_rps": None if reasons else passed / row["wall_s"],
        "excluded": sorted(reasons),
    }


def compare(rows, exclusions=None):
    observations = {}
    for row in rows:
        score = normalize(row, exclusions or {})
        identity = identify(score)
        if identity in observations:
            raise ValueError(f"duplicate run {identity}")
        observations[identity] = score
    if missing := (exclusions or {}).keys() - observations.keys():
        raise ValueError(f"exclusion does not identify a recorded run: {sorted(missing)}")
    pairs = {load: [] for load in LOADS}
    unmatched = []
    for block, load, rep in sorted({identity[1:] for identity in observations}):
        keys = [(budget, block, load, rep) for budget in (4096, 8192)]
        if any(key not in observations or observations[key]["excluded"] for key in keys):
            unmatched.append((block, load, rep))
            continue
        a, b = [observations[key] for key in keys]
        ra, rb = a["requests"], b["requests"]
        if [r["offset"] for r in ra] != [r["offset"] for r in rb]:
            unmatched.append((block, load, rep))
            continue
        pairs[load].append(
            {
                "block": block,
                "rep": rep,
                "ratio_8192_to_4096": b["wall_s"] / a["wall_s"],
                "within_3pct": max(a["wall_s"], b["wall_s"])
                <= 1.03 * min(a["wall_s"], b["wall_s"]),
                "wall_delta_ms": 1000 * (b["wall_s"] - a["wall_s"]),
                "matched_output_ids": sum(
                    left["output_ids_sha256"] is not None
                    and left["output_ids_sha256"] == right["output_ids_sha256"]
                    for left, right in zip(ra, rb)
                ),
                "comparable_output_ids": sum(
                    left["output_ids_sha256"] is not None and right["output_ids_sha256"] is not None
                    for left, right in zip(ra, rb)
                ),
            }
        )
    summaries = {}
    for load, results in pairs.items():
        ratios = [pair["ratio_8192_to_4096"] for pair in results]
        summaries[load] = {
            "pairs": results,
            "n": len(results),
            "within_3pct": sum(pair["within_3pct"] for pair in results),
            "wall_ratio_median": median(ratios) if ratios else None,
            "wall_ratio_range": [min(ratios), max(ratios)] if ratios else None,
        }
    conditions = {}
    for load in LOADS:
        conditions[load] = {}
        for budget in (4096, 8192):
            accepted = [
                r
                for r in observations.values()
                if r["load"] == load and r["budget"] == budget and not r["excluded"]
            ]
            requests = [request for r in accepted for request in r["requests"]]
            conditions[load][budget] = {
                "n_runs": len(accepted),
                "wall_s_median": median(r["wall_s"] for r in accepted) if accepted else None,
                "ttft_s_median": median(r["ttft_s"] for r in requests) if requests else None,
                "tpot_proxy_s_median": (
                    median(r["tpot_proxy_s"] for r in requests) if requests else None
                ),
                "goodput_proxy_rps_median": (
                    median(r["goodput_proxy_rps"] for r in accepted) if accepted else None
                ),
            }
    return {
        "observations": [observations[key] for key in sorted(observations)],
        "unmatched_or_excluded": unmatched,
        "conditions": conditions,
        "paired": summaries,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "inputs", type=Path, nargs="+", help="JSON Lines captures or sanitized rows"
    )
    parser.add_argument("--sanitize", type=Path, help="write normalized rows as JSON Lines")
    parser.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="BUDGET/BLOCK/LOAD/REP=REASON",
        help="keep a contaminated run in the output with the exclusion reason",
    )
    args = parser.parse_args()
    exclusions = {}
    for rule in args.exclude:
        key, reason = rule.split("=", 1)
        budget, block, load, rep = key.split("/")
        exclusions[(int(budget), int(block), load, int(rep))] = reason
    rows = (
        json.loads(line)
        for path in args.inputs
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    results = compare(rows, exclusions)
    if args.sanitize:
        data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in results["observations"])
        args.sanitize.write_text(data, encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
