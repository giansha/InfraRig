"""Summarize paired synthetic QSA diagnostic requests.

The order is fixed and the two services are restarted between conditions.
Individual matching generated token IDs are a narrow functional check only.
"""

import json
import statistics
import sys
from pathlib import Path


def load(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if len(rows) != 4 or len({row["offset"] for row in rows}) != 4:
        raise ValueError("expected four distinct cold-request inputs")
    return {row["offset"]: row for row in rows}


def compare(baseline, candidate):
    base, modified = load(baseline), load(candidate)
    if base.keys() != modified.keys():
        raise ValueError("mismatched requests")
    pairs = []
    for key in sorted(base):
        a, b = base[key], modified[key]
        if (a["prompt_tokens"], a["cached_tokens"]) != (10240, 0):
            raise ValueError("baseline was not a cold 10K request")
        if (b["prompt_tokens"], b["cached_tokens"]) != (10240, 0):
            raise ValueError("candidate was not a cold 10K request")
        if not all(
            isinstance(row.get("output_ids"), list) and len(row["output_ids"]) == 16
            for row in (a, b)
        ):
            raise ValueError("missing expected generated token IDs")
        pairs.append(
            {
                "offset": key,
                "baseline_ttft_s": a["ttft_s"],
                "candidate_ttft_s": b["ttft_s"],
                "baseline_wall_s": a["wall_s"],
                "candidate_wall_s": b["wall_s"],
                "identical_output_ids": a["output_ids"] == b["output_ids"],
            }
        )
    return {
        "pairs": pairs,
        "baseline_median_ttft_s": statistics.median(p["baseline_ttft_s"] for p in pairs),
        "candidate_median_ttft_s": statistics.median(p["candidate_ttft_s"] for p in pairs),
    }


if __name__ == "__main__":
    print(json.dumps(compare(*sys.argv[1:]), indent=2))
