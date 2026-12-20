"""Score same-process interleaved synthetic QSA measurements."""

import hashlib
import json
import statistics
import sys
from pathlib import Path


def summarize(path):
    path = Path(path)
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    grouped = {}
    for row in rows:
        if row["cached_tokens"] != 0 or row["mode"] not in ("baseline", "candidate"):
            raise ValueError("invalid request")
        key = row["offset"]
        pair = grouped.setdefault(key, [])
        if any(old["mode"] == row["mode"] for old in pair):
            raise ValueError("duplicate condition")
        if not isinstance(row.get("output_ids"), list) or len(row["output_ids"]) != 16:
            raise ValueError("missing generated IDs")
        pair.append(row)
    if not grouped or any(len(pair) != 2 for pair in grouped.values()):
        raise ValueError("incomplete pairs")
    pairs = []
    for offset, pair in sorted(grouped.items()):
        conditions = {row["mode"]: row for row in pair}
        base, test = conditions["baseline"], conditions["candidate"]
        pairs.append(
            {
                "offset": offset,
                "first": pair[0]["mode"],
                "baseline_ttft_s": base["ttft_s"],
                "candidate_ttft_s": test["ttft_s"],
                "ttft_delta_s": test["ttft_s"] - base["ttft_s"],
                "baseline_wall_s": base["wall_s"],
                "candidate_wall_s": test["wall_s"],
                "same_output_ids": base["output_ids"] == test["output_ids"],
                "baseline_clock_brackets": [base["clock_before"], base["clock_after"]],
                "candidate_clock_brackets": [test["clock_before"], test["clock_after"]],
            }
        )
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "count": len(pairs),
        "baseline_first": sum(p["first"] == "baseline" for p in pairs),
        "candidate_first": sum(p["first"] == "candidate" for p in pairs),
        "all_output_ids_match": all(p["same_output_ids"] for p in pairs),
        "baseline_median_ttft_s": statistics.median(p["baseline_ttft_s"] for p in pairs),
        "candidate_median_ttft_s": statistics.median(p["candidate_ttft_s"] for p in pairs),
        "median_paired_delta_s": statistics.median(p["ttft_delta_s"] for p in pairs),
        "pairs": pairs,
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2, sort_keys=True))
