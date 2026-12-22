"""Freeze and score the planning disagreement on the existing Qwen4 target."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from .campaign_study import evaluate, gain_range

ARMS = ("eager", "startup-1536", "demand-1024")
SOURCE = Path(__file__).resolve().parents[2]
RUNNERS = (
    "sglang_prefill_graph_live.py",
    "sglang_multibucket_live.py",
    "run_sglang_multibucket.sh",
)


def freeze():
    report = evaluate("burst_1536", "limited")
    forecast = {
        "schema_version": 1,
        "evidence_mode": report["evidence_mode"],
        "target": {
            "gpu": "RTX 5090 D",
            "model": "Qwen4-35B-A3B-NVFP4-Abliterated",
            "draft": "Qwen4-35B-A3B-Dflash2",
            "sglang_revision": "8f304aa56a51ce6bedacc4461ce5a2f2082794c3",
            "sglang_working_diff_sha256": "52e43073245dec46bf76698f9628b476db275c31947bf7c48639ff33f578298e",
        },
        "runner_sha256": {
            name: hashlib.sha256(
                (SOURCE / "review" / name).read_bytes().replace(b"\r\n", b"\n")
            ).hexdigest()
            for name in RUNNERS
        },
        "arrivals": [[at, int(bucket)] for at, bucket in report["arrivals_ms_and_bucket"]],
        "run_order": [list(ARMS[i:] + ARMS[:i]) for i in range(len(ARMS))],
        "reference": report["profile_choice"],
        "candidate": report["timeline_choice"],
        "gain_percent_interval": gain_range(
            report, report["timeline_choice"], report["profile_choice"]
        ),
        "budget": report["budget"],
        "boundary": (
            "After engine ready and common eager warmup, shift the frozen trace so the first "
            "arrival is at epoch zero. One in-flight request. Measure arrival to first token "
            "including replay queueing and first on-demand capture. Evaluate added startup "
            "capture and board memory independently as feasibility guards."
        ),
        "win_rule": (
            "All 240 matched first tokens must agree and all replay checks must pass. "
            "The recommended policy must have positive mean-TTFT gains in every block, "
            "stay within the board headroom and startup-capture guards in every block, "
            "and beat Eager mean TTFT in every block. Interval coverage is reported separately."
        ),
    }
    return forecast


def score(forecast, forecast_digest, rows):
    workload = forecast["arrivals"]
    if len(rows) != sum(map(len, forecast["run_order"])):
        raise ValueError("incomplete measured run matrix")
    for row in rows:
        if row["forecast_sha256"] != forecast_digest:
            raise ValueError("measurement used a different forecast")
        for key in ("ttft_ns", "service_ns", "first_token_ids", "graph_replay_segments"):
            if len(row[key]) != len(workload):
                raise ValueError(f"incomplete request series: {key}")
        mode = {"startup-1536": 1536, "demand-1024": 1024, "eager": None}[row["arm"]]
        if any(
            (segments > 0) != (bucket == mode)
            for segments, (_, bucket) in zip(row["graph_replay_segments"], workload, strict=True)
        ):
            raise ValueError("recorded replay differs from the frozen policy")
    result = []
    candidate_name, reference_name = forecast["candidate"], forecast["reference"]
    for block, order in enumerate(forecast["run_order"]):
        matched = sorted(
            (row for row in rows if row["block"] == block), key=lambda row: row["position"]
        )
        if [row["arm"] for row in matched] != order or [row["position"] for row in matched] != list(
            range(3)
        ):
            raise ValueError(f"block {block} does not follow the frozen rotation")
        by_arm = {row["arm"]: row for row in matched}
        eager = by_arm["eager"]
        if any(row["prompt_sha256"] != eager["prompt_sha256"] for row in matched):
            raise ValueError("paired arms used different input prompts")
        token_matches = sum(
            len(set(tokens)) == 1
            for tokens in zip(*(row["first_token_ids"] for row in matched), strict=True)
        )
        arms = {}
        for name, row in by_arm.items():
            ordered = sorted(row["ttft_ns"])
            delta_mib = row["peak_board_mib"] - eager["peak_board_mib"]
            capture = (row["capture_ns"] or 0) / 1e6
            arms[name] = {
                "mean_ttft_ms": mean(ordered) / 1e6,
                "p95_ttft_ms": ordered[(95 * len(ordered) + 99) // 100 - 1] / 1e6,
                "ready_ms": row["start_to_ready_ns"] / 1e6,
                "capture_ms": capture,
                "incremental_board_mib": delta_mib,
                "feasible": delta_mib <= forecast["budget"]["graph_mib"]
                and (
                    name != "startup-1536" or capture <= forecast["budget"]["incremental_ready_ms"]
                ),
            }
        candidate = arms[candidate_name]["mean_ttft_ms"]
        reference = arms[reference_name]["mean_ttft_ms"]
        result.append(
            {
                "block": block,
                "matching_first_tokens": token_matches,
                "arms": arms,
                "paired_gain_percent": 100 * (reference - candidate) / reference,
                "beats_eager": candidate < arms["eager"]["mean_ttft_ms"],
            }
        )
    gains = [row["paired_gain_percent"] for row in result]
    matches = sum(row["matching_first_tokens"] for row in result)
    eligible = all(row["arms"][candidate_name]["feasible"] for row in result)
    low, high = forecast["gain_percent_interval"]
    return {
        "classification": "external controlled SGLang diagnostic; EvoEngine acceptance not run",
        "blocks": result,
        "matched_first_tokens": matches,
        "expected_first_tokens": len(workload) * len(result),
        "median_paired_gain_percent": median(gains),
        "blocks_inside_forecast_interval": sum(low <= gain <= high for gain in gains),
        "candidate_supported": (
            matches == len(workload) * len(result)
            and eligible
            and all(gain > 0 for gain in gains)
            and all(row["beats_eager"] for row in result)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--forecast", type=Path)
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    if args.freeze:
        with args.freeze.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(freeze(), stream, indent=2)
            stream.write("\n")
        return
    raw = args.forecast.read_bytes()
    rows = [json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines()]
    print(json.dumps(score(json.loads(raw), hashlib.sha256(raw).hexdigest(), rows), indent=2))


if __name__ == "__main__":
    main()
