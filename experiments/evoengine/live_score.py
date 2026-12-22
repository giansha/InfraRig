"""Freeze a cross-target graph hypothesis, then score paired GPU processes."""

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path
from statistics import median

from .graph import POLICIES, Costs, run
from .study import boundaries, load_observations

CHECKPOINT = "Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"


def forecast():
    """Transfer the dimensionless busy-time crossover and replay the serial model.

    Mathematical Model:
        For each public APXInf anchor j, use H*=C_j/(E_j-G_j).
        Combine the SM100 64-token E and G with assumed C=round(H* * (E-G)).
    Reference(s):
        EvoEngine's fixed-bucket recipe at the revision in observations.json.
    Applicability:
        Pre-measurement hypothesis for the same dense Qwen3 path on RTX 5090 D.
    Simplifications & Omissions:
        Assumes transfer of both SM100 warm costs and APXInf amortization ratios;
        target-specific accuracy and first replay overhead are unvalidated.
    """
    public = load_observations()
    warm = public["sm100"]["points"][0]
    eager, replay = warm["eager_ns"], warm["replay_ns"]
    anchors = {}
    for label in ("screen", "service"):
        row = public["rtx4090"][label]
        ratio = Fraction(row["capture_ns"], row["eager_ns"] - row["replay_ns"])
        costs = Costs(eager, replay, round(ratio * (eager - replay)))
        durations = {}
        for count in (5, 6, 7, 8, 16):
            requests = [(0, True)] * count
            durations[str(count)] = {
                policy: run(policy, costs, requests)["busy_ns"] for policy in POLICIES
            }
        anchors[label] = {
            "capture_ns": costs.capture_ns,
            "boundaries": boundaries(costs),
            "busy_ns_by_hits": durations,
        }
    return {
        "checkpoint": CHECKPOINT,
        "engine_revision": public["revision"],
        "target_gpu": "NVIDIA GeForce RTX 5090 D",
        "prompt_tokens": 64,
        "batch_size": 1,
        "requests_per_process": 16,
        "blocks": [list(order) for order in itertools.permutations(POLICIES)],
        "eager_prior_ns": eager,
        "warm_replay_prior_ns": replay,
        "anchors": anchors,
        "strict_busy_crossover_hypothesis": [6, 8],
        "acceptance": (
            "Both graph arms have a median sustained crossover in [6,8], lose or tie at five "
            "hits in at least four of six blocks, and win at eight in at least four of six blocks."
        ),
    }


def _crossover(gains):
    # Identify the first count after which all measured counts stay positive.
    losses = [k for k, saved in enumerate(gains, 1) if saved <= 0]
    last_loss = max(losses, default=0)
    return last_loss + 1 if last_loss < len(gains) else None


def _score_block(rows, order, registered):
    ordered = sorted(rows, key=lambda row: row["position"])
    if [row["arm"] for row in ordered] != order:
        raise ValueError("process order does not match frozen protocol")
    shared = ("prompt_sha256", "first_token_ids", "tokens", "gpu", "backends", "torch", "cuda")
    if any(any(row[k] != ordered[0][k] for k in shared) for row in ordered):
        raise ValueError("arm inputs, outputs or runtime differ within a block")
    reference = ordered[0]
    count = registered["requests_per_process"]
    if (
        reference["gpu"] != registered["target_gpu"]
        or reference["tokens"] != registered["prompt_tokens"]
        or len(reference["first_token_ids"]) != count
        or any(len(row["samples_ns"]) != count for row in ordered)
    ):
        raise ValueError("target or request count differs from the frozen protocol")
    by_arm = {row["arm"]: row for row in ordered}
    eager = list(itertools.accumulate(by_arm["eager"]["samples_ns"]))
    results = {}
    for policy, row in by_arm.items():
        # The on-demand first TTFT already includes capture.
        setup = row["capture_ns"] if policy == "pre_capture" else 0
        elapsed = itertools.accumulate(row["samples_ns"])
        results[policy] = [base - (setup + actual) for base, actual in zip(eager, elapsed)]
    return results


def score(registered, rows):
    """Score sustained positive savings through request 16 without refitting priors."""
    orders = registered["blocks"]
    if len(rows) != len(orders) * len(POLICIES):
        raise ValueError("the campaign is incomplete")
    gains = [
        _score_block([row for row in rows if row["block"] == block], order, registered)
        for block, order in enumerate(orders)
    ]
    metrics = {}
    for key in POLICIES:
        arm = [row for row in rows if row["arm"] == key]
        curves = [block[key] for block in gains]
        median_curve = [median(column) for column in zip(*curves)]
        metrics[key] = {
            "start_to_ready_ns": median(row["start_to_ready_ns"] for row in arm),
            "capture_ns": median(row["capture_ns"] or 0 for row in arm),
            "first_ttft_ns": median(row["samples_ns"][0] for row in arm),
            "steady_ttft_ns": median(median(row["samples_ns"][1:]) for row in arm),
            "post_common_warm_peak_allocated_bytes": median(
                row["peak_since_common_warm_allocated_bytes"] for row in arm
            ),
            "post_common_warm_peak_reserved_bytes": median(
                row["peak_since_common_warm_reserved_bytes"] for row in arm
            ),
            "whole_process_peak_reserved_bytes": median(
                max(
                    row["load_and_warm_peak"]["reserved_bytes"],
                    row["peak_since_common_warm_reserved_bytes"],
                )
                for row in arm
            ),
            "median_saved_ns_by_hit_count": median_curve,
            "median_sustained_crossover": _crossover(median_curve),
            "block_crossovers": [_crossover(curve) for curve in curves],
            "wins_at_5": sum(curve[4] > 0 for curve in curves),
            "wins_at_8": sum(curve[7] > 0 for curve in curves),
        }
    lo, hi = registered["strict_busy_crossover_hypothesis"]
    required = registered.get("min_agree_blocks", 4)
    supports = all(
        row["median_sustained_crossover"] is not None
        and lo <= row["median_sustained_crossover"] <= hi
        and row["wins_at_5"] <= len(orders) - required
        and row["wins_at_8"] >= required
        for row in (metrics["pre_capture"], metrics["on_demand"])
    )
    return {"metrics": metrics, "supports_frozen_range": supports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    if bool(args.frozen) != bool(args.measurements):
        parser.error("provide both --frozen and --measurements to score a completed campaign")
    if args.frozen:
        rows = [
            json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines()
        ]
        result = score(json.loads(args.frozen.read_text(encoding="utf-8")), rows)
    else:
        result = forecast()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
