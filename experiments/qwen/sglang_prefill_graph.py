"""Freeze and score a Qwen4/SGLang test of the public amortization boundary."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from experiments.evoengine.graph import Costs, run
from experiments.evoengine.live_score import score
from experiments.evoengine.study import boundaries, load_observations


def freeze(runner):
    """Replay the transferred, dimensionless busy-time hypothesis.

    Mathematical Model:
        Normalize the saving per successful graph match to one unit. In the
        InfraRig FIFO, one unit uses 1000000 virtual ns for exact arithmetic.
        C/Delta is transferred separately from the public screen and service.
        A run with H hits saves H*Delta-C once capture is charged.
    Reference(s):
        EvoEngine prefill-bucket-graph-capture.md; experiments/evoengine/README.md.
    Applicability:
        Fixed one-request bucket, cold KV, same scheduler, first token per request.
    Simplifications & Omissions:
        Normalized duration does not predict SGLang TTFT in real milliseconds.
        No current-target timing, per-kernel model, or capture cost fitting.
    """
    public = load_observations()
    scale = 1_000_000
    predictions = {}
    for key in ("screen", "service"):
        row = public["rtx4090"][key]
        ratio = Fraction(row["capture_ns"], row["eager_ns"] - row["replay_ns"])
        costs = Costs(10 * scale, 9 * scale, round(ratio * scale))
        predictions[key] = {
            "capture_over_steady_saving": str(ratio),
            "boundaries": boundaries(costs),
            "net_savings_in_units_of_delta": {
                str(n): (
                    run("eager", costs, [(0, True)] * n)["busy_ns"]
                    - run("on_demand", costs, [(0, True)] * n)["busy_ns"]
                )
                / scale
                for n in (5, 6, 7, 8, 16)
            },
        }
    return {
        "checkpoint": "installed Qwen4-35B-A3B-NVFP4-Abliterated",
        "target_gpu": "NVIDIA GeForce RTX 5090 D",
        "sglang_commit": "8f304aa56a51ce6bedacc4461ce5a2f2082794c3",
        "sglang_diff_sha256": "52e43073245dec46bf76698f9628b476db275c31947bf7c48639ff33f578298e",
        "runner_sha256": runner,
        "prompt_tokens": 1024,
        "warmup": {"tokens": 1536, "requests": 3, "path": "eager"},
        "batch_size": 1,
        "requests_per_process": 16,
        "blocks": [
            ["eager", "pre_capture", "on_demand"],
            ["pre_capture", "on_demand", "eager"],
            ["on_demand", "eager", "pre_capture"],
        ],
        "source_anchors": predictions,
        "strict_busy_crossover_hypothesis": [6, 8],
        "min_agree_blocks": 2,
        "acceptance": (
            "Both graph arms must have a paired median sustained crossover in [6, 8], "
            "lose or tie at five hits in at least two of three blocks, and win at eight "
            "in at least two of three blocks. All 48 first tokens must match between modes."
        ),
        "evidence_mode": "external ratio transfer; no target setup or request durations fitted",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-sha256")
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--measurements", type=Path)
    args = parser.parse_args()
    if args.runner_sha256:
        result = freeze(args.runner_sha256)
    else:
        if not args.frozen or not args.measurements:
            parser.error("provide --runner-sha256 or both --frozen and --measurements")
        document = json.loads(args.frozen.read_text(encoding="utf-8"))
        rows = [
            json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines()
        ]
        result = score(document, rows)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
