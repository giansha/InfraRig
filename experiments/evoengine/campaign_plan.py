"""Export an advisory EvoEngine plan for a discriminating multi-bucket trial."""

import argparse
import json
import math
from pathlib import Path

from .campaign_study import gain_range


def build_plan(
    report, *, task_slug, direction_id, base_commit, evidence_path, costs, task_path=None
):
    """Bind a scenario gain range to the precise policy pair and timing boundary."""
    candidate = report["timeline_choice"]
    reference = report["profile_choice"]
    if candidate is None or reference is None or candidate == reference:
        raise ValueError("no unique disagreement to promote to a paired trial")

    gain = gain_range(report, candidate, reference)
    if gain[0] <= 0:
        raise ValueError("the scenario range does not support this paired trial")
    worker, verification = costs
    if any(not math.isfinite(value) or value < 0 for value in costs) or worker + verification <= 0:
        raise ValueError("provide finite nonnegative minute estimates with a positive total")
    window = report["window"]
    budget = report["budget"]
    return {
        "schema_version": 2 if task_path else 1,
        "task_slug": task_slug,
        "direction_id": direction_id,
        "base_commit": base_commit,
        "purpose": "diagnostic",
        "hypothesis": (
            f"{candidate} has lower mean TTFT than {reference} under arrival window {window}."
        ),
        "measurement_boundary": report.get("measurement_boundary")
        or (
            "Mean request arrival to first token across the fixed external trace, "
            "including queueing and on-demand capture. Start the arrival clock when common engine "
            "initialization ends, before any policy-specific capture; record ready separately."
        ),
        "state_protocol": report.get("state_protocol")
        or (
            "Run policies in isolated repeated processes with common weights, hardware and "
            "pre-epoch initialization; send identical distinct cold-prefix inputs at the attached "
            "offsets, including requests arriving before ready. No change in batch size. "
            "Check actual graph replay/fallback and exact first-token equality. "
            f"Budget {budget['graph_mib']} MiB incremental GPU peak and "
            f"{budget['incremental_ready_ms']} ms incremental ready time."
        ),
        "metric_name": "mean_ttft_ms",
        "expected_gain_percent": gain,
        "cost_minutes": {"worker": worker, "verification": verification},
        "falsifier": (
            "The paired candidate has nonpositive mean TTFT gain, or violates the readiness, "
            "GPU headroom or output equality constraint. Missing graph replay makes the trial invalid."
        ),
        "selection_reason": (
            f"The count-weighted isolated profile prioritizes {reference}. Under the same budget "
            f"and per-bucket charges, timed replay prioritizes {candidate} in all named scenarios. "
            "The interval is a synthetic mechanism check; verify both policies on the target "
            "before making any deployment decision."
        ),
        "alternatives": [
            {
                "option": reference,
                "reason_not_selected": "Retained as the paired profile-priority control.",
            },
            {
                "option": "eager",
                "reason_not_selected": "Retained for common output and incremental headroom checks.",
            },
        ],
        "evidence_paths": [evidence_path],
        **({"task_path": task_path} if task_path else {}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    for arg in ("task-slug", "direction-id", "base-commit", "evidence-path"):
        parser.add_argument(f"--{arg}", required=True)
    parser.add_argument("--task-path")
    parser.add_argument("--forecast-output", type=Path)
    parser.add_argument("--worker-minutes", type=float, required=True)
    parser.add_argument("--verification-minutes", type=float, required=True)
    args = parser.parse_args()
    try:
        report = json.loads(args.report.read_text(encoding="utf-8-sig"))
        document = build_plan(
            report,
            task_slug=args.task_slug,
            direction_id=args.direction_id,
            base_commit=args.base_commit,
            evidence_path=args.evidence_path,
            costs=(args.worker_minutes, args.verification_minutes),
            task_path=args.task_path,
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.forecast_output:
        advice = {
            "schema_version": 1,
            "provider": "infrarig",
            "metric_name": document["metric_name"],
            "reference": report["profile_choice"],
            "candidate": report["timeline_choice"],
            "expected_gain_percent": document["expected_gain_percent"],
            "evidence_mode": report["evidence_mode"],
        }
        with args.forecast_output.open("x", encoding="utf-8") as stream:
            json.dump(advice, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(document, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
