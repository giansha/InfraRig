"""Reproduce public graph results and compare scenario forecasts with profile headroom."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from infrarig import HeapScheduler, SimPyScheduler

from .graph import POLICIES, Costs, run


def load_observations():
    return json.loads(Path(__file__).with_name("observations.json").read_text(encoding="utf-8"))


def _costs(row):
    return Costs(row["eager_ns"], row["replay_ns"], row["capture_ns"])


def transfer_costs(screen, service_eager_ns):
    """Transfer the screen's absolute saving and capture cost to a given eager anchor.

    Mathematical Model:
        delta=E_screen-G_screen, G_service_prior=E_service-delta, C_prior=C_screen.
    Reference(s):
        EvoEngine prefill-bucket-graph-capture.md (sources in observations.json).
    Applicability:
        Same-implementation retrospective screen-to-service comparison.
    Simplifications & Omissions:
        Assumes unchanged absolute saving across timing boundaries. Service eager
        time is supplied but service candidate replay and capture are excluded.
    """
    saving = screen["eager_ns"] - screen["replay_ns"]
    return Costs(service_eager_ns, service_eager_ns - saving, screen["capture_ns"])


def boundaries(costs):
    """Exact strict crossover points on one serial lane.

    Mathematical Model:
        For delta=E-G>0, H matching requests win on busy time iff
        H*delta>C. All-matching simultaneous boot arrivals win on mean TTFT
        iff delta*(N+1)/2>C, before startup cost can be hidden by idle time.
    Reference(s):
        COST amortization in the upstream recipe and single FIFO recursion in graph.py.
    Applicability:
        One graph retained for the entire horizon, no work behind the first token.
    Simplifications & Omissions:
        Excludes boot overlap and any policy change after the initial capture.
    """
    delta = costs.eager_ns - costs.replay_ns
    if delta <= 0:
        return {
            "break_even_hits": None,
            "strict_busy_hits": None,
            "strict_boot_burst_mean_hits": None,
        }
    return {
        "break_even_hits": costs.capture_ns / delta,
        "strict_busy_hits": costs.capture_ns // delta + 1,
        "strict_boot_burst_mean_hits": max(1, 2 * costs.capture_ns // delta),
    }


def _sweep(costs, scenarios, scheduler):
    return {
        name: {policy: run(policy, costs, requests, scheduler=scheduler) for policy in POLICIES}
        for name, requests in scenarios.items()
    }


def _gain(baseline, candidate):
    return 100 * (baseline - candidate) / baseline


def evaluate(data, *, scheduler=HeapScheduler):
    """Compare disclosed anchors and conditional forecasts.

    Mathematical Model:
        Gain(x,y)=100*(x-y)/x. Scenario bounds are extrema over the two named
        cost configurations. The profile-only envelope allows target-specific
        recoverable latency from zero to the reported pre-change gap.
    Reference(s):
        EvoEngine's two linked recipes and Roofline implementation in observations.json.
    Applicability:
        Retrospective estimate of fixed-bucket policy tradeoffs for the APXInf target.
    Simplifications & Omissions:
        A gap is a bound only within the launch-gap-only hypothesis. It is neither
        a measured physical floor nor a prediction interval with statistical coverage.
    """
    case = data["rtx4090"]
    service = case["service"]
    screen = _costs(case["screen"])
    transferred = transfer_costs(case["screen"], service["eager_ns"])
    measured = _costs(service)

    # A common arrival schedule used for every policy and both parameter sets.
    # Four seconds exceeds one capture + replay across these disclosed anchors.
    second = 1_000_000_000
    scenarios = {
        **{f"cold_burst_{n}": [(0, True)] * n for n in (5, 6, 7, 8, 10, 11, 16)},
        "ready_sparse_8": [(4 * second * (i + 1), True) for i in range(8)],
        "early_fallback_later_hit": [(0, False), (4 * second, True)],
        "no_hits": [(0, False), (0, False)],
    }
    transfer_runs = _sweep(transferred, scenarios, scheduler)
    service_runs = _sweep(measured, scenarios, scheduler)

    # Retrospective scenario spread, separate from the one-sided profile bound.
    scenario_ranges = {}
    for name in scenarios:
        scenario_ranges[name] = {}
        for policy in POLICIES[1:]:
            busy, mean_ttft = [], []
            for sweep in (transfer_runs, service_runs):
                base, candidate = sweep[name]["eager"], sweep[name][policy]
                busy.append(_gain(base["busy_ns"], candidate["busy_ns"]))
                mean_ttft.append(_gain(mean(base["ttft_ns"]), mean(candidate["ttft_ns"])))
            scenario_ranges[name][policy] = {
                "busy_gain_percent": sorted(busy),
                "mean_ttft_gain_percent": sorted(mean_ttft),
            }

    eager_gap = case["profile"]["eager_gap_ns"]
    return {
        "evoengine_revision": data["revision"],
        "sources": data["sources"],
        "timing": "first-token FIFO, integer ns, startup on same clock as arrivals",
        "sm100_warm_only": [
            dict(point, gain_percent=_gain(point["eager_ns"], point["replay_ns"]))
            for point in data["sm100"]["points"]
        ],
        "profile_roofline_reference": {
            "status": "conditional launch-gap scenario; no public matched per-op ledger",
            "gap_recovery_ns": [0, eager_gap],
            "best_case_warm_gain_percent_on_service_anchor": 100 * eager_gap / service["eager_ns"],
            "no_positive_lower_saving": True,
            "best_case_strict_hits_if_given_screen_capture": screen.capture_ns // eager_gap + 1,
            "finite_guaranteed_hits_if_given_screen_capture": None,
            "post_change_gap_ns_diagnostic_only": case["profile"]["after_graph_gap_ns"],
        },
        "screen": {"costs": asdict(screen), "boundaries": boundaries(screen)},
        "screen_to_service": {
            "costs": asdict(transferred),
            "warm_ttft_gain_percent": _gain(transferred.eager_ns, transferred.replay_ns),
            "boundaries": boundaries(transferred),
            "runs": transfer_runs,
        },
        "service_anchored": {
            "costs": asdict(measured),
            "warm_ttft_gain_percent": _gain(measured.eager_ns, measured.replay_ns),
            "boundaries": boundaries(measured),
            "extra_peak_mib": service["extra_peak_mib"],
            "runs": service_runs,
        },
        "scenario_ranges": scenario_ranges,
        "forecast_example": {
            "hypothesis": "In an eight-hit cold burst, graph capture saves busy time.",
            "metric_name": "total FIFO busy time through first token for eight requests",
            "expected_gain_percent": [
                _gain(8 * transferred.eager_ns, 8 * transferred.eager_ns + screen.capture_ns),
                _gain(
                    8 * transferred.eager_ns,
                    8 * (transferred.eager_ns - eager_gap) + screen.capture_ns,
                ),
            ],
            "measurement_boundary": "charge capture on the same clock; include first token only",
            "state_protocol": "empty graph cache at boot, one compatible fixed-length bucket",
            "falsifier": "Capture plus eight graph replays fails to beat eight eager requests.",
            "evidence_mode": "retrospective; launch-gap-only envelope with screen capture proxy",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    args = parser.parse_args()
    scheduler = HeapScheduler if args.backend == "heap" else SimPyScheduler
    print(json.dumps(evaluate(load_observations(), scheduler=scheduler), indent=2))


if __name__ == "__main__":
    main()
