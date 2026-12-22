"""Compare an isolated-profile ranking and request-timeline ranking offline."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import combinations

from infrarig import HeapScheduler, SimPyScheduler

from .bucket_graph import Bucket, Policy, run

EAGER = "eager"
BUCKETS = ("1024", "1536")
POLICIES = {EAGER: Policy(EAGER, ())}
for mode in ("startup", "demand"):
    for size in (1, 2):
        for subset in combinations(BUCKETS, size):
            POLICIES[f"{mode}-{'-'.join(subset)}"] = Policy(mode, subset)

# Nominal 1024 values use rounded Qwen4 orders of magnitude. The 1536 graph
# arm and all demand traces are synthetic. Each row is a joint scenario.
SCENARIOS = {
    "fast_capture": {
        "1024": Bucket(84, 52, 1460, 660, 400),
        "1536": Bucket(118, 73, 910, 810, 480),
    },
    "nominal": {
        "1024": Bucket(82, 53, 1530, 680, 400),
        "1536": Bucket(115, 75, 1000, 900, 480),
    },
    "slow_capture": {
        "1024": Bucket(81, 55, 1580, 720, 400),
        "1536": Bucket(112, 76, 1090, 990, 480),
    },
}
COUNTS = {"1024": 48, "1536": 32}
WINDOWS = ("burst_1024", "burst_1536", "cold_burst_1536")
BUDGETS = {"limited": (500, 1800), "roomy": (900, 3000)}


def arrivals(window):
    """Generate the same histogram with a different burst shape or boot offset.

    Mathematical Model:
        Emit n_b requests in one burst at t=3000 ms (or t=0 for the
        cold window). The other bucket's n_s arrivals start 6000 ms
        after that burst and are spaced by 250 ms.
    Reference(s):
        Open-loop arrival semantics in INFERENCE_SIMULATION_PRINCIPLES.md.
    Applicability:
        A synthetic test designed to distinguish rollout policy rankings.
    Simplifications & Omissions:
        Constant histogram, no concurrent client feedback or variable lifetime.
    """
    burst = "1024" if window == "burst_1024" else "1536"
    sparse = next(b for b in BUCKETS if b != burst)
    start = 0 if window == "cold_burst_1536" else 3000
    return [
        *[(start, burst)] * COUNTS[burst],
        *((start + 6000 + 250 * i, sparse) for i in range(COUNTS[sparse])),
    ]


def _isolated_profile(policy, counts, costs):
    """Return a count-weighted local estimate, with capture charged once.

    Mathematical Model:
        busy=sum_b n_b*(G_b if selected else E_b) + sum_b C_b.
        C_b is zero for demand on a bucket with no requests.
    Reference(s):
        Fixed-bucket capture amortization in experiments/evoengine/study.py.
    Applicability:
        Same local time anchors as the timeline model and the same candidate set.
    Simplifications & Omissions:
        Collapses arrivals to a histogram and discards all request wait times.
        This is a controlled Profile-based proxy, not EvoEngine Manager code.
    """
    busy = 0
    for bucket, cost in costs.items():
        if bucket not in policy.buckets:
            busy += counts[bucket] * cost.eager_ms
        else:
            busy += counts[bucket] * cost.replay_ms
            if policy.mode == "startup":
                busy += cost.startup_capture_ms
            elif counts[bucket]:
                busy += cost.demand_capture_ms
    return busy


def _unique_choice(rows, metric):
    winners = set()
    for outcomes in rows.values():
        best = min(row[metric] for row in outcomes.values())
        matching = [key for key, row in outcomes.items() if row[metric] == best]
        if len(matching) != 1:
            return None
        winners.add(matching[0])
    return next(iter(winners)) if len(winners) == 1 else None


def evaluate(window, budget, *, scheduler=HeapScheduler):
    """Compare both policies using identical per-bucket priors and feasibility gates.

    Mathematical Model:
        Admit if footprint <= memory and startup sum <= ready budget in
        every sampled scenario. A first trial is recommended only when every
        scenario has the same unique minimizer. Gain=100*(reference-candidate)
        / reference for mean TTFT; take extrema over the named scenarios.
    Reference(s):
        INFERENCE_SIMULATION_PRINCIPLES.md section on decision sufficiency.
    Applicability:
        Compare a single trial choice for a known arrival trace and fixed budgets.
    Simplifications & Omissions:
        Finite scenario spread has no probabilistic coverage. No quality or
        device-minute claims follow from the synthetic data.
    """
    workload = arrivals(window)
    counts = Counter(bucket for _, bucket in workload)
    memory, startup = BUDGETS[budget]
    admitted, rejected = {}, {}
    for name, policy in POLICIES.items():
        footprint = max(
            sum(costs[b].footprint_mib for b in policy.buckets) for costs in SCENARIOS.values()
        )
        ready = (
            max(
                sum(costs[b].startup_capture_ms for b in policy.buckets)
                for costs in SCENARIOS.values()
            )
            if policy.mode == "startup"
            else 0
        )
        if footprint <= memory and ready <= startup:
            admitted[name] = policy
        else:
            rejected[name] = {"required_mib": footprint, "required_ready_increment_ms": ready}

    outcomes = {}
    for label, costs in SCENARIOS.items():
        outcomes[label] = {}
        for name, policy in admitted.items():
            stats = run(policy, costs, workload, memory, scheduler=scheduler)
            profile = _isolated_profile(policy, counts, costs)
            if stats["busy_ms"] != profile:
                raise RuntimeError("FIFO and histogram disagree on work charged")
            outcomes[label][name] = dict(stats, profile_busy_ms=profile)
    profile_choice = _unique_choice(outcomes, "profile_busy_ms")
    timeline_choice = _unique_choice(outcomes, "mean_ttft_ms")
    return {
        "evidence_mode": "synthetic mechanism check; 1024 case uses rounded single-bucket anchors",
        "window": window,
        "budget": {"graph_mib": memory, "incremental_ready_ms": startup},
        "arrivals_ms_and_bucket": workload,
        "scenarios_ms_and_mib": {
            label: {key: asdict(value) for key, value in costs.items()}
            for label, costs in SCENARIOS.items()
        },
        "excluded": rejected,
        "outcomes": outcomes,
        "profile_choice": profile_choice,
        "timeline_choice": timeline_choice,
    }


def gain_range(report, candidate, reference):
    gains = []
    for rows in report["outcomes"].values():
        baseline = rows[reference]["mean_ttft_ms"]
        gains.append(100 * (baseline - rows[candidate]["mean_ttft_ms"]) / baseline)
    return [min(gains), max(gains)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", choices=WINDOWS)
    parser.add_argument("--budget", choices=BUDGETS)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    args = parser.parse_args()
    scheduler = HeapScheduler if args.backend == "heap" else SimPyScheduler
    reports = [
        evaluate(window, budget, scheduler=scheduler)
        for window in ((args.window,) if args.window else WINDOWS)
        for budget in ((args.budget,) if args.budget else BUDGETS)
    ]
    print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))


if __name__ == "__main__":
    main()
