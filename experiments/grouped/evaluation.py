"""Retrospective operator decision evaluation on the disclosed T6 observations.

Mathematical Model:
    A 3% band retains predictions p <= 1.03 min(p). Relative loss is
    100*(observed/min(observed)-1). Direction counts use pairs whose observed
    ratio exceeds 1.03; a predicted ratio within 1.03 is an abstention.
    Random-K enumerates every K-subset uniformly without replacement. GPU
    work is the sum of observed single-candidate times, not elapsed savings.
Reference(s): sufficiency.py and docs/zh/SUFFICIENCY.md, joint section.
Applicability: Four disclosed device/load groups, three implementations and
    three mappings. This is retrospective, not an independent validation.
Simplifications & Omissions: No measurement uncertainty, repeated benchmark
    setup, compilation, orchestration, or actual screening savings are modeled.
"""

import json
from itertools import combinations
from statistics import mean
from time import perf_counter

from .forecast import LOADS, MAPPINGS
from .sufficiency import LEVELS, VARIANTS, estimate, study


def metrics(pred, actual):
    """Score one candidate set, including ties and directional abstentions."""
    fastest = min(pred.values())
    selected = [x for x in pred if pred[x] <= 1.03 * fastest]
    direction = {"correct": 0, "incorrect": 0, "abstained": 0, "observed_ties": 0}
    for a, b in combinations(pred, 2):
        if max(actual[a], actual[b]) <= 1.03 * min(actual[a], actual[b]):
            direction["observed_ties"] += 1
        elif max(pred[a], pred[b]) <= 1.03 * min(pred[a], pred[b]):
            direction["abstained"] += 1
        elif (pred[a] < pred[b]) == (actual[a] < actual[b]):
            direction["correct"] += 1
        else:
            direction["incorrect"] += 1
    return {
        **subset_score(actual, selected),
        "unique": len(selected) == 1,
        "absolute_error_ns": {x: abs(pred[x] - actual[x]) for x in pred},
        "mape_pct": 100 * mean(abs(pred[x] / actual[x] - 1) for x in pred),
        "direction": direction,
        "all_observed_gpu_ns": sum(actual.values()),
    }


def subset_score(actual, selected):
    """Score measured regret of the selected subset against the full task."""
    best = min(actual.values())
    losses = [100 * (actual[x] / best - 1) for x in selected]
    return {
        "retained": selected,
        "count": len(selected),
        "hit": any(actual[x] == best for x in selected),
        "best_loss_pct": min(losses),
        "worst_loss_pct": max(losses),
        "retained_observed_gpu_ns": sum(actual[x] for x in selected),
    }


def random_k(actual, k):
    """Exact uniform K-subset expectations and extrema over measured times."""
    best = min(actual.values())
    subsets = list(combinations(actual, k))
    losses = [[100 * (actual[x] / best - 1) for x in s] for s in subsets]
    return {
        "k": k,
        "subsets": len(subsets),
        "hit_probability": sum(min(v) == 0 for v in losses) / len(losses),
        "expected_best_loss_pct": mean(min(v) for v in losses),
        "expected_worst_loss_pct": mean(max(v) for v in losses),
        "expected_observed_gpu_ns": mean(sum(actual[x] for x in s) for s in subsets),
    }


def evaluate(*, measure_cost=True):
    """Return all decisions; optional CPU wall timing excludes I/O."""
    cases = study()
    result = {}
    for name, case in cases.items():
        device, load = name.split("/")
        models = case["models"]
        actual = {
            f"{v}:{m}": models["pipeline"][v]["observed_ns"][m] for v in VARIANTS for m in MAPPINGS
        }
        predictions = {
            level: {
                f"{v}:{m}": models[level][v]["predicted_ns"][m] for v in VARIANTS for m in MAPPINGS
            }
            for level in LEVELS
        }
        tasks = {"joint": list(actual)}
        tasks.update(
            {f"fixed_implementation:{v}": [f"{v}:{m}" for m in MAPPINGS] for v in VARIANTS}
        )
        tasks.update({f"fixed_m:{m}": [f"{v}:{m}" for v in VARIANTS] for m in MAPPINGS})
        scored = {}
        for task, keys in tasks.items():
            a = {x: actual[x] for x in keys}
            scored[task] = {
                level: metrics({x: p[x] for x in keys}, a) for level, p in predictions.items()
            }
        if "fixed" in models:
            keys = tasks["fixed_implementation:original"]
            fixed = models["fixed"]["original"]["predicted_ns"]
            scored["fixed_implementation:original"]["fixed_efficiency"] = metrics(
                {f"original:{m}": fixed[m] for m in MAPPINGS},
                {x: actual[x] for x in keys},
            )
        joint = scored["joint"]
        k = joint["pipeline"]["count"]
        # The candidate ID breaks prediction ties without using measured outcomes.
        orders = {
            level: sorted(actual, key=lambda x: (pred[x], x)) for level, pred in predictions.items()
        }
        solve_cost = {}
        if measure_cost:
            for level in LEVELS:
                start = perf_counter()
                for _ in range(100):
                    for v in VARIANTS:
                        for m in MAPPINGS:
                            estimate(LOADS[load], m, v, device, level)
                solve_cost[level] = (perf_counter() - start) * 1e6 / 100
        result[name] = {
            "tasks": scored,
            "fixed_prefetch_m8": subset_score(actual, ["prefetch:8"]),
            "physical_at_pipeline_k": subset_score(actual, orders["physical"][:k]),
            "top_k": {
                level: [subset_score(actual, order[:n]) for n in range(1, 5)]
                for level, order in orders.items()
            },
            "random_k": [random_k(actual, n) for n in range(1, 5)],
            "solve_us_per_nine": solve_cost,
        }
    return {
        "evidence": "post-reveal retrospective; no holdout",
        "heuristic_source": "docs/zh/SUFFICIENCY.md joint: post-hoc Prefetch M8",
        "top_k_tie_break": "Candidate ID lexical order, independent of measured times.",
        "fixed_efficiency": "Unavailable jointly: frozen baseline covers only 4070 original; no assumed implementation efficiency.",
        "timing_scope": "CPU wall time for nine estimates, 100 repetitions; excludes I/O and study construction. GPU work sums measured per-candidate graph ns, not actual saved time.",
        "cases": result,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
