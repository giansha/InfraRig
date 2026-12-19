"""Contrast local timing perturbations in the original Strata fork/join model.

Mathematical Model:
    Let d,p denote demand and prefetch copies per layer. Per-layer latency
    is d*(host_d+dma) + max(compute, p*(host_p+dma)). Vary one branch
    duration by +/-5,10,20,50 percent. Report mean per-token changes
    and the number of layers where the compute branch finishes last.
    Any fixed scoring residual cancels in paired differences.
Reference(s):
    experiments/strata/model.py::_commands and study.py::_fit, archived
    observations.json v1 expert counts, no-fault-wait counterfactual.
Applicability:
    Closed-form control for serialized layers and an independent copy stream.
Simplifications & Omissions:
    No cross-layer overlap, reordering, changed routing, or burst refinement.
    Isolating a branch is a sensitivity test, not a hardware speed prediction.
"""

from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from .study import _fit


def study():
    data = json.loads((Path(__file__).parent / "data/observations.json").read_text("utf8"))
    train = data["runs"]["v1"]
    tokens = train["tokens"]
    costs = _fit(data["config"], train, True)
    dma = costs.copy_bytes / costs.bytes_per_ns
    demand = costs.host_per_copy["demand"] + dma
    prefetch = costs.host_per_copy["prefetch"] + dma
    compute = costs.compute_per_layer
    pairs = Counter(tuple(pair) for row in tokens for pair in row["layers"])

    def solve(demand, prefetch, compute):
        total = sum(n * (d * demand + max(compute, p * prefetch)) for (d, p), n in pairs.items())
        exposed = sum(n for (_, p), n in pairs.items() if compute > p * prefetch)
        return total / len(tokens), exposed

    base, exposed = solve(demand, prefetch, compute)
    cases = {}
    for name in ("compute", "prefetch", "demand"):
        changes = []
        for delta in (-50, -20, -10, -5, 5, 10, 20, 50):
            args = dict(demand=demand, prefetch=prefetch, compute=compute)
            args[name] *= Fraction(100 + delta, 100)
            avg, count = solve(**args)
            changes.append(
                dict(delta_pct=delta, change_ms=float(avg - base) / 1e6, compute_last=count)
            )
        cases[name] = changes
    return dict(
        evidence="v1 calibrated fork/join sensitivity",
        layers=sum(pairs.values()),
        compute_last=exposed,
        modeled_ms=float(base) / 1e6,
        cases=cases,
    )


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
