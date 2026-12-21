"""Read the P0 simulator batch compositions without changing model execution.

Mathematical Model:
    Count each target-forward dispatch once. A prefill step has p > 0 new
    prefill tokens, and a mixed step additionally has d > 0 decode tokens.
    Consecutive equal (p, d, sequences) shapes are run-length encoded.
Reference(s): experiments/qwen/sensitivity.py and the target-forward
    dispatch payload in infrarig/components/device/batching.py.
Applicability: The checked-in v3 snapshot, P0 workloads and admission cap 2.
Simplifications & Omissions: Draft dispatches are excluded. The probe
    records simulated shapes without inferring live SGLang batch semantics.
"""

import json
from dataclasses import replace
from itertools import groupby

from infrarig import Emit
from infrarig.library import components

from .sensitivity import LOADS, candidate


def batch_shapes(load, budget):
    model = candidate(load, budget, 2)
    kinds = components()
    kind = model.document["components"]["sched"]["type"]
    original = kinds[kind]
    dispatches = []

    def attach(binding):
        react = original.factory(binding)

        def step(state, event, view):
            updated, effects = react(state, event, view)
            dispatches.extend(
                e.payload for e in effects if isinstance(e, Emit) and e.port == "dispatch"
            )
            return updated, effects

        return step

    kinds[kind] = replace(original, factory=attach)
    result = model.build(kinds).run()
    if result.reason != "Completed":
        raise RuntimeError(result.reason)
    prefill = [(p, d, n) for _, p, d, _, n, _ in dispatches if p]
    return {
        "target_forward_steps": len(dispatches),
        "prefill_steps": len(prefill),
        "mixed_steps": sum(d > 0 for _, d, _ in prefill),
        "new_prefill_tokens": sum(p for p, _, _ in prefill),
        "prefill_shapes": [
            {"prefill": p, "decode": d, "sequences": n, "steps": sum(1 for _ in group)}
            for (p, d, n), group in groupby(prefill)
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                load: {budget: batch_shapes(load, budget) for budget in (4096, 8192)}
                for load in LOADS
            },
            indent=2,
        )
    )
