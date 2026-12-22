"""Freeze scenario forecasts for the exact-route Strata prefetch candidates.

Mathematical Model:
    In each 40-layer token, scenario miss counts m_l and useful prefetch
    count h are exogenous. Prefetch budget b submits 2*b copies, except
    at the last layer; the next layer demands 2*max(0,m_l-min(b,h)).
    Both methods use identical CPU and DMA costs. The baseline joins both
    branches at each layer. The event model allows next-layer preparation
    after preceding compute and prefetch submission, while copies share a
    FIFO. Next-layer compute waits for its own demand and consumed prefetch.
References:
    model.py, study.py, FIRST_TRIAL_PROTOCOL.md, Strata nemo_model.cpp.
Applicability:
    Declared cold/warm residency scenarios for batch-one mapped MoE steps.
Simplifications & Omissions:
    Conditional forecasts, not exact routing or cache evolution. Rates come
    from historical staging observations, not the scored workloads. Bundles
    all copies of each type into one activity, omits eviction feedback and
    slot-level timing. Computes latency rather than predicting actual DMA
    overlap or the residence of a particular target expert.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from infrarig import Fixed, Flow, Simulation, Start
from infrarig.analysis.first_trial import TrialEstimate, first_trial
from infrarig.components import StreamQueue

from .model import _advance
from .study import _fit

ROOT = Path(__file__).parent
POLICIES = ("off", "one", "two")
SCENARIOS = {
    "low": {
        "low_accuracy": {"misses": 12, "variation": 4, "useful": 0, "faults": False},
        "medium_accuracy": {"misses": 12, "variation": 4, "useful": 1, "faults": False},
        "high_accuracy": {"misses": 12, "variation": 4, "useful": 2, "faults": False},
        "host_stall": {"misses": 12, "variation": 4, "useful": 1, "faults": True},
    },
    "high": {
        "low_accuracy": {"misses": 3, "variation": 3, "useful": 0, "faults": False},
        "medium_accuracy": {"misses": 3, "variation": 3, "useful": 1, "faults": False},
        "high_accuracy": {"misses": 3, "variation": 3, "useful": 2, "faults": False},
        "host_stall": {"misses": 3, "variation": 3, "useful": 1, "faults": True},
    },
}


def _demand(layer, budget, scenario):
    m = scenario["misses"] + (layer % 3 - 1) * scenario["variation"]
    hit = min(budget, scenario["useful"], m) if layer else 0
    return 2 * (m - hit), hit


def _serial(budget, scenario, costs):
    dma = costs.copy_bytes / costs.bytes_per_ns
    return sum(
        _demand(layer, budget, scenario)[0] * (costs.host_per_copy["demand"] + dma)
        + max(
            costs.compute_per_layer,
            (2 * budget if layer < 39 else 0) * (costs.host_per_copy["prefetch"] + dma),
        )
        for layer in range(40)
    )


def _events(budget, scenario, costs):
    queues = {key: StreamQueue() for key in ("host", "copy", "gpu")}

    def add(lane, role, layer, work, deps):
        key = f"{lane}:{role}:{layer}"
        queues[lane] = queues[lane].submit(Start(key, work, dependencies=tuple(deps)))
        return key

    prior_compute, prior_prefetch = [], []
    for layer in range(40):
        demand_count, hit = _demand(layer, budget, scenario)
        dependencies = list(prior_compute)
        if demand_count:
            prepare = add(
                "host",
                "demand",
                layer,
                Fixed(demand_count * costs.host_per_copy["demand"]),
                dependencies,
            )
            demand = add(
                "copy",
                "demand",
                layer,
                Flow(demand_count * costs.copy_bytes, (("h2d", 1),)),
                [prepare],
            )
            dependencies = [demand]
        elif hit:
            dependencies.extend(prior_prefetch)
        prior_compute = [add("gpu", "compute", layer, Fixed(costs.compute_per_layer), dependencies)]
        if budget and layer < 39:
            prep = add(
                "host",
                "prefetch",
                layer,
                Fixed(2 * budget * costs.host_per_copy["prefetch"]),
                dependencies,
            )
            prior_prefetch = [
                add(
                    "copy",
                    "prefetch",
                    layer,
                    Flow(2 * budget * costs.copy_bytes, (("h2d", 1),)),
                    [prep],
                )
            ]
    sim = Simulation(flows={"h2d": costs.bytes_per_ns})
    sim.component("worker", _advance, initial=(queues, frozenset()), flows=("h2d",))
    sim.send(0, "worker", "begin")
    result = sim.run()
    remaining, _ = result.states["worker"]
    if result.reason != "Completed" or not all(queue.idle for queue in remaining.values()):
        raise RuntimeError("Strata replay failed to drain")
    return result.now


def freeze():
    raw = (ROOT / "data" / "observations.json").read_bytes()
    data = json.loads(raw)
    costs = {
        faults: _fit(data["config"], data["runs"]["v1"], not faults) for faults in (False, True)
    }

    def estimate(method, budget):
        def predict(scenario):
            ns = method(budget, scenario, costs[scenario["faults"]])
            return TrialEstimate(float(ns) / 1e6, {"same_routing_contract": True})

        return predict

    return {
        "scope": "scenario ranking, 40 MoE layers per Decode token, calibrated historical staging",
        "source_sha256": sha256(raw).hexdigest(),
        "comparison": {
            state: {
                label: first_trial(
                    {name: estimate(method, budget) for budget, name in enumerate(POLICIES)},
                    settings,
                    reference="off",
                    metric="decode_moe_path",
                    unit="ms/token",
                    direction="lower",
                    boundary="40 MoE layers, shared CPU/DMA queues and GPU compute",
                    tie_fraction=0.03,
                    measurement_budget=1,
                    evidence="Strata v1 host/DMA/kernel observations and declared miss/use scenarios",
                )
                for label, method in (("sequential_baseline", _serial), ("event_replay", _events))
            }
            for state, settings in SCENARIOS.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = freeze()
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, indent=2)
            stream.write("\n")
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
