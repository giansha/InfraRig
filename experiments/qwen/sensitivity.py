"""Replay perturbations on an exported, open-loop Qwen4 workspace.

Mathematical Model:
    Scale selected GPU Flow work by (100+d)/100, holding its resource
    coefficients fixed. The serialized GPU path therefore scales its solo
    latency by the same factor. Keep submitted requests, links and host work
    unchanged. For this simultaneous burst, wall = max(client completion).
    TPOT = (latency-TTFT)/(output-1). Goodput = passing requests / wall_s.
    Compare both a common perturbation and one confined to budget 8192.
    For cap=2 estimate a local crossover in percentage points by linear
    interpolation of adjacent sampled signed gaps T8192 - T4096.
Reference(s):
    ROADMAP.md#sufficiency, data/pv.json workspace hashes, spec_serving_batcher
    and the v3 graph in data/v3_burst.json. Report simulated client times.
Applicability:
    Fixed open arrivals, serial GPU stages, distinct cold prompts, no retries.
    Keep the captured graph coverage at two sequences even when admitting one.
Simplifications & Omissions:
    Perturbations test sensitivity, including hypothetical faster-than-peak
    work. They do not estimate hardware throughput. The batching budget covers
    decode too. One acceptance seed, no multi-run service statistics or quality
    inference. Goodput thresholds are illustrative, not a deployment SLA.
"""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path

from infrarig import Flow, Model, Start
from infrarig.library import components

BASE = Model.load(Path(__file__).with_name("data") / "v3_burst.json")
BUDGETS = (2048, 4096, 8192)
DELTAS = (-50, -20, -10, -5, 5, 10, 20, 50)
FAMILIES = {
    "all": {
        "gemm_op@1",
        "gqa_attention_op@1",
        "grouped_moe_op@1",
        "linear_attn_op@1",
        "elementwise_op@1",
    },
    "gemm": {"gemm_op@1"},
    "moe": {"grouped_moe_op@1"},
    "attention": {"gqa_attention_op@1", "linear_attn_op@1"},
}
# (input tokens per request, requests, illustration TTFT limit in ms)
LOADS = {"burst": (10240, 4, 2000), "long": (131072, 1, 8000)}


def candidate(load, budget, cap, structure="base"):
    doc = BASE.document
    tokens, count, _ = LOADS[load]
    doc["inputs"] = doc["inputs"][:count]
    for item in doc["inputs"]:
        item["payload"][1] = tokens
    nodes = doc["components"]
    sched = nodes["sched"]["params"]
    sched.update(max_num_batched_tokens=budget, max_num_seqs=cap)
    if structure == "host0":
        nodes["forward/launch"]["params"]["prefill_fixed_host_ns"] = 0
    elif structure == "accept5":
        sched["spec_accept_weights"] = [0, 0, 0, 0, 1, 0, 0, 0]
    elif structure != "base":
        raise ValueError(structure)
    return Model(doc)


def _perturb(factory, scale):
    def instrument(binding):
        react = factory(binding)

        def step(state, event, view):
            updated, effects = react(state, event, view)
            return updated, tuple(
                replace(e, work=replace(e.work, remaining=e.work.remaining * scale))
                if isinstance(e, Start) and isinstance(e.work, Flow)
                else e
                for e in effects
            )

        return step

    return instrument


def run(load, budget, cap, family="all", delta=0, structure="base"):
    model = candidate(load, budget, cap, structure)
    registry = components()
    if delta:
        for name in FAMILIES[family]:
            kind = registry[name]
            registry[name] = replace(
                kind, factory=_perturb(kind.factory, Fraction(100 + delta, 100))
            )
    result = model.build(registry).run()
    if result.reason != "Completed":
        raise RuntimeError(result.reason)
    reports = {}
    for actor, node in model.document["components"].items():
        finish = registry[node["type"]].finish
        if finish:
            reports[actor] = finish(result.states[actor], node["params"])
    requests = reports["client"]["requests"]
    _, count, limit = LOADS[load]
    if len(requests) != count:
        raise RuntimeError("incomplete burst")
    wall = float(max(r["completed_ns"] for r in requests.values())) / 1e6
    metrics = {}
    passed = 0
    for key, r in requests.items():
        ttft = float(r["ttft_ns"]) / 1e6
        tpot = float((r["latency_ns"] - r["ttft_ns"]) / (r["generated_tokens"] - 1)) / 1e6
        passed += int(ttft <= limit and tpot <= 20)
        metrics[key] = dict(ttft_ms=ttft, tpot_ms=tpot)
    return dict(
        wall_ms=wall,
        drain_ms=float(result.now) / 1e6,
        requests=metrics,
        goodput_rps=passed * 1000 / wall,
        passed=passed,
        steps=reports["sched"]["steps"],
    )


def compare(points):
    best = min(r["wall_ms"] for r in points.values())
    goodput = max(r["goodput_rps"] for r in points.values())
    return dict(
        fastest=[k for k, r in points.items() if r["wall_ms"] == best],
        within_3pct=[k for k, r in points.items() if r["wall_ms"] <= best * 1.03],
        best_goodput=[k for k, r in points.items() if goodput and r["goodput_rps"] == goodput],
    )


def crossing(points):
    """Return the first sampled nonnegative reversal bracket and local secant estimate."""
    for (a, x), (b, y) in zip(points, points[1:]):
        if x < 0 <= y:
            return dict(bracket_pct=[a, b], estimate_pct=a - (b - a) * x / (y - x))
    return None


def study(load):
    configs = [(b, c) for b in BUDGETS for c in ((1, 2) if load == "burst" else (2,))]

    def sweep(**opts):
        return {f"{b}/{c}": run(load, b, c, **opts) for b, c in configs}

    baseline = sweep()
    scenarios = {s: sweep(structure=s) for s in ("host0", "accept5")}
    for family in FAMILIES:
        for delta in DELTAS:
            adjusted = sweep(family=family, delta=delta)
            scenarios[f"{family}/{delta}/common"] = adjusted
            scenarios[f"{family}/{delta}/8192"] = {
                k: adjusted[k] if k.startswith("8192/") else v for k, v in baseline.items()
            }
    scenarios["base"] = baseline
    contrasts = {}
    for structure in ("base", "host0"):
        ref = scenarios[structure]
        for family in FAMILIES:
            gaps = []
            for delta in (0, 1, 5, 10, 20, 50):
                if not delta:
                    trial = ref["8192/2"]
                elif structure == "base" and delta in DELTAS:
                    trial = scenarios[f"{family}/{delta}/8192"]["8192/2"]
                else:
                    trial = run(load, 8192, 2, family, delta, structure)
                gaps.append((delta, trial["wall_ms"] - ref["4096/2"]["wall_ms"]))
            contrasts[f"{structure}/{family}"] = dict(gaps_ms=gaps, crossing=crossing(gaps))
    return dict(
        contrasts=contrasts,
        scenarios={
            name: dict(**compare(points), points=points) for name, points in scenarios.items()
        },
    )


if __name__ == "__main__":
    print(
        json.dumps(
            dict(
                evidence="simulation sensitivity",
                source=BASE.sha256,
                loads={load: study(load) for load in LOADS},
            ),
            indent=2,
        )
    )
