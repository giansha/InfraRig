"""Retrospective T6 ablations on known, interleaved graph timings.

Mathematical Model:
    ns = dispatch + cycles / GHz. Ideal cycles = max(useful FLOP / (256*S),
    compulsory bytes / (32*S)). Physical cycles use masked A/C and full B
    per CTA, plus ceil(groups/S) times the larger of issued FMA and shared
    service cycles per CTA. All groups fit one wave. The dependency model
    also imposes 16*(load+consume+sync) cycles: each thread reads one A
    and 16/M B values per tile. Assume one outstanding load in the original
    or up to q in staged code, load=ceil((1+16/M)/q)*latency, consume=16*4,
    sync=2*16. Prefetch can hide min(load,consume) at 15 tile transitions.
    Concurrent throughput and chain interact through max, never addition.
    For equal predictions at two positive observations x<=y, the smallest
    possible maximum relative error (y-x)/(y+x) occurs at 2xy/(x+y).
Reference(s):
    benchmark.cu, diagnostic.cu, forecast.py, docs/zh/T6_DIAGNOSIS.md.
Applicability:
    Diagnostic scenarios for warm L2, K=256, N=128, 300 rows. The 4070
    scenario uses the frozen central inputs. The 5090 D scenario changes
    domain count and clock only. Common throughput assumptions are controls.
Simplifications & Omissions:
    Original serialization is a hypothesis, not a compiler guarantee.
    Latency, width, clocks and rates are scenario inputs. No SASS scheduling,
    cross-warp arrival distribution, cache eviction or frequency prediction.
    Observed outcomes are known. No fitting or new blind evaluation.
"""

from itertools import product
from math import ceil
from statistics import mean
from timeit import repeat
import json

from .diagnosis import interleaved
from .forecast import LOADS, MAPPINGS, ROOT
from .reveal import frozen, winner

DEVICES = {"4070": (36, 1.98), "5090d": (170, 2.4)}
VARIANTS = ("original", "staged", "prefetch")
LEVELS = ("ideal", "physical", "dependency", "pipeline")


def estimate(rows, m, variant, device, level, latency=256, depth=4):
    """Scenario time in ns. No timing observations enter the calculation."""
    if level not in LEVELS or variant not in VARIANTS or latency < 0 or depth < 1:
        raise ValueError("invalid diagnostic scenario")
    sms, ghz = DEVICES[device]
    n = sum(rows)
    useful = 2 * n * 128 * 256
    once = 4 * (n * (256 + 128) + len(rows) * 256 * 128)
    cycles = max(useful / (256 * sms), once / (32 * sms))
    if level != "ideal":
        groups = 8 * sum(ceil(r / m) for r in rows)
        traffic = 4 * (8 * n * (256 + 16) + groups * 256 * 16)
        scratch = 4 * 256 * (m + 16 + 18 * (m // 2))
        local = ceil(groups / sms) * max(2 * m * 16 * 256 / 256, scratch / 128)
        cycles = max(traffic / (32 * sms), local)
    if level in ("dependency", "pipeline"):
        width = 1 if variant == "original" else depth
        load = ceil((1 + 16 // m) / width) * latency
        chain = 16 * (load + 64 + 32)
        if level == "pipeline" and variant == "prefetch":
            chain -= 15 * min(load, 64)
        cycles = max(cycles, chain)
    return 1000 + cycles / ghz


def score(predicted, actual):
    """Rank M within an implementation. Retain 3% ties, no regret on abstention."""
    choice = winner(predicted)
    return dict(
        predicted_ns=predicted,
        observed_ns=actual,
        observed_choice=winner(actual),
        mape_pct=100 * mean(abs(predicted[m] / actual[m] - 1) for m in MAPPINGS),
        choice=choice,
        actual_min=min(actual, key=actual.get),
        regret_pct=None if choice is None else 100 * (actual[choice] / min(actual.values()) - 1),
    )


def study():
    controls = frozen()["data"]["forecasts"]
    output = {}
    for device in DEVICES:
        graphs = interleaved(ROOT / "data" / f"interleaved_{device}.csv")
        for i, (load, rows) in enumerate(LOADS.items()):
            actual = {
                variant: {
                    m: mean(w["ns"] for w in graphs[str(6 * v + 3 * i + j)][1:])
                    for j, m in enumerate(MAPPINGS)
                }
                for v, variant in enumerate(VARIANTS)
            }
            models = {}
            for level in LEVELS:
                models[level] = {
                    v: score({m: estimate(rows, m, v, device, level) for m in MAPPINGS}, actual[v])
                    for v in VARIANTS
                }
            if device == "4070":
                for label, field in (("fixed", "baseline_ns"), ("frozen", "ns")):
                    models[label] = {
                        "original": score(
                            {m: controls[load]["central"][str(m)][field] for m in MAPPINGS},
                            actual["original"],
                        )
                    }
            sweeps = []
            for latency, depth in product((64, 128, 256, 512), (1, 2, 4, 8)):
                preds = {
                    v: {
                        m: estimate(rows, m, v, device, "pipeline", latency, depth)
                        for m in MAPPINGS
                    }
                    for v in VARIANTS
                }
                sweeps.append(
                    dict(
                        latency=latency,
                        depth=depth,
                        choice={v: winner(times) for v, times in preds.items()},
                        prefetch_speedup={
                            m: preds["original"][m] / preds["prefetch"][m] for m in MAPPINGS
                        },
                    )
                )
            bounds = {}
            for m in MAPPINGS:
                times = [actual[v][m] for v in VARIANTS]
                bounds[m] = (max(times) - min(times)) / (max(times) + min(times))
            output[f"{device}/{load}"] = dict(
                models=models,
                identical_input_error_floor=bounds,
                observed_speedup={
                    m: actual["original"][m] / actual["prefetch"][m] for m in MAPPINGS
                },
                pipeline_scenarios=sweeps,
            )
    return output


def costs():
    """Best of three 100-sweep CPU runs, microseconds per closed-form point, excluding I/O."""
    cases = list(product(LOADS.values(), MAPPINGS, VARIANTS, DEVICES))

    def measure(level):
        def sweep():
            for args in cases:
                estimate(*args, level)

        return 1e6 * min(repeat(sweep, number=100, repeat=3)) / (100 * len(cases))

    return {level: measure(level) for level in LEVELS}


if __name__ == "__main__":
    print(
        json.dumps(
            dict(evidence="post-reveal diagnostic scenarios", cases=study(), us_per_point=costs()),
            indent=2,
        )
    )
