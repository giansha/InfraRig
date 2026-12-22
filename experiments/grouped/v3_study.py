"""Freeze and score the Grouped GEMM vector-load comparison.

Mathematical Model:
    Use physical estimate T0. Scalar has M/2+8 active warp load instructions
    per K tile; vector has ceil(M/8)+2. Dependency cycles =
    16*(96+L/sqrt(R)+ceil(loads/I)) for declared load latency L, issue width
    I and static resident CTA limit R. T=max(T0, 1000 ns+cycles/1.98 GHz).
Reference(s):
    benchmark.cu, v3_vector.cu, sufficiency.py and V3_PROTOCOL.md.
Applicability:
    FP32, N=128, K=256, 36-SM Ada, warm graph, known row distributions.
Simplifications & Omissions:
    Square-root hiding is a heuristic. Counts exclude predicate/control and
    bank conflicts. No measured issue rate, cache miss and clock fit.
"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from math import ceil, isfinite, sqrt
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

from .forecast import LOADS, MAPPINGS
from .sufficiency import estimate

ROOT = Path(__file__).parent
SCENARIOS = {"central": (256, 2), "low": (128, 4), "high": (512, 1)}
VARIANTS = ("scalar", "vector")


def predict(rows, m, variant, resident, latency, issue_width):
    physical = estimate(rows, m, "original", "4070", "physical")
    warp_loads = m // 2 + 8 if variant == "scalar" else ceil(m / 8) + 2
    dependency = 1000 + 16 * (96 + latency / sqrt(resident) + ceil(warp_loads / issue_width)) / 1.98
    return {"physical_ns": physical, "estimate_ns": max(physical, dependency)}


def freeze(static, exe):
    header, *vector = static.read_text(encoding="utf-8-sig").splitlines()
    name, values = header.split("|")
    values = list(map(int, values.split()))
    if name != "NVIDIA GeForce RTX 4070 Laptop GPU" or values[:3] != [8, 9, 36]:
        raise ValueError("target does not match the protocol")
    resources = {"scalar": dict(zip(MAPPINGS, values[7:16][2::3], strict=True)), "vector": {}}
    for row in vector:
        kind, m, registers, shared_bytes, resident = row.split()
        if kind != "vector" or int(registers) <= 0 or int(shared_bytes) <= 0:
            raise ValueError("invalid static record")
        resources["vector"][int(m)] = int(resident)
    start = perf_counter_ns()
    points = {
        case: {
            label: {
                variant: {
                    str(m): predict(rows, m, variant, resources[variant][m], *parameters)
                    for m in MAPPINGS
                }
                for variant in VARIANTS
            }
            for label, parameters in SCENARIOS.items()
        }
        for case, rows in LOADS.items()
    }
    return {
        "schema": 1,
        "static": static.read_text(encoding="utf-8-sig").splitlines(),
        "compiler": "nvcc 12.4.99 -O3 -std=c++17 -arch=sm_89",
        "sha256": {
            **{
                name: sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for name in ("benchmark.cu", "v3_vector.cu", "v3_study.py")
            },
            "executable": sha256(exe.read_bytes()).hexdigest(),
        },
        "loads": LOADS,
        "scenarios": SCENARIOS,
        "bounds": {"tie_percent": 3, "relative_mad_percent": 10, "seconds_per_point": 30},
        "points": points,
        "forecast_compute_ns": perf_counter_ns() - start,
    }


def observations(path):
    samples = defaultdict(list)
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        round_id, variant, m, ns = row.split()
        values = samples[variant, m]
        if int(round_id) != len(values) or not isfinite(float(ns)) or float(ns) <= 0:
            raise ValueError(f"invalid measurement row: {row}")
        values.append(float(ns))
    if set(samples) != {(v, str(m)) for v in VARIANTS for m in MAPPINGS} or any(
        len(values) != 21 for values in samples.values()
    ):
        raise ValueError("incomplete experiment")
    centers = {key: median(values) for key, values in samples.items()}
    spread = {
        key: median(abs(value - centers[key]) for value in values) / centers[key]
        for key, values in samples.items()
    }
    return centers, spread


def _winner(points, tie):
    m = min(points, key=points.get)
    return (
        m if all(k == m or value > points[m] * (1 + tie) for k, value in points.items()) else None
    )


def score(frozen, directory):
    report = {}
    for case, forecasts in frozen["points"].items():
        actual, mad = observations(directory / f"v3_{case}.txt")
        stable = max(mad.values()) <= 0.1
        metrics = {}
        for metric in ("physical_ns", "estimate_ns"):
            central = forecasts["central"]
            errors = [
                abs(central["vector"][str(m)][metric] / actual["vector", str(m)] - 1)
                for m in MAPPINGS
            ]
            pairs = {}
            for m in map(str, MAPPINGS):
                measured = actual["scalar", m] / actual["vector", m] - 1
                forecast = central["scalar"][m][metric] / central["vector"][m][metric] - 1
                tie = max(0.03, 2 * max(mad[v, m] for v in VARIANTS))
                pairs[m] = {
                    "measured_gain_percent": measured * 100,
                    "predicted_gain_percent": forecast * 100,
                    "direction_matches": (
                        (measured > 0) == (forecast > 0)
                        if stable and abs(measured) > tie and abs(forecast) > 0.03
                        else None
                    ),
                    "decidable_observation": stable and abs(measured) > tie,
                }
            picks = {
                _winner({m: data[metric] for m, data in s["vector"].items()}, 0.03)
                for s in forecasts.values()
            }
            choice = next(iter(picks)) if stable and len(picks) == 1 else None
            oracle = {m: t for (variant, m), t in actual.items() if variant == "vector"}
            metrics[metric] = {
                "vector_mape_percent": 100 * mean(errors),
                "pairs": pairs,
                "choice": choice,
                "regret_percent": None
                if choice is None
                else 100 * (oracle[choice] / min(oracle.values()) - 1),
            }
        report[case] = {
            "stable": stable,
            "median_ns": {f"{v}/{m}": value for (v, m), value in actual.items()},
            "relative_mad_percent": {f"{v}/{m}": 100 * value for (v, m), value in mad.items()},
            "metrics": metrics,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--static", type=Path)
    parser.add_argument("--exe", type=Path)
    parser.add_argument("--score", type=Path)
    parser.add_argument("--directory", type=Path)
    args = parser.parse_args()
    if args.freeze:
        with args.freeze.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(freeze(args.static, args.exe), output, indent=2)
            output.write("\n")
    elif args.score:
        print(
            json.dumps(
                score(json.loads(args.score.read_text(encoding="utf-8")), args.directory), indent=2
            )
        )
    else:
        parser.error("provide --freeze or --score")


if __name__ == "__main__":
    main()
