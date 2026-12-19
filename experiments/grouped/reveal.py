"""Independent T6 measurement and offline scoring.

Mathematical Model:
    Relative error p/y-1, regret y[choice]/min(y)-1, speedup y4/y.
    Kendall tau-b = sum(sign(dp)*sign(dy))/sqrt(nonzero_dp*nonzero_dy).
    Median, relative MAD and abstention rules are fixed in PROTOCOL.md.
Reference(s):
    ARCHITECTURE_V02A.md section 8.2; HOLDOUT.md and PROTOCOL.md.
Applicability:
    Matching pre-registered cases only. Default run reads saved data offline.
Simplifications & Omissions:
    No outlier removal, drift correction or hardware counter attribution.
"""

from hashlib import sha256
from itertools import combinations
import json
from math import sqrt, isfinite
from pathlib import Path
from statistics import median
import subprocess
from .forecast import ROOT, digest


def frozen():
    doc = json.loads((ROOT / "frozen.json").read_text())
    if digest(doc["data"]) != doc["sha256"]:
        raise ValueError("forecast digest mismatch")
    return doc


def measure(exe):
    doc = frozen()
    data = doc["data"]
    for p, h in data["sources"].items():
        if sha256((ROOT / p).read_bytes()).hexdigest() != h:
            raise ValueError("modified source: " + p)
    exe = Path(exe).resolve(strict=True)
    if subprocess.check_output([exe], text=True).strip() != data["device"]:
        raise ValueError("unexpected device or binary properties")
    result = {}
    for case, loads in data["loads"].items():
        out = subprocess.check_output([exe, "--measure", *map(str, loads)], text=True).splitlines()
        if out[0] != data["device"] or len(out) != 64:
            raise ValueError("incomplete measurement")
        times = {k: [] for k in ("4", "8", "16")}
        for index, line in enumerate(out[1:]):
            r, m, t = line.split()
            if int(r) != index // 3 or m != str(4 << ((index + int(r)) % 3)):
                raise ValueError("unexpected measurement order")
            times[m].append(float(t))
        result[case] = times
    return dict(
        forecast=doc["sha256"],
        binary_sha256=sha256(exe.read_bytes()).hexdigest(),
        cpu_reference="exact",
        samples_ns=result,
    )


def ratio(a, b):
    return a / b if b else None


def sign(x):
    return (x > 0) - (x < 0)


def winner(times):
    best = min(times.values())
    ties = [m for m, t in times.items() if t <= 1.03 * best]
    return ties[0] if len(ties) == 1 else None


def assess(scenarios, samples, field):
    keys = set(scenarios["central"])
    if set(samples) != keys or any(
        len(s) != 21 or not all(isfinite(t) and t > 0 for t in s) for s in samples.values()
    ):
        raise ValueError("invalid measurement set")
    y = {m: median(s) for m, s in samples.items()}
    mad = {m: median(abs(t - y[m]) for t in s) / y[m] for m, s in samples.items()}
    by = {s: {m: r[field] for m, r in rows.items()} for s, rows in scenarios.items()}
    winners = {s: winner(p) for s, p in by.items()}
    p = by["central"]
    choice = winners["central"]
    status = (
        "unstable"
        if max(mad.values()) > 0.10
        else "tie"
        if choice is None
        else "abstain"
        if len(set(winners.values())) > 1
        else "selected"
    )
    if status != "selected":
        choice = None
    points = {}
    for m in p:
        values = [x[m] for x in by.values()]
        points[m] = dict(
            predicted_ns=p[m],
            median_ns=y[m],
            relative_mad=mad[m],
            error=p[m] / y[m] - 1,
            in_envelope=min(values) <= y[m] <= max(values),
            speedup=[p["4"] / p[m], y["4"] / y[m]],
        )
    num = np = ny = distinct = called = hits = 0
    for a, b in combinations(sorted(keys), 2):
        x, z = sign(p[a] - p[b]), sign(y[a] - y[b])
        num += x * z
        np += abs(x)
        ny += abs(z)
        if abs(y[a] - y[b]) > min(y[a], y[b]) * max(0.03, 2 * mad[a], 2 * mad[b]):
            distinct += 1
            if abs(p[a] - p[b]) > min(p[a], p[b]) * 0.03:
                called += 1
                hits += int(x == z)
    return dict(
        points=points,
        tau_b=ratio(num, sqrt(np * ny)),
        status=status,
        choice=choice,
        winners=winners,
        regret=y[choice] / min(y.values()) - 1 if choice else None,
        accuracy=ratio(hits, called),
        coverage=ratio(called, distinct),
        pairs=dict(correct=hits, called=called, distinct=distinct),
        envelope_coverage=sum(pt["in_envelope"] for pt in points.values()) / len(points),
    )


def score(doc, raw):
    if raw["forecast"] != doc["sha256"] or raw["cpu_reference"] != "exact":
        raise ValueError("unmatched run")
    return {
        case: {
            field: assess(scenarios, raw["samples_ns"][case], field)
            for field in ("ns", "baseline_ns")
        }
        for case, scenarios in doc["data"]["forecasts"].items()
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", type=Path)
    args = parser.parse_args()
    if args.measure:
        result = measure(args.measure)
    else:
        result = score(frozen(), json.loads((ROOT / "observed.json").read_text()))
    print(json.dumps(result, indent=2, allow_nan=False))
