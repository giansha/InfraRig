"""Freeze and score the V2 unseen row-distribution blind test via v0.2A subcore_analytical DES.

Mathematical Model:
    Materializes each (row distribution, tile M, scenario) point onto RTX 4070 Laptop
    (36 SM, 4 sub-cores/SM, static occupancy 24/12/6 CTAs/SM for M=4/8/16) using
    ``infrarig.library.subcore.subcore_analytical`` and replays the compiled Schema v1 JSON
    through ``execution_device``. Compares against ``sufficiency.py`` ``physical`` and
    ``pipeline`` baselines under identical nominal scenarios (``central``, ``fast``, ``slow``).

Reference(s):
    - ``experiments/validation/holdout_manifest.json`` (candidate ``V2-new-shapes``).
    - ``experiments/grouped/V2_SHAPES_PROTOCOL.md``, ``infrarig/library/subcore.py``,
      ``experiments/grouped/forecast.py``, ``experiments/grouped/sufficiency.py``.

Applicability:
    Pre-measurement freeze for unseen four-expert row distributions ``[113, 89, 59, 39]`` and
    ``[281, 9, 7, 3]`` at fixed ``N=128, K=256``, FP32 SIMT scalar ``benchmark.cu`` on RTX 4070
    Laptop. Zero runtime timings or performance counters enter the frozen predictions.

Simplifications & Omissions:
    - Uses frozen static device specifications and nominal clock/L2/latency scenarios rather
      than predicting dynamic DVFS or thermal throttling.
    - Scoring helper awaits independent post-freeze randomized interleaved hardware measurements.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from infrarig.library import Workspace
from infrarig.library.analytical import HardwareSpec, execution_device, subcore_analytical
from infrarig.library.matmul import GroupedMatmul, Matmul, materialize
from infrarig.library.runner import replay_with_artifacts

from .forecast import LOADS as T6_LOADS
from .forecast import MAPPINGS, STATIC
from .subcore_model import MAX_CTAS_PER_SM, kernel_loop_profile
from .sufficiency import estimate as baseline_estimate

ROOT = Path(__file__).parent
FROZEN_PATH = ROOT / "v2_shapes_frozen.json"
V2_LOADS = {
    "v2_graded": [113, 89, 59, 39],
    "v2_extreme": [281, 9, 7, 3],
}
# (clock_ghz_str, l2_bytes_per_sm_cycle, mem_lat_cycles, launch_ns)
SCENARIOS = {
    "central": ("1.98", 32, 256, 1000),
    "fast": ("2.4", 64, 128, 500),
    "slow": ("1.2", 16, 512, 3000),
}
SUBCORE_FILE = Path(__file__).resolve().parents[2] / "infrarig" / "library" / "subcore.py"


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _digest(data: dict) -> str:
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _winner(points: dict[str, float], tie: float = 0.03) -> str | None:
    best = min(points, key=points.get)
    return (
        best if all(k == best or v > points[best] * (1 + tie) for k, v in points.items()) else None
    )


def predict_point(rows: list[int], m: int, scenario: str) -> dict:
    """Materialize one V2 point via subcore_analytical DES replay and compute baseline controls."""
    clock_str, l2_bw, mem_lat, launch_ns = SCENARIOS[scenario]
    freq = Fraction(clock_str)
    sms = 36
    max_res = MAX_CTAS_PER_SM[m]

    t0 = perf_counter()
    task = GroupedMatmul(
        "v2_product",
        tuple(Matmul(i, r, 128, 256) for i, r in enumerate(rows)),
        dtype="fp32",
    )
    sig = task.signature("simt", "fma")
    hw = HardwareSpec(
        sms,
        {"block": max_res, "smem": 102400},
        {"simt": 256 * freq, "lsu": freq},
        {"memory": l2_bw * sms * freq},
        {sig: 256 * freq},
        units={"lsu": "wf/ns"},
        source="sm89-v2-subcore-warm-L2",
    )
    loop = kernel_loop_profile(m, "original")

    def provider(t):
        plan = subcore_analytical(
            t,
            hw,
            tile=(m, 16),
            loop=loop,
            warps_per_cta=m // 2,
            max_ctas_per_sm=max_res,
            clock_ghz=freq,
            subcores_per_sm=4,
            k_tile=16,
            mem_lat=mem_lat,
            bar_lat=16,
            engine="simt",
            op="fma",
            masked=True,
            space={"smem": 64 * (m + 16)},
            launch_ns=launch_ns,
        )
        return hw, plan

    hw, plan = materialize(task, provider)
    w = Workspace()
    dev = w.add("gpu", execution_device(hw, [plan]))
    w.send(0, dev["submit"], plan.key)
    model = w.compile()
    res = replay_with_artifacts(model)
    solve_s = perf_counter() - t0

    # Baseline controls under matching scenario latency (central uses 1.98 GHz / 32 B/SM/cyc).
    phys_ns = baseline_estimate(rows, m, "original", "4070", "physical", latency=mem_lat)
    pipe_ns = baseline_estimate(rows, m, "original", "4070", "pipeline", latency=mem_lat)

    return {
        "model_sha256": model.sha256,
        "subcore_des_ns": float(res["result"].now),
        "physical_central_clock_ns": float(phys_ns),
        "pipeline_central_clock_ns": float(pipe_ns),
        "groups": plan.groups,
        "ctas_per_sm": plan.details["ctas_per_sm"],
        "res_ctas": plan.details["res_ctas"],
        "c_sub": plan.details["c_sub"],
        "lsu_wf_per_cta": plan.details["lsu_wf_per_cta"],
        "peak_residents": res["report"]["actor_reports"]["gpu/scheduler"]["peak_residents"],
        "executed_flops": plan.details["executed_flops"],
        "useful_flops": plan.details["useful_flops"],
        "solve_s": round(solve_s, 6),
    }


def build_frozen() -> dict:
    """Build deterministic immutable V2-new-shapes freeze payload (excluding timing jitter)."""
    for name, rows in V2_LOADS.items():
        if rows in T6_LOADS.values():
            raise ValueError(f"V2 load {name!r} overlaps disclosed T6 rows")
        if sum(rows) != 300 or len(rows) != 4:
            raise ValueError(f"V2 load {name!r} violates fixed 4-expert / 300-row contract")

    forecasts = {}
    choices = {}
    for case, rows in V2_LOADS.items():
        by_scenario = {}
        for sc in SCENARIOS:
            pts = {str(m): predict_point(rows, m, sc) for m in MAPPINGS}
            # Strip wall-clock solve_s from the hashed deterministic data block.
            by_scenario[sc] = {
                m: {k: v for k, v in rec.items() if k != "solve_s"} for m, rec in pts.items()
            }
        forecasts[case] = by_scenario
        per_sc_winners = {
            sc: _winner({m: rec["subcore_des_ns"] for m, rec in by_scenario[sc].items()})
            for sc in SCENARIOS
        }
        unique = set(per_sc_winners.values())
        choices[case] = {
            "per_scenario_winner": per_sc_winners,
            "consensus_choice": next(iter(unique)) if len(unique) == 1 else None,
        }

    data = {
        "schema": 1,
        "candidate_id": "V2-new-shapes",
        "status": "frozen_awaiting_reveal",
        "evidence": "V2 target-zero-calibration (unseen shapes, known implementation & device)",
        "device": STATIC,
        "loads": V2_LOADS,
        "mappings": list(MAPPINGS),
        "scenarios": {k: list(v) for k, v in SCENARIOS.items()},
        "bounds": {
            "tie_percent": 3,
            "relative_mad_percent": 10,
            "seconds_per_point": 30,
            "target_mape_percent": 20,
            "target_direction_accuracy_percent": 80,
        },
        "sources": {
            "benchmark.cu": _sha256_lf(ROOT / "benchmark.cu"),
            "V2_SHAPES_PROTOCOL.md": _sha256_lf(ROOT / "V2_SHAPES_PROTOCOL.md"),
            "v2_shapes_study.py": _sha256_lf(ROOT / "v2_shapes_study.py"),
            "infrarig/library/subcore.py": _sha256_lf(SUBCORE_FILE),
        },
        "choices": choices,
        "forecasts": forecasts,
    }
    return {"sha256": _digest(data), "data": data}


def parse_observations(path: Path) -> tuple[dict[str, float], dict[str, float]]:
    """Parse 21-round interleaved observation text: ``round_id tile_m ns`` per line."""
    samples: dict[str, list[float]] = defaultdict(list)
    for row in path.read_text(encoding="utf-8-sig").splitlines():
        row = row.strip()
        if not row:
            continue
        round_id, m, ns = row.split()
        val = float(ns)
        if int(round_id) != len(samples[m]) or not isfinite(val) or val <= 0:
            raise ValueError(f"invalid observation row: {row!r}")
        samples[m].append(val)
    expected = {str(m) for m in MAPPINGS}
    if set(samples) != expected or any(len(v) != 21 for v in samples.values()):
        raise ValueError("incomplete V2 observation file (expected 21 rounds for M=4,8,16)")
    centers = {m: median(vals) for m, vals in samples.items()}
    mad = {m: median(abs(v - centers[m]) for v in vals) / centers[m] for m, vals in samples.items()}
    return centers, mad


def score(frozen: dict, observed: dict[str, tuple[dict[str, float], dict[str, float]]]) -> dict:
    """Score frozen predictions against post-freeze observations under protocol tie/MAD rules."""
    data = frozen["data"]
    if frozen.get("sha256") != _digest(data):
        raise ValueError("frozen payload SHA-256 mismatch")
    tie_base = data["bounds"]["tie_percent"] / 100
    mad_cap = data["bounds"]["relative_mad_percent"] / 100
    report = {}
    all_errs: list[float] = []
    dir_correct = 0
    dir_decidable = 0

    for case, (actual, mad) in observed.items():
        stable = max(mad.values()) <= mad_cap
        central = data["forecasts"][case]["central"]
        preds = {m: central[m]["subcore_des_ns"] for m in map(str, MAPPINGS)}
        errs = [abs(preds[m] / actual[m] - 1) * 100 for m in map(str, MAPPINGS)]
        all_errs.extend(errs)

        pairs = {}
        for a, b in combinations(map(str, MAPPINGS), 2):
            obs_gap = abs(actual[a] / actual[b] - 1)
            pred_gap = abs(preds[a] / preds[b] - 1)
            obs_tie = max(tie_base, 2 * max(mad[a], mad[b]))
            decidable = stable and obs_gap > obs_tie
            pred_decides = pred_gap > tie_base
            match = (
                (preds[a] < preds[b]) == (actual[a] < actual[b])
                if (decidable and pred_decides)
                else None
            )
            if decidable:
                dir_decidable += 1
                if match:
                    dir_correct += 1
            pairs[f"{a}_vs_{b}"] = {
                "decidable": decidable,
                "pred_decides": pred_decides,
                "match": match,
            }

        choice = data["choices"][case]["consensus_choice"] if stable else None
        best_obs = min(actual.values())
        regret_pct = None if choice is None else (actual[choice] / best_obs - 1) * 100
        report[case] = {
            "stable": stable,
            "mape_pct": mean(errs),
            "choice": choice,
            "regret_pct": regret_pct,
            "pairs": pairs,
        }

    return {
        "overall_mape_pct": mean(all_errs),
        "direction_correct": dir_correct,
        "direction_decidable": dir_decidable,
        "cases": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze or verify V2-new-shapes blind predictions."
    )
    parser.add_argument(
        "--freeze", action="store_true", help="Write immutable v2_shapes_frozen.json."
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify checked-in freeze matches rebuild."
    )
    args = parser.parse_args()

    payload = build_frozen()
    if args.freeze:
        FROZEN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Frozen V2-new-shapes -> {FROZEN_PATH} (sha256={payload['sha256']})")
    elif args.verify:
        saved = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        if saved != payload:
            raise SystemExit("V2 freeze mismatch against checked-in v2_shapes_frozen.json")
        print(f"Verified V2-new-shapes freeze (sha256={saved['sha256']})")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
