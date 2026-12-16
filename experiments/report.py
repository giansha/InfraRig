"""Cross-study report. Keep predictions, observations and evaluation roles explicit."""

import hashlib
import json
from pathlib import Path
from statistics import mean

from infrarig import HeapScheduler

from .qwen import study as qwen
from .strata import study as strata


def _load(name):
    path = Path(__file__).parent / name / "data" / "observations.json"
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _ms(ns):
    return round(float(ns) / 1_000_000, 6)


def _strata_report(data, scheduler):
    result = strata.study(data, scheduler=scheduler)
    report = {
        "tokens": {k: len(r["tokens"]) for k, r in data["runs"].items()},
        "v1_forward_ms": _ms(result["calibration_forward_ns"]),
        "v2_forward_ms": _ms(result["observed_forward_ns"]),
        "v1_expert_overlap_ms": _ms(result["calibration_overlap_ns"]),
        "v2_expert_overlap_ms": _ms(result["observed_overlap_ns"]),
        "v1_residual_ms": _ms(result["residual_ns"]),
        "expert_overlap_by_issuer_ms": {
            k: {
                scope: _ms(mean(t["overlap_by_scope_ns"][scope] for t in r["tokens"]))
                for scope in ("demand", "prefetch")
            }
            for k, r in data["runs"].items()
        },
    }
    for name in ("unchanged", "no_fault_wait"):
        pred = result[name]
        report[name] = {
            "predicted_forward_ms": _ms(pred["forward_ns"]),
            "abs_error_pct": round(100 * float(pred["relative_error"]), 4),
            "predicted_overlap_ms": _ms(pred["overlap_ns"]),
            "overlap_error_ms": _ms(pred["overlap_error_ns"]),
        }
    return report


def _ranking(rows, case):
    def winner(field):
        exact, fp4 = (rows[mode + "/" + case][field] for mode in ("exact_v", "fp4_pv"))
        if exact == fp4:
            return "tie"
        return "exact_v" if exact < fp4 else "fp4_pv"

    return {"predicted": winner("ttft_ns"), "observed": winner("observed_ns")}


def _qwen_report(data, scheduler):
    results = qwen.study(data, scheduler=scheduler)
    requests = {}
    for key, row in results.items():
        item = {
            "split": row["split"],
            "role": "anchor" if key == "exact_v/90K-restored" else row["split"],
            "predicted_ms": _ms(row["ttft_ns"]),
            "observed_ms": _ms(row["observed_ns"]),
            "abs_error_pct": round(100 * float(row["relative_error"]), 4),
            "host_tokens": row["host_tokens"],
            "new_tokens": sum(row["chunks"]),
            "chunk_count": len(row["chunks"]),
            "workload_match": row["tokens_match"] and row["chunks_match"],
        }
        if row["single_slope_ns"] is not None:
            item["single_slope_ms"] = _ms(row["single_slope_ns"])
        requests[key] = item
    return {
        "requests": requests,
        "matched_workloads": sum(row["workload_match"] for row in requests.values()),
        "cold_ranking": _ranking(results, "near512K"),
        "restore_ranking": _ranking(results, "90K-restored"),
    }


def run(*, scheduler=HeapScheduler):
    result = {"schema": 1, "evidence_sha256": {}}
    for name, evaluate in (("strata", _strata_report), ("qwen", _qwen_report)):
        data, digest = _load(name)
        result["evidence_sha256"][name] = digest
        result[name] = evaluate(data, scheduler)
    return result
