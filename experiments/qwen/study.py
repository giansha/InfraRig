"""Calibrate cold client times and score diagnostic, held-out and transfer requests."""

from infrarig import HeapScheduler

from .model import Curve, simulate

MS = 1_000_000
PV_SPLITS = {
    "90K": "calibration",
    "216K": "calibration",
    "near512K": "holdout",
    "90K-restored": "diagnostic",
}


def _fit(rows):
    seen = set()
    for row in rows:
        key = row["mode"], row["case"]
        if key in seen:
            raise ValueError(f"duplicate experiment record {key}")
        seen.add(key)
        if row["group"] == "pv" and row["mode"] in ("exact_v", "fp4_pv"):
            expected = PV_SPLITS.get(row["case"])
        elif row["group"] == "indexer" and row["mode"] in ("baseline", "optimized"):
            expected = "transfer_holdout"
        else:
            raise ValueError(f"unknown experiment group for {key}")
        if expected is None or row["split"] != expected:
            raise ValueError(f"invalid partition for {key}")
    curves = {}
    for mode in ("exact_v", "fp4_pv"):
        short, long = sorted(
            (r for r in rows if r["mode"] == mode and r["split"] == "calibration"),
            key=lambda r: r["prompt_tokens"],
        )
        curves[mode] = Curve(
            short["prompt_tokens"],
            long["prompt_tokens"],
            short["ttft_ms"] * MS,
            long["ttft_ms"] * MS,
        )
    (anchor,) = (r for r in rows if r["mode"] == "exact_v" and r["case"] == "90K-restored")
    return curves, anchor["ttft_ms"] * MS


def study(evidence, *, scheduler=HeapScheduler):
    """Hold out long cold requests. Probe transfer separately on the indexer build."""
    rows = evidence["requests"]
    curves, restored_baseline = _fit(rows)
    results = {}
    for item in rows:
        mode, case = item["mode"], item["case"]
        restored = case == "90K-restored"
        curve = curves["exact_v" if item["group"] == "indexer" else mode]
        pred = simulate(
            curve,
            item["prompt_tokens"],
            item["chunk_size"],
            item["page_size"],
            restored_ns=restored_baseline if restored else None,
            scheduler=scheduler,
        )
        observed = item["ttft_ms"] * MS
        error = pred["ttft_ns"] - observed
        results[f"{mode}/{case}"] = {
            **pred,
            "split": item["split"],
            "observed_ns": observed,
            "error_ns": error,
            "relative_error": abs(error) / observed,
            "tokens_match": (
                pred["host_tokens"] == item["host_tokens"] == item["cached_tokens"]
                and sum(pred["chunks"]) == item["new_tokens"]
            ),
            "chunks_match": pred["chunks"] == item["chunk_tokens"],
        }
    return results
