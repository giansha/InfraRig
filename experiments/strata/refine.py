"""Diagnose and refine only the prefetch window, using v1 evidence only."""

import argparse
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from infragym import HeapScheduler, SimPyScheduler
from infragym.library import refine

from .graph import assemble, ns, predict
from .study import _fit, _mean_ns, _predict


def _check(run, detail, role):
    if run["role"] != role or detail["role"] != role:
        raise ValueError("unexpected evidence role")
    tokens = run["tokens"]
    if (
        not tokens
        or not detail["windows"]
        or 2 * detail["windows"] != sum(t["prefetch"]["count"] for t in tokens)
        or sum(detail["overlap_ns"].values())
        != sum(t["overlap_by_scope_ns"]["prefetch"] for t in tokens)
    ):
        raise ValueError("inconsistent prefetch evidence")


def _observations(run, detail):
    tokens = run["tokens"]
    return dict(
        forward_ns=_mean_ns(tokens, "forward_ns"),
        overlap_ns=_mean_ns(tokens, "expert_overlap_ns"),
        demand_ns=Fraction(sum(t["overlap_by_scope_ns"]["demand"] for t in tokens), len(tokens)),
        **{k + "_ns": Fraction(v, len(tokens)) for k, v in detail["overlap_ns"].items()},
    )


def _gap_sensitive(costs, copies, segments):
    """Can gaps change either overlap or the join in this serial, fixed-size case?"""
    tail = sum(active for _, active in segments)
    gaps = sum(gap for gap, _ in segments)
    prep = costs.host_per_copy["prefetch"] * copies
    dma = costs.copy_bytes * copies / costs.bytes_per_ns
    wait_for_stream = max(0, costs.compute_per_layer - tail - prep)
    return gaps > 0 and wait_for_stream + tail + gaps > dma


def _search(config, train, detail, scheduler):
    _check(train, detail, "fit")
    calibration = _predict(config, train, False, scheduler)
    residual = _mean_ns(train["tokens"], "forward_ns") - calibration["modeled_ns"]
    costs = _fit(config, train, True)
    model = assemble(train["tokens"], costs, residual)
    rows = [predict(model, scheduler)]
    observed = _observations(train, detail)
    decisions = []
    if observed["same_layer_tail_ns"] > 0 and rows[0]["same_layer_tail_ns"] == 0:
        # Extract parameters from independent kernel durations and gaps.
        # No observed overlap magnitude enters either cost.
        n = detail["windows"]
        parts = [[Fraction(x, n) for x in pair] for pair in detail["sum_segments_ns"]]
        params = {
            "tail_ns": ns(sum(active for _, active in parts)),
            "segments_ns": [[ns(x) for x in pair] for pair in parts],
        }
        decisions.append("post_submit_compute")
        sizes = {p for t in train["tokens"] for _, p in t["layers"] if p}
        if any(_gap_sensitive(costs, p, parts) for p in sizes):
            decisions.append("launch_gaps")
        for capability in decisions:
            model = refine(model, "prefetch", {capability}, params)
            prediction = predict(model, scheduler)
            if prediction["work_ns"] != rows[0]["work_ns"]:
                raise RuntimeError("refinement changed work budgets")
            rows.append(prediction)
    return dict(
        residual_ns=residual, calibration=observed, required=decisions, variants=rows
    ), model


def evaluate(data, detail, *, scheduler=HeapScheduler):
    report, model = _search(data["config"], data["runs"]["v1"], detail["runs"]["v1"], scheduler)
    test, measured = data["runs"]["v2"], detail["runs"]["v2"]
    _check(test, measured, "holdout")
    report["observed"] = _observations(test, measured)
    return report, model


def _ms(values):
    return {
        key[:-3] + "_ms": round(float(n) / 1e6, 6)
        for key, n in values.items()
        if key.endswith("_ns") and not isinstance(n, dict)
    }


def render(report):
    target = report["observed"]
    variants = []
    for row in report["variants"]:
        errors = {k: row[k] - target[k] for k in target}
        variants.append(
            {
                "variant": row["variant"],
                "sha256": row["sha256"],
                "spans": row["spans"],
                **_ms(row),
                "signed_error": _ms(errors),
                "forward_abs_error_pct": round(
                    100 * float(abs(errors["forward_ns"]) / target["forward_ns"]), 4
                ),
                "overlap_abs_error_pct": (
                    round(100 * float(abs(errors["overlap_ns"]) / target["overlap_ns"]), 4)
                    if target["overlap_ns"]
                    else None
                ),
            }
        )
    return {
        "schema": 1,
        "scope": "retrospective, ms/forward, v1 no-fault-wait scenario",
        "changed_actor": "prefetch" if report["required"] else None,
        "required": report["required"],
        **_ms(report),
        "v1": _ms(report["calibration"]),
        "v2": _ms(target),
        "variants": variants,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    parser.add_argument(
        "--save-model", type=Path, help="Export final graph for standalone assembly"
    )
    args = parser.parse_args()
    path = Path(__file__).parent / "data"
    raw = {k: (path / (k + ".json")).read_bytes() for k in ("observations", "issuance")}
    data, detail = (json.loads(b) for b in raw.values())
    for key, row in detail["runs"].items():
        if not any(
            row["sqlite_sha256"] in src.get("member_sha256", {}).values()
            for src in data["sources"]
            if f"etw-{key}-" in src["path"]
        ):
            raise ValueError("mismatched source trace")
    report, model = evaluate(
        data, detail, scheduler=HeapScheduler if args.backend == "heap" else SimPyScheduler
    )
    if args.save_model:
        model.save(args.save_model)
    print(
        json.dumps(
            dict(
                evidence_sha256={k: sha256(b).hexdigest() for k, b in raw.items()}, **render(report)
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
