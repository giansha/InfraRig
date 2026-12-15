"""Fit v1 timing costs and check both timing and overlap on v2."""

from fractions import Fraction
from statistics import mean

from infragym import HeapScheduler
from infragym.analysis import summarize

from .model import Costs, simulate


def _mean_ns(rows, key):
    return Fraction(sum(item[key] for item in rows), len(rows))


def _fit(config, run, remove_wait):
    rows = run["tokens"]
    width = config["copies_per_expert"]
    copy_bytes = config["copy_bytes"]
    layers = sum(len(row["layers"]) for row in rows)
    timings = {}
    total_bytes = gpu = 0
    for col, phase in enumerate(("demand", "prefetch")):
        for row in rows:
            counts = [pair[col] for pair in row["layers"]]
            if (
                not counts
                or any(n < 0 or n % width for n in counts)
                or sum(counts) != row[phase]["count"]
                or sum(counts) * copy_bytes != row[phase]["bytes"]
            ):
                raise ValueError(f"unmatched {phase} expert copies at {row['position']}")
        count = sum(row[phase]["count"] for row in rows)
        host = sum(row[phase]["host_ns"] for row in rows)
        api = sum(row[phase]["api_ns"] for row in rows)
        fault = run["off_cpu_fault_ns"][phase]
        if not 0 <= api <= host or not 0 <= fault <= host or not count:
            raise ValueError("invalid host scope breakdown")
        # API is already charged in host. Fault overlap is a scenario parameter.
        timings[phase] = Fraction(host - (fault if remove_wait else 0), count)
        total_bytes += count * copy_bytes
        gpu += sum(row[phase]["gpu_ns"] for row in rows)
    return Costs(
        timings,
        Fraction(total_bytes, gpu),
        copy_bytes,
        Fraction(sum(row["kernel_ns"] for row in rows), layers),
    )


def _predict(config, fit, remove_wait, scheduler):
    costs = _fit(config, fit, remove_wait)
    durations, overlap = [], []
    for row in fit["tokens"]:
        result = simulate(row, costs, scheduler)
        durations.append(result.now)
        overlap.append(summarize(result.spans)["overlap_ns"])
    return {"modeled_ns": mean(durations), "overlap_ns": mean(overlap)}


def study(evidence, *, scheduler=HeapScheduler):
    """Predict a forward delta and separately check transfer/compute overlap.

    Removing all fault-associated off-CPU time is an explicit counterfactual,
    not a diagnosis or a fit to the second run's hard-fault count.
    """
    runs = evidence["runs"]
    fit = runs["v1"]
    models = {
        name: _predict(evidence["config"], fit, remove, scheduler)
        for name, remove in (("unchanged", False), ("no_fault_wait", True))
    }
    observed = _mean_ns(fit["tokens"], "forward_ns")
    residual = observed - models["unchanged"]["modeled_ns"]
    for prediction in models.values():
        prediction["forward_ns"] = prediction["modeled_ns"] + residual

    # No v2 fields, including layer counts or host timing, enter either simulator.
    holdout = runs["v2"]["tokens"]
    target = _mean_ns(holdout, "forward_ns")
    actual_overlap = _mean_ns(holdout, "expert_overlap_ns")
    for prediction in models.values():
        prediction["error_ns"] = prediction["forward_ns"] - target
        prediction["relative_error"] = abs(prediction["error_ns"]) / target
        prediction["overlap_error_ns"] = prediction["overlap_ns"] - actual_overlap
    return {
        "calibration_forward_ns": observed,
        "calibration_overlap_ns": _mean_ns(fit["tokens"], "expert_overlap_ns"),
        "residual_ns": residual,
        "observed_forward_ns": target,
        "observed_overlap_ns": actual_overlap,
        **models,
    }
