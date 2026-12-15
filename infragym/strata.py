"""Strata host-staging experiment. Only v1 is ever used to construct work."""
from dataclasses import dataclass
from fractions import Fraction
from statistics import mean

from .analysis import summarize
from .events import Finished, Fixed, Message, Start
from .kernel import Simulation
from .rates import Flow
from .schedulers import HeapScheduler
from .stream import StreamQueue


@dataclass(frozen=True)
class _Costs:
    host_per_copy: dict[str, Fraction]
    bytes_per_ns: Fraction
    copy_bytes: int
    compute_per_layer: Fraction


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
            if (not counts or any(n < 0 or n % width for n in counts)
                or sum(counts) != row[phase]["count"]
                or sum(counts) * copy_bytes != row[phase]["bytes"]):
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
    return _Costs(timings, Fraction(total_bytes,gpu), copy_bytes,
                  Fraction(sum(row["kernel_ns"] for row in rows), layers))


def _commands(row, costs):
    queues = {key: StreamQueue() for key in ("host", "copy", "gpu")}
    job = row["position"]
    def submit(stream, stage, tag, work, deps):
        key = f"{stream}:{job}:{stage}:{tag}"
        queues[stream] = queues[stream].submit(Start(key, work, dependencies=deps,
                                                   correlation_ids=(str(job),)))
        return key

    # One logical step per MoE layer. Serialize demand before compute,
    # let predicted next-layer copies overlap the current layer's compute.
    before = ()
    for layer, pair in enumerate(row["layers"]):
        def load(phase, n, deps):
            tag = f"{phase}-{layer}"
            host = submit("host", "prepare", tag, Fixed(costs.host_per_copy[phase] * n), deps)
            work = Flow(costs.copy_bytes * n, (("h2d",1),))
            return submit("copy", "transfer", tag, work, (host,))

        demand = load("demand", pair[0], before)
        compute = submit("gpu", "compute", layer, Fixed(costs.compute_per_layer), (demand,))
        predicted = load("prefetch", pair[1], (demand,))
        before = compute, predicted
    return queues


def _advance(state, event, view):
    streams, ready = state
    streams = streams.copy()
    if isinstance(event, Finished) and event.outcome == "COMPLETED":
        stream = event.activity_id.split(":",1)[0]
        streams[stream] = streams[stream].complete(event.activity_id)
        ready = ready | {event.activity_id}
    elif not isinstance(event, Message):
        raise RuntimeError(f"stream operation failed: {event}")
    starts = []
    for key, stream in streams.items():
        streams[key], command = stream.dispatch(ready)
        if command:
            starts.append(command)
    return (streams, ready), tuple(starts)


def simulate_token(row, costs, scheduler=HeapScheduler):
    sim = Simulation(scheduler=scheduler, flows={"h2d":costs.bytes_per_ns})
    sim.component("worker", _advance, initial=(_commands(row,costs),frozenset()), flows=("h2d",))
    sim.send(0, "worker", "begin")
    result = sim.run()
    queues, _ = result.states["worker"]
    if result.reason != "Completed" or not all(q.idle for q in queues.values()):
        raise RuntimeError(f"stalled streams at position {row['position']}")
    return result


def _predict(config, fit, remove_wait, scheduler):
    costs = _fit(config,fit,remove_wait)
    durations, overlap = [], []
    for row in fit["tokens"]:
        result = simulate_token(row,costs,scheduler)
        durations.append(result.now)
        overlap.append(summarize(result.spans)["overlap_ns"])
    return {"modeled_ns":mean(durations), "overlap_ns":mean(overlap)}


def study(evidence, *, scheduler=HeapScheduler):
    """Predict a forward delta and separately check transfer/compute overlap.

    Removing all fault-associated off-CPU time is an explicit counterfactual,
    not a diagnosis or a fit to the second run's hard-fault count.
    """
    runs = evidence["runs"]
    fit = runs["v1"]
    models = {
        name:_predict(evidence["config"], fit, remove, scheduler)
        for name,remove in (("unchanged",False),("no_fault_wait",True))
    }
    observed = _mean_ns(fit["tokens"],"forward_ns")
    residual = observed - models["unchanged"]["modeled_ns"]
    for prediction in models.values():
        prediction["forward_ns"] = prediction["modeled_ns"] + residual

    # No v2 fields, including layer counts or host timing, enter either simulator.
    holdout = runs["v2"]["tokens"]
    target = _mean_ns(holdout, "forward_ns")
    actual_overlap = _mean_ns(holdout, "overlap_ns")
    for prediction in models.values():
        prediction["error_ns"] = prediction["forward_ns"] - target
        prediction["relative_error"] = abs(prediction["error_ns"]) / target
        prediction["overlap_error_ns"] = prediction["overlap_ns"] - actual_overlap
    return {
        "calibration_forward_ns":observed,
        "calibration_overlap_ns":_mean_ns(fit["tokens"], "overlap_ns"),
        "residual_ns":residual,
        "observed_forward_ns":target,
        "observed_overlap_ns":actual_overlap,
        **models,
    }
