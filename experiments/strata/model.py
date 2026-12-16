"""Strata host-staging experiment. Only v1 is ever used to construct work."""

from dataclasses import dataclass
from fractions import Fraction

from infrarig import Finished, Fixed, Flow, HeapScheduler, Message, Simulation, Start
from infrarig.components import StreamQueue


@dataclass(frozen=True)
class Costs:
    host_per_copy: dict[str, Fraction]
    bytes_per_ns: Fraction
    copy_bytes: int
    compute_per_layer: Fraction


def _commands(row, costs):
    queues = {key: StreamQueue() for key in ("host", "copy", "gpu")}
    job = row["position"]

    def submit(stream, stage, tag, work, deps):
        key = f"{stream}:{job}:{stage}:{tag}"
        queues[stream] = queues[stream].submit(
            Start(key, work, dependencies=deps, correlation_ids=(str(job),))
        )
        return key

    # One logical step per MoE layer. Serialize demand before compute,
    # let predicted next-layer copies overlap the current layer's compute.
    before = ()
    for layer, pair in enumerate(row["layers"]):

        def load(phase, n, deps):
            tag = f"{phase}-{layer}"
            host = submit("host", "prepare", tag, Fixed(costs.host_per_copy[phase] * n), deps)
            work = Flow(costs.copy_bytes * n, (("h2d", 1),))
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
        stream = event.activity_id.split(":", 1)[0]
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


def simulate(row, costs, scheduler=HeapScheduler):
    sim = Simulation(scheduler=scheduler, flows={"h2d": costs.bytes_per_ns})
    sim.component("worker", _advance, initial=(_commands(row, costs), frozenset()), flows=("h2d",))
    sim.send(0, "worker", "begin")
    result = sim.run()
    queues, _ = result.states["worker"]
    if result.reason != "Completed" or not all(q.idle for q in queues.values()):
        raise RuntimeError(f"stalled streams at position {row['position']}")
    return result
