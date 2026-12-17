"""Host submission threads and external operator workload sources."""

from __future__ import annotations

from infrarig.core.events import Emit
from infrarig.core.rates import Flow

from .stream import streams


def source(ctx):
    """Zero-time external ``operator_work@1`` workload driver and completion time recorder.

    Mathematical Model:
        Tracks open job IDs across ``arrive -> send`` and ``result -> recorded_ns`` at ``view.now``,
        requiring strict 1-to-1 payload conservation and completion of all injected work before exit.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` workload harness contract.

    Applicability:
        Driving micro-operator DAGs (e.g., ``host_thread@1 -> roofline_op@1`` in ``operator_stream.py``).

    Simplifications & Omissions:
        Zero client-side queueing, transport latency, or backpressure rejection.
    """
    if ctx.params:
        raise ValueError("operator source has no parameters")

    def react(state, event, view):
        pending, done = state or ({}, {})
        job = event.payload
        name = job[0]
        if event.port == "arrive":
            if name in pending or name in done:
                raise ValueError("duplicate operator id")
            return ({**pending, name: job}, done), (Emit("send", job),)
        if pending.get(name) != job:
            raise ValueError("unmatched operator result")
        pending = pending.copy()
        del pending[name]
        return (pending, {**done, name: view.now}), ()

    return react


def source_report(state, params):
    pending, done = state or ({}, {})
    if pending:
        raise RuntimeError("missing operator results")
    return {"completed_ns": done}


def thread(ctx):
    """Single-lane FIFO host submission thread consuming fixed cycles per operator job.

    Mathematical Model:
        Serializes incoming ``operator_work@1`` payloads on 1 FIFO ``StreamQueue`` lane, submitting
        ``Flow(cycles, ((host, 1),))`` on shared host resource ``host`` (cycle/ns). Under isolated
        host capacity ``C_host``, each submission advances after ``cycles / C_host`` ns.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` execution layer; ``examples/operator_stream.py`` and
        expanded ``expert_stage@1``.

    Applicability:
        Modeling CPU launch serialization and multi-actor host contention when operators must pass
        through an explicit host thread.

    Simplifications & Omissions:
        Assumes uniform cycle cost independent of batch tensor count or runtime cache locality,
        with no thread context-switch preemption penalty.
    """
    p = ctx.params
    if p.keys() != {"cycles"} or type(p["cycles"]) is not int or p["cycles"] < 0:
        raise ValueError("expected a nonnegative host cycle count")

    def work(job):
        return Flow(p["cycles"], ((ctx.resources["host"], 1),))

    return streams(1, "submit", work, lambda job: Emit("submitted", job))
