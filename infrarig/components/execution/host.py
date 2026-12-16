"""Host submission threads and external operator workload sources."""

from __future__ import annotations

from infrarig.core.events import Emit
from infrarig.core.rates import Flow

from .stream import streams


def source(ctx):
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
    p = ctx.params
    if p.keys() != {"cycles"} or type(p["cycles"]) is not int or p["cycles"] < 0:
        raise ValueError("expected a nonnegative host cycle count")

    def work(job):
        return Flow(p["cycles"], ((ctx.resources["host"], 1),))

    return streams(1, "submit", work, lambda job: Emit("submitted", job))
