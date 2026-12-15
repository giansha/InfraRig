"""Serial host submission and FIFO streams for operator workloads."""

from infragym.core.events import Emit
from infragym.core.rates import Flow

from .operators import roofline
from .stream import streams


def validate_work(job):
    if (
        not isinstance(job, tuple)
        or len(job) != 3
        or not isinstance(job[0], str)
        or not job[0]
        or ":" in job[0]
        or any(type(n) is not int or n < 0 for n in job[1:])
        or not job[1]
    ):
        raise ValueError("expected (id, positive FLOPs, nonnegative bytes)")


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


def device(ctx):
    p = ctx.params
    if (
        p.keys() != {"streams", "stage"}
        or type(p["streams"]) is not int
        or p["streams"] < 1
        or not isinstance(p["stage"], str)
        or not p["stage"].strip()
        or ":" in p["stage"]
    ):
        raise ValueError("expected a positive stream count and a stage name")

    def work(job):
        return roofline(ctx.resources["sm"], ctx.resources["hbm"], job[1], job[2])

    return streams(p["streams"], p["stage"], work, lambda job: Emit("done", job))


def thread(ctx):
    p = ctx.params
    if p.keys() != {"cycles"} or type(p["cycles"]) is not int or p["cycles"] < 0:
        raise ValueError("expected a nonnegative host cycle count")

    def work(job):
        return Flow(p["cycles"], ((ctx.resources["host"], 1),))

    return streams(1, "submit", work, lambda job: Emit("submitted", job))
