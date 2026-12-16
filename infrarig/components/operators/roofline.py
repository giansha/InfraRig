"""Generic coupled compute/memory roofline operator."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit
from infrarig.core.rates import Flow

from ._common import pos_int, valid_stage


def validate_work(job) -> None:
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


def roofline(compute: str, memory: str, flops: int, traffic: int) -> Flow:
    """Shared-resource flow in FLOPs. An isolated job takes max(F/P, B/BW)."""
    if type(flops) is not int or flops <= 0 or type(traffic) is not int or traffic < 0:
        raise ValueError("expected positive FLOPs and nonnegative bytes")
    return Flow(flops, ((compute, 1), (memory, Fraction(traffic, flops))))


def roofline_op(ctx: Binding):
    """FIFO stream operator executing (id, FLOP, bytes) jobs on shared compute/memory."""
    p = ctx.params
    if p.keys() != {"streams", "stage"} or not pos_int(p["streams"]) or not valid_stage(p["stage"]):
        raise ValueError("expected a positive stream count and a stage name")

    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def work(job):
        return roofline(compute, memory, job[1], job[2])

    return streams(p["streams"], p["stage"], work, lambda job: Emit("done", job))
