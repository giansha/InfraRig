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
    """Build a canonical uncalibrated Roofline ``Flow`` from raw FLOP and byte counts.

    Mathematical Model:
        For workload ``F = flops > 0`` FLOP and ``B = traffic >= 0`` B on resources with peak
        rates ``P_c`` (FLOP/ns) and ``P_m`` (B/ns), constructs
        ``Flow(F, ((compute, 1), (memory, B / F)))`` whose isolated duration is:

            T_min = max(F / P_c, B / P_m)   [ns]

        under the convention that ``Flow`` omits zero-demand edges when ``B == 0``.

    Reference(s):
        Williams, Waterman, & Patterson, "Roofline: An Insightful Visual Performance Model for
        Multicore Architectures" (UCB/EECS-2008-134 / CACM 2009).

    Applicability:
        Kernel-level or synthetic ``(id, FLOP, B)`` stages sharing ``compute`` and ``memory``.

    Simplifications & Omissions:
        Assumes 100% achievable peak hardware efficiency and complete compute-memory overlap
        unless pre-scaled into effective ``flops`` / ``traffic``.
    """
    if type(flops) is not int or flops <= 0 or type(traffic) is not int or traffic < 0:
        raise ValueError("expected positive FLOPs and nonnegative bytes")
    return Flow(flops, ((compute, 1), (memory, Fraction(traffic, flops))))


def roofline_op(ctx: Binding):
    """FIFO multi-stream operator executing ``operator_work@1 = (id, FLOP, B)`` via ``roofline()``.

    Mathematical Model:
        Assigns each arriving ``(job_id, F, B)`` job to the least-loaded of ``streams`` FIFO
        ``StreamQueue`` lanes and runs ``roofline(compute, memory, F, B)`` until completion.
        See ``roofline()`` for the isolated execution formula ``T_min = max(F / P_c, B / P_m)``.

    Reference(s):
        Williams et al., Roofline Model (2009); InfraRig ``MODEL_LIBRARY.md``.

    Applicability:
        Generic compute+memory stages decoupled from specific Transformer layer geometry (e.g.,
        ``examples/operator_stream.py`` and expanded ``expert_stage@1`` children).

    Simplifications & Omissions:
        Inherits FIFO non-preemptive intra-stream queueing and ideal Roofline overlap from ``roofline()``,
        with zero launch latency unless paired with ``host_thread@1`` or ``launch_overhead_op@1``.
    """
    p = ctx.params
    if p.keys() != {"streams", "stage"} or not pos_int(p["streams"]) or not valid_stage(p["stage"]):
        raise ValueError("expected a positive stream count and a stage name")

    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def work(job):
        return roofline(compute, memory, job[1], job[2])

    return streams(p["streams"], p["stage"], work, lambda job: Emit("done", job))
