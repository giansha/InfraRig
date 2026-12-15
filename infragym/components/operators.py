"""Work and resource requirements, independent of device service rates."""

from fractions import Fraction

from infragym.core.events import Emit
from infragym.core.rates import Flow

from .stream import streams


def expert_work(plan, rank, *, flops_per_token, weight_bytes):
    """Grouped execution. Charge weights once per active expert in this batch."""
    loads = [n for r, n in zip(plan.placement, plan.expert_load) if rank == r and n]
    tokens = sum(loads)
    return tokens * flops_per_token, len(loads) * weight_bytes + 2 * tokens * plan.width


def roofline(sm, hbm, flops, traffic):
    """Shared-resource flow in FLOPs. An isolated job takes max(F/P,B/BW)."""
    if type(flops) is not int or flops <= 0 or type(traffic) is not int or traffic < 0:
        raise ValueError("expected positive FLOPs and nonnegative bytes")
    return Flow(flops, ((sm, 1), (hbm, Fraction(traffic, flops))))


def _projection(params):
    rank = params["rank"]

    def job(plan):
        if plan.phase != "dispatch":
            raise ValueError("expert work needs dispatch phase")
        if rank >= len(plan.traffic):
            raise ValueError("unknown compute rank")
        cost = expert_work(
            plan,
            rank,
            flops_per_token=params["flops_per_token"],
            weight_bytes=params["weight_bytes"],
        )
        return (plan.batch_id, *cost)

    def ack(plan):
        return Emit("done", (plan, "expert_gemm", rank, rank))

    return job, ack


def _validate(params, keys):
    if (
        params.keys() != keys
        or any(type(v) is not int or v < 0 for v in params.values())
        or not params["flops_per_token"]
        or not params.get("streams", 1)
    ):
        raise ValueError("invalid expert parameters")


def expert_stage(ctx):
    _validate(ctx.params, {"rank", "flops_per_token", "weight_bytes", "streams"})
    job, ack = _projection(ctx.params)

    def work(plan):
        _, flops, traffic = job(plan)
        if not flops:
            return None
        return roofline(ctx.resources["sm"], ctx.resources["hbm"], flops, traffic)

    return streams(ctx.params["streams"], "expert_gemm", work, ack)


def project(ctx):
    """Translate one rank of a plan to ordinary operator work, retaining the receipt."""
    _validate(ctx.params, {"rank", "flops_per_token", "weight_bytes"})
    job, ack = _projection(ctx.params)

    def react(state, event, view):
        pending = dict(state or {})
        if event.port == "work":
            plan = event.payload
            workload = job(plan)
            if not workload[1]:
                return pending, (ack(plan),)
            if plan.batch_id in pending:
                raise ValueError("duplicate expert batch")
            pending[plan.batch_id] = plan
            return pending, (Emit("launch", workload),)
        plan = pending.pop(event.payload[0], None)
        if plan is None or job(plan) != event.payload:
            raise ValueError("unmatched expert result")
        return pending, (ack(plan),)

    return react
