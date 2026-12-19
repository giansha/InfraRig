"""Bind finite rank-local device launches to routed assignments.

Mathematical Model:
    For rank r, require exact equality of (expert, M_e) for positive loads
    owned by r. Submit once after dispatch and acknowledge after max(group
    finish), immediately for empty ranks. The device scheduler owns all costs.
Reference(s):
    ARCHITECTURE_V02A.md T4B; comm.routing.Plan and device.residency.
Applicability:
    A single materialized projection per nonempty batch per rank. Unknown
    shapes interrupt replay before charging the uncovered projection.
Simplifications & Omissions:
    No extra host submission, automatic padding, kernel selection or retry
    inside virtual time. Resolving uncovered shapes requires a trusted caller.
"""

from dataclasses import dataclass, field
from infrarig.core.events import Emit, Message
from . import residency


PARAMS = residency.PARAMS | {
    "rank": "Nonnegative expert-parallel destination rank.",
    "coverage": "Array of [batch id, plan key, hidden bytes, ordered [expert, rows] pairs].",
}


class Unpriced(ValueError):
    """A trusted workspace may materialize the missing shape and restart from its inputs."""

    def __init__(self, rank, batch, width, loads):
        self.rank, self.batch, self.width, self.loads = rank, batch, width, loads
        super().__init__(f"unpriced rank {rank} batch {batch}: {width} B, {loads}")


def layout(params):
    if params.keys() != PARAMS.keys():
        raise ValueError("invalid routed parameters")
    return residency.resource_layout({k: params[k] for k in residency.PARAMS})


@dataclass
class State:
    device: object = None
    pending: dict = field(default_factory=dict)


def factory(ctx):
    rank = ctx.params["rank"]
    if type(rank) is not int or rank < 0:
        raise ValueError("invalid rank")
    plans = ctx.params["plans"]
    scheduler = residency.DeviceExecutionScheduler(ctx) if plans else None
    table = {}
    for batch, key, width, loads in ctx.params["coverage"]:
        if (
            not scheduler
            or key not in scheduler.plans
            or batch in table
            or not isinstance(batch, str)
            or not batch
            or type(width) is not int
            or width < 1
        ):
            raise ValueError("invalid projection coverage")
        plan = scheduler.plans[key]
        products = plan.details.get("products")
        if (
            plan.after
            or plan.dma
            or not products
            or any(
                not isinstance(p, dict)
                or type(p.get("expert")) is not int
                or type(p.get("m")) is not int
                or p["m"] < 1
                for p in products
            )
            or loads != [[p["expert"], p["m"]] for p in products]
        ):
            raise ValueError("incompatible routed projection")
        table[batch] = (key, width, tuple(map(tuple, loads)))
    if len(table) != len(plans) or len({v[0] for v in table.values()}) != len(table):
        raise ValueError("coverage must bind each plan exactly once")

    def ack(plan):
        return Emit("done", (plan, "expert_gemm", rank, rank))

    def react(state, event, view):
        state = state or State()
        if isinstance(event, Message):
            plan = event.payload
            if plan.phase != "dispatch" or rank >= len(plan.traffic):
                raise ValueError("expected dispatch to a known rank")
            loads = tuple(
                (i, m) for i, m in enumerate(plan.expert_load) if m and plan.placement[i] == rank
            )
            if not loads:
                return state, (ack(plan),)
            if plan.batch_id not in table:
                raise Unpriced(rank, plan.batch_id, plan.width, loads)
            key, width, expected = table[plan.batch_id]
            if (width, expected) != (plan.width, loads):
                raise ValueError("routed shape differs from materialized coverage")
            state.pending[key] = plan
            event = Message("submit", key)
        state.device, effects = scheduler(state.device, event, view)
        for key in tuple(state.pending):
            if key in state.device.completed:
                effects += (ack(state.pending.pop(key)),)
        return state, effects

    return react


def report(state, params):
    if state and state.pending:
        raise RuntimeError("routed projections did not drain")
    return residency.report(state.device if state else None, params)
