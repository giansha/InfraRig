"""Composable recurrent/hybrid state-pool admission gate (e.g. Mamba / GDN slot pools)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.core.capacity import Acquire, Allocate, Denied, Granted, ObjectRef, Release, Retire
from infrarig.core.events import Emit, Message


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


@dataclass(frozen=True, slots=True)
class _GateState:
    waiting: tuple[tuple[Fraction, tuple], ...] = ()
    pending: tuple[tuple[str, int], Fraction, tuple] | None = None
    active: dict[str, tuple[ObjectRef, int]] = field(default_factory=dict)
    attempts: int = 0
    admitted_requests: int = 0
    peak_active_reqs: int = 0
    peak_slots_used: int = 0
    max_queue_depth: int = 0
    total_wait_ns: Fraction = Fraction(0)


def state_pool_gate(ctx: Binding):
    """Fixed-slot recurrent/hybrid state-pool FIFO admission gate backed by kernel leases.

    Mathematical Model:
        Models per-request fixed capacity reservation for O(1) recurrent states (e.g., Gated
        DeltaNet / Mamba slots):
        - Enforces ``|active_reqs| * slots_per_req <= capacity(state_pool)`` via strictly FIFO
          head-of-line blocking ``Acquire(Allocate(state_pool, slots_per_req), on_busy='WAIT')``.
        - Holds lease from admission until downstream ``request_done@1`` arrives on ``release``.
        - When ``allow_prefix_cache == False``, zeroes out ``prefix_key`` (``''``) before forwarding
          ``admitted`` to disable KV prefix reuse when recurrent state checkpoints are disabled.

    Reference(s):
        Hybrid recurrent/attention state memory limits (e.g. SGLang ``--max-mamba-cache-size``,
        Qwen3.5/Qwen4 GDN state-slot budgets).

    Applicability:
        Hybrid LLM serving with strict per-request recurrent state capacity and optional
        prefix-caching inhibition.

    Simplifications & Omissions:
        - Assumes rigid FIFO head-of-line admission (does not skip head request if different
          ``slots_per_req`` or preempt active requests when KV/state pools pressure each other).
        - Treats recurrent prefix reuse as binary (all or nothing via ``allow_prefix_cache``)
          rather than modeling intermediate state checkpoints along long prefixes.
    """
    expected = {"slots_per_req", "allow_prefix_cache"}
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["slots_per_req"])
        or type(p["allow_prefix_cache"]) is not bool
    ):
        raise ValueError("invalid state_pool_gate parameters")

    pool = ctx.resources["state_pool"]
    slots_per_req = p["slots_per_req"]
    allow_prefix = p["allow_prefix_cache"]

    def _try_next(state: _GateState) -> tuple[_GateState, tuple]:
        if state.pending is not None or not state.waiting:
            return state, ()
        arrival_ns, req = state.waiting[0]
        attempt_num = state.attempts + 1
        attempt = (f"{ctx.actor}:state", attempt_num)
        nxt = replace(
            state,
            waiting=state.waiting[1:],
            pending=(attempt, arrival_ns, req),
            attempts=attempt_num,
        )
        return nxt, (
            Acquire(attempt, (Allocate(pool, slots_per_req),), mode="ATOMIC", on_busy="WAIT"),
        )

    def react(state: _GateState | None, event, view):
        cur = state or _GateState()

        if isinstance(event, Message) and event.port == "arrive":
            req = event.payload
            req_id = req[0]
            if req_id in cur.active or (cur.pending is not None and cur.pending[2][0] == req_id):
                raise ValueError(f"duplicate request id {req_id!r} in {ctx.actor}")
            if any(r[0] == req_id for _, r in cur.waiting):
                raise ValueError(f"duplicate queued request id {req_id!r} in {ctx.actor}")
            waiting = (*cur.waiting, (view.now, req))
            q_depth = len(waiting) + (1 if cur.pending is not None else 0)
            cur = replace(cur, waiting=waiting, max_queue_depth=max(cur.max_queue_depth, q_depth))
            return _try_next(cur)

        if isinstance(event, Granted):
            if cur.pending is None or event.attempt != cur.pending[0]:
                raise RuntimeError(f"unexpected Granted {event!r} for {ctx.actor}")
            _, arrival_ns, req = cur.pending
            ref, lease = event.allocations[0], event.leases[0]
            req_id = req[0]
            active = {**cur.active, req_id: (ref, lease)}
            peak_reqs = max(cur.peak_active_reqs, len(active))
            peak_slots = max(cur.peak_slots_used, len(active) * slots_per_req)
            out_req = req if allow_prefix else (req[0], req[1], req[2], "", req[4], req[5])
            cur = replace(
                cur,
                pending=None,
                active=active,
                admitted_requests=cur.admitted_requests + 1,
                peak_active_reqs=peak_reqs,
                peak_slots_used=peak_slots,
                total_wait_ns=cur.total_wait_ns + (view.now - arrival_ns),
            )
            cur, more = _try_next(cur)
            return cur, (Emit("admitted", out_req), *more)

        if isinstance(event, Denied):
            if cur.pending is None or event.attempt != cur.pending[0]:
                raise RuntimeError(f"unexpected Denied {event!r} for {ctx.actor}")
            raise RuntimeError(
                f"{ctx.actor}: state_pool capacity insufficient for slots_per_req={slots_per_req}"
            )

        if isinstance(event, Message) and event.port == "release":
            req_id = event.payload[0]
            if req_id not in cur.active:
                return cur, ()
            active = dict(cur.active)
            ref, lease = active.pop(req_id)
            cur = replace(cur, active=active)
            return cur, (Release(lease), Retire(ref))

        raise RuntimeError(f"unexpected event {event!r} for {ctx.actor}")

    return react


def state_pool_gate_report(state: _GateState | None, params: dict) -> dict:
    """Verify all state-pool leases drained and summarize slot utilization and wait time."""
    if state is None:
        return {
            "admitted_requests": 0,
            "peak_active_reqs": 0,
            "peak_slots_used": 0,
            "max_queue_depth": 0,
            "total_wait_ns": Fraction(0),
        }
    if state.waiting or state.pending is not None or state.active:
        raise RuntimeError("state_pool_gate did not drain")
    return {
        "admitted_requests": state.admitted_requests,
        "peak_active_reqs": state.peak_active_reqs,
        "peak_slots_used": state.peak_slots_used,
        "max_queue_depth": state.max_queue_depth,
        "total_wait_ns": state.total_wait_ns,
    }
