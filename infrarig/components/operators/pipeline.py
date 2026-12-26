"""Batch pipeline combinators for joining parallel operator branches and finishing steps."""

from __future__ import annotations

from infrarig.assembly import Binding
from infrarig.core.events import Emit, Message

from ._common import pos_int


def _make_batch_barrier(ctx: Binding, *, emit_port: str, done_receipt: bool):
    p = ctx.params
    if p.keys() != {"branches"} or not pos_int(p["branches"]):
        raise ValueError("expected positive integer 'branches'")
    branches = p["branches"]

    def react(state, event, view):
        if not isinstance(event, Message) or event.port != "work":
            raise RuntimeError(f"unexpected batch barrier event {event!r}")
        batch = event.payload
        batch_id = batch[0]
        if branches == 1:
            out = (batch_id, "ok") if done_receipt else batch
            return state, (Emit(emit_port, out),)
        pending = dict(state or {})
        entry = pending.get(batch_id)
        if entry is None:
            pending[batch_id] = (1, batch)
            return pending, ()
        count, expected_batch = entry
        if batch != expected_batch:
            raise ValueError(f"mismatched batch payload at barrier for {batch_id!r}")
        count += 1
        if count < branches:
            pending[batch_id] = (count, expected_batch)
            return pending, ()
        del pending[batch_id]
        out = (batch_id, "ok") if done_receipt else batch
        return (pending or None), (Emit(emit_port, out),)

    return react


def batch_fork(ctx: Binding):
    """Deterministic zero-time fan-out splitter duplicating one ``batch@1`` to parallel branches.

    Mathematical Model:
        Forwards every incoming ``batch@1`` message on port ``work`` to all connected downstream
        peers on fan-out port ``next`` in ``0 ns`` simulated time without mutating payload fields.
        Pairs cleanly with ``batch_join@1(branches=B)`` to express intra-step parallel overlap
        (e.g., overlapping H2D expert weight transfers with device compute streams).

    Reference(s):
        Fork-Join DAG combinator pattern in discrete-event dataflow simulation (DEVS / InfraRig).

    Applicability:
        Splitting a ``batch@1`` pipeline into parallel operator or transfer legs before joining
        via ``batch_join@1`` or ``step_finish@1``.

    Simplifications & Omissions:
        Zero event-record or multi-stream fork latency (add explicit host/stream sync delays
        downstream if launch skew is material).
    """
    if ctx.params:
        raise ValueError("batch_fork@1 takes no parameters")

    def react(state, event, view):
        if not isinstance(event, Message) or event.port != "work":
            raise RuntimeError(f"unexpected batch_fork event {event!r}")
        return state, (Emit("next", event.payload),)

    return react


def batch_join(ctx: Binding):
    """Deterministic zero-time synchronization barrier across parallel ``batch@1`` branches.

    Mathematical Model:
        Collects one completion arrival per incoming branch for each ``batch_id`` and emits a
        single downstream ``batch@1`` token at arrival order step ``branches`` (requires identical
        batch payloads across all branches, enforcing Fork-Join conservation). Total latency
        equals ``max_b latency(branch_b)``.

    Reference(s):
        Fork-Join DAG barrier pattern in discrete-event dataflow simulation (DEVS / InfraRig).

    Applicability:
        Rejoining split intra-step operator branches (e.g., parallel Attention + Residual/Norm or
        split shared/routed FFN legs) before proceeding down a batch pipeline.

    Simplifications & Omissions:
        Zero barrier synchronization latency and zero hardware event-record overhead (use
        ``StreamQueue`` dependencies or explicit fixed event delays if stream-sync overhead matters).
    """
    return _make_batch_barrier(ctx, emit_port="next", done_receipt=False)


def step_finish(ctx: Binding):
    """Convert ``branches`` completed ``batch@1`` flows into one ``step_done@1`` receipt.

    Mathematical Model:
        Acts as a counting barrier over ``branches`` upstream DAG leaves per ``batch_id`` and
        emits ``(batch_id, 'ok')`` back to the serving batcher in zero simulated time once the
        last parallel branch finishes.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` & ``MODEL_LIBRARY.md`` batch pipeline termination contract.

    Applicability:
        Terminal adapter closing one forward step in composed ``serving_batcher@1`` /
        ``cached_serving_batcher@1`` / ``spec_serving_batcher@1`` pipelines.

    Simplifications & Omissions:
        Models deterministic lossless completion (always emits ``'ok'``; preemptions/failures from
        host timeouts or OOM mid-step are decided before dispatch or via custom fault wrappers).
    """
    return _make_batch_barrier(ctx, emit_port="done", done_receipt=True)
