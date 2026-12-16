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


def batch_join(ctx: Binding):
    """Synchronize parallel batch@1 operator branches and forward one batch@1 token."""
    return _make_batch_barrier(ctx, emit_port="next", done_receipt=False)


def step_finish(ctx: Binding):
    """Convert one or more completed batch@1 branches into a step_done@1 receipt."""
    return _make_batch_barrier(ctx, emit_port="done", done_receipt=True)
