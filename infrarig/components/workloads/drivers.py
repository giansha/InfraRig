"""External workload drivers for live KV migration benchmarks."""

from __future__ import annotations

from infrarig.assembly import Binding
from infrarig.core.events import Emit, Message


def migration_driver(ctx: Binding):
    """External driver and outcome collector for ``live_kv_migrator@1``.

    Mathematical Model:
        Forwards externally injected ``migration_req@1`` payloads on ``send`` at ``view.now`` and
        tracks each active ``mig_id`` until it returns on either ``handoff`` (successful live
        migration) or ``fallback`` (busy/outage/timeout rollback), recording exact completion
        timestamps and preserved ``request@1`` payloads.

    Reference(s):
        InfraRig ``ARCHITECTURE_V05B.md`` §3.2.3.

    Applicability:
        Standalone live-migration benchmarks and regression harnesses verifying byte conservation,
        weighted flow sharing, and zero-leak rollback without instantiating full serving stacks.

    Simplifications & Omissions:
        - Zero driver submission or receipt latency.
        - Rejects duplicate ``mig_id`` values and unmatched ``handoff`` / ``fallback`` receipts.
    """
    if ctx.params:
        raise ValueError("migration_driver has no parameters")

    def react(state, event, view):
        pending, handoffs, fallbacks = state or ({}, {}, {})
        if isinstance(event, Message) and event.port == "arrive":
            mig_id = event.payload[0]
            if mig_id in pending or mig_id in handoffs or mig_id in fallbacks:
                raise ValueError(f"duplicate migration id {mig_id!r}")
            return ({**pending, mig_id: (view.now, event.payload)}, handoffs, fallbacks), (
                Emit("send", event.payload),
            )
        if isinstance(event, Message) and event.port in ("handoff", "fallback"):
            req_id = event.payload[0]
            if req_id not in pending:
                raise ValueError(f"unmatched migration {event.port} for {req_id!r}")
            nxt = dict(pending)
            t_arr, _ = nxt.pop(req_id)
            rec = {"arrival_ns": t_arr, "completed_ns": view.now, "req": event.payload}
            if event.port == "handoff":
                return (nxt, {**handoffs, req_id: rec}, fallbacks), ()
            return (nxt, handoffs, {**fallbacks, req_id: rec}), ()
        raise RuntimeError(f"unexpected migration_driver event {event!r}")

    return react


def migration_driver_report(state, params: dict) -> dict:
    """Verify all submitted migrations resolved and summarize handoffs and fallbacks."""
    pending, handoffs, fallbacks = state or ({}, {}, {})
    if pending:
        raise RuntimeError(f"unfinished migrations: {sorted(pending)}")
    completed_ns = {
        k: v["completed_ns"] for k, v in {**handoffs, **fallbacks}.items()
    }
    return {
        "handoffs": dict(sorted(handoffs.items())),
        "fallbacks": dict(sorted(fallbacks.items())),
        "completed_ns": dict(sorted(completed_ns.items())),
    }
