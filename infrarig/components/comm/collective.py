"""Pairwise transport, rank barriers and link controls for collective phases."""

from infrarig.assembly import Binding
from infrarig.core.events import Emit, Finished, Message, SetCapacity, Start
from infrarig.core.rates import Flow


def path(ctx: Binding):
    """A directed transfer path. Both phases index the forward traffic matrix.

    Combine binds the return resources at assembly. All hops account for
    the same bytes concurrently and an empty or local exchange still acks.
    """
    if ctx.params.keys() != {"src", "dst", "phase"}:
        raise ValueError("expected src, dst and phase")
    src, dst, phase = (ctx.params[k] for k in ("src", "dst", "phase"))
    if phase not in ("dispatch", "combine") or any(type(i) is not int or i < 0 for i in (src, dst)):
        raise ValueError("invalid path rank or phase")
    links = tuple(ctx.resources.values())
    if bool(links) != (src != dst) or len(set(links)) != len(links):
        raise ValueError("remote paths need distinct links and local paths must have none")
    demands = tuple((link, 1) for link in links)

    def react(state, event, view):
        pending = dict(state or ())
        if isinstance(event, Message) and event.port == "work":
            plan = event.payload
            if plan.phase != ("routed" if phase == "dispatch" else "expert_gemm"):
                raise ValueError(f"unexpected previous phase for {phase}")
            ranks = len(plan.traffic)
            if max(src, dst) >= ranks or len(plan.traffic[src]) != ranks:
                raise ValueError("path outside traffic matrix")
            count = plan.traffic[src][dst]
            if type(count) is not int or count < 0 or type(plan.width) is not int or plan.width < 1:
                raise ValueError("invalid traffic count or byte width")
            if count and links:
                name = f"{ctx.actor}:{plan.batch_id}:{phase}"
                if name in pending:
                    raise ValueError("duplicate transfer for batch")
                pending[name] = plan
                work = Flow(count * plan.width, demands)
                return pending, (Start(name, work, correlation_ids=(plan.batch_id,)),)
        elif (
            isinstance(event, Finished)
            and event.outcome == "COMPLETED"
            and event.activity_id in pending
        ):
            plan = pending.pop(event.activity_id)
        else:
            raise RuntimeError(f"unexpected transfer event for {ctx.actor}: {event!r}")
        return pending, (Emit("done", (plan, phase, src, dst)),)

    return react


def barrier(ctx: Binding):
    """Join one completion per coordinate and producer, independently per batch."""
    if ctx.params.keys() != {"phase", "ranks"}:
        raise ValueError("expected phase and ranks")
    phase, ranks = ctx.params["phase"], ctx.params["ranks"]
    if phase not in ("dispatch", "combine", "expert_gemm") or type(ranks) is not int or ranks < 1:
        raise ValueError("invalid barrier phase or ranks")
    diagonal = phase == "expert_gemm"
    expected = ranks if diagonal else ranks * ranks
    sources = frozenset(ctx.sources["ack"])
    if len(sources) != expected:
        raise ValueError(f"{phase} barrier needs {expected} distinct sources")

    def react(state, event, view):
        if not isinstance(event, Message) or event.port != "ack" or event.source not in sources:
            raise ValueError("unexpected barrier source")
        plan, received, src, dst = event.payload
        if (
            received != phase
            or len(plan.traffic) != ranks
            or any(type(i) is not int or not 0 <= i < ranks for i in (src, dst))
            or (diagonal and src != dst)
        ):
            raise ValueError("barrier phase or rank mismatch")
        pending, completed = ({}, frozenset()) if state is None else state
        batch = plan.batch_id
        if batch in completed:
            raise ValueError("acknowledgement for completed batch")
        reference, senders, cells = pending.get(batch, (plan, frozenset(), frozenset()))
        if plan != reference or event.source in senders or (src, dst) in cells:
            raise ValueError("conflicting plan or duplicate acknowledgement")
        if len(cells) + 1 == expected:
            pending = pending.copy()
            pending.pop(batch, None)
            return (pending, completed | {batch}), (Emit("ready", plan._replace(phase=phase)),)
        entry = (plan, senders | {event.source}, cells | {(src, dst)})
        return ({**pending, batch: entry}, completed), ()

    return react


def barrier_report(state, params):
    """Detect missing replies even after the global simulation queue drains."""
    pending, completed = ({}, frozenset()) if state is None else state
    if pending:
        raise RuntimeError(f"incomplete {params['phase']} batches: {sorted(pending)}")
    return {"completed_batches": len(completed)}


def control(ctx: Binding):
    """Apply an integer B/ns update at the next control phase, including zero."""
    if ctx.params or ctx.resources.keys() != {"link"}:
        raise ValueError("capacity control expects only one bound link")

    def react(state, event, view):
        if not isinstance(event, Message) or event.port != "capacity":
            raise ValueError("expected capacity message")
        if type(event.payload) is not int or event.payload < 0:
            raise ValueError("capacity must be a nonnegative integer")
        return None, (SetCapacity(ctx.resources["link"], event.payload),)

    return react
