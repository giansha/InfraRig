"""One serialized window with a shared transfer link and a private compute stream."""

from fractions import Fraction

from infragym.core.events import Emit, Finished, Fixed, Message, Start
from infragym.core.rates import Flow

from .stream import StreamQueue


def validate_window(payload):
    """The same job wire format as admission, also accepting exact internal durations."""
    if not isinstance(payload, tuple) or len(payload) != 4:
        raise ValueError("expected (id, prepare_ns, bytes, compute_ns)")
    name, prepare, size, compute = payload
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("invalid window id")
    if type(size) is not int or size < 0:
        raise ValueError("expected nonnegative bytes")
    if any(type(n) not in (int, Fraction) or n < 0 for n in (prepare, compute)):
        raise ValueError("expected exact nonnegative durations")


def overlap_window(link, segments=()):
    """Each (gap, active) pair reassigns compute to after host submission.

    Only jobs with a transfer use the tail. The caller issues the next job
    after credit. One link can be bound to many independent window actors.
    """
    tail = sum(active for gap, active in segments)

    def react(state, event, view):
        if isinstance(event, Message):
            if state is not None:
                raise ValueError("window requires one outstanding job per actor")
            name, prepare, size, compute = event.payload
            prefix = f"{view.actor}:{name}:"
            work = segments if size else ()
            before = compute - tail if size else compute
            if before < 0:
                raise ValueError("post-submit work exceeds compute budget")

            def command(tag, cost, deps=()):
                return Start(prefix + tag, cost, dependencies=deps, correlation_ids=(name,))

            host = command("prepare", Fixed(prepare))
            copy = command("transfer", Flow(size, ((link, 1),)), (host.activity_id,))
            gpu = StreamQueue().submit(command("compute:early", Fixed(before)))
            for i, (gap, active) in enumerate(work):
                deps = (host.activity_id,) if i == 0 else ()
                if gap:
                    gpu = gpu.submit(command(f"gap:{i}", Fixed(gap), deps))
                    deps = ()
                gpu = gpu.submit(command(f"compute:tail-{i}", Fixed(active), deps))
            streams = (StreamQueue().submit(host), StreamQueue().submit(copy), gpu)
            ready = frozenset()
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            name, streams, ready = state
            streams = tuple(
                s.complete(event.activity_id) if s.active == event.activity_id else s
                for s in streams
            )
            ready = ready | {event.activity_id}
            if all(s.idle for s in streams):
                return None, (Emit("credit", name),)
        else:
            raise RuntimeError(f"unexpected window event {event}")
        queues, starts = zip(*(s.dispatch(ready) for s in streams))
        return (name, queues, ready), tuple(op for op in starts if op is not None)

    return react
