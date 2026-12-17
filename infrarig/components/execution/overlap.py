"""One serialized window with a shared transfer link and a private compute stream."""

from fractions import Fraction

from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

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
    """Three-stream causal execution window coupling host preparation, DMA transfer, and GPU compute.

    Mathematical Model:
        For job ``(name, prepare_ns, bytes, compute_ns)`` (one outstanding job per actor):
        - When ``bytes == 0``: runs ``Fixed(prepare_ns)`` on host stream and ``Fixed(compute_ns)`` on
          compute stream in parallel (no transfer, no post-submit tail).
        - When ``bytes > 0``: splits GPU compute into an early prefix ``before = compute_ns - tail``
          (where ``tail = sum(active for _, active in segments) >= 0``) eligible at entry, followed
          by serial ``(gap_i, active_i)`` segments whose head depends on ``prepare`` completion;
          meanwhile ``transfer = Flow(bytes, ((link, 1),))`` starts sequentially after ``prepare``
          and contends with other actors bound to ``link``. Emits ``credit`` once all 3 streams idle.

    Reference(s):
        - Empirical causality derived from Strata + Nemotron Nsight CUPTI traces
          (``M3_STRATA_OVERLAP``, ``review/trace_probe.py``, ``ARCHITECTURE_V01.md`` §6 C8), showing
          compute kernels launched *after* host copy submission supply primary H2D/compute overlap.
        - Multi-granularity ``refine()`` progression (``fork_join@1 -> submit_tail@1 -> submit_burst@1``).

    Applicability:
        Prefetch/staging overlap diagnostics where total duration shifts from coarse fork-join to
        post-submit kernel bursts and inter-kernel launch gaps without double-counting compute work.

    Simplifications & Omissions:
        - Enforces a single in-flight window credit per actor (overlapping successive jobs across layers
          requires wiring distinct per-worker or pipelined actors).
        - Ignores intra-kernel resource contention between H2D DMA engines and GPU SM execution
          beyond shared ``link`` bandwidth sharing.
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
