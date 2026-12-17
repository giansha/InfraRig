"""SGLang Qwen4 cold-prefill service curve and a versioned host-prefix diagnostic."""

from dataclasses import dataclass
from fractions import Fraction

from infrarig import (
    Acquire,
    Allocate,
    Await,
    Borrow,
    DataReady,
    Finished,
    Fixed,
    Granted,
    HeapScheduler,
    Message,
    Publish,
    Release,
    Simulation,
    Start,
)
from infrarig.components import SlotCache, StreamQueue


@dataclass(frozen=True)
class Curve:
    """Two-anchor piecewise-linear cumulative TTFT service curve for cold Qwen4 prefill runs.

    Mathematical Model:
        Given calibration pairs ``(short, short_ns)`` and ``(long, long_ns)`` with ``0 < short < long``:
        - For ``n <= short``: linear ray from origin ``T(n) = (short_ns / short) * n``.
        - For ``n > short``: affine slope between anchors
          ``T(n) = short_ns + ((n - short) / (long - short)) * (long_ns - short_ns)``.
        Incremental cost for chunk ``[total, total + n]`` equals ``T(total + n) - T(total)``.

    Reference(s):
        ``experiments/qwen/study.py`` & ``docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md`` Ref [23]
        (SGLang + Qwen4-35B-A3B 90K/216K/509K RTX 5090 D service observations).

    Applicability:
        Legacy offline experiment curve baseline for isolated cold chunked prefill; does not represent
        quadratic attention outside the ``[short, long]`` calibration span.

    Simplifications & Omissions:
        - End-to-end client-walltime service proxy (conflates ingress, kernel launches, and compute);
          cannot isolate operator bottlenecks or simulate dynamic concurrent batching without migrating
          to standard ``infrarig.library`` serving blocks.
    """

    short: int
    long: int
    short_ns: int
    long_ns: int

    def __post_init__(self):
        if not (0 < self.short < self.long and 0 < self.short_ns <= self.long_ns):
            raise ValueError("expected increasing calibration points")

    def single(self, n):
        return Fraction(self.short_ns * n, self.short)

    def cumulative(self, n):
        if n <= self.short:
            return self.single(n)
        return self.short_ns + Fraction(
            (n - self.short) * (self.long_ns - self.short_ns), self.long - self.short
        )


def _chunks(tokens, size):
    full, tail = divmod(tokens, size)
    return [size] * full + ([tail] if tail else [])


def _cold(steps, curve, scheduler):
    costs = []
    total = 0
    for index, n in enumerate(steps):
        cost = curve.cumulative(total + n) - curve.cumulative(total)
        costs.append(Start(f"client:request:compute:{index}", Fixed(cost)))
        total += n

    def react(queue, event, view):
        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            queue = queue.complete(event.activity_id)
        elif not isinstance(event, Message):
            raise RuntimeError(event)
        queue, command = queue.dispatch(frozenset())
        return queue, (command,) if command else ()

    sim = Simulation(scheduler=scheduler)
    sim.component("prefill", react, initial=StreamQueue(pending=tuple(costs)))
    sim.send(0, "prefill", "request")
    out = sim.run()
    if not out.states["prefill"].idle or len(out.spans) != len(steps):
        raise RuntimeError("incomplete cold request")
    return out.now


def _restore(pages, duration, scheduler):
    """Seed a resident prefix at t=0. Only the whole restored TTFT is observable."""

    def react(cache, event, view):
        if isinstance(event, Message):
            return cache, (Acquire(("seed", 0), (Allocate("pages", pages),)),)
        if isinstance(event, Granted) and event.attempt[0] == "seed":
            (ref,) = event.allocations
            return cache.install("prefix", ref, 1, pages), (
                Publish(ref, 1, ("request",)),
                Release(event.leases[0]),
                Await(ref, 1),
            )
        if isinstance(event, DataReady):
            hit = cache.lookup("prefix", view)
            if hit is None:
                raise RuntimeError("missing host prefix")
            return cache, (Acquire(("read", 0), (Borrow(hit.ref),)),)
        if isinstance(event, Granted):
            hit = cache.lookup("prefix", view)
            if hit is None:
                raise RuntimeError("prefix evicted before read")
            work = Start(
                "client:request:restored",
                Fixed(duration),
                event.leases,
                dependencies=((hit.ref, hit.version),),
            )
            return (hit.units, event.leases[0]), (work,)
        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            units, lease = cache
            return units, (Release(lease),)
        raise RuntimeError(event)

    sim = Simulation(pools={"pages": pages}, scheduler=scheduler)
    sim.component("request", react, initial=SlotCache(), pools=("pages",))
    sim.send(0, "request", "seed")
    out = sim.run()
    # The host prefix remains resident after releasing the transient read.
    if out.reason != "Completed" or len(out.spans) != 1 or out.capacity[2]:
        raise RuntimeError("incomplete prefix restore")
    return out.states["request"], out.now


def simulate(curve, prompt, chunk_size, page_size, *, restored_ns=None, scheduler=HeapScheduler):
    """Replay isolated cold chunked-prefill ``Curve`` or pre-seeded host-prefix ``_restore`` path.

    Mathematical Model:
        - Cold path (``restored_ns is None``): partitions ``prompt`` into chunks of at most
          ``chunk_size`` tokens and executes serial ``Fixed(curve.cumulative(t+c) - curve.cumulative(t))``
          spans on one ``StreamQueue``.
        - Restored path (``restored_ns is not None``): requires ``prompt = pages * page_size + tail``
          (``pages >= 1``, ``tail >= 1``), reserves ``pages`` from kernel ``Capacity`` via ``SlotCache``
          publish/await/borrow leases, and charges opaque ``Fixed(restored_ns)`` (cannot decouple host
          read bandwidth from residual tail compute without external profiling).

    Reference(s):
        ``experiments/qwen/study.py``; ``docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md`` Ref [23].

    Applicability:
        Single-request historical study prototype kept separate from ``infrarig/``.

    Simplifications & Omissions:
        Omits concurrent requests, LRU eviction interference, and white-box H2D/compute decomposition
        (pending M3.2 workspace reconnection onto ``cached_serving_batcher@1`` + ``tiered_cache@1``).
    """
    if any(type(n) is not int or n < 1 for n in (prompt, chunk_size, page_size)):
        raise ValueError("positive prompt, chunk and page sizes required")
    pages = 0
    if restored_ns is None:
        steps = _chunks(prompt, chunk_size)
        elapsed = _cold(steps, curve, scheduler)
    else:
        # Only the observed full-prefix, partial-last-page regime is supported.
        pages, tail = divmod(prompt, page_size)
        if pages == 0 or not tail:
            raise ValueError("restore requires full pages followed by a nonempty tail")
        pages, elapsed = _restore(pages, restored_ns, scheduler)
        steps = _chunks(prompt - pages * page_size, chunk_size)
    return {
        "ttft_ns": elapsed,
        "pages": pages,
        "host_tokens": pages * page_size,
        "chunks": steps,
        "host_read_ns": None,
        "single_slope_ns": curve.single(prompt) if restored_ns is None else None,
    }
