"""SGLang Qwen4 cold-prefill service curve and a versioned host-prefix diagnostic."""

from dataclasses import dataclass
from fractions import Fraction

from infragym import (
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
from infragym.components import SlotCache, StreamQueue


@dataclass(frozen=True)
class Curve:
    """Cumulative client time. Marginal costs are not per-kernel measurements."""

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
