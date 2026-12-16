"""Small end-to-end decision workload. Run as python -m review.m1_sweep."""

import argparse
from importlib.util import find_spec
from statistics import median
from time import perf_counter

import infrarig as g

MS = MB = 1_000_000
WINDOWS = (1, 2, 4, 8)


def evaluate(window, *, jobs=48, scheduler=g.HeapScheduler):
    """Return mean request latency and makespan in ms for one admission limit."""

    def transfer(state, event, view):
        if isinstance(event, g.Message):
            return state, (g.Acquire((view.actor, 1), (g.Allocate("window"),)),)
        if isinstance(event, g.Granted):
            demands = (("shared", 1),)
            if int(view.actor) % 3 == 0:
                demands += (("slow_receiver", 1),)
            work = g.Flow(100 * MB, demands)
            return event, (g.Start(view.actor, work, event.leases),)
        if isinstance(event, g.Finished):
            elapsed = view.now / MS - 2 * int(view.actor)
            return elapsed, (g.Release(state.leases[0]), g.Retire(state.allocations[0]))
        raise RuntimeError(event)

    links = {"shared": 20, "slow_receiver": 4}
    model = g.Simulation(pools={"window": window}, flows=links, scheduler=scheduler)
    for i in range(jobs):
        name = f"{i:04d}"
        model.component(name, transfer, pools=("window",), flows=links)
        model.send(2 * i * MS, name, "arrive")
    result = model.run()
    if result.reason != "Completed" or len(result.spans) != jobs:
        raise RuntimeError(result.waiting)
    return sum(result.states.values()) / jobs, result.now / MS


def rank(scheduler):
    return sorted((evaluate(w, scheduler=scheduler), w) for w in WINDOWS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    backends = [g.HeapScheduler]
    if find_spec("simpy"):
        backends.append(g.SimPyScheduler)
    expected = rank(g.HeapScheduler)
    for (mean_ms, finish_ms), window in expected:
        print(f"window={window} mean_ms={float(mean_ms):.3f} finish_ms={float(finish_ms):.3f}")
    samples = {}
    for backend in backends:
        if rank(backend) != expected:
            raise RuntimeError(f"warm-up results diverged for {backend}")
        samples[backend] = []
    for i in range(args.rounds):
        for backend in backends if i % 2 == 0 else reversed(backends):
            start = perf_counter()
            observed = rank(backend)
            samples[backend].append((perf_counter() - start) * 1000)
            if observed != expected:
                raise RuntimeError(f"decision diverged for {backend}")
    for backend, values in samples.items():
        print(
            f"{backend.__name__} wall_ms={median(values):.2f} "
            f"range={min(values):.2f}..{max(values):.2f} rounds={len(values)}"
        )


if __name__ == "__main__":
    main()
