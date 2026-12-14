"""Cost probes for the design review. No serving engine or GPU is required."""
import argparse
import hashlib
import heapq
import itertools
import platform
import sqlite3
import statistics
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import simpy


class Heap:
    def __init__(self):
        self.now, self.queue, self.ids = 0, [], itertools.count()

    def after(self, delay, callback, value):
        heapq.heappush(self.queue, (self.now + delay, next(self.ids), callback, value))

    def run(self):
        while self.queue:
            self.now, _, callback, value = heapq.heappop(self.queue)
            callback(value)


class SimPy:
    def __init__(self):
        self.env = simpy.Environment()

    @property
    def now(self):
        return self.env.now

    def after(self, delay, callback, value):
        self.env.timeout(delay, value).callbacks.append(lambda ev: callback(ev.value))

    def run(self):
        self.env.run()


def read_streams(path):
    """Only this Nsight capture, in the original 17–39 s request window."""
    print("sha256", hashlib.sha256(path.read_bytes()).hexdigest())
    sql = """
        SELECT streamId, start, end, 0 FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE copyKind=1 AND start>=17000000000 AND start<39000000000
        UNION ALL
        SELECT streamId, start, end, 1 FROM CUPTI_ACTIVITY_KIND_KERNEL
            WHERE start>=17000000000 AND start<39000000000
        ORDER BY 1, 2
    """
    streams = defaultdict(list)
    counts = [0, 0]
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        # This export contains one process. Check one-to-one correlation rather
        # than matching the nearest API return to a GPU start.
        offsets = db.execute("""
            SELECT m.correlationId, r.end - m.start, s.value
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId = m.correlationId
              AND m.globalPid = ((r.globalTid >> 24) << 24)
            JOIN StringIds s ON s.id = r.nameId
            WHERE m.copyKind = 1 AND m.start >= 17000000000 AND m.start < 39000000000
        """).fetchall()
        if (len(offsets) != len({row[0] for row in offsets}) or
                any(not row[2].startswith("cudaMemcpyAsync") for row in offsets)):
            raise ValueError("Ambiguous runtime records")
        for stream, start, end, kind in db.execute(sql):
            seq = streams[stream]
            if end <= start or (seq and seq[-1][1] > start):
                raise ValueError("Expected serial intervals within each stream")
            seq.append((start, end, kind))
            counts[kind] += 1
    if counts != [42540, 14747] or len(offsets) != counts[0]:
        raise ValueError(f"Different trace: {counts}")
    delta = [row[1] for row in offsets]
    print("H2D, kernels", counts, "GPU start before API return", sum(d > 0 for d in delta),
          "median(return-start) ns", statistics.median(delta))
    return list(streams.values())


def replay(engine, streams):
    """One start and one end callback per span. All physical times are given."""
    env = engine()
    active = [0, 0]
    last = overlap = count = 0

    def boundary(data):
        nonlocal last, overlap, count
        idx, pos, begin = data
        seq = streams[idx]
        start, end, kind = seq[pos]
        now = env.now
        if active[0] and active[1]:
            overlap += now - last
        last = now
        count += 1
        if begin:
            active[kind] += 1
            env.after(end - start, boundary, (idx, pos, False))
        else:
            active[kind] -= 1
            if pos + 1 < len(seq):
                env.after(seq[pos + 1][0] - now, boundary, (idx, pos + 1, True))

    for idx, seq in enumerate(streams):
        env.after(seq[0][0], boundary, (idx, 0, True))
    env.run()
    assert active == [0, 0] and count == 114574
    return count, overlap


def sharing(engine, pairs):
    """A starts at 0, B at 2 ms. Each needs 100 MB on a fair 20 MB/ms link.

    A stale timer at 5 ms must not complete A. Use one timer for the next
    completion of the link, invalidated on each change of the active set.
    """
    env = engine()
    remaining = {}
    epoch = last = stale = completed = 0

    def change(item):
        nonlocal epoch, last, stale, completed
        arrival, key = item
        now = env.now
        if not arrival and key != epoch:
            stale += 1
            return
        if remaining:
            progress = (now - last) * 20 // len(remaining)
            for job in remaining:
                remaining[job] -= progress
        last = now
        if arrival:
            remaining[key] = 100
        else:
            expected = completed % 2
            assert remaining[expected] == 0 and now == (completed // 2) * 12 + (8, 10)[expected]
            del remaining[expected]
            completed += 1
        epoch += 1
        if remaining:
            delay, rest = divmod(min(remaining.values()) * len(remaining), 20)
            assert rest == 0 and delay > 0
            env.after(delay, change, (False, epoch))
        elif completed < pairs * 2:
            env.after(2, change, (True, 0))
            env.after(4, change, (True, 1))

    env.after(0, change, (True, 0))
    env.after(2, change, (True, 1))
    env.run()
    assert stale == pairs and completed == 2 * pairs and not remaining
    return 2 * pairs + completed, stale


def compare(fn, data, rounds):
    engines = (Heap, SimPy)
    samples = {e: [] for e in engines}
    expected = fn(Heap, data)
    assert expected == fn(SimPy, data)
    for i in range(rounds):
        for engine in (engines if i % 2 == 0 else engines[::-1]):
            t = time.perf_counter()
            result = fn(engine, data)
            samples[engine].append(time.perf_counter() - t)
            assert result == expected
    for engine, values in samples.items():
        t = statistics.median(values)
        print(fn.__name__, engine.__name__, expected, f"median_ms={t*1e3:.2f}",
              f"useful_per_s={expected[0]/t:.0f}", f"range_ms={min(values)*1e3:.2f}-{max(values)*1e3:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or (args.inspect_only and not args.trace):
        parser.error("Supply a trace for --inspect-only and at least one round")
    print(platform.python_version(), simpy.__version__, platform.system(), "rounds", args.rounds)
    if args.trace:
        streams = read_streams(args.trace)
        if args.inspect_only:
            raise SystemExit(0)
        compare(replay, streams, args.rounds)
    compare(sharing, 25000, args.rounds)
