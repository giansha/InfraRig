"""Logical event queues for the reference kernel. The caller assigns unique keys."""

from fractions import Fraction
from heapq import heappop, heappush
from typing import Protocol

Key = tuple[Fraction, int, int]


class Scheduler(Protocol):
    def push(self, key: Key, event: object) -> None: ...
    def peek_key(self) -> Key | None: ...
    def pop(self) -> tuple[Key, object]: ...


class HeapScheduler(Scheduler):
    def __init__(self) -> None:
        self._queue: list[tuple[Key, object]] = []
        self._now = Fraction(0)

    def push(self, key: Key, event: object) -> None:
        if key[0] < self._now:
            raise ValueError("cannot schedule an event in the past")
        heappush(self._queue, (key, event))

    def peek_key(self) -> Key | None:
        return self._queue[0][0] if self._queue else None

    def pop(self) -> tuple[Key, object]:
        item = heappop(self._queue)
        self._now = item[0][0]
        return item


class SimPyScheduler(Scheduler):
    """SimPy 4.1.2 adapter. Only InfraGYM events enter this environment.

    All priorities are comparable (rank, seq) pairs. SimPy's integer default
    priorities would be incompatible, so the environment stays private.
    """

    def __init__(self) -> None:
        from simpy import Environment

        class LogicalEnvironment(Environment):
            def schedule(self, event, priority=None, delay=0):
                # Timeout sets its value before calling schedule.
                key, _ = event.value
                super().schedule(event, priority=key[1:], delay=delay)

            def head(self):
                # Public peek() returns only t. In 4.1.2, heap entries are
                # (time, priority, eid, event). Only inspect, never mutate.
                return self._queue[0][3].value

        self._env = LogicalEnvironment()

    def push(self, key: Key, event: object) -> None:
        self._env.timeout(key[0] - self._env.now, (key, event))

    def peek_key(self) -> Key | None:
        try:
            return self._env.head()[0]
        except IndexError:
            return None

    def pop(self) -> tuple[Key, object]:
        item = self._env.head()
        self._env.step()
        return item
