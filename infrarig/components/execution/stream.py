"""Component-local FIFO execution streams."""

from __future__ import annotations

from dataclasses import dataclass

from infrarig.core.events import Finished, Message, Start


@dataclass(frozen=True, slots=True)
class StreamQueue:
    """Single non-preemptive FIFO execution stream enforcing causal head-of-line order.

    Mathematical Model:
        Maintains an ordered waiting queue ``pending`` and at most one ``active`` in-flight
        activity. ``dispatch(ready)`` launches ``head = pending[0]`` if and only if
        ``active is None`` and ``head.dependencies <= ready``. Thus completion timestamps satisfy
        ``t_start(k+1) >= max(t_end(k), max_{d in deps(k+1)} t_end(d))``.

    Reference(s):
        CUDA Stream / ACL Stream / NPU Command Queue FIFO serialization semantics;
        InfraRig ``ARCHITECTURE_V01.md`` §5.

    Applicability:
        Device compute/copy queues, host worker threads, and multi-stage ``overlap_window`` lanes.

    Simplifications & Omissions:
        - Strictly single-command head-of-line per stream (models hardware multi-stream hardware
          scheduling via explicit multiple ``StreamQueue`` lanes in ``streams()``).
        - Zero inter-command stream switch latency when ``dependencies`` are already satisfied.
    """

    pending: tuple[Start, ...] = ()
    active: str | None = None

    @property
    def idle(self) -> bool:
        return self.active is None and not self.pending

    def submit(self, command: Start) -> StreamQueue:
        if not isinstance(command, Start):
            raise ValueError("expected a Start command")
        if any(
            not isinstance(dep, str) or dep == command.activity_id for dep in command.dependencies
        ):
            raise ValueError("stream dependencies must name other local activities")
        return StreamQueue((*self.pending, command), self.active)

    def dispatch(self, ready: frozenset[str]) -> tuple[StreamQueue, Start | None]:
        """Dispatch at most the head, without consuming shared readiness."""
        if self.active is not None or not self.pending:
            return self, None
        head = self.pending[0]
        if not ready.issuperset(head.dependencies):
            return self, None
        return StreamQueue(self.pending[1:], head.activity_id), head

    def complete(self, activity_id: str) -> StreamQueue:
        if self.active is None or activity_id != self.active:
            raise ValueError(f"unexpected completion {activity_id!r}, active is {self.active!r}")
        return StreamQueue(self.pending)


def streams(count, stage, work, receipt):
    """Multi-stream FIFO dispatcher assigning arriving jobs to the least-occupied lane.

    Mathematical Model:
        Routes each arriving payload ``job`` with non-``None`` work ``cost = work(job)`` to lane:
        ``lane = argmin_{i in 0..count-1} (len(pending_i) + int(active_i is not None))``
        (lowest index breaks ties), ensuring up to ``count`` concurrent in-flight activities across
        lanes while keeping strict FIFO execution within each lane. Bypasses queues if ``cost is None``.

    Reference(s):
        Join-the-Shortest-Queue (JSQ) stream scheduling across CUDA/NPU streams.

    Applicability:
        Stateless operator stages (``gemm_op``, ``gqa_attention_op``, ``linear_attn_op``,
        ``grouped_moe_op``, ``elementwise_op``, ``request_ingress``, ``batch_transfer_op``).

    Simplifications & Omissions:
        - Balances by queue item count rather than remaining work duration (does not migrate queued
          work once assigned to a stream lane).
    """

    def react(state, event, view):
        streams, jobs = state or ((StreamQueue(),) * count, {})
        streams, jobs = list(streams), dict(jobs)
        effects = []
        if isinstance(event, Message):
            job = event.payload
            cost = work(job)
            if cost is None:
                return state, (receipt(job),)
            name = f"{view.actor}:{job[0]}:{stage}"
            lane = min(
                range(count),
                key=lambda i: len(streams[i].pending) + (streams[i].active is not None),
            )
            jobs[name] = (lane, job)
            streams[lane] = streams[lane].submit(Start(name, cost, correlation_ids=(job[0],)))
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, job = jobs.pop(event.activity_id)
            streams[lane] = streams[lane].complete(event.activity_id)
            effects.append(receipt(job))
        else:
            raise RuntimeError(f"unexpected stream event {event}")
        streams[lane], command = streams[lane].dispatch(frozenset())
        if command:
            effects.append(command)
        return ((tuple(streams), jobs) if jobs else None), tuple(effects)

    return react
