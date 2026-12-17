"""Windowed admission control for a feedback-driven pipeline."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction

from infrarig.core.events import Emit, Finished, Fixed, Message, Start

Job = tuple[str, int, int, int]
Policy = str | Callable[[tuple[Job, ...]], int]


def validate_job(payload: object) -> None:
    """Validate (job_id, prepare_ns, transfer_bytes, compute_ns) on arrival."""
    if not isinstance(payload, tuple) or len(payload) != 4:
        raise ValueError("expected a four-element job tuple")
    name, *costs = payload
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("job id must be a nonempty string without ':'")
    if any(type(n) is not int or n < 0 for n in costs):
        raise ValueError("job durations and byte count must be nonnegative integers")


@dataclass(frozen=True, slots=True)
class AdmissionState:
    pending: tuple[Job, ...] = ()
    active: tuple[str, ...] = ()
    completed: tuple[tuple[str, Fraction], ...] = ()
    _wake: str | None = None


def admission(*, window: int, policy: Policy = "fifo"):
    """Bounded concurrency-window admission controller consuming ``arrive`` and ``credit``.

    Mathematical Model:
        Maintains pending queue ``Q`` and active set ``A`` with invariant ``|A| <= window``.
        Arrivals/credits occurring in the same physical time and microstep are batched before
        a zero-duration ``Fixed(0)`` arbitration wake-up, which admits up to ``window - |A|``
        jobs sequentially using ``policy``:
        - ``'fifo'``: head index ``0``.
        - ``'shortest_compute'``: ``argmin_i job_i[3]`` (non-preemptive SJF on ``compute_ns``).
        - callable: user-supplied index selector ``choose(tuple[Job, ...]) -> int``.

    Reference(s):
        Bounded-concurrency G/G/c credit gate; InfraRig ``ARCHITECTURE_V01.md`` §2 microstep
        batching and built-in ``pipeline`` registry.

    Applicability:
        Producer-consumer staging pipelines with bounded slot/queue backpressure.

    Simplifications & Omissions:
        - Zero scheduler arbitration delay beyond a single zero-time microstep barrier.
        - Non-preemptive once admitted until the corresponding ``credit`` returns.
    """
    if type(window) is not int or window < 1:
        raise ValueError("window must be a positive integer")
    if not callable(policy) and policy not in ("fifo", "shortest_compute"):
        raise ValueError("expected fifo, shortest_compute, or a job selector")

    def choose(jobs):
        if callable(policy):
            index = policy(jobs)
            if type(index) is not int or not 0 <= index < len(jobs):
                raise ValueError("policy must return a valid nonnegative candidate index")
            return index
        if policy == "shortest_compute":
            return min(range(len(jobs)), key=lambda i: jobs[i][3])
        return 0

    def react(state, event, view):
        if state is None:
            state = AdmissionState()
        if isinstance(event, Finished):
            if event.activity_id != state._wake or event.outcome != "COMPLETED":
                raise ValueError("unexpected dispatch wake-up")
            pending, active = state.pending, state.active
            effects = []
            while pending and len(active) < window:
                index = choose(pending)
                job = pending[index]
                pending = pending[:index] + pending[index + 1 :]
                active += (job[0],)
                effects.append(Emit("dispatch", job))
            return AdmissionState(pending, active, state.completed), tuple(effects)

        if not isinstance(event, Message) or event.port not in ("arrive", "credit"):
            raise ValueError("expected arrive or credit")
        if event.port == "arrive":
            validate_job(event.payload)
            name = event.payload[0]
            if (
                name in state.active
                or any(job[0] == name for job in state.pending)
                or any(done == name for done, _ in state.completed)
            ):
                raise ValueError(f"duplicate job id {name!r}")
            state = replace(state, pending=(*state.pending, event.payload))
        else:
            name = event.payload
            if name not in state.active:
                raise ValueError(f"credit for inactive job {name!r}")
            state = replace(
                state,
                active=tuple(job_id for job_id in state.active if job_id != name),
                completed=(*state.completed, (name, view.now)),
            )

        # Batch all arrivals and returns in this microstep before selecting.
        # Each wake dispatches at least one job, so total dispatches is a unique tag.
        if state._wake is None and state.pending and len(state.active) < window:
            wake = f"{view.actor}:dispatch:{len(state.completed) + len(state.active)}"
            return replace(state, _wake=wake), (Start(wake, Fixed(0)),)
        return state, ()

    return react
