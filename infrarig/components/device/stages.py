"""Composable transfer and compute callbacks. State maps each expected reply to its job."""

from .admission import validate_job
from infrarig.core.capacity import Acquire, Allocate, Borrow, Granted, ObjectRef, Release, Retire
from infrarig.core.events import Await, DataReady, Emit, Finished, Fixed, Message, Publish, Start
from infrarig.core.rates import Flow


def _name(value):
    if not isinstance(value, str) or not value or ":" in value:
        raise ValueError(f"expected a nonempty name without colons, got {value!r}")


def _quantities(*values):
    if any(type(n) is not int or n < 0 for n in values):
        raise ValueError(f"expected nonnegative integer costs, got {values!r}")


def _new_job(actor, job, pending):
    _name(actor)
    if job == actor or any(row[0] == job for row in pending.values()):
        raise ValueError(f"duplicate job name {job!r}")


def _take(pending, key):
    try:
        return pending.pop(key)
    except KeyError as exc:
        raise RuntimeError(f"unexpected or stale reply for {key!r}") from exc


def staging(*, slots: str, link: str, consumer: str, visibility_ns: int = 0):
    """Bounded staging producer linking host preparation, shared DMA ``link``, and ``Publish`` leases.

    Mathematical Model:
        For each ``dispatch(job, prepare_ns, bytes, compute_ns)``:
        1. Atomically allocates 1 unit from bounded ``slots`` pool (write lease held on slot).
        2. Executes ``Fixed(prepare_ns)`` sequentially before starting ``Flow(bytes, ((link, 1),))``.
        3. Registers ``Publish(ref, 1, (consumer,), ready_after=(transfer,), delay=visibility_ns)``
           so consumer reads cannot begin until ``t_transfer_end + visibility_ns``, releasing the
           write lease on transfer completion while preserving ownership until ``consumed(job, ref)``
           arrives to trigger ``Retire(ref)`` and upstream ``credit``.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §4.2 & §6 (async transfer lease lifetime + visibility delay).

    Applicability:
        Bounded host-staging / network staging pipelines enforcing capacity backpressure.

    Simplifications & Omissions:
        Uses uniform single-unit slot sizing regardless of payload byte size ``bytes``.
    """
    _name(consumer)
    _quantities(visibility_ns)

    def react(state, event, view):
        pending = dict(state or ())
        actor = view.actor
        match event:
            case Message("dispatch", payload):
                validate_job(payload)
                job = payload[0]
                _new_job(actor, job, pending)
                attempt = (f"{actor}:{job}:slot", 0)
                pending[attempt] = payload
                return pending, (Acquire(attempt, (Allocate(slots),)),)

            case Granted(attempt, (ref,), (lease,)):
                job, prep, size, duration = _take(pending, attempt)
                name = f"{actor}:{job}:prepare"
                pending[name] = (job, ref, lease, size, duration)
                return pending, (Start(name, Fixed(prep), (lease,), correlation_ids=(job,)),)

            case Finished(name, "COMPLETED") if name.endswith(":prepare"):
                job, ref, lease, size, duration = _take(pending, name)
                transfer = f"{actor}:{job}:transfer"
                pending[transfer] = (job, ref, lease)
                work = Flow(size, ((link, 1),))
                return pending, (
                    Start(transfer, work, (lease,), dependencies=(name,), correlation_ids=(job,)),
                    Publish(ref, 1, (consumer,), (transfer,), visibility_ns),
                    Emit("handoff", (job, ref, 1, duration)),
                )

            case Finished(name, "COMPLETED") if name.endswith(":transfer"):
                job, ref, lease = _take(pending, name)
                # Release write access now. Ownership survives until the last read has ended.
                pending[ref] = (job,)
                return pending, (Release(lease),)

            case Message("consumed", (job, ObjectRef() as ref), source):
                if source not in (None, consumer) or _take(pending, ref) != (job,):
                    raise RuntimeError(f"mismatched consumption acknowledgement: {event!r}")
                return pending, (Retire(ref), Emit("credit", job))

            case _:
                raise RuntimeError(f"{actor} cannot continue staging after {event!r}")

    return react


def compute(*, engines: str):
    """Bounded-engine consumer awaiting data visibility, atomically acquiring read+engine leases.

    Mathematical Model:
        Waits via ``Await(ref, version)`` until ``DataReady`` (``t >= t_ready + visibility_ns``),
        atomically acquires ``Borrow(ref, 'READ')`` alongside ``Allocate(engines, 1)``, runs
        ``Fixed(compute_ns)``, releases both leases, retires engine slot, and replies ``consumed``.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §4–§6; consumer-side visibility barrier pattern.

    Applicability:
        Fixed-duration compute consumer paired with ``staging()``.

    Simplifications & Omissions:
        Compute duration is statically supplied as scalar ``compute_ns`` rather than derived from
        dynamic tensor/batch shapes or contending on shared FLOP/bandwidth ``Flow`` resources.
    """

    def react(state, event, view):
        pending = dict(state or ())
        actor = view.actor
        match event:
            case Message("handoff", (job, ObjectRef() as ref, version, duration)):
                _name(job)
                _new_job(actor, job, pending)
                _quantities(version, duration)
                if (ref, version) in pending:
                    raise ValueError(f"duplicate handoff for {ref!r} version {version}")
                pending[ref, version] = (job, duration)
                return pending, (Await(ref, version),)

            case Message("handoff"):
                raise ValueError("expected handoff(job, ref, version, compute_ns)")

            case DataReady(ref, version):
                job, duration = _take(pending, (ref, version))
                attempt = (f"{actor}:{job}:engine", 0)
                pending[attempt] = (job, ref, version, duration)
                claims = (Borrow(ref, "READ"), Allocate(engines))
                return pending, (Acquire(attempt, claims, mode="ATOMIC"),)

            case Granted(attempt, (engine,), (read, write)):
                job, ref, version, duration = _take(pending, attempt)
                name = f"{actor}:{job}:compute"
                pending[name] = (job, ref, read, write, engine)
                return pending, (
                    Start(
                        name,
                        Fixed(duration),
                        (read, write),
                        dependencies=((ref, version),),
                        correlation_ids=(job,),
                    ),
                )

            case Finished(name, "COMPLETED"):
                job, ref, read, write, engine = _take(pending, name)
                return pending, (
                    Release(read),
                    Release(write),
                    Retire(engine),
                    Emit("consumed", (job, ref)),
                )

            case _:
                raise RuntimeError(f"{actor} cannot continue computing after {event!r}")

    return react
