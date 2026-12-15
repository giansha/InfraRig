"""Values exchanged with components. Times are exact nanoseconds."""

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .capacity import ObjectRef
from .rates import Flow

Number = int | Fraction


def time(value: Number) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)) or value < 0:
        raise ValueError(f"expected nonnegative integer or fractional ns, got {value!r}")
    return Fraction(value)


@dataclass(frozen=True, slots=True)
class Fixed:
    duration: Number

    def __post_init__(self):
        object.__setattr__(self, "duration", time(self.duration))


@dataclass(frozen=True, slots=True)
class Start:
    activity_id: str
    work: Fixed | Flow
    leases: tuple[int, ...] = ()
    dependencies: tuple[str | tuple[ObjectRef, int], ...] = ()
    notify_started: bool = False
    interruptible: bool = False
    correlation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SetCapacity:
    resource: str
    capacity: Number


@dataclass(frozen=True, slots=True)
class Stop:
    activity_id: str


@dataclass(frozen=True, slots=True)
class Started:
    activity_id: str


@dataclass(frozen=True, slots=True)
class StartRejected:
    activity_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class Finished:
    activity_id: str
    outcome: str = "COMPLETED"


@dataclass(frozen=True, slots=True)
class Stopped:
    activity_id: str


@dataclass(frozen=True, slots=True)
class Emit:
    port: str
    payload: object
    delay: Number = 0


@dataclass(frozen=True, slots=True)
class Message:
    port: str
    payload: object
    source: str | None = None


@dataclass(frozen=True, slots=True)
class Snapshot:
    source_id: str
    source_epoch: int
    key: str
    version: int
    sampled_at: Number
    delivered_at: Number
    value: object


@dataclass(frozen=True, slots=True)
class Publish:
    ref: ObjectRef
    version: int
    audience: tuple[str, ...]
    ready_after: tuple[str, ...] = ()
    delay: Number = 0


@dataclass(frozen=True, slots=True)
class Await:
    ref: ObjectRef
    version: int


@dataclass(frozen=True, slots=True)
class DataReady:
    ref: ObjectRef
    version: int


@dataclass(frozen=True, slots=True)
class Invalidated:
    ref: ObjectRef
    version: int


@dataclass(frozen=True, slots=True)
class Span:
    activity_id: str
    start: Fraction
    end: Fraction
    outcome: str


@dataclass(frozen=True, slots=True)
class Record:
    event_id: int
    logical_tag: tuple[Fraction, int, int]
    label: str
    subject: object
    time_bounds: tuple[Fraction, Fraction]
    cause_ids: tuple[int, ...] = ()
    correlation_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class Result:
    """Observable run summary. Scheduler keys and trace IDs are intentionally absent."""

    now: Fraction
    reason: str
    states: Mapping[str, object]
    deliveries: tuple
    spans: tuple[Span, ...]
    capacity: tuple
    visible: tuple
    snapshots: tuple
    remaining: tuple
    waiting: tuple
    wait_cycle: tuple[str, ...]
