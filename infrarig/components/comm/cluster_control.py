"""Cloud-native colocation QoS suppression controller and time-series fault/degradation profile."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

from infrarig.assembly import Binding
from infrarig.core.events import Finished, Fixed, Message, SetCapacity, Start


def _pos_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _valid_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def validate_qos_signal(payload: Any) -> None:
    if payload not in ("start", "stop"):
        raise ValueError(f"expected 'start' or 'stop', got {payload!r}")


def validate_fault_arm(payload: Any) -> None:
    if payload not in ("arm", 1):
        raise ValueError(f"expected 'arm' or 1, got {payload!r}")


@dataclass(frozen=True)
class _QoSState:
    active: bool = False
    tick_seq: int = 0
    capacity: int = 0
    ticks: int = 0
    suppress_events: int = 0
    restore_events: int = 0
    transitions: tuple[tuple[Fraction, int, Any], ...] = ()


def qos_controller(ctx: Binding):
    """Delayed-telemetry closed-loop QoS suppression controller (Koordinator / C-Koordinator).

    Mathematical Model:
        Armed by external ``'start'`` on ``control``, samples delayed telemetry
        ``snap = view.read(source_id, metric_key)`` every ``interval_ns`` until
        ``view.now >= horizon_ns`` or an external ``'stop'`` arrives. Maintains current controlled
        BE flow capacity ``C_cur`` initialized at ``nominal_capacity``:
        - If ``snap is not None`` and ``snap.value > high_watermark``:
          multiplicatively throttles BE capacity via
          ``C_next = max(min_capacity, (C_cur * suppress_bps) // 10_000)``;
        - Else if ``snap is not None`` and ``snap.value < low_watermark`` and
          ``C_cur < nominal_capacity``:
          additively restores BE capacity via
          ``step = max(1, (nominal_capacity * restore_bps) // 10_000)``,
          ``C_next = min(nominal_capacity, C_cur + step)``;
        - Otherwise holds ``C_next = C_cur`` (hysteresis deadband
          ``[low_watermark, high_watermark]``).

        Whenever ``C_next != C_cur``, emits ``SetCapacity(link, C_next)`` immediately, dynamically
        throttling or restoring in-flight BE flows through ``FlowNetwork.set_capacity``.

    Reference(s):
        - Alibaba Koordinator / C-Koordinator (``Koordlet`` CPI/interference-driven BE suppression
          and hysteresis recovery loop).
        - InfraRig ``ARCHITECTURE_V01.md`` §5 (``SetCapacity``) & §6 (delayed ``Snapshot`` views);
          ``docs/zh/SIMULATOR_SURVEY.md``.

    Applicability:
        Cloud-native GPU/CPU colocation (LS online decode vs BE batch prefill or background host
        prefetch) and control-loop oscillation analysis under non-zero telemetry delivery lag.

    Simplifications & Omissions:
        - Controls one bound BE ``flow`` resource per actor using a scalar telemetry threshold
          rather than multi-dimensional cgroup/LLC-way/memory-bandwidth partition matrices.
        - Does not directly evict or restart BE requests (setting ``min_capacity=0`` pauses BE
          progress until recovery; pair with scheduler eviction if hard eviction is desired).
    """
    required = {
        "source_id",
        "metric_key",
        "interval_ns",
        "horizon_ns",
        "nominal_capacity",
        "min_capacity",
        "high_watermark",
        "low_watermark",
        "suppress_bps",
        "restore_bps",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != required
        or not _valid_name(p["source_id"])
        or not _valid_name(p["metric_key"])
        or not _valid_name(p["stage"])
        or not _pos_int(p["interval_ns"])
        or not _pos_int(p["horizon_ns"])
        or not _pos_int(p["nominal_capacity"])
        or not _nonneg_int(p["min_capacity"])
        or p["min_capacity"] > p["nominal_capacity"]
        or not _pos_int(p["high_watermark"])
        or not _nonneg_int(p["low_watermark"])
        or p["low_watermark"] > p["high_watermark"]
        or type(p["suppress_bps"]) is not int
        or not (1 <= p["suppress_bps"] <= 9999)
        or type(p["restore_bps"]) is not int
        or not (1 <= p["restore_bps"] <= 10000)
    ):
        raise ValueError("invalid qos_controller parameters")

    source_id = p["source_id"]
    metric_key = p["metric_key"]
    interval_ns = p["interval_ns"]
    horizon_ns = p["horizon_ns"]
    nominal = p["nominal_capacity"]
    floor_cap = p["min_capacity"]
    high_wm = p["high_watermark"]
    low_wm = p["low_watermark"]
    suppress_bps = p["suppress_bps"]
    restore_bps = p["restore_bps"]
    stage = p["stage"]
    link = ctx.resources["link"]
    restore_step = max(1, (nominal * restore_bps) // 10_000)

    def _evaluate(cur: _QoSState, view) -> tuple[_QoSState, list]:
        snap = view.read(source_id, metric_key)
        val = None if snap is None else snap.value
        next_cap = cur.capacity
        sup = cur.suppress_events
        res = cur.restore_events
        if val is not None and val > high_wm:
            next_cap = max(floor_cap, (cur.capacity * suppress_bps) // 10_000)
            if next_cap < cur.capacity:
                sup += 1
        elif val is not None and val < low_wm and cur.capacity < nominal:
            next_cap = min(nominal, cur.capacity + restore_step)
            if next_cap > cur.capacity:
                res += 1

        effects: list = []
        transitions = cur.transitions
        if next_cap != cur.capacity:
            effects.append(SetCapacity(link, next_cap))
            transitions = (*transitions, (view.now, next_cap, val))
        cur = replace(
            cur,
            capacity=next_cap,
            ticks=cur.ticks + 1,
            suppress_events=sup,
            restore_events=res,
            transitions=transitions,
        )
        if view.now + interval_ns <= horizon_ns:
            seq = cur.tick_seq + 1
            cur = replace(cur, tick_seq=seq)
            effects.append(Start(f"{view.actor}:{stage}:t{seq}", Fixed(interval_ns)))
        else:
            cur = replace(cur, active=False)
        return cur, effects

    def react(state: _QoSState | None, event, view):
        cur = _QoSState(capacity=nominal) if state is None else state
        if isinstance(event, Message) and event.port == "control":
            if event.payload == "start":
                if cur.active:
                    return cur, ()
                cur = replace(cur, active=True)
                cur, effects = _evaluate(cur, view)
                return cur, tuple(effects)
            if event.payload == "stop":
                return replace(cur, active=False), ()
            raise ValueError(f"unexpected qos signal {event.payload!r}")
        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            if not cur.active:
                return cur, ()
            cur, effects = _evaluate(cur, view)
            return cur, tuple(effects)
        raise RuntimeError(f"unexpected qos_controller event {event!r}")

    return react


def qos_controller_report(state: _QoSState | None, params: dict) -> dict:
    if state is None:
        return {
            "ticks": 0,
            "suppress_events": 0,
            "restore_events": 0,
            "final_capacity": params["nominal_capacity"],
            "transitions": [],
        }
    return {
        "ticks": state.ticks,
        "suppress_events": state.suppress_events,
        "restore_events": state.restore_events,
        "final_capacity": state.capacity,
        "transitions": [
            {"at_ns": at, "capacity": cap, "observed": obs} for at, cap, obs in state.transitions
        ],
    }


@dataclass(frozen=True)
class _FaultState:
    armed: bool = False
    idx: int = 0
    applied: tuple[tuple[Fraction, int], ...] = ()


def fault_profile(ctx: Binding):
    """Time-series link degradation, outage, and recovery profile injector (SimGrid Profile).

    Mathematical Model:
        Armed by external ``'arm'`` (or ``1``) on ``arm``, steps through a strictly increasing
        schedule ``[(t_0, C_0), (t_1, C_1), ...]`` (``t_j >= 0`` ns, ``C_j >= 0`` flow capacity).
        At each scheduled instant ``t_j``, issues ``SetCapacity(link, C_j)`` (with ``C_j = 0``
        stalling all in-flight transfers immediately until a later recovery step restores
        ``C_k > 0``). Intermediate transitions wait via exact ``Fixed(t_j - now)`` timers.

    Reference(s):
        - SimGrid ``Profile`` dynamic availability/speed trace model.
        - InfraRig ``ARCHITECTURE_V01.md`` §5 (``SetCapacity``) & ``ROADMAP.md`` v0.5 cluster
          degradation/failover verification.

    Applicability:
        Deterministic fault injection for link brownouts, NIC failover outages, and thermal/power
        throttling traces across single-node and multi-node clusters.

    Simplifications & Omissions:
        - Assumes arming occurs at or before ``t_0`` (past entries ``t_j < now`` are rejected).
        - Applies piecewise-constant step changes at discrete timestamps rather than continuous
          stochastic packet-loss processes.
    """
    required = {"schedule", "stage"}
    p = ctx.params
    if p.keys() != required or not _valid_name(p["stage"]) or not isinstance(p["schedule"], list):
        raise ValueError("invalid fault_profile parameters")
    parsed: list[tuple[int, int]] = []
    for entry in p["schedule"]:
        if (
            not isinstance(entry, list)
            or len(entry) != 2
            or not _nonneg_int(entry[0])
            or not _nonneg_int(entry[1])
        ):
            raise ValueError("fault_profile schedule entries must be [at_ns>=0, capacity>=0]")
        if parsed and entry[0] <= parsed[-1][0]:
            raise ValueError("fault_profile timestamps must be strictly increasing")
        parsed.append((entry[0], entry[1]))
    schedule = tuple(parsed)
    stage = p["stage"]
    link = ctx.resources["link"]

    def _advance(cur: _FaultState, view) -> tuple[_FaultState, list]:
        effects: list = []
        idx = cur.idx
        applied = cur.applied
        while idx < len(schedule) and schedule[idx][0] == view.now:
            at_ns, cap = schedule[idx]
            effects.append(SetCapacity(link, cap))
            applied = (*applied, (view.now, cap))
            idx += 1
        if idx < len(schedule):
            target = Fraction(schedule[idx][0])
            if target < view.now:
                raise ValueError(
                    f"{view.actor}: fault schedule timestamp {target} < now {view.now}"
                )
            effects.append(Start(f"{view.actor}:{stage}:e{idx}", Fixed(target - view.now)))
        return replace(cur, idx=idx, applied=applied), effects

    def react(state: _FaultState | None, event, view):
        cur = _FaultState() if state is None else state
        if isinstance(event, Message) and event.port == "arm":
            if cur.armed:
                return cur, ()
            cur = replace(cur, armed=True)
            cur, effects = _advance(cur, view)
            return cur, tuple(effects)
        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            cur, effects = _advance(cur, view)
            return cur, tuple(effects)
        raise RuntimeError(f"unexpected fault_profile event {event!r}")

    return react


def fault_profile_report(state: _FaultState | None, params: dict) -> dict:
    if state is None:
        return {"applied": [], "final_capacity": None}
    return {
        "applied": [{"at_ns": at, "capacity": cap} for at, cap in state.applied],
        "final_capacity": state.applied[-1][1] if state.applied else None,
    }
