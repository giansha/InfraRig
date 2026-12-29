"""Two-stage append-only live KV cache migration with read pinning and zero-leak rollback."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

from infrarig.assembly import Binding
from infrarig.core.capacity import (
    Acquire,
    Allocate,
    Borrow,
    Cancel,
    Cancelled,
    Denied,
    Granted,
    ObjectRef,
    Release,
    Retire,
)
from infrarig.core.events import Emit, Finished, Fixed, Message, Start, Stop, Stopped
from infrarig.core.rates import Flow


def _id_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _pos_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _parse_pos_rational(value: Any) -> Fraction:
    if isinstance(value, bool):
        raise ValueError("flow_weight must be a positive integer or 'p/q' rational")
    if isinstance(value, int):
        if value < 1:
            raise ValueError("flow_weight must be positive")
        return Fraction(value)
    if isinstance(value, Fraction):
        if value <= 0:
            raise ValueError("flow_weight must be positive")
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("flow_weight must not be empty")
        if "/" in text:
            parts = text.split("/")
            if len(parts) != 2:
                raise ValueError(f"invalid rational flow_weight {value!r}")
            num_s, den_s = parts[0].strip(), parts[1].strip()
            if not num_s.isdigit() or not den_s.isdigit():
                raise ValueError(f"invalid rational flow_weight {value!r}")
            num, den = int(num_s), int(den_s)
            if num < 1 or den < 1:
                raise ValueError(f"flow_weight must be positive, got {value!r}")
            return Fraction(num, den)
        if not text.isdigit() or int(text) < 1:
            raise ValueError(f"invalid rational flow_weight {value!r}")
        return Fraction(int(text))
    raise ValueError(f"flow_weight must be a positive integer or 'p/q' rational, got {value!r}")


def _pages_for(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return (tokens + page_size - 1) // page_size


def validate_migration_req(payload: Any) -> None:
    """Validate a ``migration_req@1`` 7-tuple payload.

    Expected schema:
        ``(mig_id: str, kv_tokens>=1, remaining_tokens>=1, prefix_key: str,
        kv_bytes_per_token>=1, slo_ns>=0, aux_state_bytes>=0)``
    """
    if (
        not isinstance(payload, tuple)
        or len(payload) != 7
        or not _id_str(payload[0])
        or not _pos_int(payload[1])
        or not _pos_int(payload[2])
        or not isinstance(payload[3], str)
        or not _pos_int(payload[4])
        or not _nonneg_int(payload[5])
        or not _nonneg_int(payload[6])
    ):
        raise ValueError(
            "expected (mig_id, kv_tokens>=1, remaining_tokens>=1, prefix_key, "
            "kv_bytes_per_token>=1, slo_ns>=0, aux_state_bytes>=0)"
        )


@dataclass(frozen=True, slots=True)
class _MigCtx:
    mig_id: str
    initial_kv_tokens: int
    current_kv_tokens: int
    remaining_left: int
    prefix_key: str
    kv_bytes_per_token: int
    slo_ns: int
    aux_state_bytes: int
    phase: str  # alloc_src | borrow_src | prealloc_dst | s1_alpha | s1_flow | append_src | append_borrow_src | s2_alpha | s2_flow
    start_ns: Fraction
    copied_tokens: int = 0
    stage1_bytes: int = 0
    stage2_kv_bytes: int = 0
    precopy_rounds: int = 0
    round_num: int = 0
    round_tokens: int = 0
    round_start_ns: Fraction = Fraction(0)
    sub_step_rem_ns: Fraction = Fraction(0)
    prealloc_start_ns: Fraction = Fraction(0)
    prealloc_wait_ns: Fraction = Fraction(0)
    stage2_start_ns: Fraction = Fraction(0)
    src_refs: tuple[ObjectRef, ...] = ()
    src_read_leases: tuple[int, ...] = ()
    src_held_pages: int = 0
    dst_ref: ObjectRef | None = None
    dst_lease: int | None = None
    pending_attempt: tuple[str, int] | None = None
    pending_generated: int = 0
    pending_append_ref: ObjectRef | None = None
    pending_append_pages: int = 0
    active_work_id: str | None = None
    watchdog_id: str | None = None
    early_stage2_src_full: bool = False
    aborting: bool = False
    abort_reason: str | None = None


@dataclass(frozen=True)
class _MigratorState:
    active: dict[str, _MigCtx] = field(default_factory=dict)
    attempt_map: dict[tuple[str, int], str] = field(default_factory=dict)
    activity_map: dict[str, tuple[str, str]] = field(default_factory=dict)  # act_id -> (mig_id, kind)
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    attempt_seq: int = 0
    committed_migrations: int = 0
    aborted_migrations: int = 0
    abort_reasons: dict[str, int] = field(default_factory=dict)
    total_prealloc_wait_ns: Fraction = Fraction(0)
    max_downtime_ns: Fraction = Fraction(0)
    max_peak_tpot_ns: Fraction = Fraction(0)


def live_kv_migrator(ctx: Binding):
    """Append-only two-stage live KV cache migrator with read-pinned pre-copy and safe rollback.

    Mathematical Model:
        For an incoming ``migration_req@1 = (mig_id, L_0, R_0, prefix, b_tok, slo_ns, B_aux)``:
        1. **Source Pinning & Upfront Destination Preallocation**:
           Allocates ``P_src,0 = ceil(L_0 / page_size)`` on ``src_pool`` (under ``src_on_busy``),
           releases the initial ``WRITE`` lease, and acquires ``Borrow(ref, mode='READ')`` to pin
           history pages without blocking concurrent appends. Next, preallocates the exact upper
           bound ``P_dst,max = ceil((L_0 + R_0 - 1) / page_size)`` once upfront on ``dst_pool``
           (under ``dst_on_busy``), recording ``prealloc_wait_ns``. Eliminates Stage-1 AB-BA pool
           deadlocks because Stage 1 never blocks waiting to grow ``dst_pool``.
        2. **Stage 1 Concurrent Pre-copy** (``r = 1 .. max_precopy_rounds``):
           Runs while ``dirty_pages = ceil((L - L_copied) / page_size) > stop_copy_threshold_pages``
           and ``remaining_left > 1``. Each round transfers exact uncopied token bytes
           ``B_r = (L - L_copied) * b_tok`` after optional ``Fixed(alpha_ns)`` handshake over the
           deduplicated link path ``Flow(B_r, unique_links, weight=flow_weight)``. Round duration
           ``dt_r = t_end - t_start`` includes both ``alpha_ns`` and flow transfer time. Source
           decode advances concurrently without pause by:

               g_r = min(remaining_left - 1, floor((t_rem + dt_r) / src_step_ns))

           Incremental page growth on ``src_pool`` uses non-blocking ``on_busy='REJECT'``: if
           ``src_pool`` is full, migration jumps immediately to Stage-2 Freeze using the already
           reserved ``dst_pool`` space. Setting ``max_precopy_rounds=0`` reduces to pure
           stop-and-copy baseline (``O(L_0)`` downtime).
        3. **Stage 2 Freeze & Handoff**:
           Pauses source decode, optionally waits ``Fixed(stage2_alpha_ns)``, and transfers exact
           remaining KV delta plus non-precopyable auxiliary state bytes:

               B_stage2 = (L_final - L_copied) * b_tok + B_aux

           Exact token byte conservation holds: ``stage1_bytes + stage2_kv_bytes = L_final * b_tok``.
           Downtime is ``downtime_ns = t_commit - t_stage2_start`` and peak single-step interval is
           ``peak_tpot_ns = src_step_ns + downtime_ns``.
        4. **Timeout Tie-Break & Zero-Leak Reclamation**:
           When ``abort_timeout_ns > 0``, mounts an interruptible watchdog activity prefixed
           ``9_watchdog`` while work activities carry prefix ``1_``. Lexicographic delivery order
           guarantees exact ties (``elapsed == abort_timeout_ns``) commit ``handoff``; strict
           timeouts or ``Denied('BUSY'|'IMPOSSIBLE')`` cancel/stop in-flight work, release all
           leases, retire all refs on both pools, and emit the preserved ``request@1`` on
           ``fallback``.

    Reference(s):
        - Sun et al., Llumnix: Dynamic Scheduling for Large Language Model Serving (OSDI 2024).
        - InfraRig ``ARCHITECTURE_V05B.md`` §3.2.3 & ``ARCHITECTURE_V01.md`` §4 (deferred release).

    Applicability:
        Cluster load rebalancing, colocation Tier-2 eviction/migration, and elastic scale-in/out
        for active decode requests (including hybrid models carrying ``aux_state_bytes``).

    Simplifications & Omissions:
        - Holds migration-window ownership directly inside the migrator actor (the request is not
          simultaneously resident in downstream ``src_batcher`` or ``dst_batcher``), preventing
          double pool accounting during the migration window.
        - Transfers contiguous token-delta byte counts rather than modeling per-layer async hooks
          or packet-level RoCE PFC retries.
        - Models source-side concurrent generation via deterministic integer ``src_step_ns``
          progress rather than coupling to a live source GPU compute operator during Stage 1.
    """
    required = {
        "page_size",
        "src_step_ns",
        "max_precopy_rounds",
        "stop_copy_threshold_pages",
        "alpha_ns",
        "stage2_alpha_ns",
        "src_on_busy",
        "dst_on_busy",
        "abort_timeout_ns",
        "flow_weight",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != required
        or not _pos_int(p["page_size"])
        or not _pos_int(p["src_step_ns"])
        or not _nonneg_int(p["max_precopy_rounds"])
        or not _pos_int(p["stop_copy_threshold_pages"])
        or not _nonneg_int(p["alpha_ns"])
        or not _nonneg_int(p["stage2_alpha_ns"])
        or p["src_on_busy"] not in ("WAIT", "REJECT")
        or p["dst_on_busy"] not in ("WAIT", "REJECT")
        or not _nonneg_int(p["abort_timeout_ns"])
        or not _id_str(p["stage"])
    ):
        raise ValueError("invalid live_kv_migrator parameters")

    flow_weight = _parse_pos_rational(p["flow_weight"])
    src_pool = ctx.resources["src_pool"]
    dst_pool = ctx.resources["dst_pool"]
    if src_pool == dst_pool:
        raise ValueError("live_kv_migrator requires distinct src_pool and dst_pool")
    unique_links = tuple(
        dict.fromkeys((ctx.resources["tx"], ctx.resources["fabric"], ctx.resources["rx"]))
    )
    flow_demands = tuple((link, 1) for link in unique_links)

    page_size = p["page_size"]
    src_step_ns = p["src_step_ns"]
    max_precopy_rounds = p["max_precopy_rounds"]
    stop_threshold_pages = p["stop_copy_threshold_pages"]
    alpha_ns = p["alpha_ns"]
    stage2_alpha_ns = p["stage2_alpha_ns"]
    src_on_busy = p["src_on_busy"]
    dst_on_busy = p["dst_on_busy"]
    abort_timeout_ns = p["abort_timeout_ns"]

    def _release_all(m: _MigCtx, extra_leases: tuple[int, ...] = (), extra_refs: tuple[ObjectRef, ...] = ()) -> list:
        effs: list = []
        for lease in (*m.src_read_leases, *extra_leases):
            effs.append(Release(lease))
        if m.dst_lease is not None:
            effs.append(Release(m.dst_lease))
        for ref in (*m.src_refs, *extra_refs):
            effs.append(Retire(ref))
        if m.dst_ref is not None:
            effs.append(Retire(m.dst_ref))
        return effs

    def _held_leases(m: _MigCtx) -> tuple[int, ...]:
        if m.dst_lease is not None:
            return (*m.src_read_leases, m.dst_lease)
        return m.src_read_leases

    def _req_payload(m: _MigCtx) -> tuple:
        return (
            m.mig_id,
            m.current_kv_tokens,
            m.remaining_left,
            m.prefix_key,
            m.kv_bytes_per_token,
            m.slo_ns,
        )

    def _next_attempt(cur: _MigratorState, mig_id: str, tag: str) -> tuple[_MigratorState, tuple[str, int]]:
        seq = cur.attempt_seq + 1
        attempt = (f"{ctx.actor}:{mig_id}:{tag}", seq)
        return replace(cur, attempt_seq=seq, attempt_map={**cur.attempt_map, attempt: mig_id}), attempt

    def _drop_attempt(cur: _MigratorState, attempt: tuple[str, int] | None) -> _MigratorState:
        if attempt is None or attempt not in cur.attempt_map:
            return cur
        amap = dict(cur.attempt_map)
        amap.pop(attempt, None)
        return replace(cur, attempt_map=amap)

    def _drop_activity(cur: _MigratorState, act_id: str | None) -> _MigratorState:
        if act_id is None or act_id not in cur.activity_map:
            return cur
        amap = dict(cur.activity_map)
        amap.pop(act_id, None)
        return replace(cur, activity_map=amap)

    def _finalize(
        cur: _MigratorState,
        m: _MigCtx,
        *,
        outcome: str,
        now: Fraction,
        abort_reason: str | None = None,
        downtime_ns: Fraction = Fraction(0),
        extra_effects: tuple = (),
        stop_watchdog: bool = True,
        extra_leases: tuple[int, ...] = (),
        extra_refs: tuple[ObjectRef, ...] = (),
    ) -> tuple[_MigratorState, tuple]:
        effs: list = []
        if stop_watchdog and m.watchdog_id is not None:
            effs.append(Stop(m.watchdog_id))
        effs.extend(extra_effects)
        effs.extend(_release_all(m, extra_leases=extra_leases, extra_refs=extra_refs))
        effs.append(Emit(outcome, _req_payload(m)))

        cur = _drop_attempt(cur, m.pending_attempt)
        cur = _drop_activity(cur, m.active_work_id)
        active = dict(cur.active)
        active.pop(m.mig_id, None)

        peak_tpot_ns = (src_step_ns + downtime_ns) if outcome == "handoff" else Fraction(0)
        rec = {
            "outcome": outcome,
            "abort_reason": abort_reason,
            "initial_kv_tokens": m.initial_kv_tokens,
            "final_kv_tokens": m.current_kv_tokens,
            "remaining_tokens": m.remaining_left,
            "precopy_rounds": m.precopy_rounds,
            "stage1_bytes": m.stage1_bytes,
            "stage2_kv_bytes": m.stage2_kv_bytes,
            "aux_state_bytes": m.aux_state_bytes if outcome == "handoff" else 0,
            "prealloc_wait_ns": m.prealloc_wait_ns,
            "downtime_ns": downtime_ns,
            "peak_tpot_ns": peak_tpot_ns,
            "early_stage2_src_full": m.early_stage2_src_full,
            "completed_ns": now,
        }
        records = {**cur.records, m.mig_id: rec}
        reasons = dict(cur.abort_reasons)
        committed = cur.committed_migrations
        aborted = cur.aborted_migrations
        if outcome == "handoff":
            committed += 1
        else:
            aborted += 1
            key = abort_reason or "unknown"
            reasons[key] = reasons.get(key, 0) + 1
        cur = replace(
            cur,
            active=active,
            records=records,
            committed_migrations=committed,
            aborted_migrations=aborted,
            abort_reasons=reasons,
            total_prealloc_wait_ns=cur.total_prealloc_wait_ns + m.prealloc_wait_ns,
            max_downtime_ns=max(cur.max_downtime_ns, downtime_ns),
            max_peak_tpot_ns=max(cur.max_peak_tpot_ns, peak_tpot_ns),
        )
        return cur, tuple(effs)

    def _start_stage1_round(cur: _MigratorState, m: _MigCtx, now: Fraction) -> tuple[_MigratorState, tuple]:
        round_num = m.round_num + 1
        round_tokens = m.current_kv_tokens - m.copied_tokens
        round_bytes = round_tokens * m.kv_bytes_per_token
        leases = _held_leases(m)
        if alpha_ns > 0:
            act_id = f"{ctx.actor}:{m.mig_id}:1_s1_r{round_num}_alpha"
            m = replace(
                m,
                phase="s1_alpha",
                round_num=round_num,
                round_tokens=round_tokens,
                round_start_ns=now,
                active_work_id=act_id,
                pending_attempt=None,
            )
            cur = replace(
                cur,
                active={**cur.active, m.mig_id: m},
                activity_map={**cur.activity_map, act_id: (m.mig_id, "s1_alpha")},
            )
            return cur, (
                Start(
                    act_id,
                    Fixed(alpha_ns),
                    leases=leases,
                    interruptible=True,
                    correlation_ids=(m.mig_id,),
                ),
            )
        act_id = f"{ctx.actor}:{m.mig_id}:1_s1_r{round_num}_flow"
        m = replace(
            m,
            phase="s1_flow",
            round_num=round_num,
            round_tokens=round_tokens,
            round_start_ns=now,
            active_work_id=act_id,
            pending_attempt=None,
        )
        cur = replace(
            cur,
            active={**cur.active, m.mig_id: m},
            activity_map={**cur.activity_map, act_id: (m.mig_id, "s1_flow")},
        )
        work = Flow(round_bytes, flow_demands, weight=flow_weight) if round_bytes > 0 else Fixed(0)
        return cur, (
            Start(
                act_id,
                work,
                leases=leases,
                interruptible=True,
                correlation_ids=(m.mig_id,),
            ),
        )

    def _start_stage2(cur: _MigratorState, m: _MigCtx, now: Fraction) -> tuple[_MigratorState, tuple]:
        s2_kv_tokens = m.current_kv_tokens - m.copied_tokens
        s2_kv_bytes = s2_kv_tokens * m.kv_bytes_per_token
        s2_total_bytes = s2_kv_bytes + m.aux_state_bytes
        m = replace(m, stage2_start_ns=now, stage2_kv_bytes=s2_kv_bytes, pending_attempt=None)
        leases = _held_leases(m)
        if stage2_alpha_ns > 0:
            act_id = f"{ctx.actor}:{m.mig_id}:1_s2_alpha"
            m = replace(m, phase="s2_alpha", active_work_id=act_id)
            cur = replace(
                cur,
                active={**cur.active, m.mig_id: m},
                activity_map={**cur.activity_map, act_id: (m.mig_id, "s2_alpha")},
            )
            return cur, (
                Start(
                    act_id,
                    Fixed(stage2_alpha_ns),
                    leases=leases,
                    interruptible=True,
                    correlation_ids=(m.mig_id,),
                ),
            )
        if s2_total_bytes > 0:
            act_id = f"{ctx.actor}:{m.mig_id}:1_s2_flow"
            m = replace(m, phase="s2_flow", active_work_id=act_id)
            cur = replace(
                cur,
                active={**cur.active, m.mig_id: m},
                activity_map={**cur.activity_map, act_id: (m.mig_id, "s2_flow")},
            )
            return cur, (
                Start(
                    act_id,
                    Flow(s2_total_bytes, flow_demands, weight=flow_weight),
                    leases=leases,
                    interruptible=True,
                    correlation_ids=(m.mig_id,),
                ),
            )
        return _finalize(cur, m, outcome="handoff", now=now, downtime_ns=Fraction(0))

    def _after_stage1_advance(cur: _MigratorState, m: _MigCtx, now: Fraction) -> tuple[_MigratorState, tuple]:
        dirty_tokens = m.current_kv_tokens - m.copied_tokens
        dirty_pages = _pages_for(dirty_tokens, page_size)
        if (
            m.round_num < max_precopy_rounds
            and m.remaining_left > 1
            and dirty_pages > stop_threshold_pages
        ):
            return _start_stage1_round(cur, m, now)
        return _start_stage2(cur, m, now)

    def react(state: _MigratorState | None, event, view):
        cur = state or _MigratorState()

        if isinstance(event, Message) and event.port == "arrive":
            mig_id, kv_tokens, remaining, prefix_key, kv_bpt, slo_ns, aux_bytes = event.payload
            if mig_id in cur.active or mig_id in cur.records:
                raise ValueError(f"duplicate migration id {mig_id!r}")
            src_pages_init = _pages_for(kv_tokens, page_size)
            cur, src_att = _next_attempt(cur, mig_id, "src_alloc")
            effs: list = []
            watchdog_id: str | None = None
            if abort_timeout_ns > 0:
                watchdog_id = f"{ctx.actor}:{mig_id}:9_watchdog"
                cur = replace(
                    cur,
                    activity_map={**cur.activity_map, watchdog_id: (mig_id, "watchdog")},
                )
                effs.append(
                    Start(
                        watchdog_id,
                        Fixed(abort_timeout_ns),
                        interruptible=True,
                        correlation_ids=(mig_id,),
                    )
                )
            m = _MigCtx(
                mig_id=mig_id,
                initial_kv_tokens=kv_tokens,
                current_kv_tokens=kv_tokens,
                remaining_left=remaining,
                prefix_key=prefix_key,
                kv_bytes_per_token=kv_bpt,
                slo_ns=slo_ns,
                aux_state_bytes=aux_bytes,
                phase="alloc_src",
                start_ns=view.now,
                pending_attempt=src_att,
                watchdog_id=watchdog_id,
            )
            cur = replace(cur, active={**cur.active, mig_id: m})
            effs.append(
                Acquire(src_att, (Allocate(src_pool, src_pages_init),), mode="ATOMIC", on_busy=src_on_busy)
            )
            return cur, tuple(effs)

        if isinstance(event, Granted):
            mig_id = cur.attempt_map.get(event.attempt)
            if mig_id is None or mig_id not in cur.active:
                raise RuntimeError(f"unexpected Granted {event!r} for {ctx.actor}")
            m = cur.active[mig_id]
            cur = _drop_attempt(cur, event.attempt)
            if m.aborting:
                return _finalize(
                    cur,
                    replace(m, pending_attempt=None),
                    outcome="fallback",
                    now=view.now,
                    abort_reason=m.abort_reason or "timeout",
                    stop_watchdog=False,
                    extra_leases=event.leases,
                    extra_refs=event.allocations,
                )

            if m.phase == "alloc_src":
                (src_ref,) = event.allocations
                (src_w_lease,) = event.leases
                src_pages = _pages_for(m.initial_kv_tokens, page_size)
                cur, b_att = _next_attempt(cur, mig_id, "src_borrow")
                m = replace(
                    m,
                    phase="borrow_src",
                    src_refs=(src_ref,),
                    src_held_pages=src_pages,
                    pending_attempt=b_att,
                )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return cur, (
                    Release(src_w_lease),
                    Acquire(b_att, (Borrow(src_ref, "READ"),), mode="ATOMIC", on_busy="WAIT"),
                )

            if m.phase == "borrow_src":
                (src_r_lease,) = event.leases
                dst_pages_max = _pages_for(m.initial_kv_tokens + m.remaining_left - 1, page_size)
                cur, dst_att = _next_attempt(cur, mig_id, "dst_alloc")
                m = replace(
                    m,
                    phase="prealloc_dst",
                    src_read_leases=(src_r_lease,),
                    prealloc_start_ns=view.now,
                    pending_attempt=dst_att,
                )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return cur, (
                    Acquire(dst_att, (Allocate(dst_pool, dst_pages_max),), mode="ATOMIC", on_busy=dst_on_busy),
                )

            if m.phase == "prealloc_dst":
                (dst_ref,) = event.allocations
                (dst_lease,) = event.leases
                wait_ns = view.now - m.prealloc_start_ns
                m = replace(
                    m,
                    dst_ref=dst_ref,
                    dst_lease=dst_lease,
                    prealloc_wait_ns=wait_ns,
                    pending_attempt=None,
                )
                dirty_pages = _pages_for(m.current_kv_tokens - m.copied_tokens, page_size)
                if (
                    max_precopy_rounds >= 1
                    and m.remaining_left > 1
                    and dirty_pages > stop_threshold_pages
                ):
                    return _start_stage1_round(cur, m, view.now)
                return _start_stage2(cur, m, view.now)

            if m.phase == "append_src":
                (app_ref,) = event.allocations
                (app_w_lease,) = event.leases
                cur, ab_att = _next_attempt(cur, mig_id, "src_app_borrow")
                m = replace(
                    m,
                    phase="append_borrow_src",
                    src_refs=(*m.src_refs, app_ref),
                    pending_append_ref=app_ref,
                    pending_attempt=ab_att,
                )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return cur, (
                    Release(app_w_lease),
                    Acquire(ab_att, (Borrow(app_ref, "READ"),), mode="ATOMIC", on_busy="WAIT"),
                )

            if m.phase == "append_borrow_src":
                (app_r_lease,) = event.leases
                m = replace(
                    m,
                    src_read_leases=(*m.src_read_leases, app_r_lease),
                    src_held_pages=m.src_held_pages + m.pending_append_pages,
                    current_kv_tokens=m.current_kv_tokens + m.pending_generated,
                    remaining_left=m.remaining_left - m.pending_generated,
                    pending_generated=0,
                    pending_append_pages=0,
                    pending_append_ref=None,
                    pending_attempt=None,
                )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return _after_stage1_advance(cur, m, view.now)

            raise RuntimeError(f"unexpected Granted in phase {m.phase!r} for {mig_id!r}")

        if isinstance(event, Denied):
            mig_id = cur.attempt_map.get(event.attempt)
            if mig_id is None or mig_id not in cur.active:
                raise RuntimeError(f"unexpected Denied {event!r} for {ctx.actor}")
            m = cur.active[mig_id]
            cur = _drop_attempt(cur, event.attempt)
            if m.aborting:
                return _finalize(
                    cur,
                    replace(m, pending_attempt=None),
                    outcome="fallback",
                    now=view.now,
                    abort_reason=m.abort_reason or "timeout",
                    stop_watchdog=False,
                )
            if m.phase == "append_src":
                # Source pool full during incremental append: jump immediately to Stage 2 Freeze.
                m = replace(
                    m,
                    early_stage2_src_full=True,
                    pending_generated=0,
                    pending_append_pages=0,
                    pending_attempt=None,
                )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return _start_stage2(cur, m, view.now)
            if m.phase == "alloc_src":
                reason = "src_busy" if event.reason == "BUSY" else "src_capacity"
            elif m.phase == "prealloc_dst":
                reason = "dst_busy" if event.reason == "BUSY" else "dst_capacity"
            else:
                reason = event.reason.lower()
            return _finalize(
                cur,
                replace(m, pending_attempt=None),
                outcome="fallback",
                now=view.now,
                abort_reason=reason,
            )

        if isinstance(event, Cancelled):
            mig_id = cur.attempt_map.get(event.attempt)
            if mig_id is None:
                return cur, ()
            cur = _drop_attempt(cur, event.attempt)
            if mig_id not in cur.active:
                return cur, ()
            m = cur.active[mig_id]
            return _finalize(
                cur,
                replace(m, pending_attempt=None),
                outcome="fallback",
                now=view.now,
                abort_reason=m.abort_reason or "timeout",
                stop_watchdog=False,
            )

        if isinstance(event, Stopped):
            entry = cur.activity_map.get(event.activity_id)
            if entry is not None:
                cur = _drop_activity(cur, event.activity_id)
            return cur, ()

        if isinstance(event, Finished):
            entry = cur.activity_map.get(event.activity_id)
            if entry is None:
                return cur, ()
            mig_id, kind = entry
            cur = _drop_activity(cur, event.activity_id)
            if event.outcome != "COMPLETED":
                return cur, ()
            if mig_id not in cur.active:
                return cur, ()
            m = cur.active[mig_id]

            if kind == "watchdog":
                if m.aborting:
                    return cur, ()
                m = replace(m, aborting=True, abort_reason="timeout", watchdog_id=None)
                if m.phase in (
                    "alloc_src",
                    "borrow_src",
                    "prealloc_dst",
                    "append_src",
                    "append_borrow_src",
                ):
                    cur = replace(cur, active={**cur.active, mig_id: m})
                    assert m.pending_attempt is not None
                    return cur, (Cancel(m.pending_attempt),)
                assert m.active_work_id is not None
                return _finalize(
                    cur,
                    m,
                    outcome="fallback",
                    now=view.now,
                    abort_reason="timeout",
                    extra_effects=(Stop(m.active_work_id),),
                    stop_watchdog=False,
                )

            if kind == "s1_alpha":
                round_bytes = m.round_tokens * m.kv_bytes_per_token
                act_id = f"{ctx.actor}:{m.mig_id}:1_s1_r{m.round_num}_flow"
                m = replace(m, phase="s1_flow", active_work_id=act_id)
                cur = replace(
                    cur,
                    active={**cur.active, mig_id: m},
                    activity_map={**cur.activity_map, act_id: (mig_id, "s1_flow")},
                )
                work = Flow(round_bytes, flow_demands, weight=flow_weight) if round_bytes > 0 else Fixed(0)
                return cur, (
                    Start(
                        act_id,
                        work,
                        leases=_held_leases(m),
                        interruptible=True,
                        correlation_ids=(mig_id,),
                    ),
                )

            if kind == "s1_flow":
                dt_r = view.now - m.round_start_ns
                t_acc = m.sub_step_rem_ns + dt_r
                gen = min(m.remaining_left - 1, int(t_acc // src_step_ns))
                rem_ns = t_acc - gen * src_step_ns
                m = replace(
                    m,
                    copied_tokens=m.copied_tokens + m.round_tokens,
                    stage1_bytes=m.stage1_bytes + m.round_tokens * m.kv_bytes_per_token,
                    precopy_rounds=m.round_num,
                    sub_step_rem_ns=rem_ns,
                    active_work_id=None,
                )
                if gen > 0:
                    new_total_pages = _pages_for(m.current_kv_tokens + gen, page_size)
                    extra_pages = max(0, new_total_pages - m.src_held_pages)
                    if extra_pages > 0:
                        cur, app_att = _next_attempt(cur, mig_id, "src_append")
                        m = replace(
                            m,
                            phase="append_src",
                            pending_generated=gen,
                            pending_append_pages=extra_pages,
                            pending_attempt=app_att,
                        )
                        cur = replace(cur, active={**cur.active, mig_id: m})
                        return cur, (
                            Acquire(
                                app_att,
                                (Allocate(src_pool, extra_pages),),
                                mode="ATOMIC",
                                on_busy="REJECT",
                            ),
                        )
                    m = replace(
                        m,
                        current_kv_tokens=m.current_kv_tokens + gen,
                        remaining_left=m.remaining_left - gen,
                    )
                cur = replace(cur, active={**cur.active, mig_id: m})
                return _after_stage1_advance(cur, m, view.now)

            if kind == "s2_alpha":
                s2_total_bytes = m.stage2_kv_bytes + m.aux_state_bytes
                if s2_total_bytes > 0:
                    act_id = f"{ctx.actor}:{m.mig_id}:1_s2_flow"
                    m = replace(m, phase="s2_flow", active_work_id=act_id)
                    cur = replace(
                        cur,
                        active={**cur.active, mig_id: m},
                        activity_map={**cur.activity_map, act_id: (mig_id, "s2_flow")},
                    )
                    return cur, (
                        Start(
                            act_id,
                            Flow(s2_total_bytes, flow_demands, weight=flow_weight),
                            leases=_held_leases(m),
                            interruptible=True,
                            correlation_ids=(mig_id,),
                        ),
                    )
                return _finalize(
                    cur,
                    replace(m, active_work_id=None),
                    outcome="handoff",
                    now=view.now,
                    downtime_ns=view.now - m.stage2_start_ns,
                )

            if kind == "s2_flow":
                return _finalize(
                    cur,
                    replace(m, active_work_id=None),
                    outcome="handoff",
                    now=view.now,
                    downtime_ns=view.now - m.stage2_start_ns,
                )

        raise RuntimeError(f"unexpected live_kv_migrator event {event!r} for {ctx.actor}")

    return react


def live_kv_migrator_report(state: _MigratorState | None, params: dict) -> dict:
    """Verify all migrations drained and report commit/abort, downtime, and prealloc stats."""
    if state is None:
        return {
            "committed_migrations": 0,
            "aborted_migrations": 0,
            "abort_reasons": {},
            "total_prealloc_wait_ns": Fraction(0),
            "max_downtime_ns": Fraction(0),
            "max_peak_tpot_ns": Fraction(0),
            "migrations": {},
        }
    if state.active:
        raise RuntimeError(f"unfinished live migrations: {sorted(state.active)}")
    return {
        "committed_migrations": state.committed_migrations,
        "aborted_migrations": state.aborted_migrations,
        "abort_reasons": dict(state.abort_reasons),
        "total_prealloc_wait_ns": state.total_prealloc_wait_ns,
        "max_downtime_ns": state.max_downtime_ns,
        "max_peak_tpot_ns": state.max_peak_tpot_ns,
        "migrations": dict(sorted(state.records.items())),
    }
