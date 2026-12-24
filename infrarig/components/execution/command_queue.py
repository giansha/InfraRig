"""Bounded host-to-device command submission ring buffer with decomposed host CPU overhead."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby
from typing import Any

from infrarig.assembly import Binding
from infrarig.core.capacity import Acquire, Allocate, Granted, Release, Retire
from infrarig.core.events import Emit, Finished, Fixed, Message, Start


def _pos_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _valid_stage(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


@dataclass(frozen=True)
class _ActiveStep:
    batch_id: str
    payload_tail: tuple[int, int, int, int, int]
    step_start: Fraction
    k: int
    sync_this_step: bool
    seg_host_ns: Fraction
    post_ns: int
    next_seg: int = 0
    gpu_done_count: int = 0
    step_gpu_ns: Fraction = Fraction(0)
    host_active: str | None = None
    gpu_active_seg: int | None = None
    gpu_seg_start: Fraction | None = None
    gpu_queue: tuple[int, ...] = ()
    pending_attempt: tuple[str, int] | None = None
    acquire_req_at: Fraction | None = None
    sync_wait_start: Fraction | None = None
    seg_leases: tuple[tuple[int, Any, int], ...] = ()
    post_started: bool = False


@dataclass(frozen=True)
class _RingState:
    active: _ActiveStep | None = None
    attempt_seq: int = 0
    prefill_steps: int = 0
    decode_steps: int = 0
    mixed_steps: int = 0
    new_prefill_tokens: int = 0
    total_gpu_ns: Fraction = Fraction(0)
    total_step_wall_ns: Fraction = Fraction(0)
    exposed_host_ns: Fraction = Fraction(0)
    sync_wait_ns: Fraction = Fraction(0)
    ring_backpressure_ns: Fraction = Fraction(0)
    peak_ring_occupancy: int = 0
    prefill_shapes: tuple[tuple[int, int, int], ...] = ()


def command_ring_buffer(ctx: Binding):
    """Host-to-device submission ring buffer with Vidur-style decomposed CPU cost and sync barriers.

    Mathematical Model:
        Wraps any downstream ``batch@1 -> step_done@1`` device segment pipeline with a bounded
        ``CapacityResource("cmd_ring", capacity=D)`` submission queue and optional inter-segment
        synchronization barrier (gem5 ``AQLRingBuffer`` + ``BLOCKED_BBIT`` semantics).

        Given an incoming ``batch@1 = (batch_id, p, d, c, B_seq, S_kv)``:
        1. **Segment Count & Graph Eligibility:**
           ``K = segments_per_prefill`` if ``p > 0`` else ``segments_per_decode``.
           ``has_graph = (graph_max_tokens > 0) or (graph_max_seqs > 0)``
           ``within_tokens = (graph_max_tokens == 0) or (p + d <= graph_max_tokens)``
           ``within_seqs = (graph_max_seqs == 0) or (B_seq <= graph_max_seqs)``
           ``use_graph = has_graph and (p == 0 or graph_prefill) and within_tokens and within_seqs``

        2. **Decomposed Host CPU Overheads (ns, exact rational):**
           - ``sched_ns  = sched_fixed_ns + sched_per_seq_ns * B_seq`` (runs before segment 0).
           - ``prep_ns   = prep_fixed_ns + prep_per_seq_ns * B_seq``
           - ``launch_ns = graph_replay_ns if use_graph else kernels_per_step * eager_per_kernel_ns``
           - Per-segment host submit cost: ``seg_host_ns = Fraction(prep_ns + launch_ns, K)``.
           - ``post_ns   = post_fixed_ns + post_per_seq_ns * B_seq`` (runs after segment ``K - 1``).

        3. **Bounded Ring Backpressure & Explicit Sync Barrier:**
           Before segment ``i in {0..K-1}``, Host acquires 1 slot from ``cmd_ring`` via
           ``Acquire(..., mode="ATOMIC", on_busy="WAIT")``. Wait time between request and grant
           accumulates into ``ring_backpressure_ns``. Host then executes ``Fixed(seg_host_ns)`` and
           enqueues segment ``i`` into an internal single-stream device FIFO that dispatches one
           segment at a time via ``issue`` (``batch_id_seg{i}``) and awaits ``segment_done``.
           Upon ``segment_done``, the component measures ``T_gpu_i = now - t_issue_i``, releases
           and retires that segment's ``cmd_ring`` lease, and immediately issues the next queued
           segment (zero inter-segment GPU bubble when Host stayed ahead).
           When ``sync_blocking=True`` and ``K > 1``, Host blocks segment ``i + 1`` until
           ``segment_done`` arrives for segment ``i``; the blocked interval accumulates into
           ``sync_wait_ns`` and exposes ``seg_host_ns`` as a real GPU idle bubble.

        4. **Exposed Host Accounting:**
           ``exposed_host_ns = sum_steps (T_step_wall - sum_i T_gpu_i)``.

    Reference(s):
        - gem5 ``src/dev/hsa/hsa_packet_processor.cc`` (``AQLRingBuffer``, ``BLOCKED_BBIT``).
        - Agrawal et al., Vidur (MLSys 2024, ``sklearn_execution_time_predictor.py``) decomposed
          per-step host overheads (schedule, input prep, launch, output postprocessing).
        - InfraRig ``ARCHITECTURE_V01.md`` §4 (capacity leases) & ``SIMULATOR_SURVEY.md``.

    Applicability:
        Single-stream GPU/NPU serving pipelines requiring asynchronous Host-GPU launch overlap,
        bounded driver submission queue backpressure, and causal wait-shifting analysis (e.g.,
        removing per-layer ``cudaStreamSynchronize`` calls).

    Simplifications & Omissions:
        - Enforces one active step at a time per actor (multi-step host scheduling overlap across
          step boundaries requires wiring an upstream lookahead scheduler).
        - Splits ``prep_ns + launch_ns`` uniformly across ``K`` segments rather than per-layer
          kernel-count histograms.
        - Assumes downstream device subgraph executes one segment's share of layer work per
          ``issue`` message and returns matching ``(f"{batch_id}_seg{i}", status)`` on
          ``segment_done``.
    """
    required = {
        "segments_per_prefill",
        "segments_per_decode",
        "sync_blocking",
        "sched_fixed_ns",
        "sched_per_seq_ns",
        "prep_fixed_ns",
        "prep_per_seq_ns",
        "post_fixed_ns",
        "post_per_seq_ns",
        "kernels_per_step",
        "eager_per_kernel_ns",
        "graph_replay_ns",
        "graph_max_tokens",
        "graph_max_seqs",
        "graph_prefill",
        "stage",
    }
    p = ctx.params
    if set(p.keys()) != required:
        raise ValueError("invalid command_ring_buffer parameter keys")
    if (
        not _pos_int(p["segments_per_prefill"])
        or not _pos_int(p["segments_per_decode"])
        or type(p["sync_blocking"]) is not bool
        or type(p["graph_prefill"]) is not bool
        or not _pos_int(p["kernels_per_step"])
        or not _valid_stage(p["stage"])
        or any(
            not _nonneg_int(p[k])
            for k in (
                "sched_fixed_ns",
                "sched_per_seq_ns",
                "prep_fixed_ns",
                "prep_per_seq_ns",
                "post_fixed_ns",
                "post_per_seq_ns",
                "eager_per_kernel_ns",
                "graph_replay_ns",
                "graph_max_tokens",
                "graph_max_seqs",
            )
        )
    ):
        raise ValueError("invalid command_ring_buffer parameters")

    seg_prefill = p["segments_per_prefill"]
    seg_decode = p["segments_per_decode"]
    sync_blocking = p["sync_blocking"]
    sched_fixed = p["sched_fixed_ns"]
    sched_per_seq = p["sched_per_seq_ns"]
    prep_fixed = p["prep_fixed_ns"]
    prep_per_seq = p["prep_per_seq_ns"]
    post_fixed = p["post_fixed_ns"]
    post_per_seq = p["post_per_seq_ns"]
    kernels = p["kernels_per_step"]
    eager_ns = p["eager_per_kernel_ns"]
    graph_ns = p["graph_replay_ns"]
    graph_max_tokens = p["graph_max_tokens"]
    graph_max_seqs = p["graph_max_seqs"]
    graph_prefill = p["graph_prefill"]
    stage = p["stage"]
    cmd_ring = ctx.resources["cmd_ring"]
    actor = ctx.actor

    def _finish_step(cur: _RingState, now: Fraction, status: str = "ok"):
        step = cur.active
        assert step is not None
        wall = now - step.step_start
        new_state = replace(
            cur,
            active=None,
            total_gpu_ns=cur.total_gpu_ns + step.step_gpu_ns,
            total_step_wall_ns=cur.total_step_wall_ns + wall,
            exposed_host_ns=cur.exposed_host_ns + (wall - step.step_gpu_ns),
        )
        return new_state, (Emit("done", (step.batch_id, status)),)

    def _maybe_advance_host(cur: _RingState, now: Fraction, effects: list[Any]) -> _RingState:
        step = cur.active
        if (
            step is None
            or step.host_active is not None
            or step.pending_attempt is not None
            or step.next_seg >= step.k
        ):
            return cur
        if step.sync_this_step and step.next_seg > 0 and step.gpu_done_count < step.next_seg:
            if step.sync_wait_start is None:
                cur = replace(cur, active=replace(step, sync_wait_start=now))
            return cur
        attempt_seq = cur.attempt_seq + 1
        attempt = (f"{actor}:cmd", attempt_seq)
        effects.append(Acquire(attempt, (Allocate(cmd_ring, 1),), mode="ATOMIC", on_busy="WAIT"))
        return replace(
            cur,
            attempt_seq=attempt_seq,
            active=replace(step, pending_attempt=attempt, acquire_req_at=now),
        )

    def _maybe_issue_gpu(cur: _RingState, now: Fraction, effects: list[Any]) -> _RingState:
        step = cur.active
        if step is None or step.gpu_active_seg is not None or not step.gpu_queue:
            return cur
        seg_idx = step.gpu_queue[0]
        sub_batch = (f"{step.batch_id}_seg{seg_idx}", *step.payload_tail)
        effects.append(Emit("issue", sub_batch))
        return replace(
            cur,
            active=replace(
                step,
                gpu_active_seg=seg_idx,
                gpu_seg_start=now,
                gpu_queue=step.gpu_queue[1:],
            ),
        )

    def react(state: _RingState | None, event: Any, view: Any):
        cur = state if state is not None else _RingState()
        now = Fraction(view.now)

        if isinstance(event, Message) and event.port == "work":
            if cur.active is not None:
                raise RuntimeError(f"{actor}: overlapping batch received while step active")
            batch_id, pref, dec, cached, active_seqs, total_kv = event.payload
            is_prefill = pref > 0
            is_mixed = pref > 0 and dec > 0
            k = seg_prefill if is_prefill else seg_decode
            sync_this_step = sync_blocking and k > 1
            sched_ns = sched_fixed + sched_per_seq * active_seqs
            has_graph = graph_max_tokens > 0 or graph_max_seqs > 0
            within_tokens = graph_max_tokens == 0 or (pref + dec) <= graph_max_tokens
            within_seqs = graph_max_seqs == 0 or active_seqs <= graph_max_seqs
            use_graph = (
                has_graph and (not is_prefill or graph_prefill) and within_tokens and within_seqs
            )
            launch_ns = graph_ns if use_graph else kernels * eager_ns
            prep_ns = prep_fixed + prep_per_seq * active_seqs
            seg_host_ns = Fraction(prep_ns + launch_ns, k)
            post_ns = post_fixed + post_per_seq * active_seqs

            step = _ActiveStep(
                batch_id=batch_id,
                payload_tail=(pref, dec, cached, active_seqs, total_kv),
                step_start=now,
                k=k,
                sync_this_step=sync_this_step,
                seg_host_ns=seg_host_ns,
                post_ns=post_ns,
            )
            cur = replace(
                cur,
                active=step,
                prefill_steps=cur.prefill_steps + int(is_prefill),
                decode_steps=cur.decode_steps + int(not is_prefill),
                mixed_steps=cur.mixed_steps + int(is_mixed),
                new_prefill_tokens=cur.new_prefill_tokens + pref,
                prefill_shapes=(
                    (*cur.prefill_shapes, (pref, dec, active_seqs))
                    if is_prefill
                    else cur.prefill_shapes
                ),
            )
            effects: list[Any] = []
            if sched_ns > 0:
                aid = f"{actor}:{batch_id}:{stage}_sched"
                cur = replace(cur, active=replace(step, host_active=aid))
                effects.append(Start(aid, Fixed(sched_ns), correlation_ids=(batch_id,)))
            else:
                cur = _maybe_advance_host(cur, now, effects)
            return cur, tuple(effects)

        if isinstance(event, Granted):
            step = cur.active
            if step is None or event.attempt != step.pending_attempt:
                raise RuntimeError(f"{actor}: unexpected Granted {event!r}")
            assert step.acquire_req_at is not None
            bp_delta = now - step.acquire_req_at
            seg_idx = step.next_seg
            ref = event.allocations[0]
            lease = event.leases[0]
            leases = (*step.seg_leases, (seg_idx, ref, lease))
            aid = f"{actor}:{step.batch_id}:{stage}_h{seg_idx}"
            cur = replace(
                cur,
                ring_backpressure_ns=cur.ring_backpressure_ns + bp_delta,
                peak_ring_occupancy=max(cur.peak_ring_occupancy, len(leases)),
                active=replace(
                    step,
                    pending_attempt=None,
                    acquire_req_at=None,
                    host_active=aid,
                    seg_leases=leases,
                ),
            )
            return cur, (Start(aid, Fixed(step.seg_host_ns), correlation_ids=(step.batch_id,)),)

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            step = cur.active
            if step is None:
                raise RuntimeError(f"{actor}: unexpected Finished {event!r}")
            aid = event.activity_id
            effects = []

            if aid == f"{actor}:{step.batch_id}:{stage}_sched":
                cur = replace(cur, active=replace(step, host_active=None))
                cur = _maybe_advance_host(cur, now, effects)
                return cur, tuple(effects)

            if aid == f"{actor}:{step.batch_id}:{stage}_post":
                return _finish_step(cur, now)

            if aid == step.host_active:
                seg_idx = step.next_seg
                step = replace(
                    step,
                    host_active=None,
                    next_seg=seg_idx + 1,
                    gpu_queue=(*step.gpu_queue, seg_idx),
                )
                cur = replace(cur, active=step)
                cur = _maybe_issue_gpu(cur, now, effects)
                cur = _maybe_advance_host(cur, now, effects)
                return cur, tuple(effects)

            raise RuntimeError(f"{actor}: unrecognized Finished {aid!r}")

        if isinstance(event, Message) and event.port == "segment_done":
            step = cur.active
            if step is None or step.gpu_active_seg is None or step.gpu_seg_start is None:
                raise RuntimeError(f"{actor}: unexpected segment_done {event.payload!r}")
            seg_batch_id, status = event.payload
            seg_idx = step.gpu_active_seg
            expected_id = f"{step.batch_id}_seg{seg_idx}"
            if seg_batch_id != expected_id:
                raise ValueError(
                    f"{actor}: expected segment_done for {expected_id!r}, got {seg_batch_id!r}"
                )
            gpu_seg_dur = now - step.gpu_seg_start
            effects = []
            remaining_leases = []
            for idx, ref, lease in step.seg_leases:
                if idx == seg_idx or status != "ok":
                    effects.append(Release(lease))
                    effects.append(Retire(ref))
                else:
                    remaining_leases.append((idx, ref, lease))
            if status != "ok":
                step = replace(
                    step,
                    gpu_active_seg=None,
                    gpu_seg_start=None,
                    step_gpu_ns=step.step_gpu_ns + gpu_seg_dur,
                    seg_leases=(),
                )
                cur = replace(cur, active=step)
                done_state, done_effects = _finish_step(cur, now, status=status)
                return done_state, (*effects, *done_effects)

            done_count = step.gpu_done_count + 1
            sync_wait_start = step.sync_wait_start
            sync_wait_ns = cur.sync_wait_ns
            if sync_wait_start is not None and done_count >= step.next_seg:
                sync_wait_ns += now - sync_wait_start
                sync_wait_start = None
            step = replace(
                step,
                gpu_active_seg=None,
                gpu_seg_start=None,
                gpu_done_count=done_count,
                step_gpu_ns=step.step_gpu_ns + gpu_seg_dur,
                sync_wait_start=sync_wait_start,
                seg_leases=tuple(remaining_leases),
            )
            cur = replace(cur, active=step, sync_wait_ns=sync_wait_ns)
            cur = _maybe_issue_gpu(cur, now, effects)
            if done_count == step.k and not step.post_started:
                if step.post_ns > 0:
                    post_aid = f"{actor}:{step.batch_id}:{stage}_post"
                    cur = replace(
                        cur,
                        active=replace(step, host_active=post_aid, post_started=True),
                    )
                    effects.append(
                        Start(post_aid, Fixed(step.post_ns), correlation_ids=(step.batch_id,))
                    )
                    return cur, tuple(effects)
                done_state, done_effects = _finish_step(cur, now)
                return done_state, (*effects, *done_effects)
            cur = _maybe_advance_host(cur, now, effects)
            return cur, tuple(effects)

        raise RuntimeError(f"{actor}: unexpected event {event!r}")

    return react


def command_ring_report(state: _RingState | None, params: dict[str, Any]) -> dict[str, Any]:
    """Verify the ring buffer drained cleanly and summarize step, sync, and backpressure totals."""
    cur = state if state is not None else _RingState()
    if cur.active is not None:
        raise RuntimeError("command_ring_buffer did not drain active step")
    return {
        "prefill_steps": cur.prefill_steps,
        "decode_steps": cur.decode_steps,
        "mixed_steps": cur.mixed_steps,
        "new_prefill_tokens": cur.new_prefill_tokens,
        "total_gpu_ns": cur.total_gpu_ns,
        "total_step_wall_ns": cur.total_step_wall_ns,
        "exposed_host_ns": cur.exposed_host_ns,
        "sync_wait_ns": cur.sync_wait_ns,
        "ring_backpressure_ns": cur.ring_backpressure_ns,
        "peak_ring_occupancy": cur.peak_ring_occupancy,
        "prefill_shapes": [
            {"prefill": p, "decode": d, "sequences": n, "steps": sum(1 for _ in g)}
            for (p, d, n), g in groupby(cur.prefill_shapes)
        ],
    }
