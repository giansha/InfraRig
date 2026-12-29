"""Collective communication, alpha-beta bandwidth curves, compute contention and KV transfers."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
import re

from infrarig.assembly import Binding
from infrarig.core.capacity import Acquire, Allocate, Granted, Queued, Release, Retire
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

from infrarig.components.execution.stream import StreamQueue


def _id_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value and value != "alpha"


_BPS_SCALE = 10_000
_RATIONAL_RE = re.compile(r"^[0-9]+/[0-9]+$")


def _validate_protocol_steps(steps) -> tuple[tuple[int, int], ...]:
    """Validate piecewise protocol startup latency steps ``[[min_bytes, step_alpha_ns], ...]``.

    Requires ``min_bytes`` to be strictly increasing positive integers and ``step_alpha_ns`` to
    be non-negative integers. Returns an immutable tuple of ``(min_bytes, step_alpha_ns)`` pairs.
    """
    if not isinstance(steps, list):
        raise ValueError("protocol_steps must be a list of [min_bytes, step_alpha_ns] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in steps:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not _pos_int(pair[0])
            or not _nonneg_int(pair[1])
        ):
            raise ValueError(
                "protocol_steps entries must be [min_bytes >= 1, step_alpha_ns >= 0]"
            )
        if parsed and pair[0] <= parsed[-1][0]:
            raise ValueError("protocol_steps min_bytes must be strictly increasing")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def _protocol_alpha_ns(
    base_alpha_ns: int, steps: tuple[tuple[int, int], ...], size_bytes: int
) -> int:
    """Resolve effective protocol startup latency ``alpha_proto(S_msg)`` from step thresholds.

    Mathematical Model:
        Returns ``base_alpha_ns`` when ``steps`` is empty or ``size_bytes < steps[0][0]``;
        otherwise returns ``step_alpha_ns`` for the largest index ``k`` with
        ``steps[k][0] <= size_bytes``.

    Reference(s):
        - SimGrid SMPI ``smpi_config`` / LV08 eager-to-rendezvous protocol latency thresholds.

    Applicability:
        Single-domain and hierarchical collective startup latency jumps between small-message
        eager transfers and large-message rendezvous transfers.

    Simplifications & Omissions:
        - Uses discontinuous step thresholds rather than smoothed transition bands.
    """
    alpha = base_alpha_ns
    for min_bytes, step_alpha_ns in steps:
        if size_bytes >= min_bytes:
            alpha = step_alpha_ns
        else:
            break
    return alpha


def _validate_ack_overhead_bps(value) -> int:
    """Validate reverse control/ACK wire overhead in integer basis points ``[0, 10000]``."""
    if type(value) is not int or not (0 <= value <= _BPS_SCALE):
        raise ValueError(f"ack_overhead_bps must be an integer in [0, {_BPS_SCALE}], got {value!r}")
    return value


def _parse_rational_range(
    value, label: str, *, min_value: Fraction, max_value: Fraction | None = None
) -> Fraction:
    """Parse an exact non-negative rational (``int``, ``'p/q'`` str, or ``Fraction``) within bounds."""
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an int or 'p/q' rational string, got {value!r}")
    if isinstance(value, Fraction):
        frac = value
    elif type(value) is int:
        frac = Fraction(value)
    elif isinstance(value, str) and _RATIONAL_RE.fullmatch(value):
        num, den = value.split("/")
        n, d = int(num), int(den)
        if d < 1:
            raise ValueError(f"{label} denominator must be >= 1, got {value!r}")
        frac = Fraction(n, d)
    else:
        raise ValueError(f"{label} must be an int or 'p/q' rational string, got {value!r}")
    if frac < min_value or (max_value is not None and frac > max_value):
        hi = f", {max_value}" if max_value is not None else ""
        raise ValueError(f"{label} must be in [{min_value}{hi}], got {value!r}")
    return frac


def validate_comm_op(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 2
        or not _id_str(payload[0])
        or not _nonneg_int(payload[1])
    ):
        raise ValueError("expected (op_id, nonnegative_bytes)")


def _validate_bw_curve(curve) -> tuple[tuple[int, int], ...]:
    if not isinstance(curve, list):
        raise ValueError("bw_curve must be a list of [bytes, eff_pct] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in curve:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not _nonneg_int(pair[0])
            or type(pair[1]) is not int
            or not 1 <= pair[1] <= 100
        ):
            raise ValueError("bw_curve entries must be [nonneg_bytes, eff_pct in 1..100]")
        if parsed and pair[0] <= parsed[-1][0]:
            raise ValueError("bw_curve bytes must be strictly increasing")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def _efficiency(curve: tuple[tuple[int, int], ...], size_bytes: int) -> Fraction:
    if not curve:
        return Fraction(1)
    if size_bytes <= curve[0][0]:
        return Fraction(curve[0][1], 100)
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if size_bytes <= x1:
            pct = y0 + Fraction((y1 - y0) * (size_bytes - x0), x1 - x0)
            return pct / 100
    return Fraction(curve[-1][1], 100)


def _bus_factor(ranks: int, algo: str) -> Fraction:
    """Algorithmic collective bus-traffic factor gamma(N, algo).

    Mathematical Model:
        Returns ``0`` for ``N == 1``; else ``2*(N - 1)/N`` for ``'ring'`` (Reduce-Scatter +
        All-Gather), ``2`` for ``'tree'`` (Double-Binary Tree bidirectional phases), and ``1``
        for ``'flat'`` (unit pass-through ``algbw`` link rate or in-network SHARP/NVLS reduction).
    """
    if ranks == 1:
        return Fraction(0)
    if algo == "ring":
        return Fraction(2 * (ranks - 1), ranks)
    if algo == "tree":
        return Fraction(2)
    if algo == "flat":
        return Fraction(1)
    raise ValueError(f"unsupported collective algorithm {algo!r}")


def _make_comm_flow(
    effective_bytes: Fraction,
    links: tuple[str, ...],
    *,
    compute: str | None = None,
    compute_flops_per_byte: int = 0,
    ack_overhead_bps: int = 0,
) -> Flow:
    link_demand: int | Fraction = (
        Fraction(_BPS_SCALE + ack_overhead_bps, _BPS_SCALE) if ack_overhead_bps > 0 else 1
    )
    demands: list[tuple[str, int | Fraction]] = [(link, link_demand) for link in links]
    weight: int | Fraction = 1
    if compute is not None and compute_flops_per_byte > 0:
        demands.append((compute, compute_flops_per_byte))
        # Normalize weight to compute units so saturation shares fairly with compute flows.
        weight = Fraction(1, compute_flops_per_byte)
    return Flow(effective_bytes, tuple(demands), weight=weight)


def comm_driver(ctx: Binding):
    """External workload driver and completion collector for comm_op@1."""
    if ctx.params:
        raise ValueError("comm_driver has no parameters")

    def react(state, event, view):
        pending, done = state or ({}, {})
        if isinstance(event, Message) and event.port == "arrive":
            op_id = event.payload[0]
            if op_id in pending or op_id in done:
                raise ValueError(f"duplicate comm op_id {op_id!r}")
            return ({**pending, op_id: event.payload}, done), (Emit("send", event.payload),)
        if isinstance(event, Message) and event.port == "done":
            op_id = event.payload[0]
            if pending.get(op_id) != event.payload:
                raise ValueError(f"unmatched comm result {event.payload!r}")
            nxt = dict(pending)
            nxt.pop(op_id)
            return (nxt, {**done, op_id: view.now}), ()
        raise RuntimeError(f"unexpected comm_driver event {event!r}")

    return react


def comm_driver_report(state, params: dict) -> dict:
    pending, done = state or ({}, {})
    if pending:
        raise RuntimeError(f"unfinished comm ops: {sorted(pending)}")
    return {"completed_ns": done}


def _build_all_reduce(ctx: Binding, *, with_compute: bool):
    """Hockney alpha-beta AllReduce collective model with protocol steps, skew, ACK, and SM contention.

    Mathematical Model:
        Given message size ``S`` (bytes), ``N = ranks``, link bandwidth ``C_link`` (B/ns),
        base startup latency ``alpha_ns >= 0``, optional piecewise threshold table
        ``protocol_steps = [[b_j, alpha_j], ...]``, optional launch/barrier skew
        ``rank_skew_ns >= 0``, optional reverse control/ACK overhead
        ``ack_overhead_bps in [0, 10000]``, bus factor ``gamma = _bus_factor(N, algo)``
        (``0`` if ``N == 1``; ``2*(N-1)/N`` for ``ring``; ``2`` for ``tree``; ``1`` for ``flat``),
        and piecewise-linear efficiency ``eta(S) = _efficiency(bw_curve, S) in (0, 1]``:

            alpha_proto(S) = _protocol_alpha_ns(alpha_ns, protocol_steps, S)
            eff_bytes      = (S * gamma) / eta(S)                  [if N > 1 and S > 0 else 0]
            a_link         = (10000 + ack_overhead_bps) / 10000
            T_fixed(S)     = alpha_proto(S) + rank_skew_ns         [when N > 1 and not zero bypass]
            T_isolated     = T_fixed(S) + (eff_bytes * a_link) / C_link

        Zero-bypass occurs when ``N == 1`` or ``(S == 0 and alpha_proto(S) == 0)``, completing in
        ``0`` ns without charging ``rank_skew_ns``. Reverse ACK overhead scales **only** the link
        resource demand ``a_link`` while keeping ``Flow.remaining = eff_bytes`` and GPU reduction
        compute demand ``(compute, compute_flops_per_byte)`` uninflated (weight
        ``1 / compute_flops_per_byte`` when ``with_compute=True`` and ``compute_flops_per_byte > 0``).

    Reference(s):
        - Hockney, "The communication challenge for MPP: Intel Paragon and Meiko CS-2" (1994).
        - SimGrid SMPI / LV08 eager-to-rendezvous latency thresholds and reverse ACK overhead.
        - Vidur multi-rank launch/barrier synchronization jitter modeling.
        - NVIDIA ``nccl-tests`` ``algbw`` vs ``busbw`` scaling and efficiency curves.
        - DeepSeek ``DeepEP`` / SGLang TBO / vLLM DBO SM-contention latency reversal findings.

    Applicability:
        Single-domain Tensor-Parallel / Data-Parallel AllReduce steps parameterized either via peak
        physical link rate + algorithm factor (``ring``/``tree``) or pre-measured ``algbw``/SHARP
        throughput (``flat``), including small-message eager vs large-message rendezvous transitions.

    Simplifications & Omissions:
        - Abstracts multi-rank collective exchange onto one shared ``link`` resource rather than
          modeling per-rank ring hops, switch port congestion, or packet-level head-of-line delay.
        - Models reverse ACK/control frames as proportional wire-demand inflation on the forward
          ``link`` rather than simulating separate reverse-direction packets or CQE queues.
        - Computes reduction ``compute`` demand proportionally to transmitted ``eff_bytes`` across
          ``compute_flops_per_byte`` rather than separating packet-packing vs math accumulation phases.
        - Serializes messages per actor on one FIFO ``StreamQueue``; bypasses immediately when
          ``ranks == 1`` or both ``size_bytes`` and ``alpha_proto(size_bytes)`` equal ``0``.
    """
    required = {"ranks", "algo", "alpha_ns", "bw_curve", "stage"}
    if with_compute:
        required = required | {"compute_flops_per_byte"}
    optional = {"protocol_steps", "ack_overhead_bps", "rank_skew_ns"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not _pos_int(p["ranks"])
        or p["algo"] not in ("ring", "tree", "flat")
        or not _nonneg_int(p["alpha_ns"])
        or not _valid_stage(p["stage"])
        or (with_compute and not _nonneg_int(p["compute_flops_per_byte"]))
        or not _nonneg_int(p.get("rank_skew_ns", 0))
    ):
        raise ValueError("invalid all_reduce parameters")

    ranks = p["ranks"]
    factor = _bus_factor(ranks, p["algo"])
    alpha_ns = p["alpha_ns"]
    curve = _validate_bw_curve(p["bw_curve"])
    protocol_steps = _validate_protocol_steps(p.get("protocol_steps", []))
    ack_overhead_bps = _validate_ack_overhead_bps(p.get("ack_overhead_bps", 0))
    rank_skew_ns = p.get("rank_skew_ns", 0)
    stage = p["stage"]
    link = ctx.resources["link"]
    compute = ctx.resources["compute"] if with_compute else None
    compute_fpb = p["compute_flops_per_byte"] if with_compute else 0

    def react(state, event, view):
        queue, jobs = state or (StreamQueue(), {})
        jobs = dict(jobs)
        effects = []
        if isinstance(event, Message) and event.port == "work":
            op_id, size_bytes = event.payload
            proto_alpha = _protocol_alpha_ns(alpha_ns, protocol_steps, size_bytes)
            if ranks == 1 or (size_bytes == 0 and proto_alpha == 0):
                return state, (Emit("done", event.payload),)
            bus_bytes = Fraction(size_bytes) * factor
            eff_bytes = bus_bytes / _efficiency(curve, size_bytes) if bus_bytes > 0 else Fraction(0)
            fixed_ns = proto_alpha + rank_skew_ns
            if fixed_ns > 0:
                alpha_id = f"{view.actor}:{op_id}:alpha"
                queue = queue.submit(Start(alpha_id, Fixed(fixed_ns), correlation_ids=(op_id,)))
                if eff_bytes == 0:
                    jobs[alpha_id] = (event.payload, True)
                else:
                    xfer_id = f"{view.actor}:{op_id}:{stage}"
                    flow = _make_comm_flow(
                        eff_bytes,
                        (link,),
                        compute=compute,
                        compute_flops_per_byte=compute_fpb,
                        ack_overhead_bps=ack_overhead_bps,
                    )
                    jobs[alpha_id] = (event.payload, False)
                    jobs[xfer_id] = (event.payload, True)
                    queue = queue.submit(Start(xfer_id, flow, correlation_ids=(op_id,)))
            else:
                xfer_id = f"{view.actor}:{op_id}:{stage}"
                flow = _make_comm_flow(
                    eff_bytes,
                    (link,),
                    compute=compute,
                    compute_flops_per_byte=compute_fpb,
                    ack_overhead_bps=ack_overhead_bps,
                )
                jobs[xfer_id] = (event.payload, True)
                queue = queue.submit(Start(xfer_id, flow, correlation_ids=(op_id,)))
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            payload, is_final = jobs.pop(event.activity_id)
            queue = queue.complete(event.activity_id)
            if is_final:
                effects.append(Emit("done", payload))
        else:
            raise RuntimeError(f"unexpected all_reduce event {event!r}")

        queue, command = queue.dispatch(frozenset())
        if command:
            effects.append(command)
        return ((queue, jobs) if jobs else None), tuple(effects)

    return react


def all_reduce(ctx: Binding):
    """Collective AllReduce flow without compute contention.

    Mathematical Model:
        Executes Hockney ``alpha_ns + Flow((S * gamma(N, algo)) / eta(S), ((link, 1),))``
        via ``_build_all_reduce(ctx, with_compute=False)``, where ``gamma`` is ``0`` (``N=1``),
        ``2*(N-1)/N`` (``ring``), ``2`` (``tree``), or ``1`` (``flat``). See ``_build_all_reduce()``
        for full references, applicability, and omitted effects.
    """
    return _build_all_reduce(ctx, with_compute=False)


def all_reduce_compute(ctx: Binding):
    """Collective AllReduce flow coupled with concurrent device ``compute`` contention.

    Mathematical Model:
        Executes ``_build_all_reduce(ctx, with_compute=True)``, attaching demand
        ``(compute, compute_flops_per_byte)`` with weight ``1 / compute_flops_per_byte`` alongside
        ``link``. See ``_build_all_reduce()`` for full equations, DeepEP references, and omissions.
    """
    return _build_all_reduce(ctx, with_compute=True)


def rdma_compute_path(ctx: Binding):
    """Coupled 3-hop (``tx``, ``fabric``, ``rx``) RDMA path with protocol steps, ACK, and SM contention.

    Mathematical Model:
        Reads traffic matrix cell ``S = plan.traffic[src][dst] * plan.width`` bytes from
        ``routed_plan@1``. When ``S > 0``, resolves
        ``alpha_proto = _protocol_alpha_ns(alpha_ns, protocol_steps, S)``, optionally waits
        ``Fixed(alpha_proto)``, then submits one coupled joint-bottleneck fluid transfer across all
        three network hops (scaled only on wire resources by
        ``a_link = (10000 + ack_overhead_bps) / 10000``) and optional uninflated GPU compute:

            Flow(S, ((tx, a_link), (fabric, a_link), (rx, a_link)[, (compute, f_cb)]), weight=...)

        Under isolated bandwidths ``(C_tx, C_fab, C_rx)`` and compute ``C_c``, duration equals
        ``alpha_proto + S / min(C_tx / a_link, C_fab / a_link, C_rx / a_link[, C_c / f_cb])``.

    Reference(s):
        - ``deepseek-ai/DeepEP`` high-throughput (20-24 SM) vs low-latency (0 SM) dispatch/combine.
        - SimGrid coupled multi-resource path flow and LV08 reverse ACK / protocol latency thresholds.

    Applicability:
        Cross-node Expert-Parallel all-to-all dispatch/combine matrices where intra-node and
        RDMA NIC bottlenecks, protocol latency transitions, and ACK traffic interact with
        concurrent compute kernels (TBO / DBO).

    Simplifications & Omissions:
        - Assumes wormhole / cut-through joint path bottleneck without intermediate store-and-forward
          switch buffer queuing or packet-drop/RoCE PFC pause transmission retries.
        - Models reverse ACK/control frames as proportional wire-demand inflation on ``tx``,
          ``fabric``, and ``rx`` without separate reverse-path packet scheduling.
        - Zero-count cells bypass immediately in ``0`` ns regardless of ``alpha_ns`` or
          ``protocol_steps``.
    """
    required = {"src", "dst", "phase", "alpha_ns", "compute_flops_per_byte"}
    optional = {"protocol_steps", "ack_overhead_bps"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or p["phase"] not in ("dispatch", "combine")
        or not _nonneg_int(p["src"])
        or not _nonneg_int(p["dst"])
        or p["src"] == p["dst"]
        or not _nonneg_int(p["alpha_ns"])
        or not _nonneg_int(p["compute_flops_per_byte"])
    ):
        raise ValueError("invalid rdma_compute_path parameters")

    src, dst, phase = p["src"], p["dst"], p["phase"]
    alpha_ns = p["alpha_ns"]
    compute_fpb = p["compute_flops_per_byte"]
    protocol_steps = _validate_protocol_steps(p.get("protocol_steps", []))
    ack_overhead_bps = _validate_ack_overhead_bps(p.get("ack_overhead_bps", 0))
    links = (ctx.resources["tx"], ctx.resources["fabric"], ctx.resources["rx"])
    if len(set(links)) != 3:
        raise ValueError("rdma_compute_path needs distinct tx, fabric and rx links")
    compute = ctx.resources["compute"]

    def react(state, event, view):
        pending = dict(state or ())
        if isinstance(event, Message) and event.port == "work":
            plan = event.payload
            if plan.phase != ("routed" if phase == "dispatch" else "expert_gemm"):
                raise ValueError(f"unexpected previous phase for {phase}")
            ranks = len(plan.traffic)
            if max(src, dst) >= ranks or len(plan.traffic[src]) != ranks:
                raise ValueError("path outside traffic matrix")
            count = plan.traffic[src][dst]
            if not _nonneg_int(count) or not _pos_int(plan.width):
                raise ValueError("invalid traffic count or byte width")
            if count == 0:
                return (pending or None), (Emit("done", (plan, phase, src, dst)),)
            msg_bytes = count * plan.width
            size_bytes = Fraction(msg_bytes)
            proto_alpha = _protocol_alpha_ns(alpha_ns, protocol_steps, msg_bytes)
            if proto_alpha > 0:
                name = f"{ctx.actor}:{plan.batch_id}:alpha"
                if name in pending:
                    raise ValueError("duplicate transfer for batch")
                pending[name] = ("alpha", plan, size_bytes)
                return pending, (Start(name, Fixed(proto_alpha), correlation_ids=(plan.batch_id,)),)
            name = f"{ctx.actor}:{plan.batch_id}:{phase}"
            if name in pending:
                raise ValueError("duplicate transfer for batch")
            pending[name] = ("xfer", plan, size_bytes)
            flow = _make_comm_flow(
                size_bytes,
                links,
                compute=compute,
                compute_flops_per_byte=compute_fpb,
                ack_overhead_bps=ack_overhead_bps,
            )
            return pending, (Start(name, flow, correlation_ids=(plan.batch_id,)),)

        if (
            isinstance(event, Finished)
            and event.outcome == "COMPLETED"
            and event.activity_id in pending
        ):
            kind, plan, size_bytes = pending.pop(event.activity_id)
            if kind == "alpha":
                name = f"{ctx.actor}:{plan.batch_id}:{phase}"
                pending[name] = ("xfer", plan, size_bytes)
                flow = _make_comm_flow(
                    size_bytes,
                    links,
                    compute=compute,
                    compute_flops_per_byte=compute_fpb,
                    ack_overhead_bps=ack_overhead_bps,
                )
                return pending, (Start(name, flow, correlation_ids=(plan.batch_id,)),)
            return (pending or None), (Emit("done", (plan, phase, src, dst)),)

        raise RuntimeError(f"unexpected rdma_compute_path event for {ctx.actor}: {event!r}")

    return react


@dataclass(frozen=True, slots=True)
class _KVTransferState:
    pending_acq: dict[tuple[str, int], tuple[tuple[str, int], int, Fraction]] = field(
        default_factory=dict
    )
    active: dict[
        str, tuple[str, tuple[str, int], int, object, object, Fraction, Fraction]
    ] = field(default_factory=dict)
    queued_attempts: frozenset[tuple[str, int]] = frozenset()
    attempts: int = 0
    completed_ops: int = 0
    total_bytes: int = 0
    total_prealloc_wait_ns: Fraction = Fraction(0)
    max_prealloc_wait_ns: Fraction = Fraction(0)
    total_transfer_ns: Fraction = Fraction(0)
    max_transfer_ns: Fraction = Fraction(0)
    peak_prealloc_queue: int = 0
    peak_transfer_queue: int = 0
    ops: dict[str, dict[str, int | Fraction]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Truthiness reflects unfinished work only (keeps drained state compatible without finish)."""
        return bool(self.pending_acq or self.active)


def kv_transfer(ctx: Binding):
    """Coupled 3-hop RDMA KV transfer holding target ``kv_pool`` buffer leases until completion.

    Mathematical Model:
        For incoming ``comm_op@1 = (op_id, size_bytes)``:
        - Reserves ``pages = max(1, ceil(size_bytes / bytes_per_page))`` pages atomically on
          target ``kv_pool`` (blocking with ``on_busy='WAIT'`` when target pool is saturated,
          propagating backpressure to Prefill callers). Tracks
          ``prealloc_wait_ns = t_grant - t_arrive`` and ``peak_prealloc_queue``.
        - Once granted, runs optional ``Fixed(alpha_ns)`` followed by coupled 3-hop RDMA
          ``Flow(size_bytes, ((tx, 1), (fabric, 1), (rx, 1)))`` while holding the pool lease,
          retiring the transient staging allocation and returning ``done`` only on completion.
          Tracks ``transfer_ns = t_done - t_grant`` (covering ``alpha_ns`` plus in-flight RDMA)
          and ``peak_transfer_queue``.
        - When ``size_bytes == 0`` and ``alpha_ns == 0``, bypasses immediately with ``pages=0``,
          ``prealloc_wait_ns=0``, and ``transfer_ns=0`` without touching ``kv_pool`` or links.

    Reference(s):
        - Mooncake (Moonshot AI) & NVIDIA NIXL disaggregated Prefill-Decode KV transfer.
        - vLLM ``KVConnector`` / SGLang PD disaggregation backpressure queues.
        - ``pd-bench`` ``DECODE_PREALLOC_QUEUE`` / ``DECODE_TRANSFER_QUEUE`` latency decomposition.

    Applicability:
        Prefill-to-Decode KV cache handoff under NIC contention and target memory pool pressure.

    Simplifications & Omissions:
        - Holds destination ``kv_pool`` staging pages until local transfer completion (upstream
          Prefill-side KV release delay must be wired explicitly in the workspace).
        - Models layer-contiguous or whole-request transfer per ``comm_op`` unless chunked per-layer.
    """
    expected = {"bytes_per_page", "alpha_ns", "stage"}
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["bytes_per_page"])
        or not _nonneg_int(p["alpha_ns"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid kv_transfer parameters")

    bpp = p["bytes_per_page"]
    alpha_ns = p["alpha_ns"]
    stage = p["stage"]
    links = (ctx.resources["tx"], ctx.resources["fabric"], ctx.resources["rx"])
    if len(set(links)) != 3:
        raise ValueError("kv_transfer needs distinct tx, fabric and rx links")
    kv_pool = ctx.resources["kv_pool"]

    def react(state: _KVTransferState | None, event, view):
        cur = _KVTransferState() if state is None else state
        pending_acq = dict(cur.pending_acq)
        active = dict(cur.active)

        if isinstance(event, Message) and event.port == "work":
            op_id, size_bytes = event.payload
            if size_bytes == 0 and alpha_ns == 0:
                nxt = replace(
                    cur,
                    pending_acq=pending_acq,
                    active=active,
                    completed_ops=cur.completed_ops + 1,
                    ops={
                        **cur.ops,
                        op_id: {
                            "bytes": 0,
                            "pages": 0,
                            "prealloc_wait_ns": Fraction(0),
                            "transfer_ns": Fraction(0),
                        },
                    },
                )
                return nxt, (Emit("done", event.payload),)
            pages = max(1, (size_bytes + bpp - 1) // bpp)
            if pages > view.pool(kv_pool).capacity:
                raise RuntimeError(f"{ctx.actor}: transfer {op_id!r} exceeds kv_pool capacity")
            attempts = cur.attempts + 1
            attempt = (f"{ctx.actor}:kv", attempts)
            pending_acq[attempt] = (event.payload, pages, Fraction(view.now))
            nxt = replace(cur, pending_acq=pending_acq, active=active, attempts=attempts)
            return nxt, (
                Acquire(
                    attempt,
                    (Allocate(kv_pool, pages),),
                    mode="ATOMIC",
                    on_busy="WAIT",
                    notify_queued=True,
                ),
            )

        if isinstance(event, Queued):
            if event.attempt not in pending_acq:
                raise RuntimeError(f"unexpected Queued {event!r} for {ctx.actor}")
            queued_attempts = cur.queued_attempts | {event.attempt}
            nxt = replace(
                cur,
                pending_acq=pending_acq,
                active=active,
                queued_attempts=queued_attempts,
                peak_prealloc_queue=max(cur.peak_prealloc_queue, len(queued_attempts)),
            )
            return nxt, ()

        if isinstance(event, Granted):
            item = pending_acq.pop(event.attempt, None)
            if item is None:
                raise RuntimeError(f"unexpected Granted {event!r} for {ctx.actor}")
            queued_attempts = cur.queued_attempts - {event.attempt}
            payload, pages, enqueue_ns = item
            grant_ns = Fraction(view.now)
            prealloc_wait_ns = grant_ns - enqueue_ns
            op_id, size_bytes = payload
            (ref,) = event.allocations
            (lease,) = event.leases
            if alpha_ns > 0:
                name = f"{ctx.actor}:{op_id}:alpha"
                active[name] = ("alpha", payload, pages, ref, lease, prealloc_wait_ns, grant_ns)
                start = Start(name, Fixed(alpha_ns), (lease,), correlation_ids=(op_id,))
            else:
                name = f"{ctx.actor}:{op_id}:{stage}"
                active[name] = ("xfer", payload, pages, ref, lease, prealloc_wait_ns, grant_ns)
                work = (
                    Flow(size_bytes, tuple((r, 1) for r in links)) if size_bytes > 0 else Fixed(0)
                )
                start = Start(name, work, (lease,), correlation_ids=(op_id,))
            nxt = replace(
                cur,
                pending_acq=pending_acq,
                active=active,
                queued_attempts=queued_attempts,
                peak_transfer_queue=max(cur.peak_transfer_queue, len(active)),
            )
            return nxt, (start,)

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            item = active.pop(event.activity_id, None)
            if item is None:
                raise RuntimeError(f"unexpected Finished {event!r} for {ctx.actor}")
            kind, payload, pages, ref, lease, prealloc_wait_ns, grant_ns = item
            op_id, size_bytes = payload
            if kind == "alpha":
                name = f"{ctx.actor}:{op_id}:{stage}"
                active[name] = ("xfer", payload, pages, ref, lease, prealloc_wait_ns, grant_ns)
                work = (
                    Flow(size_bytes, tuple((r, 1) for r in links)) if size_bytes > 0 else Fixed(0)
                )
                nxt = replace(cur, pending_acq=pending_acq, active=active)
                return nxt, (Start(name, work, (lease,), correlation_ids=(op_id,)),)
            transfer_ns = Fraction(view.now) - grant_ns
            nxt = replace(
                cur,
                pending_acq=pending_acq,
                active=active,
                completed_ops=cur.completed_ops + 1,
                total_bytes=cur.total_bytes + size_bytes,
                total_prealloc_wait_ns=cur.total_prealloc_wait_ns + prealloc_wait_ns,
                max_prealloc_wait_ns=max(cur.max_prealloc_wait_ns, prealloc_wait_ns),
                total_transfer_ns=cur.total_transfer_ns + transfer_ns,
                max_transfer_ns=max(cur.max_transfer_ns, transfer_ns),
                ops={
                    **cur.ops,
                    op_id: {
                        "bytes": size_bytes,
                        "pages": pages,
                        "prealloc_wait_ns": prealloc_wait_ns,
                        "transfer_ns": transfer_ns,
                    },
                },
            )
            return nxt, (Release(lease), Retire(ref), Emit("done", payload))

        raise RuntimeError(f"unexpected kv_transfer event for {ctx.actor}: {event!r}")

    return react


def kv_transfer_report(state: _KVTransferState | None, params: dict) -> dict:
    """Verify all KV transfers drained and report split prealloc-queue vs transfer-queue metrics.

    Mathematical Model:
        Aggregates per-operation ``prealloc_wait_ns = t_grant - t_arrive`` (target ``kv_pool``
        admission wait) and ``transfer_ns = t_done - t_grant`` (``alpha_ns`` + 3-hop RDMA flow),
        along with queue depth high-water marks ``peak_prealloc_queue`` and ``peak_transfer_queue``.
        Raises ``RuntimeError`` if any request remains in ``pending_acq`` or ``active``.

    Reference(s):
        - Disaggregated PD serving preallocation vs RDMA transfer queue observability
          (``pd-bench`` ``DECODE_PREALLOC_QUEUE`` / ``DECODE_TRANSFER_QUEUE`` decomposition).

    Applicability:
        End-of-run verification and queue-bottleneck diagnosis for ``kv_transfer@1`` actors.

    Simplifications & Omissions:
        - Reports exact rational sums and maxima without built-in percentile bucketing (compute
          percentiles externally from the per-operation ``ops`` mapping).
    """
    if state is None:
        return {
            "completed_ops": 0,
            "total_bytes": 0,
            "total_prealloc_wait_ns": Fraction(0),
            "max_prealloc_wait_ns": Fraction(0),
            "total_transfer_ns": Fraction(0),
            "max_transfer_ns": Fraction(0),
            "peak_prealloc_queue": 0,
            "peak_transfer_queue": 0,
            "ops": {},
        }
    if state.pending_acq or state.active:
        raise RuntimeError(
            f"kv_transfer did not drain "
            f"(pending_acq={len(state.pending_acq)}, active={len(state.active)})"
        )
    return {
        "completed_ops": state.completed_ops,
        "total_bytes": state.total_bytes,
        "total_prealloc_wait_ns": state.total_prealloc_wait_ns,
        "max_prealloc_wait_ns": state.max_prealloc_wait_ns,
        "total_transfer_ns": state.total_transfer_ns,
        "max_transfer_ns": state.max_transfer_ns,
        "peak_prealloc_queue": state.peak_prealloc_queue,
        "peak_transfer_queue": state.peak_transfer_queue,
        "ops": dict(state.ops),
    }
