"""Per-step host/device data transfer operator on batch@1 (offloaded embeddings, weights, LoRA)."""

from __future__ import annotations

from infrarig.assembly import Binding
from infrarig.components.execution.stream import StreamQueue, streams
from infrarig.components.operators._common import (
    inflight_bandwidth_cap,
    nonneg_int,
    pos_int,
    pos_rational,
    valid_stage,
)
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow


def batch_transfer_op(ctx: Binding):
    """Per-step DMA / host-device transfer stage on ``batch@1`` contending on a shared physical ``link``.

    Mathematical Model:
        Unpacks the leading 6 fields of ``batch@1 = (batch_id, p, d, c, B_seq, S_kv, ...)`` (and
        forwards the full tuple unchanged, preserving any optional 7th ``prefill_slices`` element).
        Selects active step token count ``T`` per ``token_mode`` (``'all' -> p + d``,
        ``'prefill_only' -> p``, ``'decode_only' -> d``; skipped entirely when selected phase
        tokens equal ``0``) and transfers bytes:

            size_bytes = fixed_bytes + bytes_per_token * T + bytes_per_seq * B_seq

        If ``size_bytes == 0``, passes immediately in ``0`` ns. Otherwise routes to the least-loaded
        of ``streams`` FIFO lanes, optionally running ``Fixed(alpha_ns)`` (``{stage}_alpha``) then:

            Flow(size_bytes, ((link, 1),), weight=w, max_rate=cap)

        where ``w = flow_weight`` (positive rational, default ``1``) governs weighted max-min fair
        sharing against concurrent link users, and optional ``cap`` combines any explicit
        ``max_rate`` (B/ns) with Little's Law in-flight ceiling ``max_inflight_bytes / link_latency_ns``
        via ``min(max_rate, max_inflight_bytes / link_latency_ns)`` (exact ``Fraction``).

    Reference(s):
        - Per-step embedding/weight offload bandwidth contention and host-offloaded weight streaming.
        - Little's Law credit/MSHR in-flight ceiling (GPGPU-Sim ``gpu-cache.cc``, gem5 ``mshr_queue.cc``).
        - SimGrid weighted max-min fair link sharing (``Flow.weight`` / ``Flow.max_rate``).

    Applicability:
        Pinned or staged H2D/D2H transfers executed synchronously within every active forward step
        sharing PCIe / host links with KV cache eviction, restoration, or background prefetch flows.

    Simplifications & Omissions:
        - Serializes or balances across ``streams`` lanes ahead of downstream compute stages on the
          ``batch@1`` pipeline rather than automatically overlapping across layer boundaries (wire
          parallel branches with ``batch_join`` when modeling prefetch overlap).
        - Assumes pinned host staging (omits OS pageable buffer bounce-copy CPU stalls unless modeled
          upstream) and constant ``link_latency_ns`` independent of queueing delay.
    """
    required = {
        "fixed_bytes",
        "bytes_per_token",
        "bytes_per_seq",
        "token_mode",
        "alpha_ns",
        "streams",
        "stage",
    }
    optional = {"max_rate", "max_inflight_bytes", "link_latency_ns", "flow_weight"}
    p = ctx.params
    if (
        not (required <= p.keys() <= (required | optional))
        or not nonneg_int(p["fixed_bytes"])
        or not nonneg_int(p["bytes_per_token"])
        or not nonneg_int(p["bytes_per_seq"])
        or p["token_mode"] not in ("all", "prefill_only", "decode_only")
        or not nonneg_int(p["alpha_ns"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid batch_transfer_op parameters")

    cap = inflight_bandwidth_cap(
        max_rate=p.get("max_rate"),
        max_inflight_bytes=p.get("max_inflight_bytes", 0),
        link_latency_ns=p.get("link_latency_ns", 0),
    )
    weight = pos_rational(p.get("flow_weight", 1))

    link = ctx.resources["link"]
    fixed_bytes = p["fixed_bytes"]
    bpt = p["bytes_per_token"]
    bps_seq = p["bytes_per_seq"]
    token_mode = p["token_mode"]
    alpha_ns = p["alpha_ns"]
    count = p["streams"]
    stage = p["stage"]

    def _bytes_for(batch) -> int:
        _, prefill, decode, _, active_seqs, _ = batch[:6]
        if token_mode == "prefill_only":
            n_tokens = prefill
        elif token_mode == "decode_only":
            n_tokens = decode
        else:
            n_tokens = prefill + decode
        if token_mode == "prefill_only" and prefill == 0:
            return 0
        if token_mode == "decode_only" and decode == 0:
            return 0
        return fixed_bytes + bpt * n_tokens + bps_seq * active_seqs

    if alpha_ns == 0:
        return streams(
            count,
            stage,
            lambda batch: (
                Flow(b, ((link, 1),), weight=weight, max_rate=cap)
                if (b := _bytes_for(batch)) > 0
                else None
            ),
            lambda batch: Emit("next", batch),
        )

    alpha_stage = f"{stage}_alpha"

    def react(state, event, view):
        lanes, jobs = state or ((StreamQueue(),) * count, {})
        lanes, jobs = list(lanes), dict(jobs)
        effects = []
        if isinstance(event, Message) and event.port == "work":
            batch = event.payload
            batch_id = batch[0]
            size = _bytes_for(batch)
            if size == 0:
                return state, (Emit("next", batch),)
            lane = min(
                range(count),
                key=lambda i: len(lanes[i].pending) + (lanes[i].active is not None),
            )
            alpha_id = f"{view.actor}:{batch_id}:{alpha_stage}"
            xfer_id = f"{view.actor}:{batch_id}:{stage}"
            lanes[lane] = lanes[lane].submit(
                Start(alpha_id, Fixed(alpha_ns), correlation_ids=(batch_id,))
            )
            lanes[lane] = lanes[lane].submit(
                Start(
                    xfer_id,
                    Flow(size, ((link, 1),), weight=weight, max_rate=cap),
                    correlation_ids=(batch_id,),
                )
            )
            jobs[alpha_id] = (lane, batch, False)
            jobs[xfer_id] = (lane, batch, True)
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, batch, is_final = jobs.pop(event.activity_id)
            lanes[lane] = lanes[lane].complete(event.activity_id)
            if is_final:
                effects.append(Emit("next", batch))
        else:
            raise RuntimeError(f"unexpected batch_transfer_op event {event!r}")
        lanes[lane], command = lanes[lane].dispatch(frozenset())
        if command:
            effects.append(command)
        return ((tuple(lanes), jobs) if jobs else None), tuple(effects)

    return react
