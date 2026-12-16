"""Per-step host/device data transfer operator on batch@1 (offloaded embeddings, weights, LoRA)."""

from __future__ import annotations

from infragym.assembly import Binding
from infragym.components.execution.stream import StreamQueue, streams
from infragym.core.events import Emit, Finished, Fixed, Message, Start
from infragym.core.rates import Flow


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def batch_transfer_op(ctx: Binding):
    """Per-step link transfer on batch@1 contending physically with other link users (e.g. PCIe)."""
    expected = {
        "fixed_bytes",
        "bytes_per_token",
        "bytes_per_seq",
        "token_mode",
        "alpha_ns",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not _nonneg_int(p["fixed_bytes"])
        or not _nonneg_int(p["bytes_per_token"])
        or not _nonneg_int(p["bytes_per_seq"])
        or p["token_mode"] not in ("all", "prefill_only", "decode_only")
        or not _nonneg_int(p["alpha_ns"])
        or not _pos_int(p["streams"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid batch_transfer_op parameters")

    link = ctx.resources["link"]
    fixed_bytes = p["fixed_bytes"]
    bpt = p["bytes_per_token"]
    bps_seq = p["bytes_per_seq"]
    token_mode = p["token_mode"]
    alpha_ns = p["alpha_ns"]
    count = p["streams"]
    stage = p["stage"]

    def _bytes_for(batch) -> int:
        _, prefill, decode, _, active_seqs, _ = batch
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
            lambda batch: Flow(b, ((link, 1),)) if (b := _bytes_for(batch)) > 0 else None,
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
                Start(xfer_id, Flow(size, ((link, 1),)), correlation_ids=(batch_id,))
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
