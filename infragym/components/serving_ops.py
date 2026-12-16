"""Serving operator blocks: hybrid-batch attention roofline and empirical curves."""

from __future__ import annotations

from fractions import Fraction

from infragym.assembly import Binding
from infragym.core.events import Emit, Finished, Fixed, Message, Start
from infragym.core.rates import Flow

from .stream import StreamQueue, streams


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _attention_flow(sm: str, hbm: str, batch: tuple, params: dict) -> Flow | None:
    _, prefill, decode, cached, _, total_kv = batch
    n_tokens = prefill + decode
    decode_kv = total_kv - cached - prefill
    prefill_pairs = prefill * cached + Fraction(prefill * (prefill + 1), 2)
    flops = n_tokens * params["flops_per_token"] + params["attention_flops_per_kv_token"] * (
        decode_kv + prefill_pairs
    )
    traffic = params["weight_bytes"] + (total_kv + n_tokens) * params["kv_bytes_per_token"]
    if flops > 0:
        return Flow(flops, ((sm, 1), (hbm, Fraction(traffic, flops))))
    if traffic > 0:
        return Flow(traffic, ((hbm, 1),))
    return None


def attention_op(ctx: Binding):
    """Two-regime attention + projection roofline on hybrid prefill/decode batches."""
    expected = {
        "flops_per_token",
        "attention_flops_per_kv_token",
        "weight_bytes",
        "kv_bytes_per_token",
        "launch_overhead_ns",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not _nonneg_int(p["flops_per_token"])
        or not _nonneg_int(p["attention_flops_per_kv_token"])
        or not _nonneg_int(p["weight_bytes"])
        or not _nonneg_int(p["kv_bytes_per_token"])
        or not _nonneg_int(p["launch_overhead_ns"])
        or not _pos_int(p["streams"])
        or not _valid_stage(p["stage"])
        or p["stage"] == "launch"
    ):
        raise ValueError("invalid attention_op parameters")

    sm, hbm = ctx.resources["sm"], ctx.resources["hbm"]
    launch_ns = p["launch_overhead_ns"]
    count = p["streams"]
    stage = p["stage"]

    if launch_ns == 0:
        return streams(
            count,
            stage,
            lambda batch: _attention_flow(sm, hbm, batch, p),
            lambda batch: Emit("done", (batch[0], "ok")),
        )

    def react(state, event, view):
        lanes, jobs = state or ((StreamQueue(),) * count, {})
        lanes, jobs = list(lanes), dict(jobs)
        effects = []
        if isinstance(event, Message) and event.port == "work":
            batch = event.payload
            batch_id = batch[0]
            flow = _attention_flow(sm, hbm, batch, p)
            lane = min(
                range(count),
                key=lambda i: len(lanes[i].pending) + (lanes[i].active is not None),
            )
            launch_id = f"{view.actor}:{batch_id}:launch"
            lanes[lane] = lanes[lane].submit(
                Start(launch_id, Fixed(launch_ns), correlation_ids=(batch_id,))
            )
            if flow is None:
                jobs[launch_id] = (lane, batch_id, True)
            else:
                compute_id = f"{view.actor}:{batch_id}:{stage}"
                jobs[launch_id] = (lane, batch_id, False)
                jobs[compute_id] = (lane, batch_id, True)
                lanes[lane] = lanes[lane].submit(
                    Start(compute_id, flow, correlation_ids=(batch_id,))
                )
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, batch_id, is_final = jobs.pop(event.activity_id)
            lanes[lane] = lanes[lane].complete(event.activity_id)
            if is_final:
                effects.append(Emit("done", (batch_id, "ok")))
        else:
            raise RuntimeError(f"unexpected attention_op event {event!r}")
        lanes[lane], command = lanes[lane].dispatch(frozenset())
        if command:
            effects.append(command)
        return ((tuple(lanes), jobs) if jobs else None), tuple(effects)

    return react


def _validate_points(points, name: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(points, list):
        raise ValueError(f"{name} must be a list of [x, ns] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in points:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not _nonneg_int(pair[0])
            or not _nonneg_int(pair[1])
        ):
            raise ValueError(f"{name} entries must be [nonneg_int, nonneg_int]")
        if parsed and (pair[0] <= parsed[-1][0] or pair[1] < parsed[-1][1]):
            raise ValueError(f"{name} must have strictly increasing x and nondecreasing ns")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def _interp(points: tuple[tuple[int, int], ...], x: int) -> Fraction:
    if not points or x == 0:
        return Fraction(0)
    if len(points) == 1:
        x0, y0 = points[0]
        return Fraction(y0) if x0 == 0 else Fraction(y0 * x, x0)
    if x <= points[0][0]:
        x0, y0 = points[0]
        return Fraction(y0) if x0 == 0 else Fraction(y0 * x, x0)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + Fraction((y1 - y0) * (x - x0), x1 - x0)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    return y1 + Fraction((y1 - y0) * (x - x1), x1 - x0)


def curve_op(ctx: Binding):
    """Empirical piecewise-linear latency curve mapped onto a shared SM flow."""
    expected = {
        "ref_sm_rate",
        "base_ns",
        "prefill_points",
        "decode_points",
        "kv_points",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["ref_sm_rate"])
        or not _nonneg_int(p["base_ns"])
        or not _pos_int(p["streams"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid curve_op parameters")

    prefill_pts = _validate_points(p["prefill_points"], "prefill_points")
    decode_pts = _validate_points(p["decode_points"], "decode_points")
    kv_pts = _validate_points(p["kv_points"], "kv_points")
    ref_rate = p["ref_sm_rate"]
    base_ns = Fraction(p["base_ns"])
    sm = ctx.resources["sm"]

    def work(batch):
        _, prefill, decode, _, _, total_kv = batch
        solo_ns = (
            base_ns
            + _interp(prefill_pts, prefill)
            + _interp(decode_pts, decode)
            + _interp(kv_pts, total_kv)
        )
        if solo_ns == 0:
            return None
        return Flow(solo_ns * ref_rate, ((sm, 1),))

    return streams(
        p["streams"],
        p["stage"],
        work,
        lambda batch: Emit("done", (batch[0], "ok")),
    )
