"""Memory-bandwidth-bound elementwise operator (RMSNorm, RoPE, SwiGLU, Quantize)."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import StreamQueue, streams
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

from ._common import (
    bps,
    calibrate_work,
    interp_1d_clamped,
    nonneg_int,
    parse_calib_1d,
    parse_calib_rates,
    pos_int,
    valid_stage,
)


def elementwise_op(ctx: Binding):
    """Memory-bandwidth-bound elementwise and micro-kernel operator on ``batch@1``.

    Mathematical Model:
        For total batch tokens ``T = prefill + decode``, layers ``L = layers``, per-layer
        memory traffic ``b_tok = bytes_per_token``, and optional per-layer fixed launch/hook
        floor ``t_fix = fixed_ns >= 0`` (default ``0``):

            raw_m = T * L * b_tok                   [bytes]
            eff_m = raw_m / MBU                     [uncalibrated]

        When ``t_fix == 0``, submits ``Flow(eff_m, ((memory, 1),))`` on a FIFO stream lane.
        When ``t_fix > 0``, executes ``Fixed(L * t_fix)`` (capturing launch-bound micro-kernels,
        quantization/permute glue, or compute-stream async communication hooks) followed in-order
        by ``Flow(eff_m, ((memory, 1),))`` on the same stream lane.

        When 1D ``calib_points`` ``[[tokens, per_layer_ns], ...]`` and ``calib_ref_memory_rate``
        are provided, interpolates anchored solo time ``(T_hat, y_ns)`` via ``interp_1d_clamped``
        and rescales ``raw_m`` via ``calibrate_work()`` with zero compute demand.

    Reference(s):
        Memory-bound Roofline limit (Williams et al., 2009); InfraRig ``MODEL_LIBRARY.md``
        (models RMSNorm, RoPE, residual add, SiLU*gate, dynamic FP8 quantization, EP glue, and
        compute-stream async RDMA dispatch/combine hooks).

    Applicability:
        Fused or unfused bandwidth-bound and launch-latency-bound non-matmul stages contending on
        device HBM/GDDR or NPU/TPU vector pipelines.

    Simplifications & Omissions:
        - Assumes zero compute-engine occupancy on unified GPUs (omits arithmetic bottlenecks for
          transcendental functions like ``exp``/``rsqrt``/``sin``/``cos`` on low-SFU hardware).
        - Models fixed micro-kernel launch/hook floors via additive ``Fixed(L * fixed_ns)`` per
          batch rather than individual kernel-by-kernel CUDA launch queues.
    """
    required = {"bytes_per_token", "layers", "mbu_bps", "streams", "stage"}
    optional = {"fixed_ns", "calib_points", "calib_ref_memory_rate"}
    p = ctx.params
    fixed_ns = p.get("fixed_ns", 0)
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not pos_int(p["bytes_per_token"])
        or not pos_int(p["layers"])
        or not nonneg_int(fixed_ns)
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid elementwise_op parameters")

    mbu = bps(p["mbu_bps"])
    calib_pts = parse_calib_1d(p.get("calib_points"))
    _, ref_m = parse_calib_rates(p, require_compute=False, has_points=bool(calib_pts))
    layers = p["layers"]
    bytes_per_step_token = layers * p["bytes_per_token"]
    memory = ctx.resources["memory"]
    total_fixed = layers * fixed_ns
    n_streams = p["streams"]
    stage = p["stage"]

    def _flow_for(batch) -> Flow | None:
        _, prefill, decode, _, _, _ = batch[:6]
        tokens = prefill + decode
        if tokens == 0:
            return None
        raw_m = Fraction(tokens * bytes_per_step_token)
        if calib_pts:
            tok_anchor, per_layer_ns = interp_1d_clamped(calib_pts, tokens)
            anc_m = tok_anchor * bytes_per_step_token
            _, eff_memory = calibrate_work(
                Fraction(0), raw_m, Fraction(0), anc_m, layers * per_layer_ns, 0, ref_m
            )
        else:
            eff_memory = raw_m / mbu
        return Flow(eff_memory, ((memory, 1),))

    if total_fixed == 0:
        return streams(n_streams, stage, _flow_for, lambda batch: Emit("next", batch))

    def react(state, event, view):
        lanes, jobs = state or ((StreamQueue(),) * n_streams, {})
        lanes, jobs = list(lanes), dict(jobs)
        effects = []
        if isinstance(event, Message):
            batch = event.payload
            flow = _flow_for(batch)
            if flow is None:
                return state, (Emit("next", batch),)
            lane = min(
                range(n_streams),
                key=lambda i: len(lanes[i].pending) + (lanes[i].active is not None),
            )
            fix_id = f"{view.actor}:{batch[0]}:{stage}_fixed"
            mem_id = f"{view.actor}:{batch[0]}:{stage}"
            jobs[fix_id] = (lane, batch, False)
            jobs[mem_id] = (lane, batch, True)
            lanes[lane] = lanes[lane].submit(Start(fix_id, Fixed(total_fixed), correlation_ids=(batch[0],)))
            lanes[lane] = lanes[lane].submit(Start(mem_id, flow, correlation_ids=(batch[0],)))
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, batch, is_final = jobs.pop(event.activity_id)
            lanes[lane] = lanes[lane].complete(event.activity_id)
            if is_final:
                effects.append(Emit("next", batch))
        else:
            raise RuntimeError(f"unexpected elementwise_op event {event!r}")
        lanes[lane], cmd = lanes[lane].dispatch(frozenset())
        if cmd:
            effects.append(cmd)
        return ((tuple(lanes), jobs) if jobs else None), tuple(effects)

    return react
