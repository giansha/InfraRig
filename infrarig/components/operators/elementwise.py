"""Memory-bandwidth-bound elementwise operator (RMSNorm, RoPE, SwiGLU, Quantize)."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit
from infrarig.core.rates import Flow

from ._common import (
    bps,
    calibrate_work,
    interp_1d_clamped,
    parse_calib_1d,
    parse_calib_rates,
    pos_int,
    valid_stage,
)


def elementwise_op(ctx: Binding):
    """Pure memory-bandwidth-bound elementwise and normalization operator on ``batch@1``.

    Mathematical Model:
        For total batch tokens ``T = prefill + decode``, layers ``L = layers``, and per-layer
        memory traffic ``b_tok = bytes_per_token``:

            raw_m = T * L * b_tok                   [bytes]
            eff_m = raw_m / MBU                     [uncalibrated]

        When 1D ``calib_points`` ``[[tokens, per_layer_ns], ...]`` and ``calib_ref_memory_rate``
        are provided, interpolates anchored solo time ``(T_hat, y_ns)`` via ``interp_1d_clamped``
        and rescales ``raw_m`` via ``calibrate_work()`` with zero compute demand, emitting
        ``Flow(eff_m, ((memory, 1),))``.

    Reference(s):
        Memory-bound Roofline limit (Williams et al., 2009); InfraRig ``MODEL_LIBRARY.md``
        (models RMSNorm, RoPE, residual add, SiLU*gate, and dynamic quantization epilogues).

    Applicability:
        Fused or unfused bandwidth-bound non-matmul stages contending on device HBM/GDDR
        or NPU/TPU vector pipelines (when mapped separately in ``DevicePorts``).

    Simplifications & Omissions:
        - Assumes zero compute-engine occupancy on unified GPUs (omits arithmetic bottlenecks for
          transcendental functions like ``exp``/``rsqrt``/``sin``/``cos`` on low-SFU hardware).
        - Aggregates all elementwise ops per layer into constant ``bytes_per_token``, ignoring
          inter-kernel fusion changes across frameworks (e.g., fused AllReduce+RMSNorm).
    """
    required = {"bytes_per_token", "layers", "mbu_bps", "streams", "stage"}
    optional = {"calib_points", "calib_ref_memory_rate"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not pos_int(p["bytes_per_token"])
        or not pos_int(p["layers"])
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

    def work(batch):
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

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
