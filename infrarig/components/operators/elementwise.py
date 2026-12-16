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
    """Memory-bandwidth-bound elementwise stage forwarding batch@1 via next."""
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
        _, prefill, decode, _, _, _ = batch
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
