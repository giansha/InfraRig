"""Memory-bandwidth-bound elementwise operator (RMSNorm, RoPE, SwiGLU, Quantize)."""

from __future__ import annotations

from fractions import Fraction

from infragym.assembly import Binding
from infragym.components.execution.stream import streams
from infragym.core.events import Emit
from infragym.core.rates import Flow

from ._common import bps, pos_int, valid_stage


def elementwise_op(ctx: Binding):
    """Memory-bandwidth-bound elementwise stage forwarding batch@1 via next."""
    expected = {"bytes_per_token", "layers", "mbu_bps", "streams", "stage"}
    p = ctx.params
    if (
        p.keys() != expected
        or not pos_int(p["bytes_per_token"])
        or not pos_int(p["layers"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid elementwise_op parameters")

    mbu = bps(p["mbu_bps"])
    bytes_per_step_token = p["layers"] * p["bytes_per_token"]
    memory = ctx.resources["memory"]

    def work(batch):
        _, prefill, decode, _, _, _ = batch
        tokens = prefill + decode
        eff_memory = Fraction(tokens * bytes_per_step_token) / mbu
        return Flow(eff_memory, ((memory, 1),))

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
