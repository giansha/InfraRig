"""Quantized dense GEMM / projection / dense-FFN / LM-head roofline operator."""

from __future__ import annotations

from fractions import Fraction

from infragym.assembly import Binding
from infragym.components.execution.stream import streams
from infragym.core.events import Emit

from ._common import bps, pos_int, pos_rational, roofline_flow, valid_stage


def gemm_op(ctx: Binding):
    """First-principles dense matrix multiplication roofline passing batch@1 via next."""
    expected = {
        "in_features",
        "out_features",
        "layers",
        "matrices",
        "weight_bits",
        "act_bits",
        "precision_mult",
        "mfu_bps",
        "mbu_bps",
        "token_mode",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not pos_int(p["in_features"])
        or not pos_int(p["out_features"])
        or not pos_int(p["layers"])
        or not pos_int(p["matrices"])
        or p["token_mode"] not in ("all", "prefill_only", "decode_only", "active_seqs")
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid gemm_op parameters")

    weight_bytes_per_elem = pos_rational(p["weight_bits"]) / 8
    act_bytes_per_elem = pos_rational(p["act_bits"]) / 8
    precision_mult = pos_rational(p["precision_mult"])
    mfu = bps(p["mfu_bps"])
    mbu = bps(p["mbu_bps"])

    k_dim = p["in_features"]
    n_dim = p["out_features"]
    scale = p["layers"] * p["matrices"]
    weight_bytes = scale * k_dim * n_dim * weight_bytes_per_elem
    token_mode = p["token_mode"]
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def work(batch):
        _, prefill, decode, _, active_seqs, _ = batch
        if token_mode == "all":
            tokens = prefill + decode
        elif token_mode == "prefill_only":
            tokens = prefill
        elif token_mode == "decode_only":
            tokens = decode
        else:
            tokens = active_seqs
        if tokens == 0:
            return None
        flops = Fraction(scale * 2 * tokens * k_dim * n_dim)
        act_bytes = scale * tokens * (k_dim + n_dim) * act_bytes_per_elem
        eff_compute = flops / (precision_mult * mfu)
        eff_memory = (weight_bytes + act_bytes) / mbu
        return roofline_flow(compute, memory, eff_compute, eff_memory)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
