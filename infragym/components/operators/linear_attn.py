"""Linear-attention / Gated DeltaNet / Mamba O(1)-state operator."""

from __future__ import annotations

from fractions import Fraction

from infragym.assembly import Binding
from infragym.components.execution.stream import streams
from infragym.core.events import Emit

from ._common import bps, nonneg_int, pos_int, pos_rational, roofline_flow, valid_stage


def linear_attn_op(ctx: Binding):
    """Gated DeltaNet / Mamba operator with O(1) recurrent state HBM round-trip."""
    expected = {
        "num_k_heads",
        "num_v_heads",
        "key_head_dim",
        "value_head_dim",
        "layers",
        "chunk_size",
        "state_bits",
        "act_bits",
        "conv_kernel",
        "precision_mult",
        "mfu_bps",
        "mbu_bps",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not pos_int(p["num_k_heads"])
        or not pos_int(p["num_v_heads"])
        or not pos_int(p["key_head_dim"])
        or not pos_int(p["value_head_dim"])
        or not pos_int(p["layers"])
        or not pos_int(p["chunk_size"])
        or not nonneg_int(p["conv_kernel"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid linear_attn_op parameters")

    state_bytes_per_elem = pos_rational(p["state_bits"]) / 8
    act_bytes_per_elem = pos_rational(p["act_bits"]) / 8
    precision_mult = pos_rational(p["precision_mult"])
    mfu = bps(p["mfu_bps"])
    mbu = bps(p["mbu_bps"])

    hk = p["num_k_heads"]
    hv = p["num_v_heads"]
    dk = p["key_head_dim"]
    dv = p["value_head_dim"]
    layers = p["layers"]
    chunk_size = p["chunk_size"]
    conv_kernel = p["conv_kernel"]
    state_elems = hv * dk * dv
    conv_width = 2 * hk * dk + hv * dv
    act_width = 2 * hk * dk + 2 * hv * dv
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def work(batch):
        _, prefill, decode, _, active_seqs, _ = batch
        n_tokens = prefill + decode
        dec_flops = decode * 6 * state_elems
        c_eff = min(prefill, chunk_size) if prefill > 0 else 0
        pref_flops = prefill * (4 * state_elems + 2 * hv * c_eff * (dk + dv))
        conv_flops = n_tokens * 2 * conv_kernel * conv_width
        flops = Fraction(layers * (dec_flops + pref_flops + conv_flops))
        state_bytes = layers * 2 * active_seqs * state_elems * state_bytes_per_elem
        act_bytes = layers * n_tokens * act_width * act_bytes_per_elem
        eff_compute = flops / (precision_mult * mfu)
        eff_memory = (state_bytes + act_bytes) / mbu
        return roofline_flow(compute, memory, eff_compute, eff_memory)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
