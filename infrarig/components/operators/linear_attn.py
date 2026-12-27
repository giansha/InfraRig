"""Linear-attention / Gated DeltaNet / Mamba O(1)-state operator."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit

from ._common import (
    bps,
    calibrate_work,
    interp_1d_clamped,
    nonneg_int,
    parse_calib_phase_1d,
    parse_calib_rates,
    pos_int,
    pos_rational,
    roofline_flow,
    valid_stage,
)


def linear_attn_op(ctx: Binding):
    """Linear-attention / Gated DeltaNet / Mamba O(1)-state Roofline operator on ``batch@1``.

    Mathematical Model:
        Maintains a fixed recurrent matrix state of ``S_elems = H_v * d_k * d_v`` elements
        per sequence per layer, independent of context length. Let ``L = layers``,
        ``k_c = conv_kernel``, ``C = chunk_size``, ``W_conv = 2 * H_k * d_k + H_v * d_v``,
        ``W_act = 2 * H_k * d_k + 2 * H_v * d_v``, state bitwidth ``b_s``, and activation
        bitwidth ``b_a``:

        - Prefill compute (chunkwise parallel scan with ``C_eff = min(p, C)``):
              F_pref = L * p * (4 * S_elems + 2 * H_v * C_eff * (d_k + d_v) + 2 * k_c * W_conv)
        - Decode compute (stepwise delta-rule / SSM recurrence):
              F_dec  = L * d * (6 * S_elems + 2 * k_c * W_conv)
        - Fused SRAM kernel HBM round-trip (state read + write once per active sequence + Q/K/V/O I/O):
              B_mem  = L * (2 * B_seq * S_elems * (b_s / 8) + (p + d) * W_act * (b_a / 8))

        Divides compute by ``S_prec * MFU`` and memory by ``MBU``, or rescales separately per
        phase (``prefill``, ``decode``, or ``any``) via 1D ``calib_points`` and
        ``calibrate_work()`` (approximating mixed-batch split ``pref_seqs = B_seq`` if
        ``decode == 0`` else ``1``, and ``dec_seqs = B_seq`` if ``prefill == 0`` else
        ``max(1, B_seq - 1)``).

    Reference(s):
        - Yang et al., "Parallelizing Linear Transformers with the Delta Rule over Sequence Length"
          and Gated Delta Networks (ICLR 2025); ``fla-org/flash-linear-attention`` kernels.
        - Qwen3.5 / Qwen4 hybrid linear+full attention serving architecture.

    Applicability:
        Gated DeltaNet, Mamba/SSM, and chunkwise linear-attention layers where KV cache growth is
        replaced by fixed-shape per-sequence recurrent states; pair with ``state_pool_gate@1`` when
        modeling bounded recurrent slot pools.

    Simplifications & Omissions:
        - Folds elementwise SiLU/gating, L2 key/query normalization, decay ``exp(g)``/``beta`` scalar
          ops, and conv bias into ``MFU``/``MBU`` rather than issuing separate vector-engine passes.
        - Assumes SRAM fusion holds intermediate chunk state on chip across the intra-chunk loop
          (real kernels may spill register/shared memory for large ``d_k * d_v`` or small ``p``).
        - Under multi-token speculative verification, linear recurrence across ``k+1`` tokens has
          sequential dependencies and checkpoint rollback cost approximated here by per-token FLOPs
          and single state load/store per active sequence.
    """
    required = {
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
    optional = {"calib_points", "calib_ref_compute_rate", "calib_ref_memory_rate"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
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
    calib_pts = parse_calib_phase_1d(p.get("calib_points"))
    ref_c, ref_m = parse_calib_rates(p, require_compute=True, has_points=bool(calib_pts))
    pref_pts = calib_pts.get("prefill") or calib_pts.get("any")
    dec_pts = calib_pts.get("decode") or calib_pts.get("any")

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

    def prefill_raw(tok: int | Fraction, seqs: int | Fraction) -> tuple[Fraction, Fraction]:
        c_eff = min(tok, Fraction(chunk_size))
        flops = (
            Fraction(layers)
            * tok
            * (4 * state_elems + 2 * hv * c_eff * (dk + dv) + 2 * conv_kernel * conv_width)
        )
        state_bytes = layers * 2 * seqs * state_elems * state_bytes_per_elem
        act_bytes = layers * tok * act_width * act_bytes_per_elem
        return flops / precision_mult, state_bytes + act_bytes

    def decode_raw(tok: int | Fraction, seqs: int | Fraction) -> tuple[Fraction, Fraction]:
        flops = Fraction(layers) * tok * (6 * state_elems + 2 * conv_kernel * conv_width)
        state_bytes = layers * 2 * seqs * state_elems * state_bytes_per_elem
        act_bytes = layers * tok * act_width * act_bytes_per_elem
        return flops / precision_mult, state_bytes + act_bytes

    def work(batch):
        _, prefill, decode, _, active_seqs, _ = batch[:6]
        n_tokens = prefill + decode
        if n_tokens == 0:
            return None
        if not calib_pts:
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

        eff_c = Fraction(0)
        eff_m = Fraction(0)
        if prefill > 0:
            pref_seqs = active_seqs if decode == 0 else 1
            raw_c, raw_m = prefill_raw(prefill, pref_seqs)
            if pref_pts:
                tok_c, per_layer_ns = interp_1d_clamped(pref_pts, prefill)
                anc_seqs = Fraction(pref_seqs) * tok_c / prefill
                anc_c, anc_m = prefill_raw(tok_c, anc_seqs)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, raw_m / mbu
            eff_c += ec
            eff_m += em
        if decode > 0:
            dec_seqs = active_seqs if prefill == 0 else max(1, active_seqs - 1)
            raw_c, raw_m = decode_raw(decode, dec_seqs)
            if dec_pts:
                tok_c, per_layer_ns = interp_1d_clamped(dec_pts, decode)
                anc_seqs = Fraction(dec_seqs) * tok_c / decode
                anc_c, anc_m = decode_raw(tok_c, anc_seqs)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, raw_m / mbu
            eff_c += ec
            eff_m += em
        return roofline_flow(compute, memory, eff_c, eff_m)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
