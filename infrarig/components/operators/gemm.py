"""Quantized dense GEMM / projection / dense-FFN / LM-head roofline operator."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit

from ._common import (
    bps,
    calibrate_work,
    interp_1d_clamped,
    parse_calib_1d,
    parse_calib_rates,
    pos_int,
    pos_rational,
    roofline_flow,
    valid_stage,
)


def gemm_op(ctx: Binding):
    """Quantized dense GEMM / linear-projection / dense-FFN / LM-head Roofline operator.

    Mathematical Model:
        For incoming ``batch@1 = (batch_id, prefill, decode, cached, active_seqs, total_kv)``,
        selects step token count ``T`` according to ``token_mode`` (``'all' -> prefill + decode``,
        ``'prefill_only' -> prefill``, ``'decode_only' -> decode``,
        ``'active_seqs' -> active_seqs`` for end-of-sequence ``lm_head`` logits).
        Given weight/activation bitwidths ``(b_w, b_a)``, layer multiplier ``scale = L * M``,
        matrix dimensions ``(K, N)``, and precision speed multiplier ``S_prec``:

            raw_compute = (scale * 2 * K * N * T) / S_prec               [base-precision FLOP]
            raw_memory  = scale * (K * N * (b_w / 8) + T * (K + N) * (b_a / 8))   [bytes]

        Uncalibrated mode scales by basis-point efficiency ``eff_c = raw_compute / MFU``,
        ``eff_m = raw_memory / MBU``. When 1D ``calib_points`` ``[[tokens, per_layer_ns], ...]``
        and ``(calib_ref_compute_rate, calib_ref_memory_rate)`` are supplied, interpolates the
        clamped anchor ``(T_hat, y_ns)`` via ``interp_1d_clamped`` and rescales ``(raw_compute,
        raw_memory)`` by ``calibrate_work(..., L * y_ns, ...)`` before emitting ``roofline_flow``.

    Reference(s):
        - Williams et al., Roofline Model (2009); NVIDIA RTX Blackwell Whitepaper & Hopper/Blackwell
          Datasheets (Tensor Core throughput ratios & NVFP4/FP8 scaling).
        - Vidur (Agrawal et al., MLSys 2024) & NVIDIA Dynamo AIConfigurator GEMM operator modeling.

    Applicability:
        Attention QKV/O linear projections, dense SwiGLU/GELU MLPs, Mamba/GDN input/output
        projections, and vocabulary ``lm_head`` heads on unified or decoupled compute units.

    Simplifications & Omissions:
        - Assumes every layer ``L`` and matrix ``M`` reads full weights ``K * N * b_w / 8`` once
          per batch step (omits cross-step L2 weight pinning and sub-tile padding/quantization tails).
        - Omits explicit dequantize epilogue/prologue tensor-scale HBM bytes beyond effective block-
          scaled ``weight_bits`` and folds GEMM split-K / wave quantization losses into ``MFU``/``MBU``
          or empirical ``calib_points``.
        - Aggregates ``L`` homogeneous matrices into one StreamQueue submission unless decomposed into
          per-layer blocks in the user workspace.
    """
    required = {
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
    optional = {"calib_points", "calib_ref_compute_rate", "calib_ref_memory_rate"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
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
    calib_pts = parse_calib_1d(p.get("calib_points"))
    ref_c, ref_m = parse_calib_rates(p, require_compute=True, has_points=bool(calib_pts))

    k_dim = p["in_features"]
    n_dim = p["out_features"]
    layers = p["layers"]
    scale = layers * p["matrices"]
    weight_bytes = scale * k_dim * n_dim * weight_bytes_per_elem
    token_mode = p["token_mode"]
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def raw_work(tok: int | Fraction) -> tuple[Fraction, Fraction]:
        flops = Fraction(scale * 2 * k_dim * n_dim) * tok
        act_bytes = scale * tok * (k_dim + n_dim) * act_bytes_per_elem
        return flops / precision_mult, weight_bytes + act_bytes

    def work(batch):
        _, prefill, decode, _, active_seqs, _ = batch[:6]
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
        raw_c, raw_m = raw_work(tokens)
        if calib_pts:
            tok_anchor, per_layer_ns = interp_1d_clamped(calib_pts, tokens)
            anc_c, anc_m = raw_work(tok_anchor) if tok_anchor != tokens else (raw_c, raw_m)
            eff_compute, eff_memory = calibrate_work(
                raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
            )
        else:
            eff_compute = raw_c / mfu
            eff_memory = raw_m / mbu
        return roofline_flow(compute, memory, eff_compute, eff_memory)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))
