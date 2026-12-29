"""Attention operators: fine-grained MHA/GQA/QSA and coarse hybrid-batch attention."""

from __future__ import annotations

import math
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import StreamQueue, streams
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

from ._common import (
    bps,
    calibrate_work,
    interp_2d_clamped,
    nonneg_int,
    parse_calib_phase_2d,
    parse_calib_rates,
    pos_int,
    pos_rational,
    roofline_flow,
    valid_stage,
)


def _bounded_prefill_pairs(
    prefill: int | Fraction, cached: int | Fraction, kv_budget: int | Fraction
) -> Fraction:
    """Compute exact causal query-key token interactions under dense or bounded attention.

    Mathematical Model:
        Evaluates ``sum_{i=1}^{p} min(c + i, B_kv)`` for ``p = prefill``, ``c = cached``, and
        effective attention window/sparse budget ``B_kv = kv_budget`` (exact rational closed form):
        - If ``p == 0``: ``0``.
        - If ``B_kv == 0`` or ``c + p <= B_kv``: ``p * c + p * (p + 1) / 2`` (full causal trapezoid).
        - If ``c >= B_kv``: ``p * B_kv`` (every query saturates the KV budget).
        - Otherwise split at ``b = floor(B_kv - c)`` (for integer ``p, c``; ``B_kv - c`` for
          fractional calibration anchors): ``b * c + b * (b + 1) / 2 + (p - b) * B_kv``.

    Reference(s):
        Exact triangular summation for causal self-attention (FlashAttention-2, Dao 2023) extended
        to sliding-window / Top-K bounded KV attention (e.g., SWA, DSA/QSA) and rational
        block-sparse tile-union budgets.

    Applicability:
        Chunked or full prefill steps with optional cached prefix offset ``c`` and per-query
        or tile-union KV attendance ceiling ``B_kv``.

    Simplifications & Omissions:
        - Counts mathematical attention pairs rather than flash-tiling block rounding (queries near
          the diagonal in a Br x Bc tile still load/compute partial tile padding in hardware).
    """
    pf = Fraction(prefill)
    cf = Fraction(cached)
    bf = Fraction(kv_budget)
    if pf == 0:
        return Fraction(0)
    if bf == 0 or cf + pf <= bf:
        return pf * cf + pf * (pf + 1) / 2
    if cf >= bf:
        return pf * bf
    below = (
        Fraction(math.floor(bf - cf)) if (pf.denominator == 1 and cf.denominator == 1) else bf - cf
    )
    above = pf - below
    return below * cf + below * (below + 1) / 2 + above * bf


def _resolve_prefill_slices(
    batch: tuple,
    prefill: int,
    cached: int,
    decode: int,
    active_seqs: int,
    mode: str,
) -> tuple[tuple[int, int], ...]:
    """Resolve per-request ``(p_i, c_i)`` prefill slices from a 7-tuple batch or mode."""
    if prefill <= 0:
        return ()
    if len(batch) == 7 and batch[6]:
        return tuple((p_i, c_i) for p_i, c_i in batch[6])
    if mode == "balanced":
        pref_seqs = active_seqs if decode == 0 else 1
        if pref_seqs > 1:
            out: list[tuple[int, int]] = []
            for i in range(pref_seqs):
                p_i = prefill // pref_seqs + (1 if i < prefill % pref_seqs else 0)
                c_i = cached // pref_seqs + (1 if i < cached % pref_seqs else 0)
                if p_i > 0:
                    out.append((p_i, c_i))
            return tuple(out)
    return ((prefill, cached),)


def gqa_attention_op(ctx: Binding):
    """MHA / GQA / MLA / Sliding-Window / Sparse / Score-Only Indexer Roofline with split QK^T & PV precisions.

    Mathematical Model:
        For ``batch@1 = (id, p, d, c, B_seq, S_kv[, prefill_slices])``, ``L = layers``, query heads
        ``H_q``, KV heads ``H_kv``, Q/K head dimension ``d_h = head_dim``, optional value head
        dimension ``d_v = v_head_dim`` if ``v_head_dim > 0`` else ``d_h``, optional single-tensor
        compressed KV cache flag ``shared_kv_latent in {False, True}`` (for matrix-absorbed MLA
        where one latent tensor of width ``d_h`` serves both K and V reads/writes), KV budget
        ``B_kv = kv_budget``, KV compression stride ``sigma = kv_stride``, ``include_pv in {True, False}``,
        prefill block-sparse tile-union amplification ``u = tile_union_factor >= 1``, precision
        multipliers ``(S_QK, S_PV)``, bitwidths ``(b_kv, b_a)``, optional sparse-indexer Top-K
        selection budget ``k = topk_select_budget >= 0``, optional sparse KV gather utilization
        ``sparse_gather_mbu_bps in {0} U [1, 10000]``, optional sparse KV sector alignment
        ``sector_bytes >= 0``, and ``multi_req_prefill_mode in {'aggregate', 'balanced'}``:

        - Effective prefill KV budget: ``B_pref = B_kv * u`` when ``B_kv > 0`` else ``0``.
        - Per-request prefill slice resolution (when ``p > 0``):
          - If ``batch@1`` carries a 7th-element ``prefill_slices = ((p_i, c_i), ...)``:
            ``P_pref = sum_i _bounded_prefill_pairs(p_i, c_i, B_pref) / sigma`` and
            ``pref_kv_read = sum_i (min(c_i + p_i, B_pref) if B_pref > 0 else c_i + p_i)``.
          - Else if ``multi_req_prefill_mode == 'balanced'`` and ``B_pref_seqs > 1``
            (``B_pref_seqs = B_seq`` if ``d == 0`` else ``1``): partitions ``p`` and ``c`` into
            balanced integer slices ``(p_i, c_i)`` and sums identically per slice.
          - Else (``'aggregate'``): single-slice ``_bounded_prefill_pairs(p, c, B_pref) / sigma``
            and ``pref_kv_read = min(c + p, B_pref_seqs * B_pref)`` (if ``B_pref > 0`` else ``c + p``).
        - Decode KV scan: ``K_dec = S_kv - c - p``; bounded per-seq effective KV
          ``K_eff = min(K_dec, B_dec * B_kv)`` (if ``B_kv > 0`` else ``K_dec``).
          Under pure-decode speculative verification (``d > B_seq``, ``p == 0`` uncalibrated or decode
          phase), ``verify_mult = max(1, d / B_dec)`` scales compute pairs ``P_dec = K_eff * verify_mult / sigma``
          while KV cache bytes are read once per sequence tile.
        - Precision & dimension factors controlled by ``include_pv``, ``v_head_dim``, and
          ``shared_kv_latent``:
          - Effective compute dimension per pair:
            ``d_comp = d_h / S_QK + (d_v / S_PV if include_pv else 0)``.
          - Effective KV cache width per token/head:
            ``d_kv = d_h`` when ``shared_kv_latent`` or ``not include_pv``, else ``d_h + d_v``.
          - Effective activation width (Q + O when ``include_pv`` else Q):
            ``d_act = (d_h + d_v)`` if ``include_pv`` else ``d_h``.
        - Sparse KV read sector alignment (active when ``B_kv > 0`` and ``sector_bytes > 0``):
          Let ``tok_kv_b = H_kv * d_kv * (b_kv / 8)`` [bytes/token/layer]. Amplifies
          sparse KV read bytes by ``sector_factor = ceil(tok_kv_b / sector_bytes) * sector_bytes / tok_kv_b``
          while leaving sequential KV writes, activations, and Top-K buffer traffic unamplified.
        - Optional sparse-indexer Top-K page-selection phase (active only when ``include_pv = False``
          and ``k = topk_select_budget > 0``), modeling the generic ``O((L / sigma) * log2(k))``
          selection cost of compressed sparse indexers with no hardware-specific constants:
          - Let ``pairs_scored = P_pref + P_dec`` and ``c_log = ceil(log2(max(2, k)))``.
          - Score-buffer memory traffic per layer writes and scans ``pairs_scored`` scores at
            ``b_a / 8`` bytes/score and reads selected 32-bit indices
            ``n_sel = sum_i min(P_pref_i, p_i * k) + d * min(K_eff / (B_dec * sigma), k)`` (4 B/index):
                topk_mem_bytes = L * (2 * pairs_scored * (b_a / 8) + 4 * n_sel)
          - Comparison/selection compute (1 base-precision FLOP-equivalent per comparison):
                topk_compute_ops = L * pairs_scored * c_log
        - Total compute work (base-precision equivalent FLOPs):
              raw_c = L * 2 * H_q * d_comp * (P_pref + P_dec) + topk_compute_ops
        - Total memory bytes (KV read + new KV write + Q[/O] activations + optional Top-K traffic):
              kv_read       = pref_kv_read + K_eff
              kv_read_bytes = L * H_kv * d_kv * (kv_read / sigma) * (b_kv / 8) * sector_factor
              kv_wr_bytes   = L * H_kv * d_kv * (n_tokens / sigma) * (b_kv / 8)
              act_bytes     = L * H_q * d_act * n_tokens * (b_a / 8)
              other_bytes   = kv_wr_bytes + act_bytes + topk_mem_bytes
          When ``kv_budget > 0`` and ``sparse_gather_mbu_bps > 0``, sparse KV reads are divided by
          ``MBU_sparse = sparse_gather_mbu_bps / 10_000`` while sequential KV writes, activations,
          and Top-K buffer traffic are divided by ``MBU = mbu_bps / 10_000``; otherwise all bytes
          share ``MBU``.

        Uncalibrated runs divide by ``(MFU, MBU[, MBU_sparse])``. With 2D ``calib_points``
        ``[['prefill'|'decode'|'any', tokens, kv_len, per_layer_ns], ...]``, separates prefill
        (anchored at ``(p, c + p)``) and decode (anchored at ``(d, avg_dec_kv)`` where
        ``dec_seqs = B_seq`` if ``p == 0`` else ``max(1, B_seq - 1)``), rescaling each calibrated
        phase via ``calibrate_work()`` and falling back to ``(MFU, MBU[, MBU_sparse])`` for any
        uncalibrated phase.

    Reference(s):
        - Vaswani et al. (2017); Ainslie et al. GQA (arXiv:2305.13245); Dao FlashAttention-2/3.
        - FlashInfer / NVIDIA AIConfigurator ``context_attention`` & ``generation_attention``.
        - GPGPU-Sim ``abstract_hardware_model.cc`` sector transaction rounding for sparse gathers.
        - Vidur multi-request prefill decomposition & sparse compressed key-scoring indexers.

    Applicability:
        MHA, GQA, MQA, asymmetric or matrix-absorbed MLA (``v_head_dim``, ``shared_kv_latent=True``),
        sliding-window/Top-K sparse attention (with optional tile-union amplification,
        sector alignment, and distinct gather MBU), and score-only sparse indexers (``include_pv=False``,
        ``kv_stride>=1``, optional ``topk_select_budget>0``) during cold prefill, prefix-cached
        chunked prefill, multi-request mixed batches, decode, and speculative verification.

    Simplifications & Omissions:
        - Omits non-GEMM transcendental/SFU work (``exp``, online softmax max/sum rescaling, RoPE
          if not in ``elementwise_op``) and paged KV page-table indirection / irregular GQA split-KV
          reduction overheads beyond the optional scalar ``sparse_gather_mbu_bps`` and ``sector_bytes``.
        - Approximates Top-K selection via ``pairs_scored * ceil(log2(max(2, k)))`` scalar
          comparison-equivalent ops and a single score-buffer write+scan pass rather than modeling
          warp-level radix histograms, bitonic sort networks, or fused online score-to-TopK kernels.
        - Assumes dense-tile KV sharing across all ``verify_mult`` draft query tokens in a batch without
          tree-mask causal sparsity overhead within the draft block.
        - Applies ``tile_union_factor`` as a constant scalar multiplier to prefill ``kv_budget`` rather
          than simulating query-dependent block overlap distributions.
        - In mixed prefill+decode batches without 7-tuple ``prefill_slices``, ``'aggregate'`` treats
          all prefill tokens as one sequence and ``'balanced'`` splits uniformly across ``B_pref_seqs``.
    """
    required = {
        "num_q_heads",
        "num_kv_heads",
        "head_dim",
        "layers",
        "kv_bits",
        "act_bits",
        "qk_precision_mult",
        "pv_precision_mult",
        "mfu_bps",
        "mbu_bps",
        "streams",
        "stage",
    }
    optional = {
        "v_head_dim",
        "shared_kv_latent",
        "kv_budget",
        "kv_stride",
        "include_pv",
        "tile_union_factor",
        "topk_select_budget",
        "sparse_gather_mbu_bps",
        "sector_bytes",
        "multi_req_prefill_mode",
        "calib_points",
        "calib_ref_compute_rate",
        "calib_ref_memory_rate",
    }
    p = ctx.params
    v_head_dim = p.get("v_head_dim", 0)
    shared_kv_latent = p.get("shared_kv_latent", False)
    topk_budget = p.get("topk_select_budget", 0)
    sparse_mbu_bps = p.get("sparse_gather_mbu_bps", 0)
    sector_bytes = p.get("sector_bytes", 0)
    multi_req_mode = p.get("multi_req_prefill_mode", "aggregate")
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not pos_int(p["num_q_heads"])
        or not pos_int(p["num_kv_heads"])
        or p["num_kv_heads"] > p["num_q_heads"]
        or not pos_int(p["head_dim"])
        or not nonneg_int(v_head_dim)
        or type(shared_kv_latent) is not bool
        or not pos_int(p["layers"])
        or not nonneg_int(p.get("kv_budget", 0))
        or not pos_int(p.get("kv_stride", 1))
        or type(p.get("include_pv", True)) is not bool
        or not nonneg_int(topk_budget)
        or not nonneg_int(sparse_mbu_bps)
        or (sparse_mbu_bps != 0 and not (1 <= sparse_mbu_bps <= 10_000))
        or not nonneg_int(sector_bytes)
        or multi_req_mode not in ("aggregate", "balanced")
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid gqa_attention_op parameters")

    kv_bytes_per_elem = pos_rational(p["kv_bits"]) / 8
    act_bytes_per_elem = pos_rational(p["act_bits"]) / 8
    qk_mult = pos_rational(p["qk_precision_mult"])
    pv_mult = pos_rational(p["pv_precision_mult"])
    include_pv = p.get("include_pv", True)
    tile_union = pos_rational(p.get("tile_union_factor", 1))
    if tile_union < 1:
        raise ValueError("tile_union_factor must be >= 1")
    mfu = bps(p["mfu_bps"])
    mbu = bps(p["mbu_bps"])
    sparse_mbu = bps(sparse_mbu_bps) if sparse_mbu_bps > 0 else None
    calib_pts = parse_calib_phase_2d(p.get("calib_points"))
    ref_c, ref_m = parse_calib_rates(p, require_compute=True, has_points=bool(calib_pts))
    pref_slices = calib_pts.get("prefill") or calib_pts.get("any")
    dec_slices = calib_pts.get("decode") or calib_pts.get("any")

    hq = p["num_q_heads"]
    hkv = p["num_kv_heads"]
    dh = p["head_dim"]
    dv = v_head_dim if v_head_dim > 0 else dh
    layers = p["layers"]
    kv_budget = p.get("kv_budget", 0)
    kv_stride = p.get("kv_stride", 1)
    pref_budget = Fraction(kv_budget) * tile_union if kv_budget > 0 else Fraction(0)
    use_topk = (not include_pv) and topk_budget > 0
    topk_log2 = math.ceil(math.log2(max(2, topk_budget))) if use_topk else 0
    use_sparse_mbu = kv_budget > 0 and sparse_mbu is not None
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]
    compute_dim_eff = Fraction(dh) / qk_mult + (Fraction(dv) / pv_mult if include_pv else Fraction(0))
    kv_dim_total = dh if (shared_kv_latent or not include_pv) else (dh + dv)
    act_dim_total = (dh + dv) if include_pv else dh
    tok_kv_b = hkv * kv_dim_total * kv_bytes_per_elem
    if sector_bytes > 0 and kv_budget > 0 and tok_kv_b > 0:
        sector_factor = Fraction(math.ceil(tok_kv_b / sector_bytes) * sector_bytes) / tok_kv_b
    else:
        sector_factor = Fraction(1)

    def topk_overhead(
        pairs_scored: Fraction, selected_indices: Fraction
    ) -> tuple[Fraction, Fraction]:
        if not use_topk or pairs_scored == 0:
            return Fraction(0), Fraction(0)
        tk_c = Fraction(layers) * pairs_scored * topk_log2
        tk_m = Fraction(layers) * (
            2 * pairs_scored * act_bytes_per_elem + 4 * selected_indices
        )
        return tk_c, tk_m

    def mem_effective(kv_read_bytes: Fraction, other_bytes: Fraction) -> Fraction:
        if use_sparse_mbu:
            assert sparse_mbu is not None
            return kv_read_bytes / sparse_mbu + other_bytes / mbu
        return (kv_read_bytes + other_bytes) / mbu

    def prefill_parts(
        q_tok: int | Fraction, cached_len: int | Fraction
    ) -> tuple[Fraction, Fraction, Fraction]:
        qf = Fraction(q_tok)
        pairs = _bounded_prefill_pairs(q_tok, cached_len, pref_budget) / kv_stride
        raw_c = Fraction(layers * 2 * hq) * compute_dim_eff * pairs
        kv_end = Fraction(cached_len) + qf
        kv_read = min(kv_end, pref_budget) if pref_budget > 0 else kv_end
        kv_read_b = (
            layers * hkv * kv_dim_total * (kv_read / kv_stride) * kv_bytes_per_elem * sector_factor
        )
        other_b = (
            layers * hkv * kv_dim_total * (qf / kv_stride) * kv_bytes_per_elem
            + layers * hq * act_dim_total * qf * act_bytes_per_elem
        )
        if use_topk and qf > 0:
            sel_idx = min(pairs, qf * topk_budget)
            tk_c, tk_m = topk_overhead(pairs, sel_idx)
            raw_c += tk_c
            other_b += tk_m
        return raw_c, kv_read_b, other_b

    def decode_parts(
        d_tok: int | Fraction, dec_kv: int | Fraction, dec_seqs: int | Fraction
    ) -> tuple[Fraction, Fraction, Fraction]:
        df = Fraction(d_tok)
        dkv = Fraction(dec_kv)
        dseqs = Fraction(dec_seqs)
        eff_kv = min(dkv, dseqs * kv_budget) if kv_budget > 0 else dkv
        verify_mult = df / dseqs if df > dseqs else Fraction(1)
        pairs = eff_kv * verify_mult / kv_stride
        raw_c = Fraction(layers * 2 * hq) * compute_dim_eff * pairs
        kv_read_b = (
            layers * hkv * kv_dim_total * (eff_kv / kv_stride) * kv_bytes_per_elem * sector_factor
        )
        other_b = (
            layers * hkv * kv_dim_total * (df / kv_stride) * kv_bytes_per_elem
            + layers * hq * act_dim_total * df * act_bytes_per_elem
        )
        if use_topk and df > 0 and dseqs > 0:
            per_q_scores = eff_kv / (dseqs * kv_stride)
            sel_idx = df * min(per_q_scores, Fraction(topk_budget))
            tk_c, tk_m = topk_overhead(pairs, sel_idx)
            raw_c += tk_c
            other_b += tk_m
        return raw_c, kv_read_b, other_b

    def work(batch):
        _, prefill, decode, cached, active_seqs, total_kv = batch[:6]
        n_tokens = prefill + decode
        if n_tokens == 0:
            return None
        has_slices = len(batch) == 7 and bool(batch[6])
        p_slices = _resolve_prefill_slices(batch, prefill, cached, decode, active_seqs, multi_req_mode)
        if not calib_pts:
            decode_kv = total_kv - cached - prefill
            if p_slices:
                if has_slices or (multi_req_mode == "balanced" and len(p_slices) > 1):
                    prefill_pairs = sum(
                        (_bounded_prefill_pairs(p_i, c_i, pref_budget) for p_i, c_i in p_slices),
                        Fraction(0),
                    )
                    pref_kv_read = sum(
                        (
                            min(Fraction(c_i + p_i), pref_budget)
                            if pref_budget > 0
                            else Fraction(c_i + p_i)
                        )
                        for p_i, c_i in p_slices
                    )
                else:
                    prefill_pairs = _bounded_prefill_pairs(prefill, cached, pref_budget)
                    pref_seqs = active_seqs if decode == 0 else 1
                    pref_kv_end = Fraction(cached + prefill)
                    pref_kv_read = (
                        min(pref_kv_end, pref_seqs * pref_budget)
                        if pref_budget > 0
                        else pref_kv_end
                    )
            else:
                prefill_pairs = Fraction(0)
                pref_kv_read = Fraction(0)
            dec_seqs = active_seqs if prefill == 0 else max(1, active_seqs - 1)
            eff_decode_kv = (
                min(Fraction(decode_kv), Fraction(dec_seqs * kv_budget))
                if (decode > 0 and kv_budget > 0)
                else Fraction(decode_kv)
            )
            if prefill == 0 and decode > active_seqs:
                verify_mult = Fraction(decode, active_seqs)
            else:
                verify_mult = Fraction(1)
            pairs = (prefill_pairs + eff_decode_kv * verify_mult) / kv_stride
            raw_compute = Fraction(layers * 2 * hq) * compute_dim_eff * pairs
            kv_read = pref_kv_read + eff_decode_kv
            kv_read_bytes = (
                layers
                * hkv
                * kv_dim_total
                * (kv_read / kv_stride)
                * kv_bytes_per_elem
                * sector_factor
            )
            kv_write_bytes = (
                layers * hkv * kv_dim_total * (Fraction(n_tokens) / kv_stride) * kv_bytes_per_elem
            )
            act_bytes = layers * hq * act_dim_total * n_tokens * act_bytes_per_elem
            other_bytes = kv_write_bytes + act_bytes
            if use_topk:
                pref_sel = sum(
                    (
                        min(
                            _bounded_prefill_pairs(p_i, c_i, pref_budget) / kv_stride,
                            Fraction(p_i * topk_budget),
                        )
                        for p_i, c_i in p_slices
                    ),
                    Fraction(0),
                )
                dec_sel = (
                    Fraction(decode)
                    * min(eff_decode_kv / (dec_seqs * kv_stride), Fraction(topk_budget))
                    if (decode > 0 and dec_seqs > 0)
                    else Fraction(0)
                )
                tk_c, tk_m = topk_overhead(pairs, pref_sel + dec_sel)
                raw_compute += tk_c
                other_bytes += tk_m
            eff_compute = raw_compute / mfu
            eff_memory = mem_effective(kv_read_bytes, other_bytes)
            return roofline_flow(compute, memory, eff_compute, eff_memory)

        eff_c = Fraction(0)
        eff_m = Fraction(0)
        if prefill > 0:
            raw_c = Fraction(0)
            kv_read_b = Fraction(0)
            other_b = Fraction(0)
            for p_i, c_i in p_slices:
                sc, skr, sob = prefill_parts(p_i, c_i)
                raw_c += sc
                kv_read_b += skr
                other_b += sob
            raw_m = kv_read_b + other_b
            if pref_slices:
                kv_len = cached + prefill
                q_c, kv_c, per_layer_ns = interp_2d_clamped(pref_slices, prefill, kv_len)
                anc_cached = max(Fraction(0), kv_c - q_c)
                anc_c, anc_kr, anc_ob = prefill_parts(q_c, anc_cached)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_kr + anc_ob, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, mem_effective(kv_read_b, other_b)
            eff_c += ec
            eff_m += em
        if decode > 0:
            dec_kv = max(1, total_kv - cached - prefill)
            dec_seqs = active_seqs if prefill == 0 else max(1, active_seqs - 1)
            raw_c, kv_read_b, other_b = decode_parts(decode, dec_kv, dec_seqs)
            raw_m = kv_read_b + other_b
            if dec_slices:
                avg_kv = Fraction(dec_kv, dec_seqs)
                d_c, kv_c, per_layer_ns = interp_2d_clamped(dec_slices, decode, avg_kv)
                anc_seqs = Fraction(dec_seqs) * d_c / decode
                anc_kv = anc_seqs * kv_c
                anc_c, anc_kr, anc_ob = decode_parts(d_c, anc_kv, anc_seqs)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_kr + anc_ob, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, mem_effective(kv_read_b, other_b)
            eff_c += ec
            eff_m += em
        return roofline_flow(compute, memory, eff_c, eff_m)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))


def _coarse_attention_flow(compute: str, memory: str, batch: tuple, params: dict) -> Flow | None:
    _, prefill, decode, cached, active_seqs, total_kv = batch[:6]
    n_tokens = prefill + decode
    decode_kv = total_kv - cached - prefill
    mode = params.get("multi_req_prefill_mode", "aggregate")
    p_slices = _resolve_prefill_slices(batch, prefill, cached, decode, active_seqs, mode)
    prefill_pairs = sum(
        (p_i * c_i + Fraction(p_i * (p_i + 1), 2) for p_i, c_i in p_slices),
        Fraction(0),
    )
    flops = n_tokens * params["flops_per_token"] + params["attention_flops_per_kv_token"] * (
        decode_kv + prefill_pairs
    )
    traffic = params["weight_bytes"] + (total_kv + n_tokens) * params["kv_bytes_per_token"]
    if flops > 0:
        return Flow(flops, ((compute, 1), (memory, Fraction(traffic, flops))))
    if traffic > 0:
        return Flow(traffic, ((memory, 1),))
    return None


def attention_op(ctx: Binding):
    """Coarse single-block hybrid-batch projection + two-regime attention Roofline model.

    Mathematical Model:
        Given ``batch@1 = (batch_id, p, d, c, B_seq, S_kv[, prefill_slices])`` with ``n = p + d``,
        ``decode_kv = S_kv - c - p``, and ``multi_req_prefill_mode in {'aggregate', 'balanced'}``:

            prefill_pairs = sum_i (p_i * c_i + p_i * (p_i + 1) / 2)
            FLOPs         = n * flops_per_token + attention_flops_per_kv_token * (decode_kv + prefill_pairs)
            traffic       = weight_bytes + (S_kv + n) * kv_bytes_per_token

        where ``(p_i, c_i)`` comes from the 7th-element ``prefill_slices`` when present, a balanced
        integer partition across ``B_pref_seqs`` when ``multi_req_prefill_mode == 'balanced'``, or
        the single aggregate slice ``(p, c)`` otherwise. Emits ``Flow(FLOPs, ((compute, 1),
        (memory, traffic / FLOPs)))`` (or pure memory flow if ``FLOPs == 0``), optionally preceded
        on the same FIFO stream lane by ``Fixed(launch_overhead_ns)``.

    Reference(s):
        Coarse two-phase Transformer Roofline (Williams et al., 2009; vLLM/Sarathi-Serve hybrid batch
        cost model; ``INFERENCE_SIMULATION_PRINCIPLES.md``).

    Applicability:
        Coarse whole-step serving analysis (batching, chunked prefill, preemption sweeps) before decomposing
        a forward pass into fine-grained projection, attention, MoE, and elementwise blocks.

    Simplifications & Omissions:
        - Aggregates FFN/projection and attention weights into one step-level ``weight_bytes`` read and one
          combined ``Flow``, hiding intra-step phase shifts (compute-bound projections vs memory-bound decode).
        - Does not adjust per-step active weights for sparse MoE routing amplification (``E_active``),
          quantized precision ratios, sparse KV budgets, or speculative verification KV tile reuse.
    """
    required = {
        "flops_per_token",
        "attention_flops_per_kv_token",
        "weight_bytes",
        "kv_bytes_per_token",
        "launch_overhead_ns",
        "streams",
        "stage",
    }
    optional = {"multi_req_prefill_mode"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not nonneg_int(p["flops_per_token"])
        or not nonneg_int(p["attention_flops_per_kv_token"])
        or not nonneg_int(p["weight_bytes"])
        or not nonneg_int(p["kv_bytes_per_token"])
        or not nonneg_int(p["launch_overhead_ns"])
        or p.get("multi_req_prefill_mode", "aggregate") not in ("aggregate", "balanced")
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
        or p["stage"] == "launch"
    ):
        raise ValueError("invalid attention_op parameters")

    compute, memory = ctx.resources["compute"], ctx.resources["memory"]
    launch_ns = p["launch_overhead_ns"]
    count = p["streams"]
    stage = p["stage"]

    if launch_ns == 0:
        return streams(
            count,
            stage,
            lambda batch: _coarse_attention_flow(compute, memory, batch, p),
            lambda batch: Emit("done", (batch[0], "ok")),
        )

    def react(state, event, view):
        lanes, jobs = state or ((StreamQueue(),) * count, {})
        lanes, jobs = list(lanes), dict(jobs)
        effects = []
        if isinstance(event, Message) and event.port == "work":
            batch = event.payload
            batch_id = batch[0]
            flow = _coarse_attention_flow(compute, memory, batch, p)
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
