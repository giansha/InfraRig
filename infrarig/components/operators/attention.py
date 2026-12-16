"""Attention operators: fine-grained MHA/GQA/QSA and coarse hybrid-batch attention."""

from __future__ import annotations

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
    prefill: int | Fraction, cached: int | Fraction, kv_budget: int
) -> Fraction:
    """Exact sum_{i=1}^{prefill} min(cached + i, kv_budget) (or dense causal when kv_budget==0)."""
    pf = Fraction(prefill)
    cf = Fraction(cached)
    if pf == 0:
        return Fraction(0)
    if kv_budget == 0 or cf + pf <= kv_budget:
        return pf * cf + pf * (pf + 1) / 2
    if cf >= kv_budget:
        return pf * kv_budget
    below = kv_budget - cf
    above = pf - below
    return below * cf + below * (below + 1) / 2 + above * kv_budget


def gqa_attention_op(ctx: Binding):
    """MHA/GQA/Sparse/Sliding-Window/Indexer attention roofline with separate QK^T and PV precisions."""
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
        "kv_budget",
        "kv_stride",
        "calib_points",
        "calib_ref_compute_rate",
        "calib_ref_memory_rate",
    }
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not pos_int(p["num_q_heads"])
        or not pos_int(p["num_kv_heads"])
        or p["num_kv_heads"] > p["num_q_heads"]
        or not pos_int(p["head_dim"])
        or not pos_int(p["layers"])
        or not nonneg_int(p.get("kv_budget", 0))
        or not pos_int(p.get("kv_stride", 1))
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid gqa_attention_op parameters")

    kv_bytes_per_elem = pos_rational(p["kv_bits"]) / 8
    act_bytes_per_elem = pos_rational(p["act_bits"]) / 8
    qk_mult = pos_rational(p["qk_precision_mult"])
    pv_mult = pos_rational(p["pv_precision_mult"])
    mfu = bps(p["mfu_bps"])
    mbu = bps(p["mbu_bps"])
    calib_pts = parse_calib_phase_2d(p.get("calib_points"))
    ref_c, ref_m = parse_calib_rates(p, require_compute=True, has_points=bool(calib_pts))
    pref_slices = calib_pts.get("prefill") or calib_pts.get("any")
    dec_slices = calib_pts.get("decode") or calib_pts.get("any")

    hq = p["num_q_heads"]
    hkv = p["num_kv_heads"]
    dh = p["head_dim"]
    layers = p["layers"]
    kv_budget = p.get("kv_budget", 0)
    kv_stride = p.get("kv_stride", 1)
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]
    inv_prec = Fraction(1) / qk_mult + Fraction(1) / pv_mult

    def prefill_raw(q_tok: int | Fraction, cached_len: int | Fraction) -> tuple[Fraction, Fraction]:
        pairs = _bounded_prefill_pairs(q_tok, cached_len, kv_budget) / kv_stride
        raw_c = Fraction(layers * 2 * hq * dh) * pairs * inv_prec
        kv_end = Fraction(cached_len) + Fraction(q_tok)
        kv_read = min(kv_end, Fraction(kv_budget)) if kv_budget > 0 else kv_end
        kv_io = (kv_read + Fraction(q_tok)) / kv_stride
        raw_m = layers * (
            2 * hkv * dh * kv_io * kv_bytes_per_elem
            + 2 * hq * dh * Fraction(q_tok) * act_bytes_per_elem
        )
        return raw_c, raw_m

    def decode_raw(
        d_tok: int | Fraction, dec_kv: int | Fraction, dec_seqs: int | Fraction
    ) -> tuple[Fraction, Fraction]:
        df = Fraction(d_tok)
        dkv = Fraction(dec_kv)
        dseqs = Fraction(dec_seqs)
        eff_kv = min(dkv, dseqs * kv_budget) if kv_budget > 0 else dkv
        verify_mult = df / dseqs if df > dseqs else Fraction(1)
        pairs = eff_kv * verify_mult / kv_stride
        raw_c = Fraction(layers * 2 * hq * dh) * pairs * inv_prec
        kv_io = (eff_kv + df) / kv_stride
        raw_m = layers * (
            2 * hkv * dh * kv_io * kv_bytes_per_elem + 2 * hq * dh * df * act_bytes_per_elem
        )
        return raw_c, raw_m

    def work(batch):
        _, prefill, decode, cached, active_seqs, total_kv = batch
        n_tokens = prefill + decode
        if n_tokens == 0:
            return None
        if not calib_pts:
            decode_kv = total_kv - cached - prefill
            prefill_pairs = _bounded_prefill_pairs(prefill, cached, kv_budget)
            eff_decode_kv = min(decode_kv, active_seqs * kv_budget) if kv_budget > 0 else decode_kv
            if prefill == 0 and decode > active_seqs:
                verify_mult = Fraction(decode, active_seqs)
            else:
                verify_mult = Fraction(1)
            pairs = (prefill_pairs + eff_decode_kv * verify_mult) / kv_stride
            eff_compute = Fraction(layers * 2 * hq * dh) * pairs * inv_prec / mfu
            kv_read = min(total_kv, active_seqs * kv_budget) if kv_budget > 0 else total_kv
            kv_tokens_io = Fraction(kv_read + n_tokens, kv_stride)
            kv_bytes = layers * 2 * hkv * dh * kv_tokens_io * kv_bytes_per_elem
            act_bytes = layers * 2 * hq * dh * n_tokens * act_bytes_per_elem
            eff_memory = (kv_bytes + act_bytes) / mbu
            return roofline_flow(compute, memory, eff_compute, eff_memory)

        eff_c = Fraction(0)
        eff_m = Fraction(0)
        if prefill > 0:
            raw_c, raw_m = prefill_raw(prefill, cached)
            if pref_slices:
                kv_len = cached + prefill
                q_c, kv_c, per_layer_ns = interp_2d_clamped(pref_slices, prefill, kv_len)
                anc_cached = max(Fraction(0), kv_c - q_c)
                anc_c, anc_m = prefill_raw(q_c, anc_cached)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, raw_m / mbu
            eff_c += ec
            eff_m += em
        if decode > 0:
            dec_kv = max(1, total_kv - cached - prefill)
            dec_seqs = active_seqs if prefill == 0 else max(1, active_seqs - 1)
            raw_c, raw_m = decode_raw(decode, dec_kv, dec_seqs)
            if dec_slices:
                avg_kv = Fraction(dec_kv, dec_seqs)
                d_c, kv_c, per_layer_ns = interp_2d_clamped(dec_slices, decode, avg_kv)
                anc_seqs = Fraction(dec_seqs) * d_c / decode
                anc_kv = anc_seqs * kv_c
                anc_c, anc_m = decode_raw(d_c, anc_kv, anc_seqs)
                ec, em = calibrate_work(
                    raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
                )
            else:
                ec, em = raw_c / mfu, raw_m / mbu
            eff_c += ec
            eff_m += em
        return roofline_flow(compute, memory, eff_c, eff_m)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))


def _coarse_attention_flow(compute: str, memory: str, batch: tuple, params: dict) -> Flow | None:
    _, prefill, decode, cached, _, total_kv = batch
    n_tokens = prefill + decode
    decode_kv = total_kv - cached - prefill
    prefill_pairs = prefill * cached + Fraction(prefill * (prefill + 1), 2)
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
    """Coarse single-block two-regime attention + projection roofline on hybrid batches."""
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
        or not nonneg_int(p["flops_per_token"])
        or not nonneg_int(p["attention_flops_per_kv_token"])
        or not nonneg_int(p["weight_bytes"])
        or not nonneg_int(p["kv_bytes_per_token"])
        or not nonneg_int(p["launch_overhead_ns"])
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
