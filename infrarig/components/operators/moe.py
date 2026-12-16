"""Sparse MoE operators: grouped MoE roofline, routed expert stage, and work projection."""

from __future__ import annotations

import math
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit

from ._common import (
    BPS_SCALE,
    bps,
    calibrate_work,
    interp_1d_clamped,
    nonneg_int,
    parse_calib_1d,
    parse_calib_rates,
    pos_int,
    pos_rational,
    roofline_flow,
    valid_stage,
)
from .roofline import roofline


def _expected_active_experts(
    num_experts: int, top_k: int, tokens: int | Fraction, skew_bps: int
) -> Fraction:
    """Coupon-collector expected unique active experts with skew interpolation."""
    if tokens <= 0:
        return Fraction(0)
    if tokens == 1 or top_k == num_experts or skew_bps == BPS_SCALE:
        return Fraction(top_k)
    p_miss = (num_experts - top_k) / num_experts
    unif = num_experts * (1.0 - math.pow(p_miss, float(tokens)))
    unif_frac = Fraction(round(unif * 1000), 1000)
    unif_frac = max(Fraction(top_k), min(Fraction(num_experts), unif_frac))
    if skew_bps == 0:
        return unif_frac
    skew = Fraction(skew_bps, BPS_SCALE)
    return (1 - skew) * unif_frac + skew * top_k


def grouped_moe_op(ctx: Binding):
    """Sparse MoE + shared-expert roofline with coupon-collector occupancy and skew."""
    required = {
        "hidden_size",
        "moe_intermediate_size",
        "num_experts",
        "top_k",
        "shared_intermediate_size",
        "matrices_per_expert",
        "layers",
        "weight_bits",
        "act_bits",
        "routing_skew_bps",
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
        or not pos_int(p["hidden_size"])
        or not pos_int(p["moe_intermediate_size"])
        or not pos_int(p["num_experts"])
        or not pos_int(p["top_k"])
        or p["top_k"] > p["num_experts"]
        or not nonneg_int(p["shared_intermediate_size"])
        or not pos_int(p["matrices_per_expert"])
        or not pos_int(p["layers"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid grouped_moe_op parameters")

    weight_bytes_per_elem = pos_rational(p["weight_bits"]) / 8
    act_bytes_per_elem = pos_rational(p["act_bits"]) / 8
    precision_mult = pos_rational(p["precision_mult"])
    mfu = bps(p["mfu_bps"])
    mbu = bps(p["mbu_bps"])
    bps(p["routing_skew_bps"], allow_zero=True)
    calib_pts = parse_calib_1d(p.get("calib_points"))
    ref_c, ref_m = parse_calib_rates(p, require_compute=True, has_points=bool(calib_pts))

    hidden = p["hidden_size"]
    moe_inter = p["moe_intermediate_size"]
    shared_inter = p["shared_intermediate_size"]
    num_experts = p["num_experts"]
    top_k = p["top_k"]
    skew_bps = p["routing_skew_bps"]
    layers = p["layers"]
    scale = layers * p["matrices_per_expert"]
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def raw_work(tok: int | Fraction) -> tuple[Fraction, Fraction]:
        active_experts = _expected_active_experts(num_experts, top_k, tok, skew_bps)
        flops = Fraction(scale * 2 * hidden * (top_k * moe_inter + shared_inter)) * tok
        weight_bytes = (
            scale * hidden * (active_experts * moe_inter + shared_inter) * weight_bytes_per_elem
        )
        act_bytes = (
            scale
            * tok
            * (top_k * (hidden + moe_inter) + (hidden + shared_inter if shared_inter else 0))
            * act_bytes_per_elem
        )
        return flops / precision_mult, weight_bytes + act_bytes

    def work(batch):
        _, prefill, decode, _, _, _ = batch
        tokens = prefill + decode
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


def expert_work(plan, rank, *, flops_per_token, weight_bytes):
    """Grouped execution. Charge weights once per active expert in this batch."""
    loads = [n for r, n in zip(plan.placement, plan.expert_load) if rank == r and n]
    tokens = sum(loads)
    return tokens * flops_per_token, len(loads) * weight_bytes + 2 * tokens * plan.width


def _projection(params):
    rank = params["rank"]

    def job(plan):
        if plan.phase != "dispatch":
            raise ValueError("expert work needs dispatch phase")
        if rank >= len(plan.traffic):
            raise ValueError("unknown compute rank")
        cost = expert_work(
            plan,
            rank,
            flops_per_token=params["flops_per_token"],
            weight_bytes=params["weight_bytes"],
        )
        return (plan.batch_id, *cost)

    def ack(plan):
        return Emit("done", (plan, "expert_gemm", rank, rank))

    return job, ack


def _validate_expert(params, keys):
    if (
        params.keys() != keys
        or any(type(v) is not int or v < 0 for v in params.values())
        or not params["flops_per_token"]
        or not params.get("streams", 1)
    ):
        raise ValueError("invalid expert parameters")


def expert_stage(ctx: Binding):
    _validate_expert(ctx.params, {"rank", "flops_per_token", "weight_bytes", "streams"})
    job, ack = _projection(ctx.params)

    def work(plan):
        _, flops, traffic = job(plan)
        if not flops:
            return None
        return roofline(ctx.resources["compute"], ctx.resources["memory"], flops, traffic)

    return streams(ctx.params["streams"], "expert_gemm", work, ack)


def project(ctx: Binding):
    """Translate one rank of a routed_plan@1 to operator_work@1, retaining the receipt."""
    _validate_expert(ctx.params, {"rank", "flops_per_token", "weight_bytes"})
    job, ack = _projection(ctx.params)

    def react(state, event, view):
        pending = dict(state or {})
        if event.port == "work":
            plan = event.payload
            workload = job(plan)
            if not workload[1]:
                return pending, (ack(plan),)
            if plan.batch_id in pending:
                raise ValueError("duplicate expert batch")
            pending[plan.batch_id] = plan
            return pending, (Emit("launch", workload),)
        plan = pending.pop(event.payload[0], None)
        if plan is None or job(plan) != event.payload:
            raise ValueError("unmatched expert result")
        return pending, (ack(plan),)

    return react
