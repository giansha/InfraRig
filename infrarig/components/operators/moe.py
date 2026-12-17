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
    """Estimate expected distinct routed experts touched by a batch via coupon-collector + skew.

    Mathematical Model:
        For ``N = num_experts`` local experts, ``K = top_k`` selections per token, ``T = tokens``,
        and skew ``s = skew_bps / 10_000 in [0, 1]``:
        - Boundary cases: returns ``0`` if ``T <= 0``, and ``K`` if ``T == 1``, ``K == N``, or
          ``skew_bps == 10_000``.
        - Uniform routing coupon-collector expectation:
              E[E_unif] = clamp( N * (1 - ((N - K) / N)^T), K, N )
          quantized to thousandths (``round(E_unif * 1000) / 1000``) for exact ``Fraction`` math.
        - Linear skew blend toward worst-case hot-expert concentration:
              E_active = (1 - s) * E[E_unif] + s * K   (returns ``E_unif`` directly when ``s == 0``).

    Reference(s):
        Classical coupon-collector occupancy applied to sparse MoE weight loading in InfraRig
        ``MODEL_LIBRARY.md``, Vidur / AIConfigurator MoE analytical estimators, DeepSeek-V3
        (arXiv:2412.19437), and Qwen3.5/Qwen4 sparse MoE serving models.

    Applicability:
        Expected memory traffic estimation when per-token router scores are unavailable (such as
        open-loop/closed-loop serving batchers); use ``expert_work`` + ``topk`` for deterministic
        per-token routed score traces.

    Simplifications & Omissions:
        - Assumes independent, identically distributed token-to-expert routing probabilities (under
          ``s == 0``) across layers and tokens rather than correlated sequential token clustering.
        - Treats ``E_unif`` via without-replacement per-token approximation ``((N - K) / N)^T`` and
          rounds to 3 decimal places for rational kernel determinism.
    """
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
    """Sparse Mixture-of-Experts + optional shared-expert Roofline operator on ``batch@1``.

    Mathematical Model:
        For total step tokens ``T = prefill + decode``, ``L = layers``, ``M = matrices_per_expert``,
        hidden width ``H``, routed intermediate ``I_moe``, shared intermediate ``I_shared``, and
        expected unique active experts ``E_active = _expected_active_experts(N, K, T, skew_bps)``:

            FLOPs      = L * M * 2 * T * H * (K * I_moe + I_shared)
            raw_c      = FLOPs / S_prec
            W_bytes    = L * M * H * (E_active * I_moe + I_shared) * (b_w / 8)
            A_bytes    = L * M * T * (K * (H + I_moe) + 1_{I_shared > 0} * (H + I_shared)) * (b_a / 8)
            raw_m      = W_bytes + A_bytes

        Uncalibrated execution divides by ``(MFU, MBU)``; when 1D ``calib_points`` are provided,
        rescales ``(raw_c, raw_m)`` via ``calibrate_work()`` anchored at ``interp_1d_clamped(..., T)``.
        When speculative decoding feeds ``T = active_seqs * (k + 1)``, ``E_active`` automatically
        captures the grouped-GEMM weight-loading amplification penalty.

    Reference(s):
        Vidur & NVIDIA AIConfigurator MoE Roofline models; Mixtral (Jiang et al., 2024),
        DeepSeek-V3 (arXiv:2412.19437), and Qwen3.5/Qwen4 sparse MoE kernels (e.g. CUTLASS/Triton
        grouped GEMM).

    Applicability:
        Single-device or TP/EP-sharded sparse MoE FFN stages driven by token-count batches without
        explicit per-token routing score matrices.

    Simplifications & Omissions:
        - Omits token-to-expert routing gate GEMM/Top-K softmax overhead and token gather/scatter
          permutation kernels unless charged in ``gemm_op`` / ``elementwise_op``.
        - Uses expected active expert count rather than skewed per-expert token padding/alignment or
          CUDA threadblock wave imbalance across uneven expert bucket sizes (absorbed into ``MFU``/
          ``MBU`` or ``calib_points``).
        - Assumes permanently active shared experts run at the same quantization precision as routed
          experts unless ``shared_intermediate_size=0`` and split into a separate ``gemm_op``.
    """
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
    """Compute exact grouped-GEMM FLOPs and HBM bytes for one EP rank from a ``routed_plan@1``.

    Mathematical Model:
        Given routed assignments ``n_e = plan.expert_load[e]`` and expert owner ``plan.placement[e]``,
        let ``loads = [n_e : plan.placement[e] == rank and n_e > 0]`` and ``T_r = sum(loads)``.
        Charges each distinct active expert's weights once per batch plus activation read+write:

            FLOPs = T_r * flops_per_token
            bytes = len(loads) * weight_bytes + 2 * T_r * plan.width

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` EP grouped-GEMM dispatch/compute formulation (``examples/moe_ep.py``).

    Applicability:
        Explicit multi-rank EP graphs connected downstream of ``topk_router@1`` where concrete
        per-token expert load imbalance is tracked.

    Simplifications & Omissions:
        - Charges scalar ``flops_per_token`` linearly without modeling micro-GEMM padding alignment
          or non-linear efficiency drops for tiny per-expert token counts.
        - Ignores dispatch/combine scatter-gather copy overhead inside device memory beyond ``2 * width``.
    """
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
    """Coarse EP rank compute stage pairing ``expert_work()`` cost with shared Roofline execution.

    Mathematical Model:
        Evaluates ``(flops, bytes) = expert_work(plan, rank, ...)`` on the rank's routed batch
        and submits ``roofline(compute, memory, flops, bytes)`` into ``streams`` FIFO device queues.
        No-op batches (``flops == 0``) acknowledge immediately in zero simulated time.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md``; refines via ``host_submit`` expansion into
        ``expert_work@1 -> host_thread@1 -> roofline_op@1``.

    Applicability:
        Multi-rank MoE workspaces where each GPU/NPU handles an explicit partition of routed experts
        without explicitly modeling host submission cycles prior to kernel dispatch.

    Simplifications & Omissions:
        Assumes zero host-thread submission serialization; expand via ``refine()`` or user
        ``@subsystem`` (``submitted_expert``) when studying CPU launch bottlenecks.
    """
    _validate_expert(ctx.params, {"rank", "flops_per_token", "weight_bytes", "streams"})
    job, ack = _projection(ctx.params)

    def work(plan):
        _, flops, traffic = job(plan)
        if not flops:
            return None
        return roofline(ctx.resources["compute"], ctx.resources["memory"], flops, traffic)

    return streams(ctx.params["streams"], "expert_gemm", work, ack)


def project(ctx: Binding):
    """Zero-time adapter translating one EP rank's ``routed_plan@1`` to ``operator_work@1``.

    Mathematical Model:
        Computes ``(batch_id, flops, bytes) = (batch_id, *expert_work(plan, rank, ...))`` and
        forwards non-zero jobs via ``launch`` while storing ``plan`` by ``batch_id``; bypasses
        downstream submission when ``flops == 0`` and reconstructs ``collective_ack@1`` on ``result``.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` multi-actor ``host_submit`` expansion contract.

    Applicability:
        Used inside user ``@subsystem`` decompositions or ``refine(expansion='host_submit')``
        between ``topk_router@1`` / exchange barriers and ``host_thread@1 -> roofline_op@1``.

    Simplifications & Omissions:
        Assumes zero projection metadata/shape-calculation CPU latency and delegates grouped-GEMM
        limitations from ``expert_work()``.
    """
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
