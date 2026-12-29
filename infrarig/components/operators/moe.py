"""Sparse MoE operators: grouped MoE roofline, routed expert stage, and work projection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import StreamQueue, streams
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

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
        - Boundary cases: returns ``0`` if ``T <= 0``, and ``K`` if ``T <= 1``, ``K == N``, or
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
    if tokens <= 1 or top_k == num_experts or skew_bps == BPS_SCALE:
        return Fraction(top_k)
    p_miss = (num_experts - top_k) / num_experts
    unif = num_experts * (1.0 - math.pow(p_miss, float(tokens)))
    unif_frac = Fraction(round(unif * 1000), 1000)
    unif_frac = max(Fraction(top_k), min(Fraction(num_experts), unif_frac))
    if skew_bps == 0:
        return unif_frac
    skew = Fraction(skew_bps, BPS_SCALE)
    return (1 - skew) * unif_frac + skew * top_k


def _parse_pos_rate(value, label: str) -> Fraction:
    """Parse a positive rational rate or weight (positive int, ``'p/q'`` str, or positive Fraction)."""
    if isinstance(value, Fraction):
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value!r}")
        return value
    try:
        return pos_rational(value)
    except ValueError as exc:
        raise ValueError(f"invalid {label}: {value!r}") from exc


def _parse_opt_pos_rate(value, label: str) -> Fraction | None:
    if value is None:
        return None
    return _parse_pos_rate(value, label)


def _sector_round_up(bytes_val: Fraction, sector_bytes: int) -> Fraction:
    """Round a non-negative byte quantity up to the next integer multiple of ``sector_bytes``."""
    if sector_bytes <= 0 or bytes_val <= 0:
        return bytes_val
    return Fraction(math.ceil(bytes_val / sector_bytes) * sector_bytes)


def grouped_moe_op(ctx: Binding):
    """Sparse Mixture-of-Experts + optional shared-expert Roofline operator on ``batch@1``.

    Mathematical Model:
        For total step tokens ``T = prefill + decode``, ``L = layers``, ``M = matrices_per_expert``,
        hidden width ``H``, routed intermediate ``I_moe``, shared intermediate ``I_shared``,
        optional sector granularity ``S_sec = sector_bytes`` (``>= 0`` B), and optional synchronous
        EP hot-rank amplification ``sigma_strag = straggler_factor >= 1`` (default ``1``):

            T_routed   = T * sigma_strag
            E_active   = min(N, T_routed * K, _expected_active_experts(N, K, T_routed, skew_bps))
            FLOPs      = L * M * 2 * H * (T_routed * K * I_moe + T * I_shared)
            raw_c      = FLOPs / S_prec
            W_bytes    = L * M * H * (E_active * I_moe + I_shared) * (b_w / 8)
            A_shared   = L * M * T * 1_{I_shared > 0} * (H + I_shared) * (b_a / 8)
            If S_sec == 0:
                A_routed = L * M * T_routed * K * (H + I_moe) * (b_a / 8)
            If S_sec > 0 and T_routed > 0:
                exp_act_b = M * ((T_routed * K) / E_active) * (H + I_moe) * (b_a / 8)
                A_routed  = ceil(exp_act_b / S_sec) * S_sec * E_active * L
            raw_m      = W_bytes + A_routed + A_shared

        Only the routed-expert branch scales by ``sigma_strag``; DP-replicated shared experts
        remain at ``1x`` local ``T``. Uncalibrated execution divides by ``(MFU, MBU)``; when 1D
        ``calib_points`` are provided, rescales ``(raw_c, raw_m)`` via ``calibrate_work()``
        anchored at the hot rank's effective routed load ``interp_1d_clamped(..., T_routed)``
        (evaluated without double-multiplying ``sigma_strag`` on the unskewed calibration anchor).
        When ``straggler_factor == 1``, reduces identically to the unskewed formulation.
        Safely unpacks ``batch[:6]`` and forwards the full incoming ``batch@1`` tuple unchanged.

    Reference(s):
        Vidur MoE Roofline analytical estimators; GPGPU-Sim ``abstract_hardware_model.cc``
        (sector-aligned global memory transaction rounding); Mixtral (Jiang et al., 2024),
        DeepSeek-V3 (arXiv:2412.19437), and EPLB synchronous EP straggler load imbalance.

    Applicability:
        Single-device or TP/EP-sharded sparse MoE FFN stages driven by token-count batches without
        explicit per-token routing score matrices, across GPU, NPU, and TPU device models, including
        synchronous EP hot-rank bottleneck sweeps.

    Simplifications & Omissions:
        - Omits token-to-expert routing gate GEMM/Top-K softmax overhead and token gather/scatter
          permutation kernels unless charged in ``gemm_op`` / ``elementwise_op``.
        - Applies sector rounding to the expected per-expert activation slice rather than concrete
          per-bucket token histograms; weight loading assumes full contiguous expert tiles.
        - Applies a single scalar ``straggler_factor`` to routed token volume rather than
          simulating per-rank expert histograms.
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
    optional = {
        "calib_points",
        "calib_ref_compute_rate",
        "calib_ref_memory_rate",
        "sector_bytes",
        "straggler_factor",
    }
    p = ctx.params
    sector_bytes = p.get("sector_bytes", 0)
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
        or not nonneg_int(sector_bytes)
    ):
        raise ValueError("invalid grouped_moe_op parameters")

    straggler_factor = _parse_pos_rate(p.get("straggler_factor", 1), "straggler_factor")
    if straggler_factor < 1:
        raise ValueError(f"straggler_factor must be >= 1, got {p.get('straggler_factor')!r}")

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
    matrices = p["matrices_per_expert"]
    scale = layers * matrices
    compute, memory = ctx.resources["compute"], ctx.resources["memory"]

    def raw_work(tok: int | Fraction, *, apply_straggler: bool = True) -> tuple[Fraction, Fraction]:
        t_local = Fraction(tok)
        t_routed = t_local * straggler_factor if apply_straggler else t_local
        active_experts = min(
            Fraction(num_experts),
            t_routed * top_k,
            _expected_active_experts(num_experts, top_k, t_routed, skew_bps),
        )
        flops = Fraction(scale * 2 * hidden) * (
            t_routed * top_k * moe_inter + t_local * shared_inter
        )
        weight_bytes = (
            scale * hidden * (active_experts * moe_inter + shared_inter) * weight_bytes_per_elem
        )
        shared_act_bytes = (
            scale * t_local * (hidden + shared_inter) * act_bytes_per_elem
            if shared_inter
            else Fraction(0)
        )
        if sector_bytes > 0 and t_routed > 0:
            exp_act_b = (
                Fraction(matrices)
                * ((t_routed * top_k) / active_experts)
                * (hidden + moe_inter)
                * act_bytes_per_elem
            )
            routed_act_bytes = _sector_round_up(exp_act_b, sector_bytes) * active_experts * layers
        else:
            routed_act_bytes = (
                scale * t_routed * top_k * (hidden + moe_inter) * act_bytes_per_elem
            )
        return flops / precision_mult, weight_bytes + routed_act_bytes + shared_act_bytes

    def work(batch):
        _, prefill, decode, _, _, _ = batch[:6]
        tokens = prefill + decode
        if tokens == 0:
            return None
        raw_c, raw_m = raw_work(tokens)
        if calib_pts:
            t_routed = Fraction(tokens) * straggler_factor
            tok_anchor, per_layer_ns = interp_1d_clamped(calib_pts, t_routed)
            anc_c, anc_m = (
                raw_work(tok_anchor, apply_straggler=False)
                if (tok_anchor != tokens or straggler_factor != 1)
                else (raw_c, raw_m)
            )
            eff_compute, eff_memory = calibrate_work(
                raw_c, raw_m, anc_c, anc_m, layers * per_layer_ns, ref_c, ref_m
            )
        else:
            eff_compute = raw_c / mfu
            eff_memory = raw_m / mbu
        return roofline_flow(compute, memory, eff_compute, eff_memory)

    return streams(p["streams"], p["stage"], work, lambda batch: Emit("next", batch))


@dataclass(frozen=True, slots=True)
class _ExpertCacheState:
    lanes: tuple[StreamQueue, ...]
    jobs: dict[str, tuple[int, tuple, str]]
    steps: int = 0
    total_expert_fetches: Fraction = Fraction(0)
    total_expert_misses: Fraction = Fraction(0)
    total_h2d_bytes: Fraction = Fraction(0)
    resident_slots: Fraction = Fraction(0)


def _expert_cache_hit_rate(
    *,
    num_experts: int,
    cache_slots: int | Fraction,
    active_experts: Fraction,
    routing_skew_bps: int,
    is_prefill: bool,
    prefill_hit_bps: int | None,
    decode_hit_bps: int | None,
) -> Fraction:
    occ = Fraction(cache_slots)
    if occ >= num_experts:
        return Fraction(1)
    if occ <= 0:
        return Fraction(0)
    if is_prefill and prefill_hit_bps is not None:
        return Fraction(prefill_hit_bps, BPS_SCALE)
    if (not is_prefill) and decode_hit_bps is not None:
        return Fraction(decode_hit_bps, BPS_SCALE)
    f_res = occ / num_experts
    if routing_skew_bps == 0 or active_experts <= 0:
        return f_res
    skew = Fraction(routing_skew_bps, BPS_SCALE)
    fit_factor = min(Fraction(1), occ / active_experts)
    return min(Fraction(1), f_res + (Fraction(1) - f_res) * skew * fit_factor)


def expert_cache_op(ctx: Binding):
    """Host/device hybrid MoE expert LRU cache & transfer stage on ``batch@1``.

    Mathematical Model:
        For step batch ``(batch_id, prefill, decode, cached, active_seqs, total_kv_tokens, ...)``
        (unpacking ``batch[:6]`` and forwarding ``batch`` intact) with active tokens
        ``T = prefill + decode``, total routed experts per layer ``N = num_experts``,
        activated experts per token ``K = top_k``, cache capacity ``S = cache_slots in [0, N]``,
        MoE layer count ``L = layers``, per-expert weight size ``B_e = expert_weight_bytes``,
        and routing skew ``s = routing_skew_bps / 10_000``:

        1. Expected unique routed experts touched per layer via coupon-collector + skew:
               E_active = _expected_active_experts(N, K, T, routing_skew_bps).
        2. Occupied slot count ``S_occ`` and effective cache hit rate ``h in [0, 1]``:
           - Stateless (``stateful_warmup=False``, default): ``S_occ = S``.
           - Stateful (``stateful_warmup=True``): tracks exact rational ``resident_slots``
             initialized to ``initial_resident_slots in [0, S]`` with ``S_occ = min(S, resident_slots)``.
           - Hit rate:
               h = 1                                             if S_occ >= N
               h = 0                                             if S_occ <= 0
               h = prefill_hit_bps / 10_000                      if prefill > 0 and override given
               h = decode_hit_bps / 10_000                       if prefill == 0 and override given
               h = f_res + (1 - f_res) * s * min(1, S_occ / E_active)   otherwise, f_res = S_occ / N.
           - Per-layer misses ``m = E_active * (1 - h)`` advance stateful occupancy:
               cold_fill      = min(m, max(0, S - S_occ))
               resident_slots = min(S, S_occ + m)
        3. Transfer volume, staging overhead, and rate-capped flow isolation:
               E_miss_total   = L * m
               transfer_bytes = E_miss_total * B_e
               overhead_ns    = E_miss_total * miss_overhead_ns
           Steady-state rate ceiling combines optional explicit ``max_rate`` and Little's Law
           cap ``max_inflight_bytes / link_latency_ns`` via ``min`` (rejecting partial pairs).
           During stateful warming when ``cold_max_rate`` is set and ``cold_fill > 0``:
               cold_cap      = cold_max_rate * (m / cold_fill)
               effective_cap = min(steady_cap, cold_cap)   (or cold_cap when steady_cap is None).
           Submits ``Flow(transfer_bytes, ((link, 1),), weight=flow_weight, max_rate=effective_cap)``,
           ensuring transfer time is at least ``max(transfer_bytes / C_link, cold_bytes / cold_max_rate)``
           while allowing weighted foreground demand vs. background prefetch isolation on ``link``.

    Reference(s):
        gem5 ``src/mem/cache/mshr_queue.cc`` (``demandReserve`` foreground/prefetch isolation);
        SimGrid ``src/kernel/lmm/maxmin.cpp`` (weighted max-min fairness with per-flow caps);
        InfraRig ``MODEL_LIBRARY.md`` analytical hybrid MoE offloading model.

    Applicability:
        Single- or multi-stream hybrid MoE offloading pipelines on ``batch@1`` (serial or
        overlapped with compute via ``batch_fork@1`` + ``batch_join@1``) across GPU, NPU, and TPU
        models, including cold-to-warm page-in transitions and foreground/prefetch link contention.

    Simplifications & Omissions:
        - Models expected occupancy ``resident_slots`` and hit rate per step rather than simulating
          a discrete per-expert LRU eviction table over concrete token routing IDs.
        - Uses a single scalar ``cold_max_rate`` for first-time cold slot fills; once
          ``resident_slots >= cache_slots``, ``cold_max_rate`` no longer constrains transfers.
    """
    required = {
        "num_experts",
        "top_k",
        "cache_slots",
        "expert_weight_bytes",
        "layers",
        "routing_skew_bps",
        "miss_overhead_ns",
        "streams",
        "stage",
    }
    optional = {
        "prefill_hit_bps",
        "decode_hit_bps",
        "stateful_warmup",
        "initial_resident_slots",
        "cold_max_rate",
        "max_rate",
        "max_inflight_bytes",
        "link_latency_ns",
        "flow_weight",
    }
    p = ctx.params
    stateful_warmup = p.get("stateful_warmup", False)
    initial_resident_slots = p.get("initial_resident_slots", 0)
    max_inflight_bytes = p.get("max_inflight_bytes", 0)
    link_latency_ns = p.get("link_latency_ns", 0)
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not pos_int(p["num_experts"])
        or not pos_int(p["top_k"])
        or p["top_k"] > p["num_experts"]
        or not nonneg_int(p["cache_slots"])
        or p["cache_slots"] > p["num_experts"]
        or not pos_int(p["expert_weight_bytes"])
        or not pos_int(p["layers"])
        or not nonneg_int(p["miss_overhead_ns"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
        or type(stateful_warmup) is not bool
        or not nonneg_int(initial_resident_slots)
        or initial_resident_slots > p["cache_slots"]
        or not nonneg_int(max_inflight_bytes)
        or not nonneg_int(link_latency_ns)
        or (max_inflight_bytes > 0) != (link_latency_ns > 0)
    ):
        raise ValueError("invalid expert_cache_op parameters")

    bps(p["routing_skew_bps"], allow_zero=True)
    prefill_hit = p.get("prefill_hit_bps")
    decode_hit = p.get("decode_hit_bps")
    if prefill_hit is not None:
        bps(prefill_hit, allow_zero=True)
    if decode_hit is not None:
        bps(decode_hit, allow_zero=True)

    cold_max_rate = _parse_opt_pos_rate(p.get("cold_max_rate"), "cold_max_rate")
    explicit_max_rate = _parse_opt_pos_rate(p.get("max_rate"), "max_rate")
    little_cap = (
        Fraction(max_inflight_bytes, link_latency_ns) if max_inflight_bytes > 0 else None
    )
    if explicit_max_rate is not None and little_cap is not None:
        steady_cap: Fraction | None = min(explicit_max_rate, little_cap)
    else:
        steady_cap = explicit_max_rate if explicit_max_rate is not None else little_cap
    flow_weight = _parse_pos_rate(p.get("flow_weight", 1), "flow_weight")

    num_experts = p["num_experts"]
    top_k = p["top_k"]
    cache_slots = p["cache_slots"]
    expert_weight_bytes = p["expert_weight_bytes"]
    layers = p["layers"]
    routing_skew_bps = p["routing_skew_bps"]
    miss_overhead_ns = p["miss_overhead_ns"]
    count = p["streams"]
    stage = p["stage"]
    overhead_stage = f"{stage}_miss_oh"
    link = ctx.resources["link"]
    init_resident = Fraction(initial_resident_slots) if stateful_warmup else Fraction(cache_slots)

    def react(state: _ExpertCacheState | None, event, view):
        cur = state or _ExpertCacheState(
            lanes=(StreamQueue(),) * count, jobs={}, resident_slots=init_resident
        )
        lanes = list(cur.lanes)
        jobs = dict(cur.jobs)
        steps = cur.steps
        total_fetches = cur.total_expert_fetches
        total_misses = cur.total_expert_misses
        total_bytes = cur.total_h2d_bytes
        resident_slots = cur.resident_slots
        effects = []

        if isinstance(event, Message) and event.port == "work":
            batch = event.payload
            batch_id, prefill, decode, _, _, _ = batch[:6]
            tokens = prefill + decode
            if tokens == 0:
                return cur, (Emit("next", batch),)

            s_occ = (
                min(Fraction(cache_slots), cur.resident_slots)
                if stateful_warmup
                else Fraction(cache_slots)
            )
            active = _expected_active_experts(num_experts, top_k, tokens, routing_skew_bps)
            hit_rate = _expert_cache_hit_rate(
                num_experts=num_experts,
                cache_slots=s_occ,
                active_experts=active,
                routing_skew_bps=routing_skew_bps,
                is_prefill=prefill > 0,
                prefill_hit_bps=prefill_hit,
                decode_hit_bps=decode_hit,
            )
            miss_per_layer = active * (Fraction(1) - hit_rate)
            if stateful_warmup:
                cold_fill = min(miss_per_layer, max(Fraction(0), Fraction(cache_slots) - s_occ))
                resident_slots = min(Fraction(cache_slots), s_occ + miss_per_layer)
            else:
                cold_fill = Fraction(0)

            step_fetches = layers * active
            step_misses = layers * miss_per_layer
            step_bytes = step_misses * expert_weight_bytes
            step_oh_ns = step_misses * miss_overhead_ns

            effective_cap = steady_cap
            if cold_max_rate is not None and cold_fill > 0:
                cold_cap = cold_max_rate * (miss_per_layer / cold_fill)
                effective_cap = cold_cap if effective_cap is None else min(effective_cap, cold_cap)

            steps += 1
            total_fetches += step_fetches
            total_misses += step_misses
            total_bytes += step_bytes

            next_state = _ExpertCacheState(
                lanes=tuple(lanes),
                jobs=jobs,
                steps=steps,
                total_expert_fetches=total_fetches,
                total_expert_misses=total_misses,
                total_h2d_bytes=total_bytes,
                resident_slots=resident_slots,
            )
            if step_bytes == 0 and step_oh_ns == 0:
                return next_state, (Emit("next", batch),)

            lane = min(
                range(count),
                key=lambda i: len(lanes[i].pending) + (lanes[i].active is not None),
            )
            flow_spec = Flow(step_bytes, ((link, 1),), weight=flow_weight, max_rate=effective_cap)
            if step_oh_ns > 0 and step_bytes > 0:
                oh_name = f"{view.actor}:{batch_id}:{overhead_stage}"
                xfer_name = f"{view.actor}:{batch_id}:{stage}"
                jobs[oh_name] = (lane, batch, "oh")
                jobs[xfer_name] = (lane, batch, "xfer")
                lanes[lane] = lanes[lane].submit(
                    Start(oh_name, Fixed(step_oh_ns), correlation_ids=(batch_id,))
                )
                lanes[lane] = lanes[lane].submit(
                    Start(
                        xfer_name,
                        flow_spec,
                        dependencies=(oh_name,),
                        correlation_ids=(batch_id,),
                    )
                )
            elif step_bytes > 0:
                xfer_name = f"{view.actor}:{batch_id}:{stage}"
                jobs[xfer_name] = (lane, batch, "xfer")
                lanes[lane] = lanes[lane].submit(
                    Start(xfer_name, flow_spec, correlation_ids=(batch_id,))
                )
            else:
                oh_name = f"{view.actor}:{batch_id}:{overhead_stage}"
                jobs[oh_name] = (lane, batch, "xfer")
                lanes[lane] = lanes[lane].submit(
                    Start(oh_name, Fixed(step_oh_ns), correlation_ids=(batch_id,))
                )
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, batch, phase = jobs.pop(event.activity_id)
            lanes[lane] = lanes[lane].complete(event.activity_id)
            if phase == "xfer":
                effects.append(Emit("next", batch))
        else:
            raise RuntimeError(f"unexpected expert_cache_op event {event!r}")

        ready = (
            frozenset((event.activity_id,))
            if isinstance(event, Finished) and event.outcome == "COMPLETED"
            else frozenset()
        )
        lanes[lane], command = lanes[lane].dispatch(ready)
        if command:
            effects.append(command)
        return (
            _ExpertCacheState(
                lanes=tuple(lanes),
                jobs=jobs,
                steps=steps,
                total_expert_fetches=total_fetches,
                total_expert_misses=total_misses,
                total_h2d_bytes=total_bytes,
                resident_slots=resident_slots,
            ),
            tuple(effects),
        )

    return react


def expert_cache_report(state: _ExpertCacheState | None, params: dict) -> dict:
    """Verify all expert cache transfers drained and summarize fetch/miss/hit/warmup statistics."""
    stateful = bool(params.get("stateful_warmup", False))
    cache_slots = Fraction(params.get("cache_slots", 0))
    if state is None:
        report: dict[str, object] = {
            "steps": 0,
            "total_expert_fetches": Fraction(0),
            "total_expert_misses": Fraction(0),
            "effective_hit_rate": Fraction(1),
            "total_h2d_bytes": Fraction(0),
        }
        if stateful:
            init_res = Fraction(params.get("initial_resident_slots", 0))
            report["final_resident_slots"] = init_res
            report["warmup_complete"] = init_res >= cache_slots
        return report
    if state.jobs or any(not lane.idle for lane in state.lanes):
        raise RuntimeError("expert_cache_op did not drain")
    eff_hit = (
        Fraction(1) - (state.total_expert_misses / state.total_expert_fetches)
        if state.total_expert_fetches > 0
        else Fraction(1)
    )
    report = {
        "steps": state.steps,
        "total_expert_fetches": state.total_expert_fetches,
        "total_expert_misses": state.total_expert_misses,
        "effective_hit_rate": eff_hit,
        "total_h2d_bytes": state.total_h2d_bytes,
    }
    if stateful:
        report["final_resident_slots"] = state.resident_slots
        report["warmup_complete"] = state.resident_slots >= cache_slots
    return report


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
