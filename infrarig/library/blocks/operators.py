"""Operator-level block builders (GEMM, Attention, Linear Attn, MoE, Elementwise, Roofline)."""

from infrarig.library.workspace import Block


def roofline_op(compute, memory, *, streams=1, stage="compute"):
    """Build a ``roofline_op@1`` executing ``(id, FLOP, B)`` on shared ``compute``/``memory`` flows.

    Isolated duration follows ``max(FLOP / P_c, B / P_m)``. Full formulation and assumptions live in
    ``infrarig.components.operators.roofline.roofline_op`` and ``MODEL_LIBRARY.md``.
    """
    return Block(
        "roofline_op@1", dict(streams=streams, stage=stage), {"compute": compute, "memory": memory}
    )


def expert_stage(compute, memory, *, rank, flops_per_token, weight_bytes, streams=1):
    """Build a coarse EP rank ``expert_stage@1`` billing active-expert weights + token FLOPs.

    Expands to ``expert_work -> host_thread -> roofline_op`` via ``refine()``. Full math and
    omissions live in ``infrarig.components.operators.moe.expert_stage``.
    """
    return Block(
        "expert_stage@1",
        dict(
            rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes, streams=streams
        ),
        {"compute": compute, "memory": memory},
    )


def expert_work(*, rank, flops_per_token, weight_bytes):
    """Build an ``expert_work@1`` adapter converting ``routed_plan@1`` to ``operator_work@1``.

    See ``infrarig.components.operators.moe.project`` and ``expert_work``.
    """
    return Block(
        "expert_work@1", dict(rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes)
    )


def attention_op(
    compute,
    memory,
    *,
    flops_per_token,
    attention_flops_per_kv_token,
    weight_bytes,
    kv_bytes_per_token,
    launch_overhead_ns=0,
    multi_req_prefill_mode="aggregate",
    streams=1,
    stage="attention",
):
    """Build a coarse single-block hybrid ``attention_op@1`` Roofline + launch overhead actor.

    Models quadratic prefill + linear KV decode scan on ``batch@1`` (supporting 7-tuple
    ``prefill_slices`` and optional ``multi_req_prefill_mode='balanced'``); full equations and coarse
    aggregation limits live in ``infrarig.components.operators.attention.attention_op``.
    """
    params = dict(
        flops_per_token=flops_per_token,
        attention_flops_per_kv_token=attention_flops_per_kv_token,
        weight_bytes=weight_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        launch_overhead_ns=launch_overhead_ns,
        streams=streams,
        stage=stage,
    )
    if multi_req_prefill_mode != "aggregate":
        params["multi_req_prefill_mode"] = multi_req_prefill_mode
    return Block(
        "attention_op@1",
        params,
        {"compute": compute, "memory": memory},
    )


def curve_op(
    compute,
    *,
    ref_compute_rate,
    base_ns=0,
    prefill_points=(),
    decode_points=(),
    kv_points=(),
    streams=1,
    stage="compute",
):
    """Build a ``curve_op@1`` additive piecewise-linear LUT proxy mapped onto ``compute`` [FLOP/ns].

    Intended for black-box baselines; interpolation rules, linear extrapolation caveats, and
    coupled-contention omissions live in ``infrarig.components.operators.curves.curve_op``.
    """
    return Block(
        "curve_op@1",
        dict(
            ref_compute_rate=ref_compute_rate,
            base_ns=base_ns,
            prefill_points=[list(pair) for pair in prefill_points],
            decode_points=[list(pair) for pair in decode_points],
            kv_points=[list(pair) for pair in kv_points],
            streams=streams,
            stage=stage,
        ),
        {"compute": compute},
    )


def _attach_calib(
    params: dict,
    calib_points,
    calib_ref_memory_rate: int,
    calib_ref_compute_rate: int | None = None,
) -> dict:
    pts = [list(row) for row in calib_points]
    if pts:
        params["calib_points"] = pts
        if calib_ref_compute_rate is not None:
            params["calib_ref_compute_rate"] = calib_ref_compute_rate
        params["calib_ref_memory_rate"] = calib_ref_memory_rate
    return params


def gemm_op(
    compute,
    memory,
    *,
    in_features,
    out_features,
    layers=1,
    matrices=1,
    weight_bits=16,
    act_bits=16,
    precision_mult=1,
    mfu_bps=10_000,
    mbu_bps=10_000,
    token_mode="all",
    streams=1,
    stage="gemm",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    """Build a quantized dense ``gemm_op@1`` Roofline (or CSV-calibrated Flow) operator on ``batch@1``.

    Bitwidths and ``precision_mult`` accept ints or exact ``'p/q'`` rationals; ``calib_points``
    takes optional 1D ``[[tokens, per_layer_ns], ...]``. Full equations, references, and omitted
    effects live in ``infrarig.components.operators.gemm.gemm_op`` and ``MODEL_LIBRARY.md``.
    """
    return Block(
        "gemm_op@1",
        _attach_calib(
            dict(
                in_features=in_features,
                out_features=out_features,
                layers=layers,
                matrices=matrices,
                weight_bits=weight_bits,
                act_bits=act_bits,
                precision_mult=precision_mult,
                mfu_bps=mfu_bps,
                mbu_bps=mbu_bps,
                token_mode=token_mode,
                streams=streams,
                stage=stage,
            ),
            calib_points,
            calib_ref_memory_rate,
            calib_ref_compute_rate,
        ),
        {"compute": compute, "memory": memory},
    )


def gqa_attention_op(
    compute,
    memory,
    *,
    num_q_heads,
    num_kv_heads,
    head_dim,
    v_head_dim=0,
    shared_kv_latent=False,
    layers=1,
    kv_bits=16,
    act_bits=16,
    qk_precision_mult=1,
    pv_precision_mult=1,
    kv_budget=0,
    kv_stride=1,
    include_pv=True,
    tile_union_factor=1,
    topk_select_budget=0,
    sparse_gather_mbu_bps=0,
    sector_bytes=0,
    multi_req_prefill_mode="aggregate",
    mfu_bps=10_000,
    mbu_bps=10_000,
    streams=1,
    stage="gqa_attention",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    """Build a ``gqa_attention_op@1`` MHA/GQA/MLA/Sparse-Window/Indexer operator with split QK^T & PV precisions.

    Supports asymmetric value head width ``v_head_dim`` (default ``0`` = ``head_dim``) and
    single-tensor compressed KV caches ``shared_kv_latent=True`` (e.g., matrix-absorbed MLA),
    ``kv_budget`` bounded attention, ``tile_union_factor`` block-sparse prefill union
    amplification, ``kv_stride`` compressed indexers, ``include_pv=False`` score-only mode (QK^T
    + K-only traffic), optional ``topk_select_budget`` sparse-indexer Top-K selection overhead,
    optional ``sparse_gather_mbu_bps`` and ``sector_bytes`` for sparse KV cache reads, 7-tuple
    ``prefill_slices`` or ``multi_req_prefill_mode='balanced'``, speculative KV tile sharing, and
    optional 2D ``calib_points`` ``[['prefill'|'decode'|'any', tokens, kv_len, ns]]``. Default-valued
    optional fields are omitted from ``Block.params`` to preserve frozen Model JSON hashes. Full
    formulas and omissions live in ``infrarig.components.operators.attention.gqa_attention_op``.
    """
    params = dict(
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        layers=layers,
        kv_bits=kv_bits,
        act_bits=act_bits,
        qk_precision_mult=qk_precision_mult,
        pv_precision_mult=pv_precision_mult,
        kv_budget=kv_budget,
        kv_stride=kv_stride,
        include_pv=include_pv,
        tile_union_factor=tile_union_factor,
        mfu_bps=mfu_bps,
        mbu_bps=mbu_bps,
        streams=streams,
        stage=stage,
    )
    if type(v_head_dim) is bool or v_head_dim != 0:
        params["v_head_dim"] = v_head_dim
    if shared_kv_latent is not False:
        params["shared_kv_latent"] = shared_kv_latent
    if type(topk_select_budget) is bool or topk_select_budget != 0:
        params["topk_select_budget"] = topk_select_budget
    if type(sparse_gather_mbu_bps) is bool or sparse_gather_mbu_bps != 0:
        params["sparse_gather_mbu_bps"] = sparse_gather_mbu_bps
    if type(sector_bytes) is bool or sector_bytes != 0:
        params["sector_bytes"] = sector_bytes
    if multi_req_prefill_mode != "aggregate":
        params["multi_req_prefill_mode"] = multi_req_prefill_mode
    return Block(
        "gqa_attention_op@1",
        _attach_calib(
            params,
            calib_points,
            calib_ref_memory_rate,
            calib_ref_compute_rate,
        ),
        {"compute": compute, "memory": memory},
    )


def linear_attn_op(
    compute,
    memory,
    *,
    num_k_heads,
    num_v_heads,
    key_head_dim,
    value_head_dim,
    layers=1,
    chunk_size=64,
    state_bits=32,
    act_bits=16,
    conv_kernel=4,
    precision_mult=1,
    mfu_bps=10_000,
    mbu_bps=10_000,
    streams=1,
    stage="linear_attn",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    """Build a ``linear_attn_op@1`` Gated DeltaNet / Mamba O(1)-state operator on ``batch@1``.

    Models chunkwise prefill, stepwise recurrent state HBM round-trips, short conv1d, and optional
    phase-tagged 1D ``calib_points``. Full equations and omissions live in
    ``infrarig.components.operators.linear_attn.linear_attn_op``.
    """
    return Block(
        "linear_attn_op@1",
        _attach_calib(
            dict(
                num_k_heads=num_k_heads,
                num_v_heads=num_v_heads,
                key_head_dim=key_head_dim,
                value_head_dim=value_head_dim,
                layers=layers,
                chunk_size=chunk_size,
                state_bits=state_bits,
                act_bits=act_bits,
                conv_kernel=conv_kernel,
                precision_mult=precision_mult,
                mfu_bps=mfu_bps,
                mbu_bps=mbu_bps,
                streams=streams,
                stage=stage,
            ),
            calib_points,
            calib_ref_memory_rate,
            calib_ref_compute_rate,
        ),
        {"compute": compute, "memory": memory},
    )


def grouped_moe_op(
    compute,
    memory,
    *,
    hidden_size,
    moe_intermediate_size,
    num_experts,
    top_k,
    shared_intermediate_size=0,
    matrices_per_expert=3,
    layers=1,
    weight_bits=16,
    act_bits=16,
    routing_skew_bps=0,
    sector_bytes=0,
    straggler_factor=1,
    precision_mult=1,
    mfu_bps=10_000,
    mbu_bps=10_000,
    streams=1,
    stage="grouped_moe",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    """Build a ``grouped_moe_op@1`` sparse MoE + shared-expert operator on ``batch@1``.

    Uses coupon-collector expected unique experts blended by ``routing_skew_bps`` (0..10000),
    optional ``sector_bytes`` per-expert activation rounding, optional synchronous EP hot-rank
    ``straggler_factor >= 1`` (scaling routed branch only; omitted when default ``1``), and
    optional 1D ``calib_points``. Full equations, references, and omissions live in
    ``infrarig.components.operators.moe.grouped_moe_op``.
    """
    params = dict(
        hidden_size=hidden_size,
        moe_intermediate_size=moe_intermediate_size,
        num_experts=num_experts,
        top_k=top_k,
        shared_intermediate_size=shared_intermediate_size,
        matrices_per_expert=matrices_per_expert,
        layers=layers,
        weight_bits=weight_bits,
        act_bits=act_bits,
        routing_skew_bps=routing_skew_bps,
        precision_mult=precision_mult,
        mfu_bps=mfu_bps,
        mbu_bps=mbu_bps,
        streams=streams,
        stage=stage,
    )
    if type(sector_bytes) is bool or sector_bytes != 0:
        params["sector_bytes"] = sector_bytes
    if type(straggler_factor) is bool or straggler_factor != 1:
        params["straggler_factor"] = straggler_factor
    return Block(
        "grouped_moe_op@1",
        _attach_calib(
            params,
            calib_points,
            calib_ref_memory_rate,
            calib_ref_compute_rate,
        ),
        {"compute": compute, "memory": memory},
    )


def elementwise_op(
    memory,
    *,
    bytes_per_token,
    layers=1,
    fixed_ns=0,
    mbu_bps=10_000,
    streams=1,
    stage="elementwise",
    calib_points=(),
    calib_ref_memory_rate=0,
):
    """Build an ``elementwise_op@1`` memory-bandwidth and launch-floor stage for norm/RoPE/glue/hook traffic.

    Supports optional per-layer fixed launch/hook floor ``fixed_ns >= 0`` (omitted when default
    ``0`` to preserve frozen Model JSON hashes) and optional 1D ``calib_points``. Full model
    details live in ``infrarig.components.operators.elementwise.elementwise_op``.
    """
    params = dict(
        bytes_per_token=bytes_per_token,
        layers=layers,
        mbu_bps=mbu_bps,
        streams=streams,
        stage=stage,
    )
    if type(fixed_ns) is bool or fixed_ns != 0:
        params["fixed_ns"] = fixed_ns
    return Block(
        "elementwise_op@1",
        _attach_calib(
            params,
            calib_points,
            calib_ref_memory_rate,
        ),
        {"memory": memory},
    )


def expert_cache_op(
    link,
    *,
    num_experts,
    top_k,
    cache_slots,
    expert_weight_bytes,
    layers=1,
    routing_skew_bps=0,
    miss_overhead_ns=0,
    prefill_hit_bps=None,
    decode_hit_bps=None,
    stateful_warmup=False,
    initial_resident_slots=0,
    cold_max_rate=None,
    max_rate=None,
    max_inflight_bytes=0,
    link_latency_ns=0,
    flow_weight=1,
    streams=1,
    stage="expert_h2d",
):
    """Build an ``expert_cache_op@1`` CPU/GPU hybrid MoE LRU expert cache & H2D transfer stage.

    Contends on shared ``link`` (``B/ns``) using coupon-collector active expert occupancy and
    skewed LRU hit rates (or explicit ``prefill_hit_bps``/``decode_hit_bps`` overrides), with
    optional cross-step ``stateful_warmup``, ``cold_max_rate`` / Little's Law in-flight caps, and
    ``flow_weight`` foreground/prefetch sharing. Default-valued optional fields are omitted to
    preserve frozen Model JSON hashes. Full equations live in
    ``infrarig.components.operators.moe.expert_cache_op``.
    """
    params = dict(
        num_experts=num_experts,
        top_k=top_k,
        cache_slots=cache_slots,
        expert_weight_bytes=expert_weight_bytes,
        layers=layers,
        routing_skew_bps=routing_skew_bps,
        miss_overhead_ns=miss_overhead_ns,
        streams=streams,
        stage=stage,
    )
    if prefill_hit_bps is not None:
        params["prefill_hit_bps"] = prefill_hit_bps
    if decode_hit_bps is not None:
        params["decode_hit_bps"] = decode_hit_bps
    if stateful_warmup is not False:
        params["stateful_warmup"] = stateful_warmup
    if type(initial_resident_slots) is bool or initial_resident_slots != 0:
        params["initial_resident_slots"] = initial_resident_slots
    if cold_max_rate is not None:
        params["cold_max_rate"] = cold_max_rate
    if max_rate is not None:
        params["max_rate"] = max_rate
    if type(max_inflight_bytes) is bool or max_inflight_bytes != 0:
        params["max_inflight_bytes"] = max_inflight_bytes
    if type(link_latency_ns) is bool or link_latency_ns != 0:
        params["link_latency_ns"] = link_latency_ns
    if type(flow_weight) is bool or flow_weight != 1:
        params["flow_weight"] = flow_weight
    return Block("expert_cache_op@1", params, {"link": link})


def batch_fork():
    """Build a ``batch_fork@1`` zero-time fan-out splitter duplicating one ``batch@1`` to branches.

    See ``infrarig.components.operators.pipeline.batch_fork``.
    """
    return Block("batch_fork@1", {})


def batch_join(*, branches=2):
    """Build a ``batch_join@1`` zero-time synchronization barrier across ``branches`` ``batch@1`` legs.

    See ``infrarig.components.operators.pipeline.batch_join``.
    """
    return Block("batch_join@1", dict(branches=branches))


def step_finish(*, branches=1):
    """Build a ``step_finish@1`` barrier turning completed ``batch@1`` leaves into ``step_done@1``.

    See ``infrarig.components.operators.pipeline.step_finish``.
    """
    return Block("step_finish@1", dict(branches=branches))
