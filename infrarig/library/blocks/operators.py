"""Operator-level block builders (GEMM, Attention, Linear Attn, MoE, Elementwise, Roofline)."""

from infrarig.library.workspace import Block


def roofline_op(compute, memory, *, streams=1, stage="compute"):
    return Block(
        "roofline_op@1", dict(streams=streams, stage=stage), {"compute": compute, "memory": memory}
    )


def expert_stage(compute, memory, *, rank, flops_per_token, weight_bytes, streams=1):
    return Block(
        "expert_stage@1",
        dict(
            rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes, streams=streams
        ),
        {"compute": compute, "memory": memory},
    )


def expert_work(*, rank, flops_per_token, weight_bytes):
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
    streams=1,
    stage="attention",
):
    return Block(
        "attention_op@1",
        dict(
            flops_per_token=flops_per_token,
            attention_flops_per_kv_token=attention_flops_per_kv_token,
            weight_bytes=weight_bytes,
            kv_bytes_per_token=kv_bytes_per_token,
            launch_overhead_ns=launch_overhead_ns,
            streams=streams,
            stage=stage,
        ),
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
    layers=1,
    kv_bits=16,
    act_bits=16,
    qk_precision_mult=1,
    pv_precision_mult=1,
    kv_budget=0,
    kv_stride=1,
    mfu_bps=10_000,
    mbu_bps=10_000,
    streams=1,
    stage="gqa_attention",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    return Block(
        "gqa_attention_op@1",
        _attach_calib(
            dict(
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
    precision_mult=1,
    mfu_bps=10_000,
    mbu_bps=10_000,
    streams=1,
    stage="grouped_moe",
    calib_points=(),
    calib_ref_compute_rate=0,
    calib_ref_memory_rate=0,
):
    return Block(
        "grouped_moe_op@1",
        _attach_calib(
            dict(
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
            ),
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
    mbu_bps=10_000,
    streams=1,
    stage="elementwise",
    calib_points=(),
    calib_ref_memory_rate=0,
):
    return Block(
        "elementwise_op@1",
        _attach_calib(
            dict(
                bytes_per_token=bytes_per_token,
                layers=layers,
                mbu_bps=mbu_bps,
                streams=streams,
                stage=stage,
            ),
            calib_points,
            calib_ref_memory_rate,
        ),
        {"memory": memory},
    )


def batch_join(*, branches=2):
    return Block("batch_join@1", dict(branches=branches))


def step_finish(*, branches=1):
    return Block("step_finish@1", dict(branches=branches))
