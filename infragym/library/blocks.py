"""Individual block templates. Connections, placement, paths and policies are caller choices."""

from .workspace import Block


def operator_source():
    return Block("operator_source@1")


def host_thread(host, *, cycles):
    return Block("host_thread@1", dict(cycles=cycles), {"host": host})


def roofline_op(sm, hbm, *, streams=1, stage="compute"):
    return Block("roofline_op@1", dict(streams=streams, stage=stage), {"sm": sm, "hbm": hbm})


def expert_stage(sm, hbm, *, rank, flops_per_token, weight_bytes, streams=1):
    return Block(
        "expert_stage@1",
        dict(
            rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes, streams=streams
        ),
        {"sm": sm, "hbm": hbm},
    )


def expert_work(*, rank, flops_per_token, weight_bytes):
    return Block(
        "expert_work@1", dict(rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes)
    )


def topk_router(*, ranks, placement, top_k, hot=()):
    return Block("topk_router@1", dict(ranks=ranks, placement=placement, top_k=top_k, hot=hot))


def barrier(phase, ranks):
    return Block("barrier@1", dict(phase=phase, ranks=ranks))


def loopback(phase, src, dst):
    return Block("loopback@1", dict(phase=phase, src=src, dst=dst))


def p2p_link(phase, src, dst, *, link):
    return Block("p2p_link@1", dict(phase=phase, src=src, dst=dst), {"link": link})


def rdma_path(phase, src, dst, *, tx, fabric, rx):
    return Block(
        "rdma_path@1", dict(phase=phase, src=src, dst=dst), {"tx": tx, "fabric": fabric, "rx": rx}
    )


def rate_control(link):
    return Block("rate_control@1", bind={"link": link}, controls=(link,))


def continuous_batcher(
    kv_pool,
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size=16,
    chunked_prefill=True,
    policy="decode_first",
    preemption="recompute",
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
):
    return Block(
        "continuous_batcher@1",
        dict(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=list(spec_accept_weights),
            seed=seed,
        ),
        {"kv_pool": kv_pool},
    )


def serving_batcher(
    kv_pool,
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size=16,
    chunked_prefill=True,
    policy="decode_first",
    preemption="recompute",
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
):
    return Block(
        "serving_batcher@1",
        dict(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=list(spec_accept_weights),
            seed=seed,
        ),
        {"kv_pool": kv_pool},
    )


def cached_serving_batcher(
    kv_pool,
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size=16,
    chunked_prefill=True,
    policy="decode_first",
    preemption="recompute",
    cache_prefix_write="on_complete",
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
):
    return Block(
        "cached_serving_batcher@1",
        dict(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            cache_prefix_write=cache_prefix_write,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=list(spec_accept_weights),
            seed=seed,
        ),
        {"kv_pool": kv_pool},
    )


def request_source():
    return Block("request_source@1")


def open_workload(
    *,
    mode="constant",
    profiles,
    count=0,
    interval_ns=100,
    phases=(),
    prefix_pool=(),
    seed=0,
):
    return Block(
        "open_workload@1",
        dict(
            mode=mode,
            seed=seed,
            count=count,
            interval_ns=interval_ns,
            phases=[list(row) for row in phases],
            profiles=[list(row) for row in profiles],
            prefix_pool=list(prefix_pool),
        ),
    )


def closed_loop_source(
    *,
    accumulate_context=True,
    max_context_tokens=0,
    think_jitter_ns=0,
    seed=0,
    stage="think",
):
    return Block(
        "closed_loop_source@1",
        dict(
            accumulate_context=accumulate_context,
            max_context_tokens=max_context_tokens,
            think_jitter_ns=think_jitter_ns,
            seed=seed,
            stage=stage,
        ),
    )


def attention_op(
    sm,
    hbm,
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
        {"sm": sm, "hbm": hbm},
    )


def curve_op(
    sm,
    *,
    ref_sm_rate,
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
            ref_sm_rate=ref_sm_rate,
            base_ns=base_ns,
            prefill_points=[list(pair) for pair in prefill_points],
            decode_points=[list(pair) for pair in decode_points],
            kv_points=[list(pair) for pair in kv_points],
            streams=streams,
            stage=stage,
        ),
        {"sm": sm},
    )


def cache_driver():
    return Block("cache_driver@1")


def prefix_cache(l1_pool):
    return Block("prefix_cache@1", bind={"l1_pool": l1_pool})


def tiered_cache(
    l1_pool,
    l2_pool,
    restore_link,
    *,
    evict_link=None,
    write_policy="write_back",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
):
    return Block(
        "tiered_cache@1",
        dict(
            write_policy=write_policy,
            restore_overhead_ns=restore_overhead_ns,
            evict_overhead_ns=evict_overhead_ns,
        ),
        {
            "l1_pool": l1_pool,
            "l2_pool": l2_pool,
            "restore_link": restore_link,
            "evict_link": evict_link or restore_link,
        },
    )


def comm_driver():
    return Block("comm_driver@1")


def all_reduce(
    link,
    *,
    ranks,
    algo="ring",
    alpha_ns=0,
    bw_curve=(),
    stage="all_reduce",
):
    return Block(
        "all_reduce@1",
        dict(
            ranks=ranks,
            algo=algo,
            alpha_ns=alpha_ns,
            bw_curve=[list(pair) for pair in bw_curve],
            stage=stage,
        ),
        {"link": link},
    )


def all_reduce_sm(
    link,
    sm,
    *,
    ranks,
    sm_flops_per_byte,
    algo="ring",
    alpha_ns=0,
    bw_curve=(),
    stage="all_reduce",
):
    return Block(
        "all_reduce_sm@1",
        dict(
            ranks=ranks,
            algo=algo,
            alpha_ns=alpha_ns,
            bw_curve=[list(pair) for pair in bw_curve],
            stage=stage,
            sm_flops_per_byte=sm_flops_per_byte,
        ),
        {"link": link, "sm": sm},
    )


def rdma_sm_path(
    phase,
    src,
    dst,
    *,
    tx,
    fabric,
    rx,
    sm,
    alpha_ns=0,
    sm_flops_per_byte=0,
):
    return Block(
        "rdma_sm_path@1",
        dict(
            src=src,
            dst=dst,
            phase=phase,
            alpha_ns=alpha_ns,
            sm_flops_per_byte=sm_flops_per_byte,
        ),
        {"tx": tx, "fabric": fabric, "rx": rx, "sm": sm},
    )


def kv_transfer(
    *,
    tx,
    fabric,
    rx,
    kv_pool,
    bytes_per_page,
    alpha_ns=0,
    stage="kv_transfer",
):
    return Block(
        "kv_transfer@1",
        dict(bytes_per_page=bytes_per_page, alpha_ns=alpha_ns, stage=stage),
        {"tx": tx, "fabric": fabric, "rx": rx, "kv_pool": kv_pool},
    )
