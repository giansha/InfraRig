"""Device-level block builders: batching schedulers and prefix/tiered KV caches."""

from infrarig.library.workspace import Block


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


def spec_serving_batcher(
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
    spec_draft_steps=1,
    spec_accept_weights=(),
    seed=0,
):
    return Block(
        "spec_serving_batcher@1",
        dict(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            cache_prefix_write=cache_prefix_write,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=list(spec_accept_weights),
            seed=seed,
        ),
        {"kv_pool": kv_pool},
    )


def state_pool_gate(state_pool, *, slots_per_req=1, allow_prefix_cache=True):
    return Block(
        "state_pool_gate@1",
        dict(slots_per_req=slots_per_req, allow_prefix_cache=allow_prefix_cache),
        {"state_pool": state_pool},
    )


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
