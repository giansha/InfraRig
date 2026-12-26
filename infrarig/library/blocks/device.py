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
    allow_mixed_batch=True,
):
    """Build a ``continuous_batcher@1`` unified token-budget scheduler over kernel ``kv_pool``.

    Supports ``'decode_first' | 'prefill_first' | 'fcfs'``, chunked prefill, optional non-hybrid
    phase-pure batching (``allow_mixed_batch=False``), ``recompute`` preemption, and single-pass
    speculative acceptance weights. Full scheduling equations and omissions live in
    ``infrarig.components.device.batching._build_batcher`` and ``MODEL_LIBRARY.md``.
    """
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
            allow_mixed_batch=allow_mixed_batch,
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
    allow_mixed_batch=True,
):
    """Build a ``serving_batcher@1`` with fan-in arrivals and fan-out ``request_done@1`` receipts.

    Full scheduling (including ``allow_mixed_batch``), preemption, and speculative equations live in
    ``infrarig.components.device.batching._build_batcher``.
    """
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
            allow_mixed_batch=allow_mixed_batch,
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
    allow_mixed_batch=True,
):
    """Build a ``cached_serving_batcher@1`` connecting ``serving_batcher`` to ``prefix_cache@1``/``tiered_cache@1``.

    Skips page-aligned prefix tokens up to ``(prompt - 1) // page_size``, pins L1 blocks during
    execution, and requests cache evictions under KV pressure. See
    ``infrarig.components.device.batching._build_batcher``.
    """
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
            allow_mixed_batch=allow_mixed_batch,
        ),
        {"kv_pool": kv_pool},
    )


def spec_batcher(
    kv_pool,
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size=16,
    chunked_prefill=True,
    policy="decode_first",
    preemption="recompute",
    spec_draft_tokens=0,
    spec_draft_steps=1,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
):
    """Build an uncached two-stage ``spec_batcher@1`` issuing ``draft_dispatch`` before verify.

    Requires NO ``prefix_cache@1`` or ``cache_req``/``cache_res`` wiring. Wire ``draft_dispatch``
    and ``draft_done`` for draft passes alongside ``dispatch`` and ``step_done`` for verification.
    See ``infrarig.components.device.batching._build_batcher``.
    """
    return Block(
        "spec_batcher@1",
        dict(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=list(spec_accept_weights),
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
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
    allow_mixed_batch=True,
    use_cache=True,
):
    """Build a two-stage speculative serving batcher issuing ``draft_dispatch`` passes before verify.

    When ``use_cache=True`` (default), returns ``spec_serving_batcher@1``, which requires wiring
    ``cache_req`` -> ``prefix_cache.request`` and ``prefix_cache.result`` -> ``cache_res``.
    When ``use_cache=False``, returns ``spec_batcher@1``, omitting prefix-cache ports entirely.
    Supports single-pass block drafts (``spec_draft_steps=1``, e.g. DFLASH/MTP-1) or ``k``-step
    autoregressive drafts (EAGLE), and optional non-hybrid batching (``allow_mixed_batch=False``).
    See ``infrarig.components.device.batching._build_batcher``.
    """
    if not use_cache:
        return spec_batcher(
            kv_pool,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
        )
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
            allow_mixed_batch=allow_mixed_batch,
        ),
        {"kv_pool": kv_pool},
    )


def state_pool_gate(state_pool, *, slots_per_req=1, allow_prefix_cache=True):
    """Build a ``state_pool_gate@1`` FIFO capacity gate holding ``slots_per_req`` recurrent state slots.

    Setting ``allow_prefix_cache=False`` strips ``prefix_key`` when recurrent states lack checkpoints.
    Full details live in ``infrarig.components.device.state_pool.state_pool_gate``.
    """
    return Block(
        "state_pool_gate@1",
        dict(slots_per_req=slots_per_req, allow_prefix_cache=allow_prefix_cache),
        {"state_pool": state_pool},
    )


def prefix_cache(l1_pool):
    """Build a single-tier GPU L1 ``prefix_cache@1`` LRU cache on ``l1_pool`` [pages].

    Full lookup, pin/unpin lease protection, and omissions live in
    ``infrarig.components.device.tiered_cache.prefix_cache``.
    """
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
    """Build a two-tier ``tiered_cache@1`` (L1 GPU / L2 Host) with LRU & async link contention.

    ``write_policy`` selects ``'write_back' | 'write_through' | 'none'``; ``evict_link`` defaults to
    ``restore_link``. Full protocol, equations, and omissions live in
    ``infrarig.components.device.tiered_cache.tiered_cache``.
    """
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
