"""Device-level block builders: batching schedulers and prefix/tiered KV caches."""

from infrarig.library.workspace import Block


def _resolve_batcher_params(
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size,
    chunked_prefill,
    policy,
    preemption,
    preemption_mode,
    spec_draft_tokens,
    spec_accept_weights,
    seed,
    allow_mixed_batch,
    watermark_pages,
    emit_prefill_slices,
    cache_prefix_write=None,
    spec_draft_steps=None,
    assume_prefilled=False,
):
    eff_preemption = preemption
    if preemption_mode is not None:
        if preemption != "recompute" and preemption_mode != preemption:
            raise ValueError("preemption and preemption_mode conflict")
        eff_preemption = preemption_mode
    params = dict(
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
        page_size=page_size,
        chunked_prefill=chunked_prefill,
        policy=policy,
        preemption=eff_preemption,
        spec_draft_tokens=spec_draft_tokens,
        spec_accept_weights=list(spec_accept_weights),
        seed=seed,
        allow_mixed_batch=allow_mixed_batch,
    )
    if cache_prefix_write is not None:
        params["cache_prefix_write"] = cache_prefix_write
    if spec_draft_steps is not None:
        params["spec_draft_steps"] = spec_draft_steps
    if watermark_pages != 0 or type(watermark_pages) is bool:
        params["watermark_pages"] = watermark_pages
    if emit_prefill_slices is not False:
        params["emit_prefill_slices"] = emit_prefill_slices
    if assume_prefilled is not False:
        params["assume_prefilled"] = assume_prefilled
    return params


def continuous_batcher(
    kv_pool,
    *,
    max_num_batched_tokens,
    max_num_seqs,
    page_size=16,
    chunked_prefill=True,
    policy="decode_first",
    preemption="recompute",
    preemption_mode=None,
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
    watermark_pages=0,
    emit_prefill_slices=False,
):
    """Build a ``continuous_batcher@1`` unified token-budget scheduler over kernel ``kv_pool``.

    Supports ``'decode_first' | 'prefill_first' | 'fcfs'``, chunked prefill, optional non-hybrid
    phase-pure batching (``allow_mixed_batch=False``), ``recompute`` preemption, optional
    admission ``watermark_pages``, optional 7-tuple ``emit_prefill_slices``, and single-pass
    speculative acceptance weights. Optional v0.4.2 keys are omitted when at their defaults to
    preserve frozen Model JSON hashes. Full scheduling equations and omissions live in
    ``infrarig.components.device.batching._build_batcher`` and ``MODEL_LIBRARY.md``.
    """
    return Block(
        "continuous_batcher@1",
        _resolve_batcher_params(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            preemption_mode=preemption_mode,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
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
    preemption_mode=None,
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
    watermark_pages=0,
    emit_prefill_slices=False,
    assume_prefilled=False,
):
    """Build a ``serving_batcher@1`` with fan-in arrivals and fan-out ``request_done@1`` receipts.

    Optional ``assume_prefilled=True`` skips prefill compute for upstream prefilled or migrated
    requests (omitted when ``False`` to keep default model JSON hashes unchanged). Full scheduling
    (including ``allow_mixed_batch``, ``watermark_pages``, and ``emit_prefill_slices``),
    preemption, and speculative equations live in ``infrarig.components.device.batching._build_batcher``.
    """
    return Block(
        "serving_batcher@1",
        _resolve_batcher_params(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            preemption_mode=preemption_mode,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
            assume_prefilled=assume_prefilled,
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
    preemption_mode=None,
    cache_prefix_write="on_complete",
    spec_draft_tokens=0,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
    watermark_pages=0,
    emit_prefill_slices=False,
    assume_prefilled=False,
):
    """Build a ``cached_serving_batcher@1`` connecting ``serving_batcher`` to ``prefix_cache@1``/``tiered_cache@1``.

    Skips page-aligned prefix tokens up to ``(prompt - 1) // page_size``, pins L1 blocks during
    execution, supports ``preemption='recompute'|'swap'`` (or ``preemption_mode`` alias),
    optional ``watermark_pages`` admission reserve, optional 7-tuple ``emit_prefill_slices``,
    optional ``assume_prefilled=True`` (omitted when ``False``), and requests cache evictions under
    KV pressure. See ``infrarig.components.device.batching._build_batcher``.
    """
    return Block(
        "cached_serving_batcher@1",
        _resolve_batcher_params(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            preemption_mode=preemption_mode,
            cache_prefix_write=cache_prefix_write,
            spec_draft_tokens=spec_draft_tokens,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
            assume_prefilled=assume_prefilled,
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
    preemption_mode=None,
    spec_draft_tokens=0,
    spec_draft_steps=1,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
    watermark_pages=0,
    emit_prefill_slices=False,
    assume_prefilled=False,
):
    """Build an uncached two-stage ``spec_batcher@1`` issuing ``draft_dispatch`` before verify.

    Requires NO ``prefix_cache@1`` or ``cache_req``/``cache_res`` wiring. Wire ``draft_dispatch``
    and ``draft_done`` for draft passes alongside ``dispatch`` and ``step_done`` for verification.
    Optional ``assume_prefilled=True`` skips prefill compute (omitted when ``False``).
    See ``infrarig.components.device.batching._build_batcher``.
    """
    return Block(
        "spec_batcher@1",
        _resolve_batcher_params(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            preemption_mode=preemption_mode,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
            assume_prefilled=assume_prefilled,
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
    preemption_mode=None,
    cache_prefix_write="on_complete",
    spec_draft_tokens=0,
    spec_draft_steps=1,
    spec_accept_weights=(),
    seed=0,
    allow_mixed_batch=True,
    watermark_pages=0,
    emit_prefill_slices=False,
    use_cache=True,
    assume_prefilled=False,
):
    """Build a two-stage speculative serving batcher issuing ``draft_dispatch`` passes before verify.

    When ``use_cache=True`` (default), returns ``spec_serving_batcher@1``, which requires wiring
    ``cache_req`` -> ``prefix_cache.request`` and ``prefix_cache.result`` -> ``cache_res``.
    When ``use_cache=False``, returns ``spec_batcher@1``, omitting prefix-cache ports entirely.
    Supports single-pass block drafts (``spec_draft_steps=1``) or ``k``-step autoregressive drafts,
    ``preemption='recompute'|'swap'`` (when ``use_cache=True``), optional ``watermark_pages``,
    optional 7-tuple ``emit_prefill_slices``, optional ``assume_prefilled=True`` (omitted when
    ``False``), and optional non-hybrid batching.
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
            preemption_mode=preemption_mode,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
            assume_prefilled=assume_prefilled,
        )
    return Block(
        "spec_serving_batcher@1",
        _resolve_batcher_params(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            page_size=page_size,
            chunked_prefill=chunked_prefill,
            policy=policy,
            preemption=preemption,
            preemption_mode=preemption_mode,
            cache_prefix_write=cache_prefix_write,
            spec_draft_tokens=spec_draft_tokens,
            spec_draft_steps=spec_draft_steps,
            spec_accept_weights=spec_accept_weights,
            seed=seed,
            allow_mixed_batch=allow_mixed_batch,
            watermark_pages=watermark_pages,
            emit_prefill_slices=emit_prefill_slices,
            assume_prefilled=assume_prefilled,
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
    write_through_min_hits=0,
    write_through_async=False,
    aux_state_bytes_per_entry=0,
):
    """Build a two-tier ``tiered_cache@1`` (L1 GPU / L2 Host) with LRU & async link contention.

    ``write_policy`` selects ``'write_back' | 'write_through' | 'none'``; ``evict_link`` defaults to
    ``restore_link``. Optional ``write_through_min_hits``, ``write_through_async``, and
    ``aux_state_bytes_per_entry`` are emitted only when non-default to keep default model JSON
    unchanged. Full protocol, equations, and omissions live in
    ``infrarig.components.device.tiered_cache.tiered_cache``.
    """
    params = dict(
        write_policy=write_policy,
        restore_overhead_ns=restore_overhead_ns,
        evict_overhead_ns=evict_overhead_ns,
    )
    if write_through_min_hits != 0 or isinstance(write_through_min_hits, bool):
        params["write_through_min_hits"] = write_through_min_hits
    if write_through_async is not False:
        params["write_through_async"] = write_through_async
    if aux_state_bytes_per_entry != 0 or isinstance(aux_state_bytes_per_entry, bool):
        params["aux_state_bytes_per_entry"] = aux_state_bytes_per_entry
    return Block(
        "tiered_cache@1",
        params,
        {
            "l1_pool": l1_pool,
            "l2_pool": l2_pool,
            "restore_link": restore_link,
            "evict_link": evict_link or restore_link,
        },
    )


def radix_prefix_cache(
    l1_pool,
    l2_pool,
    restore_link,
    *,
    evict_link=None,
    write_policy="write_back",
    restore_overhead_ns=0,
    evict_overhead_ns=0,
    write_through_min_hits=0,
    write_through_async=False,
    aux_state_bytes_per_entry=0,
    aux_state_capacity=0,
    evict_granularity="node",
    lazy_branch_checkpoint=False,
):
    """Build a hierarchical two-tier ``radix_prefix_cache@1`` over L1/L2 pools and links.

    Plug-compatible with ``cached_serving_batcher@1`` and ``spec_serving_batcher@1`` via the
    ``cache_op@1`` / ``cache_slice@1`` protocol. Supports ``'/'``-delimited prefix trees,
    leaf-first LRU eviction, optional page-level partial tail eviction (``evict_granularity='page'``),
    lazy branching checkpoints (``lazy_branch_checkpoint=True``), deferred/async write-through,
    auxiliary checkpoint transfer bytes, and bounded hybrid recurrent-state LRU capacity
    (``aux_state_capacity > 0``). Optional parameters are emitted only when non-default to keep
    default model JSON unchanged. Full equations and omissions live in
    ``infrarig.components.device.radix_cache.radix_prefix_cache``.
    """
    params = dict(
        write_policy=write_policy,
        restore_overhead_ns=restore_overhead_ns,
        evict_overhead_ns=evict_overhead_ns,
    )
    if write_through_min_hits != 0 or isinstance(write_through_min_hits, bool):
        params["write_through_min_hits"] = write_through_min_hits
    if write_through_async is not False:
        params["write_through_async"] = write_through_async
    if aux_state_bytes_per_entry != 0 or isinstance(aux_state_bytes_per_entry, bool):
        params["aux_state_bytes_per_entry"] = aux_state_bytes_per_entry
    if aux_state_capacity != 0 or isinstance(aux_state_capacity, bool):
        params["aux_state_capacity"] = aux_state_capacity
    if evict_granularity != "node":
        params["evict_granularity"] = evict_granularity
    if lazy_branch_checkpoint is not False:
        params["lazy_branch_checkpoint"] = lazy_branch_checkpoint
    return Block(
        "radix_prefix_cache@1",
        params,
        {
            "l1_pool": l1_pool,
            "l2_pool": l2_pool,
            "restore_link": restore_link,
            "evict_link": evict_link or restore_link,
        },
    )
