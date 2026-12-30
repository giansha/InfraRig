"""Hierarchical two-tier (L1/L2) radix prefix cache with leaf-first LRU and aux state slots."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from infrarig.assembly import Binding
from infrarig.core.capacity import (
    Acquire,
    Allocate,
    Borrow,
    Denied,
    Granted,
    ObjectRef,
    Release,
    Retire,
)
from infrarig.core.events import Emit, Finished, Fixed, Message, Publish, Start
from infrarig.core.rates import Flow

from .cache import SlotCache


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _touch(lru: tuple[str, ...], key: str) -> tuple[str, ...]:
    return (*(k for k in lru if k != key), key)


def _touch_many(lru: tuple[str, ...], keys: tuple[str, ...]) -> tuple[str, ...]:
    drop = set(keys)
    return (*(k for k in lru if k not in drop), *keys)


def _drop_lru(lru: tuple[str, ...], key: str) -> tuple[str, ...]:
    return tuple(k for k in lru if k != key)


def _drop_dict(mapping: dict, key: str) -> dict:
    if key not in mapping:
        return mapping
    return {k: v for k, v in mapping.items() if k != key}


def _prefix_chain(key: str) -> tuple[str, ...]:
    """Split a '/'-delimited key into cumulative root->leaf ancestor keys."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError(f"invalid cache key {key!r}")
    parts = key.split("/")
    if any(not seg for seg in parts):
        raise ValueError(f"cache key must not contain empty path segments: {key!r}")
    chain: list[str] = []
    acc = ""
    for seg in parts:
        acc = seg if not acc else f"{acc}/{seg}"
        chain.append(acc)
    return tuple(chain)


def _parse_explicit_units(key: str) -> tuple[int, ...] | None:
    """Parse optional per-segment '#pages' suffixes when every segment specifies one."""
    parts = key.split("/")
    units: list[int] = []
    for seg in parts:
        if "#" not in seg:
            return None
        _, raw = seg.rsplit("#", 1)
        if not raw.isdigit():
            return None
        val = int(raw)
        if val < 1:
            return None
        units.append(val)
    return tuple(units)


def _split_proportional(total: int, weights: tuple[int, ...]) -> tuple[int, ...]:
    """Split non-negative integer total across weights, giving rounding remainder to last."""
    m = len(weights)
    if m == 0:
        return ()
    total_w = sum(weights)
    if total_w <= 0 or total <= 0:
        return (0,) * m
    out = [total * w // total_w for w in weights]
    out[-1] += total - sum(out)
    return tuple(out)


def _parent_set(cache: SlotCache) -> set[str]:
    parents: set[str] = set()
    for key, _ in cache.entries:
        if "/" in key:
            parents.add(key.rsplit("/", 1)[0])
    return parents


@dataclass(frozen=True, slots=True)
class _NodeMeta:
    units: int
    size_bytes: int
    version: int


@dataclass(frozen=True, slots=True)
class _TrimSpec:
    key: str
    keep_units: int
    keep_bytes: int
    trim_units: int
    trim_bytes: int


@dataclass(frozen=True, slots=True)
class _PendingRadixOp:
    kind: str  # "put_l1" | "restore_l1" | "trim_l1" | "merge_l1" | "pin_l1" | "wt_l2" | "wb_l2"
    op_id: str
    key: str
    total_units: int
    total_bytes: int
    chain: tuple[str, ...] = ()
    node_specs: tuple[tuple[str, int, int], ...] = ()  # (node_key, units, bytes)
    l1_ancestor_keys: tuple[str, ...] = ()
    l1_ancestor_units: int = 0
    l1_ref: ObjectRef | None = None
    l2_refs: tuple[ObjectRef, ...] = ()
    orig_key: str = ""
    req_units: int = 0
    is_partial: bool = False
    trimmed_specs: tuple[_TrimSpec, ...] = ()
    evict_reply: tuple[str, str, int] | None = None  # (op_id, key, freed)
    # Tail-only restore metadata: (key, restore_units, restore_bytes, full_units, old_l1_ref | None)
    restore_node_plans: tuple[tuple[str, int, int, int, ObjectRef | None], ...] = ()
    # For merge_l1: (restored_keys, xfer_bytes, matched_units, is_partial, req_units, orig_key)
    merge_meta: tuple[tuple[str, ...], int, int, bool, int, str] | None = None


@dataclass(frozen=True, slots=True)
class _ActiveRadixTransfer:
    kind: str  # "restore_setup" | "restore" | "wt_setup" | "wt" | "wb_setup" | "wb"
    op_id: str
    key: str
    units: int  # total matched units for restore; node units for wt/wb
    xfer_bytes: int  # total Flow bytes including aux_state_bytes_per_entry
    l1_refs: tuple[ObjectRef, ...]
    l1_leases: tuple[int, ...]
    l2_refs: tuple[ObjectRef, ...]
    l2_leases: tuple[int, ...]
    node_specs: tuple[tuple[str, int, int], ...] = ()
    l1_ancestor_leases: tuple[int, ...] = ()
    l1_ancestor_units: int = 0
    req_units: int = 0
    is_partial: bool = False
    # Tail-only restore metadata: (key, restore_units, restore_bytes, full_units, old_l1_ref | None)
    restore_node_plans: tuple[tuple[str, int, int, int, ObjectRef | None], ...] = ()
    tail_l1_leases: tuple[int, ...] = ()
    orig_key: str = ""


@dataclass(frozen=True, slots=True)
class _RadixState:
    l1: SlotCache = field(default_factory=SlotCache)
    l2: SlotCache = field(default_factory=SlotCache)
    l1_lru: tuple[str, ...] = ()
    l2_lru: tuple[str, ...] = ()
    node_meta: dict[str, _NodeMeta] = field(default_factory=dict)
    trimmed_tails: dict[str, tuple[int, int]] = field(default_factory=dict)
    checkpointed_nodes: frozenset[str] = frozenset()
    pending_branch_checkpoints: frozenset[str] = frozenset()
    l1_dirty: frozenset[str] = frozenset()
    writing_back: frozenset[str] = frozenset()
    restoring: frozenset[str] = frozenset()
    putting: frozenset[str] = frozenset()
    wt_in_flight: frozenset[str] = frozenset()
    l1_hits_by_key: dict[str, int] = field(default_factory=dict)
    aux_lru: tuple[str, ...] = ()
    pins: dict[str, tuple[str, tuple[tuple[str, int], ...]]] = field(default_factory=dict)
    pin_by_key: dict[str, tuple[str, ...]] = field(default_factory=dict)
    pending_acquires: dict[tuple[str, int], _PendingRadixOp] = field(default_factory=dict)
    active_transfers: dict[str, _ActiveRadixTransfer] = field(default_factory=dict)
    pending_wt_replies: tuple[tuple[frozenset[str], tuple], ...] = ()
    blocked: tuple[tuple, ...] = ()
    attempts: int = 0
    next_version: int = 1
    l1_hits: int = 0
    partial_l1_hits: int = 0
    l2_restores: int = 0
    partial_l2_restores: int = 0
    misses: int = 0
    puts: int = 0
    put_skipped: int = 0
    l1_evictions: int = 0
    l2_evictions: int = 0
    writebacks: int = 0
    write_throughs: int = 0
    restored_bytes: int = 0
    written_back_bytes: int = 0
    matched_pages_total: int = 0
    requested_pages_total: int = 0
    aux_state_evictions: int = 0
    page_trimmed_evictions: int = 0
    trimmed_pages_total: int = 0
    lazy_branch_misses: int = 0
    materialized_branch_checkpoints: int = 0
    peak_l1_pages: int = 0
    peak_l2_pages: int = 0
    peak_aux_state_slots: int = 0


def _with_radix_peaks(state: _RadixState) -> _RadixState:
    l1_pages = sum(entry.units for _, entry in state.l1.entries)
    l2_pages = sum(entry.units for _, entry in state.l2.entries)
    return replace(
        state,
        peak_l1_pages=max(state.peak_l1_pages, l1_pages),
        peak_l2_pages=max(state.peak_l2_pages, l2_pages),
        peak_aux_state_slots=max(state.peak_aux_state_slots, len(state.aux_lru)),
    )


def _pinned_node_keys(state: _RadixState) -> set[str]:
    out: set[str] = set()
    for _, chain_leases in state.pins.values():
        for k, _ in chain_leases:
            out.add(k)
    return out


def _prune_meta(state: _RadixState) -> _RadixState:
    live = {k for k, _ in state.l1.entries} | {k for k, _ in state.l2.entries}
    live |= state.writing_back | state.restoring | state.putting | state.wt_in_flight
    l1_live = {k for k, _ in state.l1.entries} | state.putting | state.restoring
    node_meta = (
        state.node_meta
        if len(live) == len(state.node_meta)
        else {k: v for k, v in state.node_meta.items() if k in live}
    )
    trimmed_tails = (
        state.trimmed_tails
        if all(k in l1_live for k in state.trimmed_tails)
        else {k: v for k, v in state.trimmed_tails.items() if k in l1_live}
    )
    checkpointed_nodes = (
        state.checkpointed_nodes
        if state.checkpointed_nodes <= live
        else (state.checkpointed_nodes & live)
    )
    pending_branch_checkpoints = (
        state.pending_branch_checkpoints
        if state.pending_branch_checkpoints <= live
        else (state.pending_branch_checkpoints & live)
    )
    if (
        node_meta is state.node_meta
        and trimmed_tails is state.trimmed_tails
        and checkpointed_nodes is state.checkpointed_nodes
        and pending_branch_checkpoints is state.pending_branch_checkpoints
    ):
        return state
    return replace(
        state,
        node_meta=node_meta,
        trimmed_tails=trimmed_tails,
        checkpointed_nodes=checkpointed_nodes,
        pending_branch_checkpoints=pending_branch_checkpoints,
    )


def radix_prefix_cache(ctx: Binding):
    """Hierarchical two-tier (L1/L2) radix prefix cache implementing ``cache_op@1`` / ``cache_slice@1``.

    Mathematical Model:
        Decomposes each ``'/'``-delimited key ``k = s_0/s_1/.../s_{m-1}`` into cumulative ancestor
        prefixes ``P(k) = (s_0, s_0/s_1, ..., k)`` (flat keys without ``'/'`` form 1-node trees).
        Each node ``p in P(k)`` owns a kernel-managed L1 and/or L2 ``ObjectRef`` slice of
        ``(u_p, b_p)`` pages and bytes:

        - **Segment allocation on ``put(k, U, B)``**:
          1. If every segment carries an explicit ``#<pos_int>`` suffix, segment ``i`` receives
             that exact page count ``u_i`` and proportional bytes ``b_i`` summing to ``B``.
          2. Otherwise, any prefix node already tracked in L1/L2 keeps its existing ``(u_p, b_p)``.
             Let ``U_exist, B_exist`` be the sum over existing ancestors and ``m_miss`` be the
             number of missing suffix nodes. Set ``R_U = U - U_exist``:
             - If ``R_U >= m_miss``, split ``R_U`` evenly across the ``m_miss`` suffix nodes
               (``q, r = divmod(R_U, m_miss)``; first ``r`` nodes receive ``q + 1``, rest ``q``).
             - Else, each missing suffix node receives ``1`` unit (so extending parent ``p`` with
               ``p/child`` assigns ``child`` ``max(1, U - U_exist)`` pages).
             Remaining bytes ``max(0, B - B_exist)`` are distributed proportionally to the newly
             allocated unit counts (remainder assigned to the final node).
          3. All missing L1 nodes are allocated via a single atomic ``Acquire`` so partial chains
             are never committed.

        - **Longest-Prefix Match (LPM) on ``get(k, U, B)``**:
          Walks ``P(k)`` root->leaf to find deepest contiguous L1-ready depth ``d_1`` and L2-ready
          depth ``d_2 >= d_1``. When ``aux_state_capacity > 0``, usable L1 depth ``d_1* <= d_1`` is
          truncated back to the deepest prefix node holding a live auxiliary recurrent-state slot
          (or ``0`` if none). If ``d_2 > d_1``, missing L2 suffix nodes ``P(k)[d_1:d_2]`` are
          promoted to L1 while borrowing shared ``READ`` leases on ``P(k)[:d_1]``, paying
          ``Fixed(restore_overhead_ns) + Flow(sum_{p in suffix} b_p + aux_state_bytes_per_entry)``.
          Otherwise, ``d_1* > 0`` emits ``'l1_hit'`` for ``P(k)[d_1* - 1]`` with cumulative pages
          ``sum_{p in P(k)[:d_1*]} u_p``; ``d_1* == 0`` emits ``'miss'``.

        - **Leaf-first LRU eviction**:
          L1 and L2 eviction only reclaim leaf nodes (nodes with zero resident children in that
          tier), unpinned (effective ``reader_count == 0``), and idle (not restoring/writing back).
          Evicting a leaf can expose its parent as a leaf in subsequent passes, protecting shared
          ancestor prefixes under capacity pressure.

        - **Coupled auxiliary state LRU (``aux_state_capacity > 0``)**:
          Each endpoint inserted via ``put`` or promoted via L2 restore acquires a slot in an LRU
          table of capacity ``aux_state_capacity`` (touched on hit/pin). When full, the oldest
          unpinned slot is evicted (``aux_state_evictions += 1``), shrinking usable LPM depth for
          that branch without freeing KV pages.

        - **Page-level partial tail eviction (``evict_granularity='page'``)**:
          First reclaims whole unpinned LRU leaves with ``u_v <= deficit``. If a positive deficit
          remains and the next eligible unpinned LRU leaf ``v`` satisfies ``u_v > deficit``, a
          dirty leaf without an L2 backup under ``write_back`` is written back whole first;
          otherwise only ``trim_u = deficit`` tail pages are trimmed, retaining
          ``keep_u = u_v - trim_u >= 1`` pages via atomic ``Retire`` + ``Allocate(l1_pool, keep_u)``
          while preserving ``v``'s LRU position and recording cumulative ``(trimmed_u, trimmed_b)``
          with exact proportional integer byte accounting (``keep_b = cur_b * keep_u // cur_u``,
          ``trim_b = cur_b - keep_b``). On subsequent ``get``, an L2-backed trimmed node restores
          only its missing tail ``restore_u = full_u - keep_u`` (``restore_b + aux_state_bytes_per_entry``)
          over ``restore_link`` before atomically merging back to ``full_u``; an unbacked trimmed
          node returns a partial L1 hit of ``ancestor_units + keep_u``.

        - **Lazy branching checkpoints (``lazy_branch_checkpoint=True``)**:
          Models hybrid recurrent-state + KV radix trees that defer intermediate checkpoints until
          a second branch actually forks at a node. On ``put(c_0, ..., c_{m-1})``, only the leaf
          endpoint ``c_{m-1}`` is unconditionally marked checkpointed; strict ancestors ``c_j``
          (``j < m - 1``) are materialized only if already checkpointed or flagged pending by a
          prior fork miss. On ``get``, if the deepest KV-matched node ``c_k`` is an uncheckpointed
          strict ancestor, ``c_k`` is flagged pending (``lazy_branch_misses += 1``) and usable
          depth truncates to the deepest strict ancestor holding a live checkpoint (or ``0``).

        - **Pin / Unpin & Write policies**:
          ``pin(k)`` atomically acquires ``Borrow(READ)`` leases on every node in ``P(k)``;
          ``unpin(k)`` releases the entire chain. ``write_through`` copies nodes to L2 on
          ``evict_link`` under ``Borrow(READ)`` either immediately (``write_through_min_hits == 0``)
          or once per-node L1 hits reach ``>= write_through_min_hits``. Each write-through node
          emits a ``"wt_setup"`` ``Fixed(write_through_overhead_ns)`` span (when
          ``write_through_overhead_ns > 0``) followed by a ``"wt"`` ``Flow(b_p + aux_state_bytes_per_entry,
          ((evict_link, 1),))`` span (or ``Fixed(0)`` when transfer bytes are zero). When
          ``write_through_async=True`` (default, preserving historical non-blocking runtime
          behavior), triggering ``put``/``get`` emits its ``cache_slice@1`` result immediately
          while write-through transfers contend asynchronously on ``evict_link``; when
          ``write_through_async=False``, the triggering ``put`` (for ``write_through_min_hits == 0``)
          or threshold-crossing ``get`` holds its single ``cache_slice@1`` reply in
          ``pending_wt_replies`` until every chain node requiring L2 backing (both newly initiated
          transfers, including across L2-eviction retries, and nodes already in ``wt_in_flight``)
          completes (skipping nodes already backed in L2 with ``l2.units >= l1.units``).
          ``write_back`` defers L1->L2 copy until leaf-first eviction targets a dirty leaf, adding
          ``evict_overhead_ns`` and ``aux_state_bytes_per_entry``.

    Reference(s):
        - Hierarchical prefix-tree KV caching with reference-counted / lease-protected leaf-first
          LRU eviction, two-tier offload/restore, and hit-threshold admission.
        - Coupled recurrent-state slot LRU and lazy fork-point checkpointing for hybrid
          attention + recurrent-state prefix caching.
        - Page-level partial tail eviction and tail-only L2 restore for long-context prefix reuse.
        - Synchronous vs. asynchronous write-through backup with per-node setup latency and shared
          physical-bus ``Flow`` contention (max-min fair sharing when ``evict_link`` shares a
          resource with foreground transfer operators).

    Applicability:
        Multi-turn branching workloads, shared repository/system prefixes, two-tier L1/L2 KV
        offload over shared DMA links (including synchronous or asynchronous write-through backup
        contending with foreground H2D/spill transfers on a shared physical PCIe bus), and hybrid
        attention + recurrent-state prefix caching.

    Simplifications & Omissions:
        - Path hierarchy uses explicit ``'/'`` delimiters rather than byte- or token-level online
          trie splitting.
        - Tree traversal, LPM lookup, and LRU bookkeeping consume zero host CPU cycles (attach
          separate host overhead stages if modeling host metadata stalls).
        - ``aux_state_bytes_per_entry`` is added once per restore, write-back, or write-through
          transfer ``Flow`` rather than per individual KV page.
        - ``write_through_overhead_ns`` is applied independently per node as a ``Fixed`` span
          before its ``Flow`` rather than serialized across a single host DMA submission queue.
        - Blocking ``write_through_async=False`` holds only the triggering ``put``/``get`` reply
          and does not serialize the actor's input port against independent concurrent operations.
        - Partial tail eviction trims strictly from the logical tail of a leaf node and preserves
          its single-object slot representation upon tail-only L2 merge.
    """
    required = {"write_policy", "restore_overhead_ns", "evict_overhead_ns"}
    optional = {
        "write_through_min_hits",
        "write_through_async",
        "write_through_overhead_ns",
        "aux_state_bytes_per_entry",
        "aux_state_capacity",
        "evict_granularity",
        "lazy_branch_checkpoint",
    }
    p = ctx.params
    if (
        not (required <= p.keys() <= (required | optional))
        or p["write_policy"] not in ("none", "write_through", "write_back")
        or not _nonneg_int(p["restore_overhead_ns"])
        or not _nonneg_int(p["evict_overhead_ns"])
        or not _nonneg_int(p.get("write_through_min_hits", 0))
        or not isinstance(p.get("write_through_async", True), bool)
        or not _nonneg_int(p.get("write_through_overhead_ns", 0))
        or not _nonneg_int(p.get("aux_state_bytes_per_entry", 0))
        or not _nonneg_int(p.get("aux_state_capacity", 0))
        or p.get("evict_granularity", "node") not in ("node", "page")
        or not isinstance(p.get("lazy_branch_checkpoint", False), bool)
    ):
        raise ValueError("invalid radix_prefix_cache parameters")

    write_policy = p["write_policy"]
    restore_overhead = p["restore_overhead_ns"]
    evict_overhead = p["evict_overhead_ns"]
    write_through_min_hits = p.get("write_through_min_hits", 0)
    write_through_async = p.get("write_through_async", True)
    write_through_overhead = p.get("write_through_overhead_ns", 0)
    aux_state_bytes = p.get("aux_state_bytes_per_entry", 0)
    aux_state_capacity = p.get("aux_state_capacity", 0)
    evict_granularity = p.get("evict_granularity", "node")
    lazy_branch_checkpoint = p.get("lazy_branch_checkpoint", False)
    l1_pool = ctx.resources["l1_pool"]
    l2_pool = ctx.resources["l2_pool"]
    restore_link = ctx.resources["restore_link"]
    evict_link = ctx.resources["evict_link"]
    actor = ctx.actor

    def _next_attempt(state: _RadixState, tag: str) -> tuple[_RadixState, tuple[str, int]]:
        num = state.attempts + 1
        return replace(state, attempts=num), (f"{actor}:{tag}", num)

    def _acquire_aux_slot(state: _RadixState, key: str) -> _RadixState:
        if aux_state_capacity <= 0:
            return state
        if key in state.aux_lru:
            return _with_radix_peaks(replace(state, aux_lru=_touch(state.aux_lru, key)))
        aux_lru = state.aux_lru
        evicted = state.aux_state_evictions
        checkpointed = state.checkpointed_nodes
        pinned = _pinned_node_keys(state)
        while len(aux_lru) >= aux_state_capacity:
            victim = next((k for k in aux_lru if k not in pinned and k != key), None)
            if victim is None:
                break
            aux_lru = _drop_lru(aux_lru, victim)
            evicted += 1
            if lazy_branch_checkpoint:
                checkpointed = checkpointed - {victim}
        if len(aux_lru) < aux_state_capacity:
            aux_lru = (*aux_lru, key)
        return _with_radix_peaks(
            replace(
                state,
                aux_lru=aux_lru,
                aux_state_evictions=evicted,
                checkpointed_nodes=checkpointed,
            )
        )

    def _record_put_checkpoints(state: _RadixState, chain: tuple[str, ...]) -> _RadixState:
        if not lazy_branch_checkpoint:
            return _acquire_aux_slot(state, chain[-1])
        checkpointed = state.checkpointed_nodes
        pending_cp = state.pending_branch_checkpoints
        materialized = state.materialized_branch_checkpoints
        cur = state
        # Materialize strict ancestors only if flagged pending by a prior fork miss.
        for anc in chain[:-1]:
            if anc in pending_cp:
                pending_cp = pending_cp - {anc}
                checkpointed = checkpointed | {anc}
                materialized += 1
                cur = replace(
                    cur,
                    checkpointed_nodes=checkpointed,
                    pending_branch_checkpoints=pending_cp,
                    materialized_branch_checkpoints=materialized,
                )
                cur = _acquire_aux_slot(cur, anc)
                checkpointed = cur.checkpointed_nodes
                pending_cp = cur.pending_branch_checkpoints
        leaf = chain[-1]
        checkpointed = checkpointed | {leaf}
        pending_cp = pending_cp - {leaf}
        cur = replace(
            cur,
            checkpointed_nodes=checkpointed,
            pending_branch_checkpoints=pending_cp,
            materialized_branch_checkpoints=materialized,
        )
        return _acquire_aux_slot(cur, leaf)

    def _install_trimmed_nodes(
        cur: _RadixState,
        trimmed_specs: tuple[_TrimSpec, ...],
        allocs: tuple[ObjectRef, ...],
        leases: tuple[int, ...],
    ) -> tuple[_RadixState, list]:
        l1 = cur.l1
        trimmed_tails = dict(cur.trimmed_tails)
        ver = cur.next_version
        effects: list = []
        trimmed_keys: set[str] = set()
        trim_count = 0
        trim_pages = 0
        for spec, ref, write_lease in zip(trimmed_specs, allocs, leases):
            l1 = l1.install(spec.key, ref, ver, spec.keep_units)
            prev_tu, prev_tb = trimmed_tails.get(spec.key, (0, 0))
            trimmed_tails[spec.key] = (prev_tu + spec.trim_units, prev_tb + spec.trim_bytes)
            effects.append(Publish(ref, ver, (actor,)))
            effects.append(Release(write_lease))
            trimmed_keys.add(spec.key)
            trim_count += 1
            trim_pages += spec.trim_units
            ver += 1
        cur = _with_radix_peaks(
            replace(
                cur,
                l1=l1,
                trimmed_tails=trimmed_tails,
                putting=cur.putting - trimmed_keys,
                next_version=ver,
                page_trimmed_evictions=cur.page_trimmed_evictions + trim_count,
                trimmed_pages_total=cur.trimmed_pages_total + trim_pages,
            )
        )
        return cur, effects

    def _emit_standalone_trim(
        state: _RadixState,
        trimmed_specs: tuple[_TrimSpec, ...],
        *,
        evict_reply: tuple[str, str, int] | None = None,
    ) -> tuple[_RadixState, list]:
        if not trimmed_specs:
            return state, []
        state, attempt = _next_attempt(state, "trim")
        pending = {
            **state.pending_acquires,
            attempt: _PendingRadixOp(
                kind="trim_l1",
                op_id=evict_reply[0] if evict_reply is not None else f"trim_{attempt[1]}",
                key=trimmed_specs[0].key,
                total_units=sum(s.keep_units for s in trimmed_specs),
                total_bytes=0,
                trimmed_specs=trimmed_specs,
                evict_reply=evict_reply,
            ),
        }
        state = replace(state, pending_acquires=pending)
        claims = tuple(Allocate(l1_pool, s.keep_units) for s in trimmed_specs)
        return state, [Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT")]

    def _plan_node_specs(
        state: _RadixState, key: str, total_units: int, total_bytes: int
    ) -> tuple[tuple[str, ...], list[tuple[str, int, int]]]:
        """Determine (node_key, units, bytes) for every prefix node along key."""
        chain = _prefix_chain(key)
        explicit = _parse_explicit_units(key)
        if explicit is not None:
            b_split = _split_proportional(total_bytes, explicit)
            specs: list[tuple[str, int, int]] = []
            for k, u, b in zip(chain, explicit, b_split):
                meta = state.node_meta.get(k)
                if meta is not None and (
                    state.l1._find(k) is not None or state.l2._find(k) is not None
                ):
                    specs.append((k, meta.units, meta.size_bytes))
                else:
                    specs.append((k, u, b))
            return chain, specs

        specs_existing: list[tuple[str, int, int]] = []
        missing_keys: list[str] = []
        existing_units = 0
        existing_bytes = 0
        for k in chain:
            meta = state.node_meta.get(k)
            if meta is not None and (
                state.l1._find(k) is not None or state.l2._find(k) is not None
            ):
                specs_existing.append((k, meta.units, meta.size_bytes))
                existing_units += meta.units
                existing_bytes += meta.size_bytes
            else:
                missing_keys.append(k)

        if not missing_keys:
            return chain, specs_existing

        m_miss = len(missing_keys)
        rem_units = total_units - existing_units
        if rem_units >= m_miss:
            q, r = divmod(rem_units, m_miss)
            miss_units = tuple(q + (1 if i < r else 0) for i in range(m_miss))
        else:
            miss_units = (1,) * m_miss
        rem_bytes = max(0, total_bytes - existing_bytes)
        miss_bytes = _split_proportional(rem_bytes, miss_units)

        by_key: dict[str, tuple[int, int]] = {k: (u, b) for k, u, b in specs_existing}
        for k, u, b in zip(missing_keys, miss_units, miss_bytes):
            by_key[k] = (u, b)
        return chain, [(k, by_key[k][0], by_key[k][1]) for k in chain]

    def _evict_l2_for(state: _RadixState, units: int, exclude: set[str], view):
        """Evict unpinned L2 leaf nodes in LRU order until enough free pages exist."""
        effects: list = []
        free = view.pool(l2_pool).free
        l2 = state.l2
        l2_lru = state.l2_lru
        evicted = state.l2_evictions

        while free < units:
            parents = _parent_set(l2)
            made_progress = False
            for victim in tuple(l2_lru):
                if victim in exclude or victim in parents:
                    continue
                entry = l2._find(victim)
                if entry is None:
                    l2_lru = _drop_lru(l2_lru, victim)
                    made_progress = True
                    break
                nxt_l2, retire = l2.evict(victim, view)
                if retire is not None:
                    l2 = nxt_l2
                    l2_lru = _drop_lru(l2_lru, victim)
                    effects.append(retire)
                    free += entry.units
                    evicted += 1
                    made_progress = True
                    break
            if not made_progress:
                break

        nxt = _prune_meta(replace(state, l2=l2, l2_lru=l2_lru, l2_evictions=evicted))
        return nxt, effects, free

    def _start_writeback(state: _RadixState, victim: str, view):
        entry = state.l1._find(victim)
        meta = state.node_meta[victim]
        assert entry is not None
        state, l2_effects, _ = _evict_l2_for(state, entry.units, {victim}, view)
        state, attempt = _next_attempt(state, "wb")
        op_id = f"wb_{attempt[1]}"
        pending = {
            **state.pending_acquires,
            attempt: _PendingRadixOp(
                kind="wb_l2",
                op_id=op_id,
                key=victim,
                total_units=entry.units,
                total_bytes=meta.size_bytes,
                l1_ref=entry.ref,
            ),
        }
        state = replace(
            state,
            writing_back=state.writing_back | {victim},
            pending_acquires=pending,
        )
        claims = (Borrow(entry.ref, "READ"), Allocate(l2_pool, entry.units))
        return state, [
            *l2_effects,
            Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT"),
        ]

    def _free_l1_for(
        state: _RadixState,
        units: int,
        exclude: set[str],
        view,
        *,
        extra_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        """Reclaim L1 pages strictly leaf-first in LRU order, protecting shared ancestors."""
        effects: list = []
        free = view.pool(l1_pool).free + extra_free
        rel = released_reads or {}
        l1 = state.l1
        l1_lru = state.l1_lru
        l1_dirty = state.l1_dirty
        l1_hits_by_key = state.l1_hits_by_key
        aux_lru = state.aux_lru
        trimmed_tails = state.trimmed_tails
        putting = state.putting
        evicted = state.l1_evictions
        wb_started = False
        attempted_wb: set[str] = set()
        trimmed_specs: list[_TrimSpec] = []

        while free < units:
            parents = _parent_set(l1)
            deficit = units - free
            made_progress = False
            for victim in tuple(l1_lru):
                if (
                    victim in exclude
                    or victim in parents
                    or victim in state.writing_back
                    or victim in putting
                    or victim in attempted_wb
                ):
                    continue
                entry = l1._find(victim)
                if entry is None:
                    l1_lru = _drop_lru(l1_lru, victim)
                    made_progress = True
                    break
                if evict_granularity == "page" and entry.units > deficit:
                    continue
                obj = view.object(entry.ref)
                if obj is None or obj.retiring or obj.has_writer:
                    continue
                effective_readers = obj.reader_count - rel.get(entry.ref, 0)
                if effective_readers > 0:
                    continue
                needs_wb = (
                    write_policy == "write_back"
                    and victim in l1_dirty
                    and state.l2._find(victim) is None
                )
                if needs_wb:
                    state = replace(
                        state,
                        l1=l1,
                        l1_lru=l1_lru,
                        l1_dirty=l1_dirty,
                        l1_hits_by_key=l1_hits_by_key,
                        aux_lru=aux_lru,
                        trimmed_tails=trimmed_tails,
                        putting=putting,
                        l1_evictions=evicted,
                    )
                    state, wb_eff = _start_writeback(state, victim, view)
                    effects.extend(wb_eff)
                    wb_started = True
                    attempted_wb.add(victim)
                    l1, l1_lru, l1_dirty, l1_hits_by_key, aux_lru, evicted = (
                        state.l1,
                        state.l1_lru,
                        state.l1_dirty,
                        state.l1_hits_by_key,
                        state.aux_lru,
                        state.l1_evictions,
                    )
                    trimmed_tails = state.trimmed_tails
                    putting = state.putting
                    made_progress = True
                    break
                if rel.get(entry.ref, 0) == 0:
                    nxt_l1, retire = l1.evict(victim, view)
                else:
                    remaining = tuple(pair for pair in l1.entries if pair[0] != victim)
                    nxt_l1, retire = SlotCache(remaining), Retire(entry.ref)
                if retire is not None:
                    l1 = nxt_l1
                    l1_lru = _drop_lru(l1_lru, victim)
                    l1_dirty = l1_dirty - {victim}
                    l1_hits_by_key = _drop_dict(l1_hits_by_key, victim)
                    aux_lru = _drop_lru(aux_lru, victim)
                    trimmed_tails = _drop_dict(trimmed_tails, victim)
                    effects.append(retire)
                    free += entry.units
                    evicted += 1
                    made_progress = True
                    break
            if not made_progress and evict_granularity == "page" and free < units:
                deficit = units - free
                for victim in tuple(l1_lru):
                    if (
                        victim in exclude
                        or victim in parents
                        or victim in state.writing_back
                        or victim in putting
                        or victim in attempted_wb
                    ):
                        continue
                    entry = l1._find(victim)
                    if entry is None or entry.units <= deficit:
                        continue
                    obj = view.object(entry.ref)
                    if obj is None or obj.retiring or obj.has_writer:
                        continue
                    effective_readers = obj.reader_count - rel.get(entry.ref, 0)
                    if effective_readers > 0:
                        continue
                    needs_wb = (
                        write_policy == "write_back"
                        and victim in l1_dirty
                        and state.l2._find(victim) is None
                    )
                    if needs_wb:
                        state = replace(
                            state,
                            l1=l1,
                            l1_lru=l1_lru,
                            l1_dirty=l1_dirty,
                            l1_hits_by_key=l1_hits_by_key,
                            aux_lru=aux_lru,
                            trimmed_tails=trimmed_tails,
                            putting=putting,
                            l1_evictions=evicted,
                        )
                        state, wb_eff = _start_writeback(state, victim, view)
                        effects.extend(wb_eff)
                        wb_started = True
                        attempted_wb.add(victim)
                        l1, l1_lru, l1_dirty, l1_hits_by_key, aux_lru, evicted = (
                            state.l1,
                            state.l1_lru,
                            state.l1_dirty,
                            state.l1_hits_by_key,
                            state.aux_lru,
                            state.l1_evictions,
                        )
                        trimmed_tails = state.trimmed_tails
                        putting = state.putting
                        made_progress = True
                        break
                    trim_units = deficit
                    keep_units = entry.units - trim_units
                    meta = state.node_meta.get(victim)
                    _prev_tu, prev_tb = trimmed_tails.get(victim, (0, 0))
                    full_bytes = meta.size_bytes if meta is not None else 0
                    cur_bytes = max(0, full_bytes - prev_tb)
                    keep_bytes = cur_bytes * keep_units // entry.units
                    trim_bytes = cur_bytes - keep_bytes
                    if rel.get(entry.ref, 0) == 0:
                        nxt_l1, retire = l1.evict(victim, view)
                    else:
                        remaining = tuple(pair for pair in l1.entries if pair[0] != victim)
                        nxt_l1, retire = SlotCache(remaining), Retire(entry.ref)
                    if retire is not None:
                        l1 = nxt_l1
                        putting = putting | {victim}
                        effects.append(retire)
                        trimmed_specs.append(
                            _TrimSpec(
                                key=victim,
                                keep_units=keep_units,
                                keep_bytes=keep_bytes,
                                trim_units=trim_units,
                                trim_bytes=trim_bytes,
                            )
                        )
                        free += trim_units
                        made_progress = True
                        break
            if not made_progress:
                break

        nxt = _prune_meta(
            replace(
                state,
                l1=l1,
                l1_lru=l1_lru,
                l1_dirty=l1_dirty,
                l1_hits_by_key=l1_hits_by_key,
                aux_lru=aux_lru,
                trimmed_tails=trimmed_tails,
                putting=putting,
                l1_evictions=evicted,
            )
        )
        return nxt, effects, free, wb_started, tuple(trimmed_specs)

    def _schedule_write_through_nodes(
        state: _RadixState, op_id: str, keys: tuple[str, ...], view
    ) -> tuple[_RadixState, list, frozenset[str]]:
        effects: list = []
        awaited: set[str] = set()
        if write_policy != "write_through":
            return state, effects, frozenset()
        for k in keys:
            if k in state.wt_in_flight:
                awaited.add(k)
                continue
            if k in state.writing_back or k in state.trimmed_tails:
                continue
            entry1 = state.l1._find(k)
            if entry1 is None:
                continue
            old_l2 = state.l2._find(k)
            if old_l2 is not None and old_l2.units >= entry1.units:
                continue
            if old_l2 is not None:
                nxt_l2, retire_l2 = state.l2.evict(k, view)
                if retire_l2 is not None:
                    state = replace(state, l2=nxt_l2, l2_lru=_drop_lru(state.l2_lru, k))
                    effects.append(retire_l2)
                else:
                    continue
            state, l2_eff, _ = _evict_l2_for(state, entry1.units, {k}, view)
            effects.extend(l2_eff)
            meta = state.node_meta.get(k)
            size_bytes = meta.size_bytes if meta is not None else 0
            state, wt_attempt = _next_attempt(state, "wt")
            wt_op_id = f"{op_id}_wt{wt_attempt[1]}"
            wt_pending = {
                **state.pending_acquires,
                wt_attempt: _PendingRadixOp(
                    kind="wt_l2",
                    op_id=wt_op_id,
                    key=k,
                    total_units=entry1.units,
                    total_bytes=size_bytes,
                    l1_ref=entry1.ref,
                ),
            }
            state = replace(
                state,
                wt_in_flight=state.wt_in_flight | {k},
                pending_acquires=wt_pending,
            )
            awaited.add(k)
            claims = (Borrow(entry1.ref, "READ"), Allocate(l2_pool, entry1.units))
            effects.append(Acquire(wt_attempt, claims, mode="ATOMIC", on_busy="REJECT"))
        return state, effects, frozenset(awaited)

    def _resolve_pending_wt_replies(
        state: _RadixState, finished_key: str
    ) -> tuple[_RadixState, list]:
        if not state.pending_wt_replies:
            return state, []
        still_pending: list[tuple[frozenset[str], tuple]] = []
        effects: list = []
        changed = False
        for wait_keys, reply in state.pending_wt_replies:
            if finished_key in wait_keys:
                changed = True
                rem = wait_keys - {finished_key}
                if not rem:
                    effects.append(Emit("result", reply))
                else:
                    still_pending.append((rem, reply))
            else:
                still_pending.append((wait_keys, reply))
        if not changed:
            return state, effects
        return replace(state, pending_wt_replies=tuple(still_pending)), effects

    def _lpm_depths(state: _RadixState, chain: tuple[str, ...], view):
        """Return (l1_depth, l2_depth, usable_l1_depth, blocked_on_put, blocked_on_restore)."""
        l1_depth = 0
        for k in chain:
            if k in state.putting:
                return l1_depth, l1_depth, 0, True, False
            if k in state.restoring:
                return l1_depth, l1_depth, 0, False, True
            hit1 = state.l1.lookup(k, view)
            if hit1 is not None:
                hit2 = state.l2.lookup(k, view)
                if hit2 is not None and hit2.units > hit1.units:
                    # Stop full L1 depth before a trimmed L2-backed node so tail-only restore triggers.
                    break
                l1_depth += 1
            else:
                break

        l2_depth = l1_depth
        for k in chain[l1_depth:]:
            if k in state.restoring:
                return l1_depth, l2_depth, 0, False, True
            if state.l2.lookup(k, view) is not None:
                l2_depth += 1
            else:
                break

        usable_l1_depth = l1_depth
        if aux_state_capacity > 0:
            aux_set = set(state.aux_lru)
            usable_l1_depth = 0
            for d in range(l1_depth, 0, -1):
                if chain[d - 1] in aux_set:
                    usable_l1_depth = d
                    break

        return l1_depth, l2_depth, usable_l1_depth, False, False

    def _usable_checkpoint_depth(state: _RadixState, chain: tuple[str, ...], max_depth: int) -> int:
        aux_set = set(state.aux_lru) if aux_state_capacity > 0 else None
        for d in range(max_depth, 0, -1):
            node = chain[d - 1]
            if node in state.checkpointed_nodes and (aux_set is None or node in aux_set):
                return d
        return 0

    def _handle_op(
        state: _RadixState,
        payload: tuple,
        view,
        *,
        extra_l1_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        op_id, action, key, units, size_bytes = payload

        if action == "probe":
            chain = _prefix_chain(key)
            l1_depth, l2_depth, usable_l1, _, _ = _lpm_depths(state, chain, view)
            if lazy_branch_checkpoint:
                match_depth = max(l1_depth, l2_depth)
                if (
                    0 < match_depth < len(chain)
                    and chain[match_depth - 1] not in state.checkpointed_nodes
                ):
                    fallback_d = _usable_checkpoint_depth(state, chain, match_depth - 1)
                    l1_depth = min(l1_depth, fallback_d)
                    l2_depth = min(l2_depth, fallback_d)
                    usable_l1 = min(usable_l1, fallback_d)
            if l2_depth > l1_depth:
                matched_key = chain[l2_depth - 1]
                total_u = sum(state.l1.lookup(k, view).units for k in chain[:l1_depth]) + sum(
                    state.l2.lookup(k, view).units for k in chain[l1_depth:l2_depth]
                )
                leaf = state.l2.lookup(matched_key, view)
                assert leaf is not None
                return state, [
                    Emit(
                        "result", (op_id, matched_key, "l2_hit", total_u, 0, leaf.ref, leaf.version)
                    )
                ]
            if usable_l1 > 0:
                matched_key = chain[usable_l1 - 1]
                total_u = sum(state.l1.lookup(k, view).units for k in chain[:usable_l1])
                leaf = state.l1.lookup(matched_key, view)
                assert leaf is not None
                return replace(state, l1_hits=state.l1_hits + 1), [
                    Emit(
                        "result", (op_id, matched_key, "l1_hit", total_u, 0, leaf.ref, leaf.version)
                    )
                ]
            return replace(state, misses=state.misses + 1), [
                Emit("result", (op_id, key, "miss", units, 0, None, 0))
            ]

        if action == "pin":
            chain = _prefix_chain(key)
            entries = []
            for k in chain:
                hit1 = state.l1.lookup(k, view)
                if hit1 is None:
                    return replace(state, misses=state.misses + 1), [
                        Emit("result", (op_id, key, "miss", units, 0, None, 0))
                    ]
                entries.append(hit1)
            state, attempt = _next_attempt(state, "pin")
            pending = {
                **state.pending_acquires,
                attempt: _PendingRadixOp(
                    kind="pin_l1",
                    op_id=op_id,
                    key=key,
                    total_units=sum(e.units for e in entries),
                    total_bytes=0,
                    chain=chain,
                ),
            }
            state = replace(
                state, l1_lru=_touch_many(state.l1_lru, chain), pending_acquires=pending
            )
            if aux_state_capacity > 0 and key in state.aux_lru:
                state = replace(state, aux_lru=_touch(state.aux_lru, key))
            claims = tuple(Borrow(e.ref, "READ") for e in entries)
            return state, [Acquire(attempt, claims, mode="ATOMIC")]

        if action == "unpin":
            key_pins = state.pin_by_key.get(key, ())
            if not key_pins:
                raise ValueError(f"no active pin on key {key!r} for {actor}")
            pin_op = key_pins[0]
            pins = dict(state.pins)
            _, chain_leases = pins.pop(pin_op)
            pin_by_key = dict(state.pin_by_key)
            if len(key_pins) == 1:
                del pin_by_key[key]
            else:
                pin_by_key[key] = key_pins[1:]
            state = replace(state, pins=pins, pin_by_key=pin_by_key)
            effects = [Release(lease) for _, lease in chain_leases]
            effects.append(Emit("result", (op_id, key, "unpinned", 0, 0, None, 0)))
            return state, effects

        if action == "evict":
            base_free = view.pool(l1_pool).free
            target = base_free + units
            state, evict_eff, after_free, wb_started, trimmed_specs = _free_l1_for(
                state,
                target,
                set(),
                view,
                extra_free=extra_l1_free,
                released_reads=released_reads,
            )
            freed = max(0, after_free - base_free)
            if trimmed_specs:
                state, trim_eff = _emit_standalone_trim(
                    state, trimmed_specs, evict_reply=(op_id, key, freed)
                )
                return state, [*evict_eff, *trim_eff]
            if freed == 0 and wb_started:
                return replace(state, blocked=(*state.blocked, payload)), evict_eff
            return state, [
                *evict_eff,
                Emit("result", (op_id, key, "evicted", freed, 0, None, 0)),
            ]

        if action == "get":
            chain = _prefix_chain(key)
            state = replace(state, requested_pages_total=state.requested_pages_total + units)
            l1_depth, l2_depth, usable_l1, wait_put, wait_restore = _lpm_depths(state, chain, view)
            if wait_put or wait_restore:
                return replace(state, blocked=(*state.blocked, payload)), []

            if lazy_branch_checkpoint:
                match_depth = max(l1_depth, l2_depth)
                if 0 < match_depth < len(chain):
                    fork_key = chain[match_depth - 1]
                    if fork_key not in state.checkpointed_nodes:
                        state = replace(
                            state,
                            pending_branch_checkpoints=state.pending_branch_checkpoints
                            | {fork_key},
                            lazy_branch_misses=state.lazy_branch_misses + 1,
                        )
                        fallback_d = _usable_checkpoint_depth(state, chain, match_depth - 1)
                        l1_depth = min(l1_depth, fallback_d)
                        l2_depth = min(l2_depth, fallback_d)
                        usable_l1 = min(usable_l1, fallback_d)

            if l2_depth > l1_depth:
                l1_ancestors = chain[:l1_depth]
                l1_anc_entries = [state.l1.lookup(k, view) for k in l1_ancestors]
                l1_anc_units = sum(e.units for e in l1_anc_entries if e is not None)
                suffix = chain[l1_depth:l2_depth]
                suffix_specs: list[tuple[str, int, int]] = []
                restore_node_plans: list[tuple[str, int, int, int, ObjectRef | None]] = []
                l2_refs: list[ObjectRef] = []
                tail_l1_refs: list[ObjectRef] = []
                alloc_restore_units = 0
                full_restore_units = 0
                for k in suffix:
                    hit2 = state.l2.lookup(k, view)
                    assert hit2 is not None
                    hit1 = state.l1.lookup(k, view)
                    meta = state.node_meta.get(k)
                    full_b = meta.size_bytes if meta is not None else 0
                    if hit1 is not None and hit2.units > hit1.units:
                        obj1 = view.object(hit1.ref)
                        if obj1 is None or obj1.retiring or obj1.has_writer:
                            return replace(state, blocked=(*state.blocked, payload)), []
                        restore_u = hit2.units - hit1.units
                        trimmed = state.trimmed_tails.get(k)
                        if trimmed is not None and trimmed[0] == restore_u:
                            restore_b = trimmed[1]
                        else:
                            keep_b = full_b * hit1.units // hit2.units
                            restore_b = max(0, full_b - keep_b)
                        suffix_specs.append((k, restore_u, restore_b))
                        restore_node_plans.append((k, restore_u, restore_b, hit2.units, hit1.ref))
                        tail_l1_refs.append(hit1.ref)
                        alloc_restore_units += restore_u
                    else:
                        suffix_specs.append((k, hit2.units, full_b))
                        restore_node_plans.append((k, hit2.units, full_b, hit2.units, None))
                        alloc_restore_units += hit2.units
                    l2_refs.append(hit2.ref)
                    full_restore_units += hit2.units
                if full_restore_units > view.pool(l1_pool).capacity:
                    raise RuntimeError(f"{actor}: restore units exceed l1_pool capacity")
                exclude = set(chain[:l2_depth])
                state, evict_eff, free, wb_started, trimmed_specs = _free_l1_for(
                    state,
                    alloc_restore_units,
                    exclude,
                    view,
                    extra_free=extra_l1_free,
                    released_reads=released_reads,
                )
                if free < alloc_restore_units:
                    if trimmed_specs:
                        state, trim_eff = _emit_standalone_trim(state, trimmed_specs)
                        evict_eff.extend(trim_eff)
                    if (
                        not wb_started
                        and not state.writing_back
                        and not state.pins
                        and not state.active_transfers
                        and not state.wt_in_flight
                    ):
                        l1_owned = sum(e.units for _, e in state.l1.entries)
                        if view.pool(l1_pool).capacity - free > l1_owned:
                            return replace(state, misses=state.misses + 1), [
                                *evict_eff,
                                Emit("result", (op_id, key, "miss", units, 0, None, 0)),
                            ]
                        raise RuntimeError(f"{actor}: cannot free L1 space for {key!r}")
                    return replace(state, blocked=(*state.blocked, payload)), evict_eff
                is_partial = (chain[l2_depth - 1] != key) or (
                    l1_anc_units + full_restore_units < units
                )
                state, attempt = _next_attempt(state, "restore")
                pending = {
                    **state.pending_acquires,
                    attempt: _PendingRadixOp(
                        kind="restore_l1",
                        op_id=op_id,
                        key=chain[l2_depth - 1],
                        total_units=l1_anc_units + full_restore_units,
                        total_bytes=sum(b for _, _, b in suffix_specs),
                        chain=chain[:l2_depth],
                        node_specs=tuple(suffix_specs),
                        l1_ancestor_keys=l1_ancestors,
                        l1_ancestor_units=l1_anc_units,
                        l2_refs=tuple(l2_refs),
                        orig_key=key,
                        req_units=units,
                        is_partial=is_partial,
                        trimmed_specs=trimmed_specs,
                        restore_node_plans=tuple(restore_node_plans),
                    ),
                }
                state = replace(
                    state,
                    l2_lru=_touch_many(state.l2_lru, suffix),
                    restoring=state.restoring | set(suffix),
                    pending_acquires=pending,
                )
                # Borrow L1 ancestors, Borrow trimmed L1 heads, Borrow L2 suffix, Allocate L1 suffix/tails,
                # and atomically re-allocate any trimmed victim heads.
                claims = (
                    *(Borrow(e.ref, "READ") for e in l1_anc_entries if e is not None),
                    *(Borrow(ref, "READ") for ref in tail_l1_refs),
                    *(Borrow(ref, "READ") for ref in l2_refs),
                    *(Allocate(l1_pool, u) for _, u, _ in suffix_specs),
                    *(Allocate(l1_pool, s.keep_units) for s in trimmed_specs),
                )
                return state, [
                    *evict_eff,
                    Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT"),
                ]

            if usable_l1 > 0:
                matched_chain = chain[:usable_l1]
                matched_key = matched_chain[-1]
                matched_units = sum(state.l1.lookup(k, view).units for k in matched_chain)
                leaf = state.l1.lookup(matched_key, view)
                assert leaf is not None
                hits_map = dict(state.l1_hits_by_key)
                wt_candidates: list[str] = []
                for k in matched_chain:
                    hits_map[k] = hits_map.get(k, 0) + 1
                    if write_through_min_hits >= 1 and hits_map[k] >= write_through_min_hits:
                        wt_candidates.append(k)
                is_partial = (matched_key != key) or (matched_units < units)
                state = replace(
                    state,
                    l1_lru=_touch_many(state.l1_lru, matched_chain),
                    l1_hits_by_key=hits_map,
                    l1_hits=state.l1_hits + 1,
                    partial_l1_hits=state.partial_l1_hits + (1 if is_partial else 0),
                    matched_pages_total=state.matched_pages_total + matched_units,
                )
                if aux_state_capacity > 0 and matched_key in state.aux_lru:
                    state = replace(state, aux_lru=_touch(state.aux_lru, matched_key))
                hit_reply = (op_id, matched_key, "l1_hit", matched_units, 0, leaf.ref, leaf.version)
                effects: list = []
                awaited: frozenset[str] = frozenset()
                wt_eff: list = []
                if write_policy == "write_through" and wt_candidates:
                    state, wt_eff, awaited = _schedule_write_through_nodes(
                        state, op_id, tuple(wt_candidates), view
                    )
                if not write_through_async and awaited:
                    state = replace(
                        state,
                        pending_wt_replies=(*state.pending_wt_replies, (awaited, hit_reply)),
                    )
                else:
                    effects.append(Emit("result", hit_reply))
                effects.extend(wt_eff)
                return state, effects

            return replace(state, misses=state.misses + 1), [
                Emit("result", (op_id, key, "miss", units, 0, None, 0))
            ]

        if action == "put":
            chain = _prefix_chain(key)
            if any(
                k in state.restoring or k in state.writing_back or k in state.putting for k in chain
            ):
                return replace(state, blocked=(*state.blocked, payload)), []

            chain, node_specs = _plan_node_specs(state, key, units, size_bytes)
            missing_specs = [(k, u, b) for k, u, b in node_specs if state.l1._find(k) is None]
            replace_eff: list = []
            reclaimed = 0

            if not missing_specs:
                current_total = sum(state.l1._find(k).units for k in chain)
                leaf = state.l1._find(key)
                assert leaf is not None
                if units <= current_total:
                    state = replace(state, l1_lru=_touch_many(state.l1_lru, chain))
                    state = _record_put_checkpoints(state, chain)
                    return state, [
                        Emit(
                            "result",
                            (op_id, key, "l1_hit", current_total, 0, leaf.ref, leaf.version),
                        )
                    ]
                # Upgrade leaf only if it has no L1 children and is unpinned.
                parents = _parent_set(state.l1)
                obj = view.object(leaf.ref)
                rel = released_reads or {}
                eff_readers = (obj.reader_count - rel.get(leaf.ref, 0)) if obj else 0
                parent_units = current_total - leaf.units
                new_leaf_units = units - parent_units
                if (
                    key in parents
                    or obj is None
                    or obj.retiring
                    or obj.has_writer
                    or eff_readers > 0
                    or key in state.wt_in_flight
                    or new_leaf_units > view.pool(l1_pool).capacity
                ):
                    state = replace(state, l1_lru=_touch_many(state.l1_lru, chain))
                    state = _record_put_checkpoints(state, chain)
                    return state, [
                        Emit(
                            "result",
                            (op_id, key, "l1_hit", current_total, 0, leaf.ref, leaf.version),
                        )
                    ]
                parent_bytes = sum(
                    state.node_meta[k].size_bytes for k in chain[:-1] if k in state.node_meta
                )
                new_leaf_bytes = max(0, size_bytes - parent_bytes)
                remaining = tuple(pair for pair in state.l1.entries if pair[0] != key)
                state = replace(
                    state,
                    l1=SlotCache(remaining),
                    l1_lru=_drop_lru(state.l1_lru, key),
                    l1_dirty=state.l1_dirty - {key},
                    l1_hits_by_key=_drop_dict(state.l1_hits_by_key, key),
                    trimmed_tails=_drop_dict(state.trimmed_tails, key),
                )
                replace_eff.append(Retire(leaf.ref))
                reclaimed = leaf.units
                missing_specs = [(key, new_leaf_units, new_leaf_bytes)]

            alloc_units = sum(u for _, u, _ in missing_specs)
            if alloc_units > view.pool(l1_pool).capacity:
                return replace(state, put_skipped=state.put_skipped + 1), [
                    *replace_eff,
                    Emit("result", (op_id, key, "miss", 0, 0, None, 0)),
                ]
            exclude = set(chain)
            state, evict_eff, free, wb_started, trimmed_specs = _free_l1_for(
                state,
                alloc_units,
                exclude,
                view,
                extra_free=extra_l1_free + reclaimed,
                released_reads=released_reads,
            )
            if free < alloc_units:
                if trimmed_specs:
                    state, trim_eff = _emit_standalone_trim(state, trimmed_specs)
                    evict_eff.extend(trim_eff)
                if (
                    not wb_started
                    and not state.writing_back
                    and not state.pins
                    and not state.active_transfers
                    and not state.wt_in_flight
                ):
                    l1_owned = sum(e.units for _, e in state.l1.entries)
                    if view.pool(l1_pool).capacity - free > l1_owned:
                        return replace(state, put_skipped=state.put_skipped + 1), [
                            *replace_eff,
                            *evict_eff,
                            Emit("result", (op_id, key, "miss", 0, 0, None, 0)),
                        ]
                    raise RuntimeError(f"{actor}: cannot free L1 space for {key!r}")
                return replace(state, blocked=(*state.blocked, payload)), [*replace_eff, *evict_eff]

            total_after = (
                sum(
                    (state.l1.lookup(k, view).units if state.l1.lookup(k, view) is not None else 0)
                    for k in chain
                )
                + alloc_units
            )
            state, attempt = _next_attempt(state, "put")
            pending = {
                **state.pending_acquires,
                attempt: _PendingRadixOp(
                    kind="put_l1",
                    op_id=op_id,
                    key=key,
                    total_units=total_after,
                    total_bytes=size_bytes,
                    chain=chain,
                    node_specs=tuple(missing_specs),
                    trimmed_specs=trimmed_specs,
                ),
            }
            missing_keys = {k for k, _, _ in missing_specs}
            state = replace(
                state,
                putting=state.putting | missing_keys,
                pending_acquires=pending,
            )
            claims = (
                *(Allocate(l1_pool, u) for _, u, _ in missing_specs),
                *(Allocate(l1_pool, s.keep_units) for s in trimmed_specs),
            )
            return state, [
                *replace_eff,
                *evict_eff,
                Acquire(attempt, claims, mode="ATOMIC", on_busy="REJECT"),
            ]

        raise ValueError(f"unsupported cache action {action!r}")

    def _retry_blocked(
        state: _RadixState,
        view,
        *,
        extra_l1_free: int = 0,
        released_reads: dict[ObjectRef, int] | None = None,
    ):
        if not state.blocked:
            return state, []
        queued = state.blocked
        state = replace(state, blocked=())
        effects: list = []
        rem_extra = extra_l1_free
        for payload in queued:
            before_pending = len(state.pending_acquires)
            state, more = _handle_op(
                state,
                payload,
                view,
                extra_l1_free=rem_extra,
                released_reads=released_reads,
            )
            effects.extend(more)
            if len(state.pending_acquires) > before_pending:
                rem_extra = max(0, rem_extra - payload[3])
        return state, effects

    def _start_restore_transfer(
        op_id: str,
        key: str,
        total_units: int,
        base_bytes: int,
        l1_refs: tuple[ObjectRef, ...],
        l1_leases: tuple[int, ...],
        l2_refs: tuple[ObjectRef, ...],
        l2_leases: tuple[int, ...],
        node_specs: tuple[tuple[str, int, int], ...],
        l1_anc_leases: tuple[int, ...],
        l1_anc_units: int,
        req_units: int,
        is_partial: bool,
        restore_node_plans: tuple[tuple[str, int, int, int, ObjectRef | None], ...] = (),
        tail_l1_leases: tuple[int, ...] = (),
        orig_key: str = "",
    ):
        xfer_bytes = base_bytes + aux_state_bytes
        all_leases = (*l1_anc_leases, *tail_l1_leases, *l2_leases, *l1_leases)
        if restore_overhead > 0:
            name = f"{actor}:{op_id}:restore_setup"
            return (
                name,
                _ActiveRadixTransfer(
                    "restore_setup",
                    op_id,
                    key,
                    total_units,
                    xfer_bytes,
                    l1_refs,
                    l1_leases,
                    l2_refs,
                    l2_leases,
                    node_specs=node_specs,
                    l1_ancestor_leases=l1_anc_leases,
                    l1_ancestor_units=l1_anc_units,
                    req_units=req_units,
                    is_partial=is_partial,
                    restore_node_plans=restore_node_plans,
                    tail_l1_leases=tail_l1_leases,
                    orig_key=orig_key,
                ),
                Start(name, Fixed(restore_overhead), all_leases, correlation_ids=(op_id,)),
            )
        name = f"{actor}:{op_id}:restore"
        work = Flow(xfer_bytes, ((restore_link, 1),)) if xfer_bytes > 0 else Fixed(0)
        return (
            name,
            _ActiveRadixTransfer(
                "restore",
                op_id,
                key,
                total_units,
                xfer_bytes,
                l1_refs,
                l1_leases,
                l2_refs,
                l2_leases,
                node_specs=node_specs,
                l1_ancestor_leases=l1_anc_leases,
                l1_ancestor_units=l1_anc_units,
                req_units=req_units,
                is_partial=is_partial,
                restore_node_plans=restore_node_plans,
                tail_l1_leases=tail_l1_leases,
                orig_key=orig_key,
            ),
            Start(name, work, all_leases, correlation_ids=(op_id,)),
        )

    def _start_single_transfer(
        kind: str,
        op_id: str,
        key: str,
        units: int,
        base_bytes: int,
        l1_ref: ObjectRef,
        l1_lease: int,
        l2_ref: ObjectRef,
        l2_lease: int,
    ):
        xfer_bytes = base_bytes + aux_state_bytes
        if kind == "wb":
            if evict_overhead > 0:
                name = f"{actor}:{op_id}:evict_setup"
                return (
                    name,
                    _ActiveRadixTransfer(
                        "wb_setup",
                        op_id,
                        key,
                        units,
                        xfer_bytes,
                        (l1_ref,),
                        (l1_lease,),
                        (l2_ref,),
                        (l2_lease,),
                    ),
                    Start(
                        name, Fixed(evict_overhead), (l1_lease, l2_lease), correlation_ids=(op_id,)
                    ),
                )
            name = f"{actor}:{op_id}:writeback"
            work = Flow(xfer_bytes, ((evict_link, 1),)) if xfer_bytes > 0 else Fixed(0)
            return (
                name,
                _ActiveRadixTransfer(
                    "wb",
                    op_id,
                    key,
                    units,
                    xfer_bytes,
                    (l1_ref,),
                    (l1_lease,),
                    (l2_ref,),
                    (l2_lease,),
                ),
                Start(name, work, (l1_lease, l2_lease), correlation_ids=(op_id,)),
            )
        if write_through_overhead > 0:
            name = f"{actor}:{op_id}:wt_setup"
            return (
                name,
                _ActiveRadixTransfer(
                    "wt_setup",
                    op_id,
                    key,
                    units,
                    xfer_bytes,
                    (l1_ref,),
                    (l1_lease,),
                    (l2_ref,),
                    (l2_lease,),
                ),
                Start(
                    name,
                    Fixed(write_through_overhead),
                    (l1_lease, l2_lease),
                    correlation_ids=(op_id,),
                ),
            )
        name = f"{actor}:{op_id}:write_through"
        work = Flow(xfer_bytes, ((evict_link, 1),)) if xfer_bytes > 0 else Fixed(0)
        return (
            name,
            _ActiveRadixTransfer(
                "wt",
                op_id,
                key,
                units,
                xfer_bytes,
                (l1_ref,),
                (l1_lease,),
                (l2_ref,),
                (l2_lease,),
            ),
            Start(name, work, (l1_lease, l2_lease), correlation_ids=(op_id,)),
        )

    def react(state: _RadixState | None, event, view):
        cur = state or _RadixState()

        if isinstance(event, Message) and event.port == "request":
            released = None
            if event.payload[1] == "unpin":
                key_pins = cur.pin_by_key.get(event.payload[2], ())
                if key_pins:
                    _, chain_leases = cur.pins[key_pins[0]]
                    released = {}
                    for k, _ in chain_leases:
                        entry = cur.l1._find(k)
                        if entry is not None:
                            released[entry.ref] = released.get(entry.ref, 0) + 1
            cur, effects = _handle_op(cur, event.payload, view)
            if event.payload[1] == "unpin":
                cur, more = _retry_blocked(cur, view, released_reads=released)
                effects.extend(more)
            return cur, tuple(effects)

        if isinstance(event, Granted):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Granted {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)

            if req.kind == "pin_l1":
                chain_leases = tuple(zip(req.chain, event.leases))
                pins = {**cur.pins, req.op_id: (req.key, chain_leases)}
                pin_by_key = dict(cur.pin_by_key)
                pin_by_key[req.key] = (*pin_by_key.get(req.key, ()), req.op_id)
                leaf = cur.l1._find(req.key)
                assert leaf is not None
                cur = replace(cur, pins=pins, pin_by_key=pin_by_key)
                return cur, (
                    Emit(
                        "result",
                        (req.op_id, req.key, "pinned", req.total_units, 0, leaf.ref, leaf.version),
                    ),
                )

            if req.kind == "trim_l1":
                cur, effects = _install_trimmed_nodes(
                    cur, req.trimmed_specs, event.allocations, event.leases
                )
                if req.evict_reply is not None:
                    e_op_id, e_key, freed = req.evict_reply
                    effects.append(Emit("result", (e_op_id, e_key, "evicted", freed, 0, None, 0)))
                cur, more = _retry_blocked(cur, view)
                effects.extend(more)
                return cur, tuple(effects)

            if req.kind == "put_l1":
                n_new = len(req.node_specs)
                new_allocs = event.allocations[:n_new]
                new_leases = event.leases[:n_new]
                trim_allocs = event.allocations[n_new:]
                trim_leases = event.leases[n_new:]
                l1 = cur.l1
                meta = dict(cur.node_meta)
                l1_dirty = cur.l1_dirty
                trimmed_tails = cur.trimmed_tails
                ver = cur.next_version
                effects: list = []
                new_keys: list[str] = []
                leaf_ref = None
                leaf_ver = 0
                for (k, u, b), ref, write_lease in zip(req.node_specs, new_allocs, new_leases):
                    meta[k] = _NodeMeta(u, b, ver)
                    l1 = l1.install(k, ref, ver, u)
                    trimmed_tails = _drop_dict(trimmed_tails, k)
                    if write_policy == "write_back":
                        l1_dirty = l1_dirty | {k}
                    effects.append(Publish(ref, ver, (actor,)))
                    effects.append(Release(write_lease))
                    new_keys.append(k)
                    if k == req.key:
                        leaf_ref = ref
                        leaf_ver = ver
                    ver += 1
                if leaf_ref is None:
                    existing_leaf = l1._find(req.key)
                    assert existing_leaf is not None
                    leaf_ref = existing_leaf.ref
                    leaf_ver = existing_leaf.version
                cur = replace(
                    cur,
                    l1=l1,
                    l1_lru=_touch_many(cur.l1_lru, req.chain),
                    node_meta=meta,
                    trimmed_tails=trimmed_tails,
                    l1_dirty=l1_dirty,
                    putting=cur.putting - set(new_keys),
                    next_version=ver,
                    puts=cur.puts + 1,
                )
                if req.trimmed_specs:
                    cur, trim_eff = _install_trimmed_nodes(
                        cur, req.trimmed_specs, trim_allocs, trim_leases
                    )
                    effects.extend(trim_eff)
                cur = _record_put_checkpoints(cur, req.chain)
                cur = _with_radix_peaks(cur)
                put_reply = (
                    req.op_id,
                    req.key,
                    "populated",
                    req.total_units,
                    0,
                    leaf_ref,
                    leaf_ver,
                )
                wt_eff: list = []
                awaited: frozenset[str] = frozenset()
                if write_policy == "write_through" and write_through_min_hits == 0:
                    cur, wt_eff, awaited = _schedule_write_through_nodes(
                        cur, req.op_id, req.chain, view
                    )
                if not write_through_async and awaited:
                    cur = replace(
                        cur,
                        pending_wt_replies=(*cur.pending_wt_replies, (awaited, put_reply)),
                    )
                else:
                    effects.append(Emit("result", put_reply))
                # Coalesce blocked gets whose exact key matches the newly populated endpoint.
                other_blocked = []
                for payload in cur.blocked:
                    if payload[1] == "get" and payload[2] == req.key:
                        is_partial = req.total_units < payload[3]
                        cur = replace(
                            cur,
                            l1_hits=cur.l1_hits + 1,
                            partial_l1_hits=cur.partial_l1_hits + (1 if is_partial else 0),
                            matched_pages_total=cur.matched_pages_total + req.total_units,
                        )
                        effects.append(
                            Emit(
                                "result",
                                (
                                    payload[0],
                                    req.key,
                                    "l1_hit",
                                    req.total_units,
                                    0,
                                    leaf_ref,
                                    leaf_ver,
                                ),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                effects.extend(wt_eff)
                return cur, tuple(effects)

            if req.kind == "restore_l1":
                n_anc = len(req.l1_ancestor_keys)
                n_tail = sum(1 for p in req.restore_node_plans if p[4] is not None)
                n_suf = len(req.node_specs)
                l1_anc_leases = event.leases[:n_anc]
                tail_l1_leases = event.leases[n_anc : n_anc + n_tail]
                l2_leases = event.leases[n_anc + n_tail : n_anc + n_tail + n_suf]
                l1_leases = event.leases[n_anc + n_tail + n_suf : n_anc + n_tail + 2 * n_suf]
                l1_allocs = event.allocations[:n_suf]
                trim_allocs = event.allocations[n_suf:]
                trim_leases = event.leases[n_anc + n_tail + 2 * n_suf :]
                trim_eff: list = []
                if req.trimmed_specs:
                    cur, trim_eff = _install_trimmed_nodes(
                        cur, req.trimmed_specs, trim_allocs, trim_leases
                    )
                name, xfer, start = _start_restore_transfer(
                    req.op_id,
                    req.key,
                    req.total_units,
                    req.total_bytes,
                    l1_allocs,
                    l1_leases,
                    req.l2_refs,
                    l2_leases,
                    req.node_specs,
                    l1_anc_leases,
                    req.l1_ancestor_units,
                    req_units=req.req_units,
                    is_partial=req.is_partial,
                    restore_node_plans=req.restore_node_plans,
                    tail_l1_leases=tail_l1_leases,
                    orig_key=req.orig_key,
                )
                active = {**cur.active_transfers, name: xfer}
                return replace(cur, active_transfers=active), (*trim_eff, start)

            if req.kind == "merge_l1":
                assert req.merge_meta is not None
                restored_keys, xfer_bytes, matched_units, is_partial, _, _ = req.merge_meta
                l1 = cur.l1
                trimmed_tails = cur.trimmed_tails
                ver = cur.next_version
                effects = []
                leaf_ref = event.allocations[-1]
                leaf_ver = ver
                for (k, _, _, full_u, old_ref), ref, write_lease in zip(
                    req.restore_node_plans, event.allocations, event.leases
                ):
                    if old_ref is not None:
                        remaining = tuple(pair for pair in l1.entries if pair[0] != k)
                        l1 = SlotCache(remaining)
                    l1 = l1.install(k, ref, ver, full_u)
                    trimmed_tails = _drop_dict(trimmed_tails, k)
                    effects.append(Publish(ref, ver, (actor,)))
                    effects.append(Release(write_lease))
                    leaf_ref = ref
                    leaf_ver = ver
                    ver += 1
                full_chain = _prefix_chain(req.key)
                checkpointed = cur.checkpointed_nodes
                pending_cp = cur.pending_branch_checkpoints
                if lazy_branch_checkpoint:
                    checkpointed = checkpointed | {req.key}
                    pending_cp = pending_cp - {req.key}
                cur = replace(
                    cur,
                    l1=l1,
                    l1_lru=_touch_many(cur.l1_lru, full_chain),
                    trimmed_tails=trimmed_tails,
                    checkpointed_nodes=checkpointed,
                    pending_branch_checkpoints=pending_cp,
                    restoring=cur.restoring - set(restored_keys),
                    next_version=ver,
                    l2_restores=cur.l2_restores + 1,
                    partial_l2_restores=cur.partial_l2_restores + (1 if is_partial else 0),
                    restored_bytes=cur.restored_bytes + xfer_bytes,
                    matched_pages_total=cur.matched_pages_total + matched_units,
                )
                cur = _acquire_aux_slot(cur, req.key)
                cur = _with_radix_peaks(cur)
                effects.append(
                    Emit(
                        "result",
                        (
                            req.op_id,
                            req.key,
                            "l2_restore",
                            matched_units,
                            xfer_bytes,
                            leaf_ref,
                            leaf_ver,
                        ),
                    )
                )
                other_blocked = []
                for payload in cur.blocked:
                    if payload[1] == "get" and payload[2] == req.key:
                        is_p = matched_units < payload[3]
                        cur = replace(
                            cur,
                            l1_hits=cur.l1_hits + 1,
                            partial_l1_hits=cur.partial_l1_hits + (1 if is_p else 0),
                            matched_pages_total=cur.matched_pages_total + matched_units,
                        )
                        effects.append(
                            Emit(
                                "result",
                                (
                                    payload[0],
                                    req.key,
                                    "l1_hit",
                                    matched_units,
                                    0,
                                    leaf_ref,
                                    leaf_ver,
                                ),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                cur, more = _retry_blocked(cur, view)
                effects.extend(more)
                return cur, tuple(effects)

            if req.kind in ("wt_l2", "wb_l2"):
                (l2_ref,) = event.allocations
                l1_read, l2_write = event.leases
                assert req.l1_ref is not None
                mode = "wt" if req.kind == "wt_l2" else "wb"
                name, xfer, start = _start_single_transfer(
                    mode,
                    req.op_id,
                    req.key,
                    req.total_units,
                    req.total_bytes,
                    req.l1_ref,
                    l1_read,
                    l2_ref,
                    l2_write,
                )
                active = {**cur.active_transfers, name: xfer}
                return replace(cur, active_transfers=active), (start,)

            raise RuntimeError(f"unknown pending op {req.kind!r}")

        if isinstance(event, Denied):
            pending = dict(cur.pending_acquires)
            req = pending.pop(event.attempt, None)
            if req is None:
                raise RuntimeError(f"unexpected Denied {event!r} for {actor}")
            cur = replace(cur, pending_acquires=pending)
            if event.reason == "IMPOSSIBLE":
                raise RuntimeError(f"{actor}: pool capacity insufficient for {req.key!r}")

            if req.trimmed_specs:
                trim_keys = {s.key for s in req.trimmed_specs}
                l1_lru = cur.l1_lru
                l1_dirty = cur.l1_dirty
                l1_hits_by_key = cur.l1_hits_by_key
                aux_lru = cur.aux_lru
                trimmed_tails = cur.trimmed_tails
                for tk in trim_keys:
                    l1_lru = _drop_lru(l1_lru, tk)
                    l1_dirty = l1_dirty - {tk}
                    l1_hits_by_key = _drop_dict(l1_hits_by_key, tk)
                    aux_lru = _drop_lru(aux_lru, tk)
                    trimmed_tails = _drop_dict(trimmed_tails, tk)
                cur = _prune_meta(
                    replace(
                        cur,
                        l1_lru=l1_lru,
                        l1_dirty=l1_dirty,
                        l1_hits_by_key=l1_hits_by_key,
                        aux_lru=aux_lru,
                        trimmed_tails=trimmed_tails,
                        putting=cur.putting - trim_keys,
                        l1_evictions=cur.l1_evictions + len(trim_keys),
                    )
                )

            if req.kind == "trim_l1":
                eff_out: list = []
                if req.evict_reply is not None:
                    e_op_id, e_key, _ = req.evict_reply
                    eff_out.append(Emit("result", (e_op_id, e_key, "evicted", 0, 0, None, 0)))
                cur, more = _retry_blocked(cur, view)
                eff_out.extend(more)
                return cur, tuple(eff_out)

            if req.kind == "merge_l1":
                assert req.merge_meta is not None
                restored_keys, _, matched_units, _, req_units, orig_key = req.merge_meta
                l1 = cur.l1
                l1_lru = cur.l1_lru
                trimmed_tails = cur.trimmed_tails
                for k, _, _, _, old_ref in req.restore_node_plans:
                    if old_ref is not None:
                        l1 = SlotCache(tuple(pair for pair in l1.entries if pair[0] != k))
                        l1_lru = _drop_lru(l1_lru, k)
                        trimmed_tails = _drop_dict(trimmed_tails, k)
                cur = _prune_meta(
                    replace(
                        cur,
                        l1=l1,
                        l1_lru=l1_lru,
                        trimmed_tails=trimmed_tails,
                        restoring=cur.restoring - set(restored_keys),
                    )
                )
                raw = (req.op_id, "get", orig_key or req.key, req_units or matched_units, 0)
                cur, eff = _handle_op(cur, raw, view)
                return cur, tuple(eff)

            if req.kind == "restore_l1":
                suffix_keys = {k for k, _, _ in req.node_specs}
                cur = replace(cur, restoring=cur.restoring - suffix_keys)
                raw = (
                    req.op_id,
                    "get",
                    req.orig_key or req.key,
                    req.req_units or req.total_units,
                    req.total_bytes,
                )
                cur, eff = _handle_op(cur, raw, view)
                return cur, tuple(eff)

            if req.kind == "put_l1":
                missing_keys = {k for k, _, _ in req.node_specs}
                cur = replace(cur, putting=cur.putting - missing_keys)
                raw = (req.op_id, "put", req.key, req.total_units, req.total_bytes)
                cur, eff = _handle_op(cur, raw, view)
                if not (missing_keys & cur.putting):
                    cur, more = _retry_blocked(cur, view)
                    eff.extend(more)
                return cur, tuple(eff)

            if req.kind in ("wt_l2", "wb_l2"):
                if req.total_units > view.pool(l2_pool).capacity:
                    raise RuntimeError(f"{actor}: l2_pool capacity insufficient for {req.key!r}")
                cur, l2_eff, free = _evict_l2_for(cur, req.total_units, {req.key}, view)
                cur, retry_attempt = _next_attempt(cur, "l2retry")
                pending = {**cur.pending_acquires, retry_attempt: req}
                assert req.l1_ref is not None
                claims = (Borrow(req.l1_ref, "READ"), Allocate(l2_pool, req.total_units))
                on_busy = "WAIT" if free < req.total_units else "REJECT"
                return replace(cur, pending_acquires=pending), (
                    *l2_eff,
                    Acquire(retry_attempt, claims, mode="ATOMIC", on_busy=on_busy),
                )

            raise RuntimeError(f"{actor}: denied {req.kind!r} ({event.reason})")

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            active = dict(cur.active_transfers)
            xfer = active.pop(event.activity_id, None)
            if xfer is None:
                raise RuntimeError(f"unexpected Finished {event!r} for {actor}")
            cur = replace(cur, active_transfers=active)

            if xfer.kind == "restore_setup":
                name = f"{actor}:{xfer.op_id}:restore"
                work = (
                    Flow(xfer.xfer_bytes, ((restore_link, 1),)) if xfer.xfer_bytes > 0 else Fixed(0)
                )
                nxt = replace(xfer, kind="restore")
                all_leases = (
                    *xfer.l1_ancestor_leases,
                    *xfer.tail_l1_leases,
                    *xfer.l2_leases,
                    *xfer.l1_leases,
                )
                cur = replace(cur, active_transfers={**cur.active_transfers, name: nxt})
                return cur, (Start(name, work, all_leases, correlation_ids=(xfer.op_id,)),)

            if xfer.kind == "wb_setup":
                name = f"{actor}:{xfer.op_id}:writeback"
                work = (
                    Flow(xfer.xfer_bytes, ((evict_link, 1),)) if xfer.xfer_bytes > 0 else Fixed(0)
                )
                nxt = replace(xfer, kind="wb")
                all_leases = (*xfer.l1_leases, *xfer.l2_leases)
                cur = replace(cur, active_transfers={**cur.active_transfers, name: nxt})
                return cur, (Start(name, work, all_leases, correlation_ids=(xfer.op_id,)),)

            if xfer.kind == "wt_setup":
                name = f"{actor}:{xfer.op_id}:write_through"
                work = (
                    Flow(xfer.xfer_bytes, ((evict_link, 1),)) if xfer.xfer_bytes > 0 else Fixed(0)
                )
                nxt = replace(xfer, kind="wt")
                all_leases = (*xfer.l1_leases, *xfer.l2_leases)
                cur = replace(cur, active_transfers={**cur.active_transfers, name: nxt})
                return cur, (Start(name, work, all_leases, correlation_ids=(xfer.op_id,)),)

            if xfer.kind == "restore":
                if any(p[4] is not None for p in xfer.restore_node_plans):
                    effects = []
                    for anc_lease in xfer.l1_ancestor_leases:
                        effects.append(Release(anc_lease))
                    for tail_lease in xfer.tail_l1_leases:
                        effects.append(Release(tail_lease))
                    for l2_lease in xfer.l2_leases:
                        effects.append(Release(l2_lease))
                    for l1_lease in xfer.l1_leases:
                        effects.append(Release(l1_lease))
                    for _, _, _, _, old_ref in xfer.restore_node_plans:
                        if old_ref is not None:
                            effects.append(Retire(old_ref))
                    for ref in xfer.l1_refs:
                        effects.append(Retire(ref))
                    restored_keys = tuple(p[0] for p in xfer.restore_node_plans)
                    cur, merge_attempt = _next_attempt(cur, "merge")
                    pending = {
                        **cur.pending_acquires,
                        merge_attempt: _PendingRadixOp(
                            kind="merge_l1",
                            op_id=xfer.op_id,
                            key=xfer.key,
                            total_units=xfer.units,
                            total_bytes=xfer.xfer_bytes,
                            restore_node_plans=xfer.restore_node_plans,
                            merge_meta=(
                                restored_keys,
                                xfer.xfer_bytes,
                                xfer.units,
                                xfer.is_partial,
                                xfer.req_units,
                                xfer.orig_key,
                            ),
                        ),
                    }
                    claims = tuple(Allocate(l1_pool, p[3]) for p in xfer.restore_node_plans)
                    cur = replace(cur, pending_acquires=pending)
                    effects.append(Acquire(merge_attempt, claims, mode="ATOMIC", on_busy="REJECT"))
                    return cur, tuple(effects)

                l1 = cur.l1
                ver = cur.next_version
                effects = []
                restored_keys: list[str] = []
                leaf_ref = xfer.l1_refs[-1]
                leaf_ver = ver
                for (k, u, _), ref, l1_lease, l2_lease in zip(
                    xfer.node_specs, xfer.l1_refs, xfer.l1_leases, xfer.l2_leases
                ):
                    l1 = l1.install(k, ref, ver, u)
                    effects.append(Publish(ref, ver, (actor,)))
                    effects.append(Release(l1_lease))
                    effects.append(Release(l2_lease))
                    restored_keys.append(k)
                    leaf_ref = ref
                    leaf_ver = ver
                    ver += 1
                for anc_lease in xfer.l1_ancestor_leases:
                    effects.append(Release(anc_lease))
                full_chain = _prefix_chain(xfer.key)
                checkpointed = cur.checkpointed_nodes
                pending_cp = cur.pending_branch_checkpoints
                if lazy_branch_checkpoint:
                    checkpointed = checkpointed | {xfer.key}
                    pending_cp = pending_cp - {xfer.key}
                cur = replace(
                    cur,
                    l1=l1,
                    l1_lru=_touch_many(cur.l1_lru, full_chain),
                    checkpointed_nodes=checkpointed,
                    pending_branch_checkpoints=pending_cp,
                    restoring=cur.restoring - set(restored_keys),
                    next_version=ver,
                    l2_restores=cur.l2_restores + 1,
                    partial_l2_restores=cur.partial_l2_restores + (1 if xfer.is_partial else 0),
                    restored_bytes=cur.restored_bytes + xfer.xfer_bytes,
                    matched_pages_total=cur.matched_pages_total + xfer.units,
                )
                cur = _acquire_aux_slot(cur, xfer.key)
                cur = _with_radix_peaks(cur)
                effects.append(
                    Emit(
                        "result",
                        (
                            xfer.op_id,
                            xfer.key,
                            "l2_restore",
                            xfer.units,
                            xfer.xfer_bytes,
                            leaf_ref,
                            leaf_ver,
                        ),
                    )
                )
                other_blocked = []
                for payload in cur.blocked:
                    if payload[1] == "get" and payload[2] == xfer.key:
                        is_partial = xfer.units < payload[3]
                        cur = replace(
                            cur,
                            l1_hits=cur.l1_hits + 1,
                            partial_l1_hits=cur.partial_l1_hits + (1 if is_partial else 0),
                            matched_pages_total=cur.matched_pages_total + xfer.units,
                        )
                        effects.append(
                            Emit(
                                "result",
                                (
                                    payload[0],
                                    xfer.key,
                                    "l1_hit",
                                    xfer.units,
                                    0,
                                    leaf_ref,
                                    leaf_ver,
                                ),
                            )
                        )
                    else:
                        other_blocked.append(payload)
                cur = replace(cur, blocked=tuple(other_blocked))
                cur, more = _retry_blocked(cur, view)
                effects.extend(more)
                return cur, tuple(effects)

            if xfer.kind == "wt":
                ver = cur.next_version
                l2_ref = xfer.l2_refs[0]
                l1_ref = xfer.l1_refs[0]
                l2 = cur.l2.install(xfer.key, l2_ref, ver, xfer.units)
                cur = _with_radix_peaks(
                    replace(
                        cur,
                        l2=l2,
                        l2_lru=_touch(cur.l2_lru, xfer.key),
                        wt_in_flight=cur.wt_in_flight - {xfer.key},
                        next_version=ver + 1,
                        write_throughs=cur.write_throughs + 1,
                        written_back_bytes=cur.written_back_bytes + xfer.xfer_bytes,
                    )
                )
                effects = [
                    Publish(l2_ref, ver, (actor,)),
                    Release(xfer.l2_leases[0]),
                    Release(xfer.l1_leases[0]),
                ]
                cur, reply_eff = _resolve_pending_wt_replies(cur, xfer.key)
                effects.extend(reply_eff)
                cur, more = _retry_blocked(cur, view, released_reads={l1_ref: 1})
                effects.extend(more)
                return cur, tuple(effects)

            if xfer.kind == "wb":
                ver = cur.next_version
                l2_ref = xfer.l2_refs[0]
                l1_ref = xfer.l1_refs[0]
                l2 = cur.l2.install(xfer.key, l2_ref, ver, xfer.units)
                remaining_l1 = tuple(pair for pair in cur.l1.entries if pair[0] != xfer.key)
                cur = _prune_meta(
                    _with_radix_peaks(
                        replace(
                            cur,
                            l1=SlotCache(remaining_l1),
                            l2=l2,
                            l1_lru=_drop_lru(cur.l1_lru, xfer.key),
                            l2_lru=_touch(cur.l2_lru, xfer.key),
                            l1_dirty=cur.l1_dirty - {xfer.key},
                            l1_hits_by_key=_drop_dict(cur.l1_hits_by_key, xfer.key),
                            aux_lru=_drop_lru(cur.aux_lru, xfer.key),
                            writing_back=cur.writing_back - {xfer.key},
                            next_version=ver + 1,
                            l1_evictions=cur.l1_evictions + 1,
                            writebacks=cur.writebacks + 1,
                            written_back_bytes=cur.written_back_bytes + xfer.xfer_bytes,
                        )
                    )
                )
                effects = [
                    Publish(l2_ref, ver, (actor,)),
                    Release(xfer.l2_leases[0]),
                    Release(xfer.l1_leases[0]),
                    Retire(l1_ref),
                ]
                cur, more = _retry_blocked(cur, view, extra_l1_free=xfer.units)
                effects.extend(more)
                return cur, tuple(effects)

        raise RuntimeError(f"unexpected event {event!r} for {actor}")

    return react


def radix_prefix_cache_report(state: _RadixState | None, params: dict) -> dict:
    """Drain-safe summary report for ``radix_prefix_cache@1``."""
    if state is None:
        return {
            "l1_hits": 0,
            "partial_l1_hits": 0,
            "l2_restores": 0,
            "partial_l2_restores": 0,
            "misses": 0,
            "puts": 0,
            "put_skipped": 0,
            "l1_evictions": 0,
            "l2_evictions": 0,
            "writebacks": 0,
            "write_throughs": 0,
            "restored_bytes": 0,
            "written_back_bytes": 0,
            "matched_pages_total": 0,
            "requested_pages_total": 0,
            "aux_state_evictions": 0,
            "page_trimmed_evictions": 0,
            "trimmed_pages_total": 0,
            "lazy_branch_misses": 0,
            "materialized_branch_checkpoints": 0,
            "peak_l1_pages": 0,
            "peak_l2_pages": 0,
            "peak_aux_state_slots": 0,
            "l1_keys": [],
            "l2_keys": [],
        }
    if (
        state.pending_acquires
        or state.active_transfers
        or state.pending_wt_replies
        or state.blocked
        or state.writing_back
        or state.restoring
        or state.putting
        or state.wt_in_flight
    ):
        raise RuntimeError("radix prefix cache did not drain")
    if state.pins:
        raise RuntimeError(f"unreleased cache pins: {sorted(state.pins)}")
    return {
        "l1_hits": state.l1_hits,
        "partial_l1_hits": state.partial_l1_hits,
        "l2_restores": state.l2_restores,
        "partial_l2_restores": state.partial_l2_restores,
        "misses": state.misses,
        "puts": state.puts,
        "put_skipped": state.put_skipped,
        "l1_evictions": state.l1_evictions,
        "l2_evictions": state.l2_evictions,
        "writebacks": state.writebacks,
        "write_throughs": state.write_throughs,
        "restored_bytes": state.restored_bytes,
        "written_back_bytes": state.written_back_bytes,
        "matched_pages_total": state.matched_pages_total,
        "requested_pages_total": state.requested_pages_total,
        "aux_state_evictions": state.aux_state_evictions,
        "page_trimmed_evictions": state.page_trimmed_evictions,
        "trimmed_pages_total": state.trimmed_pages_total,
        "lazy_branch_misses": state.lazy_branch_misses,
        "materialized_branch_checkpoints": state.materialized_branch_checkpoints,
        "peak_l1_pages": state.peak_l1_pages,
        "peak_l2_pages": state.peak_l2_pages,
        "peak_aux_state_slots": state.peak_aux_state_slots,
        "l1_keys": list(state.l1_lru),
        "l2_keys": list(state.l2_lru),
    }
