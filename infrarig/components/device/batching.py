"""Continuous batching schedulers with unified token budgets, prefix cache hooks, and spec decode."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.core.capacity import Acquire, Allocate, Denied, Granted, ObjectRef, Release, Retire
from infrarig.core.events import Emit, Message


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _id_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def validate_request(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 6
        or not _id_str(payload[0])
        or not _pos_int(payload[1])
        or not _pos_int(payload[2])
        or not isinstance(payload[3], str)
        or not _pos_int(payload[4])
        or not _nonneg_int(payload[5])
    ):
        raise ValueError(
            "expected (req_id, prompt_tokens>=1, max_new_tokens>=1, "
            "prefix_key, kv_bytes_per_token>=1, slo_ns>=0)"
        )


def validate_batch(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) not in (6, 7)
        or not _id_str(payload[0])
        or not all(_nonneg_int(v) for v in payload[1:6])
        or payload[1] + payload[2] < 1
        or payload[4] < 1
        or payload[5] < payload[1] + payload[2] + payload[3]
    ):
        raise ValueError(
            "expected (batch_id, prefill, decode, cached, active_seqs>=1, total_kv_tokens"
            "[, prefill_slices])"
        )
    if len(payload) == 7:
        slices = payload[6]
        if not isinstance(slices, (tuple, list)):
            raise ValueError("prefill_slices must be a tuple or list of (p_i>=1, c_i>=0) pairs")
        sum_p = 0
        sum_c = 0
        for item in slices:
            if (
                not isinstance(item, (tuple, list))
                or len(item) != 2
                or not _pos_int(item[0])
                or not _nonneg_int(item[1])
            ):
                raise ValueError("each prefill slice must be a (p_i>=1, c_i>=0) pair")
            sum_p += item[0]
            sum_c += item[1]
        if sum_p != payload[1] or sum_c != payload[3]:
            raise ValueError("prefill_slices must sum to (prefill, cached)")


def validate_step_done(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 2
        or not _id_str(payload[0])
        or payload[1] not in ("ok", "preempted", "failed")
    ):
        raise ValueError("expected (batch_id, 'ok'|'preempted'|'failed')")


def validate_request_done(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 6
        or not _id_str(payload[0])
        or not _pos_int(payload[1])
        or not _pos_int(payload[2])
        or not isinstance(payload[3], str)
        or isinstance(payload[4], bool)
        or not isinstance(payload[4], (int, Fraction))
        or payload[4] < 0
        or isinstance(payload[5], bool)
        or not isinstance(payload[5], (int, Fraction))
        or payload[5] < 0
    ):
        raise ValueError(
            "expected (req_id, prompt_tokens>=1, generated_tokens>=1, "
            "prefix_key, first_token_ns>=0, completed_ns>=0)"
        )


@dataclass(frozen=True, slots=True)
class _Req:
    req_id: str
    prompt_tokens: int
    max_new_tokens: int
    prefix_key: str
    kv_bytes_per_token: int
    slo_ns: int
    arrival_ns: Fraction
    target_prompt: int
    computed: int = 0
    generated: int = 0
    decode_steps: int = 0
    spec_accepted_tokens: int = 0
    cached_prefix_tokens: int = 0
    pinned_prefix_keys: tuple[str, ...] = ()
    pinned_key_tokens: tuple[tuple[str, int], ...] = ()
    pending_swap_keys: tuple[tuple[str, int], ...] = ()
    first_token_ns: Fraction | None = None
    last_token_ns: Fraction | None = None
    completed_ns: Fraction | None = None
    itl_ns: tuple[Fraction, ...] = ()
    allocs: tuple[tuple[ObjectRef, int, int], ...] = ()
    held_pages: int = 0


@dataclass(frozen=True, slots=True)
class _Entry:
    req_id: str
    kind: str  # "prefill" | "decode"
    take: int
    cached: int
    end_kv: int


@dataclass(frozen=True, slots=True)
class _PendingAcquire:
    attempt: tuple[str, int]
    batch_id: str
    entries: tuple[_Entry, ...]
    admit_ids: tuple[str, ...]
    alloc_reqs: tuple[tuple[str, int], ...]
    allow_new: bool
    tried_evict: bool = False


@dataclass(frozen=True, slots=True)
class _PendingEvict:
    op_id: str
    allow_new: bool
    alloc_reqs: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class _InFlight:
    batch_id: str
    entries: tuple[_Entry, ...]
    draft_batches: tuple[tuple, ...] = ()
    draft_idx: int = 0


@dataclass(frozen=True, slots=True)
class _SwapRestore:
    req: _Req
    remaining: tuple[tuple[str, int], ...]
    restored_tokens: int = 0
    pinned: tuple[tuple[str, int], ...] = ()
    await_get_op: str | None = None
    await_pin_op: str | None = None
    await_key: str = ""
    await_expected: int = 0


@dataclass(frozen=True, slots=True)
class _State:
    waiting: tuple[_Req, ...] = ()
    running: tuple[_Req, ...] = ()
    completed: dict[str, _Req] = field(default_factory=dict)
    in_flight: _InFlight | None = None
    pending_acquire: _PendingAcquire | None = None
    pending_evict: _PendingEvict | None = None
    pending_swap_put: tuple[str, str, int] | None = None  # (op_id, req_id, swap_pages)
    swap_restore: _SwapRestore | None = None
    cache_lookup: dict[str, _Req] = field(default_factory=dict)  # op_id -> req
    cache_pinning: dict[str, tuple[_Req, int]] = field(
        default_factory=dict
    )  # op_id -> (req, matched_tokens)
    pending_unpin_puts: dict[str, tuple[tuple | None, tuple | None]] = field(
        default_factory=dict
    )  # unpin_op_id -> (put_payload|None, completed_payload|None)
    pending_cache_acks: frozenset[str] = frozenset()
    cache_op_seq: int = 0
    swap_op_seq: int = 0
    steps: int = 0
    consecutive_prefill_steps: int = 0
    attempts: int = 0
    preemptions: int = 0
    swapped_out_reqs: int = 0
    swapped_tokens: int = 0
    recomputed_tokens: int = 0
    spec_verify_tokens: int = 0
    spec_accepted_tokens: int = 0
    spec_decode_steps: int = 0
    spec_draft_passes: int = 0
    cache_l1_hits: int = 0
    cache_l2_restores: int = 0
    cache_misses: int = 0
    cache_matched_tokens: int = 0
    cache_evict_requests: int = 0
    peak_running_seqs: int = 0
    peak_kv_pages_used: int = 0
    peak_kv_pool_pages_used: int = 0
    peak_active_kv_tokens: int = 0


def _pages_for(tokens: int, page_size: int) -> int:
    if tokens <= 0:
        return 0
    return (tokens + page_size - 1) // page_size


def _make_batch_payload(
    batch_id: str, entries: tuple[_Entry, ...], *, emit_prefill_slices: bool = False
) -> tuple:
    prefill = sum(e.take for e in entries if e.kind == "prefill")
    decode = sum(e.take for e in entries if e.kind == "decode")
    cached = sum(e.cached for e in entries if e.kind == "prefill")
    total_kv = sum(e.end_kv for e in entries)
    if emit_prefill_slices:
        slices = tuple((e.take, e.cached) for e in entries if e.kind == "prefill")
        return (batch_id, prefill, decode, cached, len(entries), total_kv, slices)
    return (batch_id, prefill, decode, cached, len(entries), total_kv)


def _make_draft_batches(
    batch_id: str,
    entries: tuple[_Entry, ...],
    draft_steps: int,
    *,
    emit_prefill_slices: bool = False,
) -> tuple[tuple, ...]:
    decode_entries = tuple(e for e in entries if e.kind == "decode" and e.take > 1)
    if not decode_entries or draft_steps < 1:
        return ()
    max_draft = max(e.take - 1 for e in decode_entries)
    n_steps = min(draft_steps, max_draft)
    cur_kv = [e.end_kv - e.take for e in decode_entries]
    draft_counts = [e.take - 1 for e in decode_entries]
    batches: list[tuple] = []
    for step_i in range(n_steps):
        decode_sum = 0
        active = 0
        total_kv = 0
        for idx, d in enumerate(draft_counts):
            tok = d // n_steps + (1 if step_i < d % n_steps else 0)
            if tok > 0:
                cur_kv[idx] += tok
                decode_sum += tok
                active += 1
                total_kv += cur_kv[idx]
        if decode_sum > 0:
            if emit_prefill_slices:
                batches.append(
                    (f"{batch_id}_draft{step_i + 1}", 0, decode_sum, 0, active, total_kv, ())
                )
            else:
                batches.append(
                    (f"{batch_id}_draft{step_i + 1}", 0, decode_sum, 0, active, total_kv)
                )
    return tuple(batches)


def _sample_spec_accept(
    seed: int,
    req_id: str,
    decode_step: int,
    take: int,
    weights: tuple[int, ...],
) -> int:
    if take <= 1:
        return 1
    usable = weights[:take]
    total = sum(usable)
    if total <= 0:
        return 1
    rng = random.Random(f"{seed}:{req_id}:{decode_step}")
    pick = rng.randrange(total)
    acc = 0
    for idx, w in enumerate(usable, start=1):
        acc += w
        if pick < acc:
            return idx
    return take


def _align_prefill_take(take: int, rem: int, page_size: int, chunk_align_pages: bool) -> int:
    if chunk_align_pages and take < rem and take >= page_size:
        return (take // page_size) * page_size
    return take


def _next_consecutive_prefill(prev: int, entries: tuple[_Entry, ...]) -> int:
    has_prefill = any(e.kind == "prefill" for e in entries)
    has_decode = any(e.kind == "decode" for e in entries)
    if has_prefill and not has_decode:
        return prev + 1
    if has_decode:
        return 0
    return prev


def _plan_entries(
    waiting: tuple[_Req, ...],
    running: tuple[_Req, ...],
    *,
    max_tokens: int,
    max_seqs: int,
    chunked_prefill: bool,
    policy: str,
    allow_new: bool,
    spec_draft_tokens: int,
    allow_mixed_batch: bool = True,
    page_size: int = 1,
    max_prefill_tokens: int = 0,
    max_consecutive_prefill_steps: int = 0,
    consecutive_prefill_steps: int = 0,
    chunk_align_pages: bool = False,
) -> tuple[tuple[_Entry, ...], tuple[str, ...]]:
    step_budget = max_prefill_tokens if max_prefill_tokens > 0 else max_tokens
    prefill_chunk_cap = max_tokens
    budget = step_budget
    decode_used = 0
    entries: list[_Entry] = []
    admit_ids: list[str] = []
    verify_width = spec_draft_tokens + 1

    has_ready_decode = any(r.computed >= r.target_prompt for r in running)
    effective_policy = (
        "decode_first"
        if (
            max_consecutive_prefill_steps >= 1
            and consecutive_prefill_steps >= max_consecutive_prefill_steps
            and has_ready_decode
        )
        else policy
    )

    def _add_decode(req: _Req) -> None:
        nonlocal budget, decode_used
        decode_room = max_tokens - decode_used
        if budget < 1 or decode_room < 1:
            return
        take = min(verify_width, budget, decode_room)
        entries.append(_Entry(req.req_id, "decode", take, 0, req.computed + take))
        budget -= take
        decode_used += take

    def _add_running_prefill(req: _Req) -> None:
        nonlocal budget
        if budget < 1:
            return
        rem = req.target_prompt - req.computed
        if chunked_prefill:
            take = min(rem, prefill_chunk_cap, budget)
            take = _align_prefill_take(take, rem, page_size, chunk_align_pages)
        elif rem <= budget or not entries:
            take = rem
        else:
            return
        entries.append(_Entry(req.req_id, "prefill", take, req.computed, req.computed + take))
        budget = max(0, budget - take)

    def schedule_decodes():
        for req in running:
            if budget < 1 or decode_used >= max_tokens:
                break
            if req.computed >= req.target_prompt:
                _add_decode(req)

    def schedule_running_prefills():
        for req in running:
            if budget < 1:
                break
            if req.computed < req.target_prompt:
                _add_running_prefill(req)

    def schedule_running_fcfs():
        phase: str | None = None
        for req in running:
            if budget < 1:
                break
            kind = "prefill" if req.computed < req.target_prompt else "decode"
            if not allow_mixed_batch and phase is not None and kind != phase:
                continue
            before = len(entries)
            if kind == "prefill":
                _add_running_prefill(req)
            else:
                _add_decode(req)
            if len(entries) > before and phase is None:
                phase = kind

    def schedule_waiting(only_kind: str | None = None):
        nonlocal budget, decode_used
        if not allow_new:
            return
        active = len(running)
        for req in waiting:
            if active >= max_seqs or budget < 1:
                break
            if req.pending_swap_keys:
                continue
            rem = req.target_prompt - req.computed
            req_kind = "decode" if rem <= 0 else "prefill"
            if only_kind is not None and req_kind != only_kind:
                continue
            if not allow_mixed_batch and entries and req_kind != entries[0].kind:
                continue
            if req_kind == "decode":
                decode_room = max_tokens - decode_used
                if decode_room < 1:
                    continue
                take = min(verify_width, budget, decode_room)
                entries.append(_Entry(req.req_id, "decode", take, 0, req.computed + take))
                admit_ids.append(req.req_id)
                active += 1
                budget -= take
                decode_used += take
                continue
            if chunked_prefill:
                take = min(rem, prefill_chunk_cap, budget)
                take = _align_prefill_take(take, rem, page_size, chunk_align_pages)
            elif rem <= budget or not entries:
                take = rem
            else:
                break
            entries.append(_Entry(req.req_id, "prefill", take, req.computed, req.computed + take))
            admit_ids.append(req.req_id)
            active += 1
            budget = max(0, budget - take)
            if not chunked_prefill and take >= step_budget:
                break

    if allow_mixed_batch:
        if effective_policy == "decode_first":
            schedule_decodes()
            schedule_running_prefills()
            schedule_waiting()
        elif effective_policy == "prefill_first":
            schedule_running_prefills()
            schedule_waiting("prefill")
            schedule_decodes()
            schedule_waiting("decode")
        else:  # "fcfs"
            schedule_running_fcfs()
            schedule_waiting()
    elif effective_policy == "decode_first":
        schedule_decodes()
        if entries:
            schedule_waiting("decode")
        else:
            schedule_running_prefills()
            schedule_waiting()
    elif effective_policy == "prefill_first":
        schedule_running_prefills()
        schedule_waiting("prefill")
        if not entries:
            schedule_decodes()
            schedule_waiting("decode")
    else:  # "fcfs"
        schedule_running_fcfs()
        if not entries or entries[0].kind == "prefill":
            schedule_waiting()
        else:
            schedule_waiting("decode")

    return tuple(entries), tuple(admit_ids)


def continuous_batcher(ctx: Binding):
    """Unified token-budget batcher accepting external ``request@1`` without cache/draft hooks.

    Mathematical Model:
        Configured ``_build_batcher(ctx, emit_completed=False, use_cache=False, use_draft=False)``;
        see ``_build_batcher()`` for the complete queueing, KV paging, preemption, and speculative
        acceptance equations, references, applicability, and simplifications.
    """
    return _build_batcher(ctx, emit_completed=False, use_cache=False, use_draft=False)


def serving_batcher(ctx: Binding):
    """Composable continuous batcher with internal ``request@1`` arrivals and ``completed`` receipts.

    Mathematical Model:
        Configured ``_build_batcher(ctx, emit_completed=True, use_cache=False, use_draft=False)``;
        see ``_build_batcher()`` for full scheduling, KV paging, preemption, and speculative models.
    """
    return _build_batcher(ctx, emit_completed=True, use_cache=False, use_draft=False)


def cached_serving_batcher(ctx: Binding):
    """Composable continuous batcher integrated with ``prefix_cache@1`` or ``tiered_cache@1``.

    Mathematical Model:
        Configured ``_build_batcher(ctx, emit_completed=True, use_cache=True, use_draft=False)``;
        see ``_build_batcher()`` for prefix truncation ``(prompt_tokens - 1) // page_size``,
        pin/evict flow, scheduling, preemption, and speculative acceptance models.
    """
    return _build_batcher(ctx, emit_completed=True, use_cache=True, use_draft=False)


def spec_batcher(ctx: Binding):
    """Two-stage speculative serving batcher without prefix-cache wiring.

    Mathematical Model:
        Configured ``_build_batcher(ctx, emit_completed=True, use_cache=False, use_draft=True)``;
        orchestrates explicit ``draft_dispatch`` / ``draft_done`` passes before target verification
        on ``dispatch`` / ``step_done`` without requiring ``cache_req`` / ``cache_res`` links.
        See ``_build_batcher()`` for full scheduling, KV paging, and speculative acceptance models.
    """
    return _build_batcher(ctx, emit_completed=True, use_cache=False, use_draft=True)


def spec_serving_batcher(ctx: Binding):
    """Two-stage speculative cached batcher orchestrating explicit ``draft_dispatch`` before verify.

    Mathematical Model:
        Configured ``_build_batcher(ctx, emit_completed=True, use_cache=True, use_draft=True)``;
        see ``_build_batcher()`` for multi-step draft partitioning, cache integration, and
        weighted speculative acceptance equations.
    """
    return _build_batcher(ctx, emit_completed=True, use_cache=True, use_draft=True)


def _validate_spec_weights(raw_weights, draft: int, name: str) -> tuple[int, ...]:
    if (
        not isinstance(raw_weights, list)
        or len(raw_weights) != draft + 1
        or not all(_nonneg_int(w) for w in raw_weights)
        or sum(raw_weights) <= 0
    ):
        raise ValueError(
            f"{name} must have length spec_draft_tokens + 1 with positive total weight"
        )
    return tuple(raw_weights)


def _parse_spec_weight_map(
    raw_map,
    draft: int,
    name: str,
    *,
    allow_empty_key: bool,
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if not isinstance(raw_map, dict):
        raise ValueError(f"{name} must be a dict mapping str keys to weight lists")
    if draft == 0:
        if raw_map:
            raise ValueError(f"{name} must be empty when spec_draft_tokens == 0")
        return ()
    parsed: list[tuple[str, tuple[int, ...]]] = []
    for k, v in raw_map.items():
        if not isinstance(k, str) or (not allow_empty_key and not _id_str(k)):
            raise ValueError(f"invalid key {k!r} in {name}")
        parsed.append((k, _validate_spec_weights(v, draft, f"{name}[{k!r}]")))
    parsed.sort(key=lambda item: (-len(item[0]), item[0]))
    return tuple(parsed)


def _resolve_spec_weights(
    req_id: str,
    prefix_key: str,
    default_weights: tuple[int, ...],
    by_req: dict[str, tuple[int, ...]],
    by_prefix: tuple[tuple[str, tuple[int, ...]], ...],
) -> tuple[int, ...]:
    direct = by_req.get(req_id)
    if direct is not None:
        return direct
    for key, weights in by_prefix:
        if key == "":
            if prefix_key == "":
                return weights
        elif prefix_key == key or prefix_key.startswith(key + "/"):
            return weights
    return default_weights


def _parse_spec_params(
    p: dict,
) -> tuple[
    int,
    tuple[int, ...],
    int,
    dict[str, tuple[int, ...]],
    tuple[tuple[str, tuple[int, ...]], ...],
]:
    draft = p.get("spec_draft_tokens", 0)
    raw_weights = p.get("spec_accept_weights", [])
    raw_by_req = p.get("spec_accept_by_req", {})
    raw_by_prefix = p.get("spec_accept_by_prefix", {})
    seed = p.get("seed", 0)
    if not _nonneg_int(draft) or not _nonneg_int(seed) or not isinstance(raw_weights, list):
        raise ValueError("invalid speculative decoding parameters")
    by_req = dict(
        _parse_spec_weight_map(raw_by_req, draft, "spec_accept_by_req", allow_empty_key=False)
    )
    by_prefix = _parse_spec_weight_map(
        raw_by_prefix, draft, "spec_accept_by_prefix", allow_empty_key=True
    )
    if draft == 0:
        if raw_weights:
            raise ValueError("spec_accept_weights must be empty when spec_draft_tokens == 0")
        return 0, (1,), seed, by_req, by_prefix
    if not raw_weights:
        return draft, (1,) * (draft + 1), seed, by_req, by_prefix
    weights = _validate_spec_weights(raw_weights, draft, "spec_accept_weights")
    return draft, weights, seed, by_req, by_prefix


def _build_batcher(ctx: Binding, *, emit_completed: bool, use_cache: bool, use_draft: bool):
    """Build iteration-level continuous batching scheduler with optional cache and spec decode.

    Mathematical Model:
        1. **Step Token & Concurrency Budgeting** (``_plan_entries``):
           Respects per-step ceiling ``B_tok = max_num_batched_tokens`` and concurrency limit
           ``B_seq = max_num_seqs``. Optional ``max_prefill_tokens`` (``0`` disables, else requires
           ``max_prefill_tokens >= max_num_batched_tokens``) separates the total step admission
           budget ``B_step = max_prefill_tokens`` from the per-request prefill chunk cap and decode
           token ceiling ``B_tok``; under ``allow_mixed_batch=True``, decode + prefill share
           ``B_step`` while decode remains bounded by ``B_tok``. Decode requests claim
           ``min(k + 1, budget, B_tok - decode_used)`` verification tokens (``k = spec_draft_tokens``).
           Running/waiting prefill requests take ``min(rem, B_tok, budget)`` under
           ``chunked_prefill=True``, or full ``rem`` when ``rem <= budget`` or ``entries`` is
           empty under ``chunked_prefill=False`` (stopping once ``take >= B_step``). When
           ``chunk_align_pages=True``, any split prefill chunk (``take < rem``) with
           ``take >= page_size`` rounds down to ``(take // page_size) * page_size`` (never shrinking
           below ``1``). Ordering follows ``policy``:
           - ``'decode_first'``: running decodes -> running prefills -> waiting prefills (vLLM V1).
           - ``'prefill_first'``: running prefills -> waiting prefills -> running decodes.
           - ``'fcfs'``: running sequences in arrival order (prefill or decode) -> waiting prefills.
           Optional ``max_consecutive_prefill_steps`` (``0`` disables) tracks consecutive pure-prefill
           dispatches (``prefill > 0 and decode == 0``; reset to ``0`` whenever ``decode > 0``);
           once the streak reaches ``max_consecutive_prefill_steps`` and at least one running
           sequence is ready to decode, step ordering temporarily overrides to ``'decode_first'``
           (pure decode when ``allow_mixed_batch=False``, decode-prioritized mixed step when
           ``allow_mixed_batch=True``).
           When ``allow_mixed_batch=False`` (non-hybrid mode), every emitted batch is phase-pure
           (either all ``prefill`` or all ``decode``): ``'prefill_first'`` skips decodes when any
           prefill entry is planned; ``'decode_first'`` skips prefills when any decode entry is
           planned; ``'fcfs'`` locks the step phase to the first schedulable sequence in running
           (or waiting) order and admits only matching-phase sequences.
        2. **Paged KV Allocation, Watermark Admission & Eviction/Preemption**:
           Private tokens per request ``max(0, end_kv - cached_prefix_tokens)`` map to page delta
           ``ceil(private_tokens / page_size) - held_pages``. When ``watermark_pages > 0``, new
           ``waiting`` admissions are trimmed so ``kv_pool.free - planned_alloc_pages >=
           watermark_pages``; already-``running`` sequences may draw from the watermark reserve so
           active decodes finish without spurious preemption. ``watermark_pages >= kv_pool.capacity``
           raises ``RuntimeError``. Atomic acquisition retries without new admissions first, then
           emits cache ``evict`` (if cached), then preempts newest active request (``running[-1]``
           LIFO) via:
           - ``'recompute'``: resets ``computed = 0`` and ``target_prompt = prompt_tokens + generated``.
           - ``'swap'`` (cached batchers only): releases private leases, unpins any shared prefix
             keys, writes ONLY private full pages ``max(0, computed - cached_prefix_tokens) //
             page_size`` to ``cache_req`` under flat key ``_swap_<actor>_<req>_<seq>`` (no ``/``
             or ``:``), records sub-page remainder in ``recomputed_tokens``, and on resume restores
             and re-pins ``(*original_prefixes, swap_key)`` via ``cache_req`` (gracefully falling
             back to ``recomputed_tokens`` if L2 evicted a key).
        3. **Prefix Lookup, Pinning & Optional 7-tuple ``prefill_slices``**:
           When ``use_cache=True``, queries ``prefix_key`` (if non-empty and ``prompt_tokens >=
           page_size``), truncating cached pages to ``min(units, (prompt_tokens - 1) // page_size)``
           so at least 1 uncached tail token executes prefill to yield a concrete first-token
           timestamp. When ``emit_prefill_slices=True``, emits 7-tuple ``batch@1`` carrying exact
           per-request ``((p_i, c_i), ...)`` prefill slices (empty ``()`` on pure decode).
        4. **Speculative Decoding & Heterogeneous Acceptance** (``spec_draft_tokens >= 1``):
           Two-stage mode (``use_draft=True``) emits ``min(spec_draft_steps, max_draft)`` sequential
           ``draft_dispatch`` steps partitioning ``k`` draft tokens before ``dispatch`` verify.
           Per-request acceptance weights resolve with precedence:
           (i) exact ``spec_accept_by_req[req_id]``,
           (ii) longest matching key ``p`` in ``spec_accept_by_prefix`` under ``'/'`` segment
                boundary rules (``prefix_key == p`` or ``prefix_key.startswith(p + '/')``;
                ``p == ''`` matches only empty ``prefix_key == ''``),
           (iii) global ``spec_accept_weights``.
           Target step acceptance draws deterministic ``tau in {1..take}`` from the resolved
           normalized weights using seeded RNG ``"{seed}:{req_id}:{decode_step}"``; ITL records
           ``(t_now - last_token_ns)`` on token 1 of the block and ``0`` for the remaining
           ``tau - 1`` co-emitted tokens, so ``tpot_ns = (t_end - t_first) / N_gen``. Per-request
           totals are exposed under top-level ``batcher_report["spec_by_request"]``.

    Reference(s):
        - Yu et al., Orca (OSDI 2022); Kwon et al., PagedAttention / vLLM V1 (SOSP 2023) watermark
          admission & swap/recompute preemption.
        - Agrawal et al., Sarathi-Serve (OSDI 2024) unified chunked prefill & decode-prioritized stall-free batching.
        - Vidur ``vllm_replica_scheduler.py`` / ``sarathi_replica_scheduler.py``; Leviathan et al.
          (ICML 2023), EAGLE, and DFLASH block speculative decoding; SGLang ``PrefillAdder``
          (``exact_chunk_fill=False`` page-aligned chunk cuts), RadixCache / FCFS.

    Applicability:
        Single-device or replicated serving schedulers supporting mixed prefill+decode steps,
        separated prefill admission budgets, decode stall guards, page-aligned chunk cuts, prefix
        caching, admission watermarks, KV pressure recomputation or L2 swap preemption, exact
        per-request prefill slices, and heterogeneous speculative draft+verify loops.

    Simplifications & Omissions:
        - Swap preemption moves only integer page-aligned private KV chunks through ``cache_op@1``
          (sub-page tails recompute upon resume).
        - Zero scheduler CPU planning latency (step arbitration emits the next step immediately at
          ``step_done``; model scheduler CPU delays via upstream/downstream host blocks if needed).
        - Prefix cache matches flat whole ``prefix_key`` prefixes aligned to integer pages (or
          ``'/'``-delimited paths when paired with ``radix_prefix_cache@1``) rather than splitting
          arbitrary token sequences at internal trie divergence points.
        - Heterogeneous speculative acceptance weights are static per ``req_id`` or ``prefix_key``
          (does not model dynamic online drift across decode positions within a single request).
        - If an upstream ``state_pool_gate@1`` sets ``allow_prefix_cache=False``, it strips
          ``prefix_key`` to ``''`` before reaching the batcher; callers needing per-request
          overrides without prefix keys must use ``spec_accept_by_req``.
        - Models single batched ``dispatch`` per step without multi-step asynchronous output overlap.
    """
    required = {
        "max_num_batched_tokens",
        "max_num_seqs",
        "page_size",
        "chunked_prefill",
        "policy",
        "preemption",
    }
    optional = {
        "spec_draft_tokens",
        "spec_accept_weights",
        "spec_accept_by_req",
        "spec_accept_by_prefix",
        "seed",
        "allow_mixed_batch",
        "watermark_pages",
        "emit_prefill_slices",
        "preemption_mode",
        "max_consecutive_prefill_steps",
        "max_prefill_tokens",
        "chunk_align_pages",
    }
    if use_cache:
        optional = optional | {"cache_prefix_write"}
    if use_draft:
        optional = optional | {"spec_draft_steps"}
    if emit_completed:
        optional = optional | {"assume_prefilled"}

    p = ctx.params
    if not required.issubset(p.keys()) or not set(p.keys()).issubset(required | optional):
        raise ValueError("invalid batcher parameter keys")
    allow_mixed_batch = p.get("allow_mixed_batch", True)
    watermark_pages = p.get("watermark_pages", 0)
    emit_prefill_slices = p.get("emit_prefill_slices", False)
    max_consecutive_prefill_steps = p.get("max_consecutive_prefill_steps", 0)
    max_prefill_tokens = p.get("max_prefill_tokens", 0)
    chunk_align_pages = p.get("chunk_align_pages", False)
    assume_prefilled = p.get("assume_prefilled", False) if emit_completed else False
    raw_preemption = p["preemption"]
    raw_preemption_mode = p.get("preemption_mode")
    if raw_preemption_mode is not None:
        if raw_preemption_mode not in ("recompute", "swap"):
            raise ValueError("invalid preemption_mode")
        if raw_preemption != "recompute" and raw_preemption != raw_preemption_mode:
            raise ValueError("preemption and preemption_mode conflict")
        preemption = raw_preemption_mode
    else:
        preemption = raw_preemption
    if (
        not _pos_int(p["max_num_batched_tokens"])
        or not _pos_int(p["max_num_seqs"])
        or not _pos_int(p["page_size"])
        or type(p["chunked_prefill"]) is not bool
        or type(allow_mixed_batch) is not bool
        or not _nonneg_int(watermark_pages)
        or type(emit_prefill_slices) is not bool
        or not _nonneg_int(max_consecutive_prefill_steps)
        or not _nonneg_int(max_prefill_tokens)
        or (0 < max_prefill_tokens < p["max_num_batched_tokens"])
        or type(chunk_align_pages) is not bool
        or type(assume_prefilled) is not bool
        or p["policy"] not in ("decode_first", "prefill_first", "fcfs")
        or preemption not in ("recompute", "swap")
    ):
        raise ValueError("invalid batcher parameters")
    if preemption == "swap" and not use_cache:
        raise ValueError("preemption='swap' requires a cached batcher")

    spec_draft_tokens, spec_weights, spec_seed, spec_by_req, spec_by_prefix = _parse_spec_params(p)
    spec_draft_steps = p.get("spec_draft_steps", 1) if use_draft else 0
    if use_draft and not _pos_int(spec_draft_steps):
        raise ValueError("spec_draft_steps must be a positive integer")
    cache_prefix_write = p.get("cache_prefix_write", "on_complete") if use_cache else "none"
    if cache_prefix_write not in ("on_complete", "none"):
        raise ValueError("cache_prefix_write must be 'on_complete' or 'none'")

    max_tokens = p["max_num_batched_tokens"]
    max_seqs = p["max_num_seqs"]
    page_size = p["page_size"]
    chunked_prefill = p["chunked_prefill"]
    policy = p["policy"]
    kv_pool = ctx.resources["kv_pool"]
    safe_actor = ctx.actor.replace(":", "_").replace("/", "_")

    def _is_idle(state: _State) -> bool:
        return (
            state.in_flight is None
            and state.pending_acquire is None
            and state.pending_evict is None
            and state.pending_swap_put is None
            and state.swap_restore is None
        )

    def _next_cache_op(state: _State, prefix: str) -> tuple[_State, str]:
        seq = state.cache_op_seq + 1
        return replace(state, cache_op_seq=seq), f"{ctx.actor}_{prefix}_{seq}"

    def _release_effects(req: _Req) -> list:
        effects = []
        for ref, lease, _ in req.allocs:
            effects.append(Release(lease))
            effects.append(Retire(ref))
        return effects

    def _emit_unpin(state: _State, key: str) -> tuple[_State, Emit]:
        state, op_id = _next_cache_op(state, "unpin")
        state = replace(state, pending_cache_acks=state.pending_cache_acks | {op_id})
        return state, Emit("cache_req", (op_id, "unpin", key, 0, 0))

    def _start_in_flight(batch_id: str, entries: tuple[_Entry, ...]) -> tuple[_InFlight, Emit]:
        if use_draft and spec_draft_tokens > 0:
            draft_batches = _make_draft_batches(
                batch_id,
                entries,
                spec_draft_steps,
                emit_prefill_slices=emit_prefill_slices,
            )
            if draft_batches:
                return (
                    _InFlight(batch_id, entries, draft_batches=draft_batches, draft_idx=0),
                    Emit("draft_dispatch", draft_batches[0]),
                )
        return _InFlight(batch_id, entries), Emit(
            "dispatch",
            _make_batch_payload(batch_id, entries, emit_prefill_slices=emit_prefill_slices),
        )

    def _record_peaks(
        state: _State, running: tuple[_Req, ...], entries: tuple[_Entry, ...], view
    ) -> _State:
        pinned_pages: dict[str, int] = {}
        for r in running:
            for p_key, p_toks in r.pinned_key_tokens:
                p_pages = p_toks // page_size
                if p_pages > pinned_pages.get(p_key, 0):
                    pinned_pages[p_key] = p_pages
        active_pages = sum(r.held_pages for r in running) + sum(pinned_pages.values())
        pool = view.pool(kv_pool)
        pool_used = max(pool.capacity - pool.free, active_pages)
        entry_end = {e.req_id: e.end_kv for e in entries}
        active_tokens = sum(entry_end.get(r.req_id, r.computed) for r in running)
        return replace(
            state,
            peak_running_seqs=max(state.peak_running_seqs, len(running)),
            peak_kv_pages_used=max(state.peak_kv_pages_used, active_pages),
            peak_kv_pool_pages_used=max(state.peak_kv_pool_pages_used, pool_used),
            peak_active_kv_tokens=max(state.peak_active_kv_tokens, active_tokens),
        )

    def _start_next_swap_key(cur: _State, sr: _SwapRestore):
        key, exp_toks = sr.remaining[0]
        cur, get_id = _next_cache_op(cur, "get")
        pages = _pages_for(exp_toks, page_size)
        size_b = pages * page_size * sr.req.kv_bytes_per_token
        sr = replace(
            sr, await_get_op=get_id, await_pin_op=None, await_key=key, await_expected=exp_toks
        )
        return replace(cur, swap_restore=sr), (
            Emit("cache_req", (get_id, "get", key, pages, size_b)),
        )

    def _finish_swap_restore(cur: _State, sr: _SwapRestore, view, extra_recomp: int = 0):
        resumed = replace(
            sr.req,
            computed=sr.restored_tokens,
            cached_prefix_tokens=sr.restored_tokens,
            pinned_prefix_keys=tuple(k for k, _ in sr.pinned),
            pinned_key_tokens=sr.pinned,
            pending_swap_keys=(),
        )
        cur = replace(
            cur,
            swap_restore=None,
            waiting=(resumed, *cur.waiting),
            recomputed_tokens=cur.recomputed_tokens + extra_recomp,
        )
        return _dispatch_or_acquire(cur, view, allow_new=True, wait_if_busy=False)

    def _entry_needed_pages(entry: _Entry, by_id: dict[str, _Req]) -> int:
        req = by_id[entry.req_id]
        private_tokens = max(0, entry.end_kv - req.cached_prefix_tokens)
        return max(0, _pages_for(private_tokens, page_size) - req.held_pages)

    def _dispatch_or_acquire(
        state: _State,
        view,
        *,
        allow_new: bool,
        wait_if_busy: bool,
        tried_evict: bool = False,
        extra_free_pages: int = 0,
    ):
        pool = view.pool(kv_pool)
        effective_free = pool.free + extra_free_pages
        if watermark_pages > 0 and watermark_pages >= pool.capacity:
            raise RuntimeError(
                f"{ctx.actor}: watermark_pages ({watermark_pages}) must be < "
                f"kv_pool capacity ({pool.capacity})"
            )

        if (
            allow_new
            and use_cache
            and preemption == "swap"
            and state.swap_restore is None
            and len(state.running) < max_seqs
        ):
            for idx, wreq in enumerate(state.waiting):
                if wreq.pending_swap_keys:
                    swap_pages_needed = sum(
                        _pages_for(t, page_size) for _, t in wreq.pending_swap_keys
                    )
                    can_restore = (not state.running) or (
                        effective_free >= swap_pages_needed + max(1, watermark_pages)
                    )
                    if can_restore:
                        waiting = (*state.waiting[:idx], *state.waiting[idx + 1 :])
                        sr = _SwapRestore(req=wreq, remaining=wreq.pending_swap_keys)
                        return _start_next_swap_key(replace(state, waiting=waiting), sr)
                    break

        entries, admit_ids = _plan_entries(
            state.waiting,
            state.running,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            chunked_prefill=chunked_prefill,
            policy=policy,
            allow_new=allow_new,
            spec_draft_tokens=spec_draft_tokens,
            allow_mixed_batch=allow_mixed_batch,
            page_size=page_size,
            max_prefill_tokens=max_prefill_tokens,
            max_consecutive_prefill_steps=max_consecutive_prefill_steps,
            consecutive_prefill_steps=state.consecutive_prefill_steps,
            chunk_align_pages=chunk_align_pages,
        )
        if not entries:
            return state, ()

        by_id = {req.req_id: req for req in (*state.running, *state.waiting)}
        if watermark_pages > 0 and allow_new and admit_ids:
            admit_set = set(admit_ids)
            running_needed = sum(
                _entry_needed_pages(e, by_id) for e in entries if e.req_id not in admit_set
            )
            kept_admits: list[str] = []
            admitted_needed = 0
            first_blocked_need = 0
            for aid in admit_ids:
                a_entry = next(e for e in entries if e.req_id == aid)
                need = _entry_needed_pages(a_entry, by_id)
                if effective_free - (running_needed + admitted_needed + need) >= watermark_pages:
                    kept_admits.append(aid)
                    admitted_needed += need
                else:
                    if first_blocked_need == 0:
                        first_blocked_need = need
                    break
            if len(kept_admits) < len(admit_ids):
                kept_set = set(kept_admits)
                entries = tuple(
                    e for e in entries if (e.req_id not in admit_set) or (e.req_id in kept_set)
                )
                admit_ids = tuple(kept_admits)
                if not entries:
                    if use_cache and not tried_evict and not state.running:
                        evict_need = max(1, watermark_pages + first_blocked_need - effective_free)
                        state, op_id = _next_cache_op(state, "evict")
                        state = replace(
                            state,
                            pending_evict=_PendingEvict(op_id, True, ()),
                            cache_evict_requests=state.cache_evict_requests + 1,
                        )
                        return state, (
                            Emit("cache_req", (op_id, "evict", "_evict", evict_need, 0)),
                        )
                    return state, ()

        alloc_reqs: list[tuple[str, int]] = []
        for entry in entries:
            needed = _entry_needed_pages(entry, by_id)
            if needed > 0:
                alloc_reqs.append((entry.req_id, needed))

        step_num = state.steps + 1
        batch_id = f"step{step_num}"
        if not alloc_reqs:
            admit_set = set(admit_ids)
            admitted = tuple(r for r in state.waiting if r.req_id in admit_set)
            waiting = tuple(r for r in state.waiting if r.req_id not in admit_set)
            running = state.running + admitted
            flight, emit_eff = _start_in_flight(batch_id, entries)
            new_state = replace(
                state,
                waiting=waiting,
                running=running,
                in_flight=flight,
                steps=step_num,
                consecutive_prefill_steps=_next_consecutive_prefill(
                    state.consecutive_prefill_steps, entries
                ),
            )
            new_state = _record_peaks(new_state, running, entries, view)
            return new_state, (emit_eff,)

        attempt_num = state.attempts + 1
        attempt = (f"{ctx.actor}:kv", attempt_num)
        claims = tuple(Allocate(kv_pool, delta) for _, delta in alloc_reqs)
        on_busy = "WAIT" if (wait_if_busy or (not state.running and not use_cache)) else "REJECT"
        pending = _PendingAcquire(
            attempt=attempt,
            batch_id=batch_id,
            entries=entries,
            admit_ids=admit_ids,
            alloc_reqs=tuple(alloc_reqs),
            allow_new=allow_new,
            tried_evict=tried_evict,
        )
        new_state = replace(state, pending_acquire=pending, attempts=attempt_num)
        return new_state, (Acquire(attempt, claims, mode="ATOMIC", on_busy=on_busy),)

    def _fallback_after_busy(
        cur: _State,
        *,
        allow_new: bool,
        alloc_reqs: tuple[tuple[str, int], ...],
        view,
    ):
        if allow_new and cur.running:
            return _dispatch_or_acquire(cur, view, allow_new=False, wait_if_busy=False)

        pool_cap = view.pool(kv_pool).capacity
        by_id = {r.req_id: r for r in cur.running}
        for req_id, delta in alloc_reqs:
            if req_id in by_id and by_id[req_id].held_pages + delta > pool_cap:
                raise RuntimeError(f"{ctx.actor}: request {req_id!r} exceeds kv_pool capacity")

        if len(cur.running) > 1:
            victim = cur.running[-1]
            effects = _release_effects(victim)
            old_pinned = victim.pinned_key_tokens
            if use_cache:
                for p_key in victim.pinned_prefix_keys:
                    cur, unpin_eff = _emit_unpin(cur, p_key)
                    effects.append(unpin_eff)
            new_target = (
                victim.prompt_tokens + victim.generated
                if victim.generated > 0
                else victim.prompt_tokens
            )
            if use_cache and preemption == "swap":
                private_tokens = max(0, victim.computed - victim.cached_prefix_tokens)
                swap_pages = private_tokens // page_size
                swap_toks = swap_pages * page_size
                swap_tail = private_tokens - swap_toks
                if swap_pages > 0:
                    swap_seq = cur.swap_op_seq + 1
                    safe_req = victim.req_id.replace(":", "_").replace("/", "_")
                    swap_key = f"_swap_{safe_actor}_{safe_req}_{swap_seq}"
                    pending_keys = (*old_pinned, (swap_key, swap_toks))
                    cur, put_id = _next_cache_op(cur, "put")
                    swap_bytes = swap_toks * victim.kv_bytes_per_token
                    effects.append(
                        Emit("cache_req", (put_id, "put", swap_key, swap_pages, swap_bytes))
                    )
                    reset_victim = replace(
                        victim,
                        target_prompt=new_target,
                        computed=0,
                        cached_prefix_tokens=0,
                        pinned_prefix_keys=(),
                        pinned_key_tokens=(),
                        pending_swap_keys=pending_keys,
                        allocs=(),
                        held_pages=0,
                    )
                    cur = replace(
                        cur,
                        running=cur.running[:-1],
                        waiting=(reset_victim, *cur.waiting),
                        pending_swap_put=(put_id, victim.req_id, swap_pages),
                        swap_op_seq=swap_seq,
                        preemptions=cur.preemptions + 1,
                        swapped_out_reqs=cur.swapped_out_reqs + 1,
                        swapped_tokens=cur.swapped_tokens + swap_toks,
                        recomputed_tokens=cur.recomputed_tokens + swap_tail,
                    )
                    return cur, tuple(effects)
                reset_victim = replace(
                    victim,
                    target_prompt=new_target,
                    computed=0,
                    cached_prefix_tokens=0,
                    pinned_prefix_keys=(),
                    pinned_key_tokens=(),
                    pending_swap_keys=old_pinned,
                    allocs=(),
                    held_pages=0,
                )
                cur = replace(
                    cur,
                    running=cur.running[:-1],
                    waiting=(reset_victim, *cur.waiting),
                    preemptions=cur.preemptions + 1,
                    recomputed_tokens=cur.recomputed_tokens + swap_tail,
                )
                next_state, more = _dispatch_or_acquire(
                    cur, view, allow_new=False, wait_if_busy=False
                )
                return next_state, (*effects, *more)

            reset_victim = replace(
                victim,
                target_prompt=new_target,
                computed=0,
                cached_prefix_tokens=0,
                pinned_prefix_keys=(),
                pinned_key_tokens=(),
                pending_swap_keys=(),
                allocs=(),
                held_pages=0,
            )
            cur = replace(
                cur,
                running=cur.running[:-1],
                waiting=(reset_victim, *cur.waiting),
                preemptions=cur.preemptions + 1,
                recomputed_tokens=cur.recomputed_tokens + victim.computed,
            )
            next_state, more = _dispatch_or_acquire(cur, view, allow_new=False, wait_if_busy=False)
            return next_state, (*effects, *more)

        # If a queued waiting request holds a pinned prefix while the lone running request
        # (or head waiting request) is starved on shared kv_pool, release the newest waiting pin
        # so the cache can evict it and break potential deadlocks.
        if use_cache:
            for idx in range(len(cur.waiting) - 1, -1, -1):
                wreq = cur.waiting[idx]
                if wreq.pinned_prefix_keys:
                    unpin_effs = []
                    for p_key in wreq.pinned_prefix_keys:
                        cur, unpin_eff = _emit_unpin(cur, p_key)
                        unpin_effs.append(unpin_eff)
                    reset_w = replace(
                        wreq,
                        computed=0,
                        cached_prefix_tokens=0,
                        pinned_prefix_keys=(),
                        pinned_key_tokens=(),
                    )
                    new_waiting = (*cur.waiting[:idx], reset_w, *cur.waiting[idx + 1 :])
                    cur = replace(cur, waiting=new_waiting)
                    needed = sum(delta for _, delta in alloc_reqs)
                    cur, op_id = _next_cache_op(cur, "evict")
                    cur = replace(
                        cur,
                        pending_evict=_PendingEvict(op_id, allow_new, alloc_reqs),
                        cache_evict_requests=cur.cache_evict_requests + 1,
                    )
                    return cur, (
                        *unpin_effs,
                        Emit("cache_req", (op_id, "evict", "_evict", needed, 0)),
                    )

        return _dispatch_or_acquire(
            cur, view, allow_new=not cur.running, wait_if_busy=True, tried_evict=True
        )

    def react(state: _State | None, event, view):
        cur = state or _State()

        if isinstance(event, Message) and event.port == "arrive":
            req_id, prompt, max_new, prefix_key, kv_bytes, slo_ns = event.payload
            known = (
                {r.req_id for r in (*cur.waiting, *cur.running)}
                | {r.req_id for r in cur.cache_lookup.values()}
                | {r.req_id for r, _ in cur.cache_pinning.values()}
                | cur.completed.keys()
            )
            if req_id in known:
                raise ValueError(f"duplicate request id {req_id!r}")
            req = _Req(
                req_id=req_id,
                prompt_tokens=prompt,
                max_new_tokens=max_new,
                prefix_key=prefix_key,
                kv_bytes_per_token=kv_bytes,
                slo_ns=slo_ns,
                arrival_ns=view.now,
                target_prompt=prompt,
                computed=prompt if assume_prefilled else 0,
            )
            if use_cache and prefix_key and prompt >= page_size:
                cur, op_id = _next_cache_op(cur, "get")
                prefix_pages = prompt // page_size
                prefix_bytes = prefix_pages * page_size * kv_bytes
                lookup = {**cur.cache_lookup, op_id: req}
                cur = replace(cur, cache_lookup=lookup)
                return cur, (
                    Emit("cache_req", (op_id, "get", prefix_key, prefix_pages, prefix_bytes)),
                )
            cur = replace(cur, waiting=(*cur.waiting, req))
            if _is_idle(cur):
                return _dispatch_or_acquire(cur, view, allow_new=True, wait_if_busy=False)
            return cur, ()

        if use_cache and isinstance(event, Message) and event.port == "cache_res":
            op_id, key, outcome, units, _, _, _ = event.payload

            if cur.pending_swap_put is not None and cur.pending_swap_put[0] == op_id:
                _, victim_id, swap_pages = cur.pending_swap_put
                cur = replace(cur, pending_swap_put=None)
                if outcome not in ("populated", "l1_hit"):
                    # Swap put could not allocate in L1; drop the swap key and fall back.
                    swap_toks = swap_pages * page_size
                    new_waiting = []
                    for wreq in cur.waiting:
                        if wreq.req_id == victim_id and wreq.pending_swap_keys:
                            new_waiting.append(
                                replace(wreq, pending_swap_keys=wreq.pending_swap_keys[:-1])
                            )
                        else:
                            new_waiting.append(wreq)
                    cur = replace(
                        cur,
                        waiting=tuple(new_waiting),
                        recomputed_tokens=cur.recomputed_tokens + swap_toks,
                    )
                return _dispatch_or_acquire(cur, view, allow_new=False, wait_if_busy=False)

            if cur.swap_restore is not None and op_id == cur.swap_restore.await_get_op:
                sr = cur.swap_restore
                if outcome in ("l1_hit", "l2_restore") and units > 0:
                    matched_tokens = min(units * page_size, sr.await_expected)
                    if matched_tokens > 0:
                        cur, pin_id = _next_cache_op(cur, "pin")
                        sr = replace(
                            sr,
                            await_get_op=None,
                            await_pin_op=pin_id,
                            await_expected=matched_tokens,
                            await_key=key,
                        )
                        cur = replace(
                            cur,
                            swap_restore=sr,
                            cache_l1_hits=cur.cache_l1_hits + (1 if outcome == "l1_hit" else 0),
                            cache_l2_restores=cur.cache_l2_restores
                            + (1 if outcome == "l2_restore" else 0),
                        )
                        return cur, (Emit("cache_req", (pin_id, "pin", key, 0, 0)),)
                unrecovered = sum(t for _, t in sr.remaining)
                return _finish_swap_restore(cur, sr, view, extra_recomp=unrecovered)

            if cur.swap_restore is not None and op_id == cur.swap_restore.await_pin_op:
                sr = cur.swap_restore
                if outcome == "pinned":
                    orig_expected = sr.remaining[0][1]
                    shortfall = orig_expected - sr.await_expected
                    new_pinned = (*sr.pinned, (sr.await_key, sr.await_expected))
                    new_restored = sr.restored_tokens + sr.await_expected
                    sr = replace(
                        sr,
                        pinned=new_pinned,
                        restored_tokens=new_restored,
                        remaining=sr.remaining[1:],
                        await_pin_op=None,
                    )
                    if shortfall > 0:
                        unrecovered = shortfall + sum(t for _, t in sr.remaining)
                        return _finish_swap_restore(cur, sr, view, extra_recomp=unrecovered)
                    if sr.remaining:
                        return _start_next_swap_key(cur, sr)
                    return _finish_swap_restore(cur, sr, view)
                unrecovered = sum(t for _, t in sr.remaining)
                return _finish_swap_restore(cur, sr, view, extra_recomp=unrecovered)

            if op_id in cur.pending_unpin_puts:
                follow = dict(cur.pending_unpin_puts)
                put_args, completed_payload = follow.pop(op_id)
                cur = replace(cur, pending_unpin_puts=follow)
                eff: list = []
                if put_args is not None:
                    cur, put_id = _next_cache_op(cur, "put")
                    cur = replace(cur, pending_cache_acks=cur.pending_cache_acks | {put_id})
                    eff.append(Emit("cache_req", (put_id, "put", *put_args)))
                if completed_payload is not None:
                    eff.append(Emit("completed", completed_payload))
                return cur, tuple(eff)

            if op_id in cur.pending_cache_acks:
                cur = replace(cur, pending_cache_acks=cur.pending_cache_acks - {op_id})
                return cur, ()

            if cur.pending_evict is not None and cur.pending_evict.op_id == op_id:
                ev = cur.pending_evict
                cur = replace(cur, pending_evict=None)
                if outcome == "evicted" and units > 0:
                    return _dispatch_or_acquire(
                        cur, view, allow_new=ev.allow_new, wait_if_busy=False, tried_evict=True
                    )
                return _fallback_after_busy(
                    cur, allow_new=ev.allow_new, alloc_reqs=ev.alloc_reqs, view=view
                )

            if op_id in cur.cache_lookup:
                lookup = dict(cur.cache_lookup)
                req = lookup.pop(op_id)
                cur = replace(cur, cache_lookup=lookup)
                if outcome in ("l1_hit", "l2_restore") and units > 0:
                    matched_pages = min(units, (req.prompt_tokens - 1) // page_size)
                    matched_tokens = matched_pages * page_size
                    if matched_tokens > 0:
                        cur, pin_id = _next_cache_op(cur, "pin")
                        pinning = {**cur.cache_pinning, pin_id: (req, matched_tokens)}
                        cur = replace(
                            cur,
                            cache_pinning=pinning,
                            cache_l1_hits=cur.cache_l1_hits + (1 if outcome == "l1_hit" else 0),
                            cache_l2_restores=cur.cache_l2_restores
                            + (1 if outcome == "l2_restore" else 0),
                            cache_matched_tokens=cur.cache_matched_tokens + matched_tokens,
                        )
                        return cur, (Emit("cache_req", (pin_id, "pin", key, 0, 0)),)
                cur = replace(
                    cur,
                    waiting=(*cur.waiting, req),
                    cache_misses=cur.cache_misses + 1,
                )
                if _is_idle(cur):
                    return _dispatch_or_acquire(cur, view, allow_new=True, wait_if_busy=False)
                return cur, ()

            if op_id in cur.cache_pinning:
                pinning = dict(cur.cache_pinning)
                req, matched_tokens = pinning.pop(op_id)
                cur = replace(cur, cache_pinning=pinning)
                if outcome == "pinned":
                    req = replace(
                        req,
                        computed=req.prompt_tokens if assume_prefilled else matched_tokens,
                        cached_prefix_tokens=matched_tokens,
                        pinned_prefix_keys=(key,),
                        pinned_key_tokens=((key, matched_tokens),),
                    )
                else:
                    cur = replace(
                        cur,
                        cache_matched_tokens=max(0, cur.cache_matched_tokens - matched_tokens),
                        cache_misses=cur.cache_misses + 1,
                    )
                cur = replace(cur, waiting=(*cur.waiting, req))
                if _is_idle(cur):
                    return _dispatch_or_acquire(cur, view, allow_new=True, wait_if_busy=False)
                return cur, ()

            raise RuntimeError(f"unexpected cache_res {event.payload!r} for {ctx.actor}")

        if isinstance(event, Granted):
            pending = cur.pending_acquire
            if pending is None or event.attempt != pending.attempt:
                raise RuntimeError(f"unexpected Granted {event!r} for {ctx.actor}")
            added: dict[str, tuple[ObjectRef, int, int]] = {}
            for (req_id, delta), ref, lease in zip(
                pending.alloc_reqs, event.allocations, event.leases
            ):
                added[req_id] = (ref, lease, delta)

            def apply_alloc(req: _Req) -> _Req:
                item = added.get(req.req_id)
                if item is None:
                    return req
                return replace(req, allocs=(*req.allocs, item), held_pages=req.held_pages + item[2])

            admit_set = set(pending.admit_ids)
            admitted = tuple(apply_alloc(r) for r in cur.waiting if r.req_id in admit_set)
            waiting = tuple(r for r in cur.waiting if r.req_id not in admit_set)
            running = tuple(apply_alloc(r) for r in cur.running) + admitted
            flight, emit_eff = _start_in_flight(pending.batch_id, pending.entries)
            new_state = replace(
                cur,
                waiting=waiting,
                running=running,
                in_flight=flight,
                pending_acquire=None,
                steps=cur.steps + 1,
                consecutive_prefill_steps=_next_consecutive_prefill(
                    cur.consecutive_prefill_steps, pending.entries
                ),
            )
            new_state = _record_peaks(new_state, running, pending.entries, view)
            return new_state, (emit_eff,)

        if isinstance(event, Denied):
            pending = cur.pending_acquire
            if pending is None or event.attempt != pending.attempt:
                raise RuntimeError(f"unexpected Denied {event!r} for {ctx.actor}")
            if event.reason == "IMPOSSIBLE":
                raise RuntimeError(f"{ctx.actor}: kv_pool capacity insufficient for step")
            cur = replace(cur, pending_acquire=None)
            if use_cache and not pending.tried_evict:
                needed = sum(delta for _, delta in pending.alloc_reqs)
                cur, op_id = _next_cache_op(cur, "evict")
                cur = replace(
                    cur,
                    pending_evict=_PendingEvict(op_id, pending.allow_new, pending.alloc_reqs),
                    cache_evict_requests=cur.cache_evict_requests + 1,
                )
                return cur, (Emit("cache_req", (op_id, "evict", "_evict", needed, 0)),)
            return _fallback_after_busy(
                cur, allow_new=pending.allow_new, alloc_reqs=pending.alloc_reqs, view=view
            )

        if use_draft and isinstance(event, Message) and event.port == "draft_done":
            done_id, status = event.payload
            flight = cur.in_flight
            if (
                flight is None
                or flight.draft_idx >= len(flight.draft_batches)
                or flight.draft_batches[flight.draft_idx][0] != done_id
            ):
                raise ValueError(f"unexpected draft_done {event.payload!r} for {ctx.actor}")
            cur = replace(cur, spec_draft_passes=cur.spec_draft_passes + 1)
            if status != "ok":
                cur = replace(cur, in_flight=None)
                if cur.running or cur.waiting:
                    return _dispatch_or_acquire(cur, view, allow_new=True, wait_if_busy=False)
                return cur, ()
            next_idx = flight.draft_idx + 1
            next_flight = replace(flight, draft_idx=next_idx)
            cur = replace(cur, in_flight=next_flight)
            if next_idx < len(flight.draft_batches):
                return cur, (Emit("draft_dispatch", flight.draft_batches[next_idx]),)
            return cur, (
                Emit(
                    "dispatch",
                    _make_batch_payload(
                        flight.batch_id,
                        flight.entries,
                        emit_prefill_slices=emit_prefill_slices,
                    ),
                ),
            )

        if isinstance(event, Message) and event.port == "step_done":
            batch_id, status = event.payload
            flight = cur.in_flight
            if (
                flight is None
                or flight.draft_idx != len(flight.draft_batches)
                or flight.batch_id != batch_id
            ):
                raise ValueError(f"unexpected step_done {event.payload!r} for {ctx.actor}")
            cur = replace(cur, in_flight=None)
            effects: list = []
            spec_verify = cur.spec_verify_tokens
            spec_accepted = cur.spec_accepted_tokens
            spec_steps = cur.spec_decode_steps
            if status == "ok":
                by_id = {r.req_id: r for r in cur.running}
                completed = dict(cur.completed)
                finished_ids: set[str] = set()
                released_pages = 0
                for entry in flight.entries:
                    req = by_id[entry.req_id]
                    if entry.kind == "prefill":
                        computed = req.computed + entry.take
                        if computed == req.target_prompt:
                            generated = req.generated + 1
                            if req.first_token_ns is None:
                                first_ns = view.now
                                itl = req.itl_ns
                            else:
                                first_ns = req.first_token_ns
                                itl = (*req.itl_ns, view.now - req.last_token_ns)
                            req = replace(
                                req,
                                computed=computed,
                                generated=generated,
                                first_token_ns=first_ns,
                                last_token_ns=view.now,
                                itl_ns=itl,
                            )
                        else:
                            req = replace(req, computed=computed)
                    else:
                        step_idx = req.decode_steps + 1
                        remaining_gen = req.max_new_tokens - req.generated
                        if spec_draft_tokens > 0:
                            req_weights = _resolve_spec_weights(
                                req.req_id,
                                req.prefix_key,
                                spec_weights,
                                spec_by_req,
                                spec_by_prefix,
                            )
                            raw_acc = _sample_spec_accept(
                                spec_seed, req.req_id, step_idx, entry.take, req_weights
                            )
                            accepted = min(raw_acc, remaining_gen)
                            spec_verify += entry.take
                            spec_accepted += accepted
                            spec_steps += 1
                            req_spec_accepted = req.spec_accepted_tokens + accepted
                        else:
                            accepted = 1
                            req_spec_accepted = req.spec_accepted_tokens
                        if req.first_token_ns is None:
                            first_ns = view.now
                            extra_itls = (Fraction(0),) * (accepted - 1)
                        else:
                            assert req.last_token_ns is not None
                            first_ns = req.first_token_ns
                            step_dt = view.now - req.last_token_ns
                            extra_itls = (step_dt,) + (Fraction(0),) * (accepted - 1)
                        req = replace(
                            req,
                            computed=req.computed + accepted,
                            generated=req.generated + accepted,
                            decode_steps=step_idx,
                            spec_accepted_tokens=req_spec_accepted,
                            first_token_ns=first_ns,
                            last_token_ns=view.now,
                            itl_ns=(*req.itl_ns, *extra_itls),
                        )

                    if req.generated == req.max_new_tokens:
                        effects.extend(_release_effects(req))
                        released_pages += req.held_pages
                        completed_payload = None
                        if emit_completed:
                            assert req.first_token_ns is not None
                            completed_payload = (
                                req.req_id,
                                req.prompt_tokens,
                                req.generated,
                                req.prefix_key,
                                req.first_token_ns,
                                view.now,
                            )
                        put_args = None
                        if use_cache and cache_prefix_write == "on_complete" and req.prefix_key:
                            total_pages = (req.prompt_tokens + req.generated) // page_size
                            cached_pages = req.cached_prefix_tokens // page_size
                            if total_pages > cached_pages:
                                put_bytes = total_pages * page_size * req.kv_bytes_per_token
                                put_args = (req.prefix_key, total_pages, put_bytes)

                        if use_cache and req.pinned_prefix_keys:
                            for p_key in req.pinned_prefix_keys[:-1]:
                                cur, early_unpin = _emit_unpin(cur, p_key)
                                effects.append(early_unpin)
                            cur, unpin_id = _next_cache_op(cur, "unpin")
                            effects.append(
                                Emit(
                                    "cache_req",
                                    (unpin_id, "unpin", req.pinned_prefix_keys[-1], 0, 0),
                                )
                            )
                            if put_args is not None:
                                # Wait 1 zero-time microstep for unpin's Release to commit before
                                # upgrading the same prefix key and emitting completed.
                                follow = {
                                    **cur.pending_unpin_puts,
                                    unpin_id: (put_args, completed_payload),
                                }
                                cur = replace(cur, pending_unpin_puts=follow)
                                completed_payload = None
                            else:
                                cur = replace(
                                    cur, pending_cache_acks=cur.pending_cache_acks | {unpin_id}
                                )
                        elif put_args is not None:
                            cur, put_id = _next_cache_op(cur, "put")
                            cur = replace(cur, pending_cache_acks=cur.pending_cache_acks | {put_id})
                            effects.append(Emit("cache_req", (put_id, "put", *put_args)))

                        if completed_payload is not None:
                            effects.append(Emit("completed", completed_payload))
                        completed[req.req_id] = replace(
                            req,
                            completed_ns=view.now,
                            allocs=(),
                            held_pages=0,
                            pinned_prefix_keys=(),
                            pinned_key_tokens=(),
                            pending_swap_keys=(),
                        )
                        finished_ids.add(req.req_id)
                    else:
                        by_id[req.req_id] = req

                running = tuple(
                    by_id[r.req_id] for r in cur.running if r.req_id not in finished_ids
                )
                cur = replace(
                    cur,
                    running=running,
                    completed=completed,
                    spec_verify_tokens=spec_verify,
                    spec_accepted_tokens=spec_accepted,
                    spec_decode_steps=spec_steps,
                )

            if cur.running or cur.waiting:
                next_state, more = _dispatch_or_acquire(
                    cur,
                    view,
                    allow_new=True,
                    wait_if_busy=False,
                    extra_free_pages=released_pages if status == "ok" else 0,
                )
                return next_state, (*effects, *more)
            return cur, tuple(effects)

        raise RuntimeError(f"unexpected event {event!r} for {ctx.actor}")

    return react


def batcher_report(state: _State | None, params: dict) -> dict:
    """Verify all requests drained and summarize TTFT, ITL, TPOT, preemptions, spec & cache stats."""
    use_cache = "cache_prefix_write" in params
    use_draft = "spec_draft_steps" in params
    spec_draft_tokens = params.get("spec_draft_tokens", 0)
    if state is None:
        base = {
            "steps": 0,
            "preemptions": 0,
            "recomputed_tokens": 0,
            "spec_verify_tokens": 0,
            "spec_accepted_tokens": 0,
            "avg_accept_length": Fraction(1),
            "spec_by_request": {},
            "peak_running_seqs": 0,
            "peak_kv_pages_used": 0,
            "peak_kv_pool_pages_used": 0,
            "peak_active_kv_tokens": 0,
            "requests": {},
        }
        if use_draft:
            base["spec_draft_passes"] = 0
        if use_cache:
            base.update(
                swapped_out_reqs=0,
                swapped_tokens=0,
                cache_l1_hits=0,
                cache_l2_restores=0,
                cache_misses=0,
                cache_matched_tokens=0,
                cache_evict_requests=0,
            )
        return base
    if (
        state.waiting
        or state.running
        or state.in_flight
        or state.pending_acquire
        or state.pending_evict
        or state.pending_swap_put
        or state.swap_restore
        or state.cache_lookup
        or state.cache_pinning
        or state.pending_unpin_puts
        or state.pending_cache_acks
    ):
        raise RuntimeError("continuous batcher did not drain")
    requests = {}
    for req_id, req in sorted(state.completed.items()):
        assert req.first_token_ns is not None and req.completed_ns is not None
        ttft = req.first_token_ns - req.arrival_ns
        itl = list(req.itl_ns)
        max_itl = max(itl) if itl else Fraction(0)
        tpot = (req.completed_ns - req.first_token_ns) / len(itl) if itl else Fraction(0)
        entry = {
            "prompt_tokens": req.prompt_tokens,
            "generated_tokens": req.generated,
            "arrival_ns": req.arrival_ns,
            "first_token_ns": req.first_token_ns,
            "completed_ns": req.completed_ns,
            "ttft_ns": ttft,
            "itl_ns": itl,
            "max_itl_ns": max_itl,
            "tpot_ns": tpot,
            "cached_prefix_tokens": req.cached_prefix_tokens,
            "slo_met": (req.completed_ns - req.arrival_ns <= req.slo_ns)
            if req.slo_ns > 0
            else True,
        }
        requests[req_id] = entry
    avg_accept = (
        Fraction(state.spec_accepted_tokens, state.spec_decode_steps)
        if state.spec_decode_steps > 0
        else Fraction(1)
    )
    spec_by_request = (
        {
            req_id: {
                "steps": req.decode_steps,
                "accepted_tokens": req.spec_accepted_tokens,
            }
            for req_id, req in sorted(state.completed.items())
        }
        if spec_draft_tokens > 0
        else {}
    )
    out = {
        "steps": state.steps,
        "preemptions": state.preemptions,
        "recomputed_tokens": state.recomputed_tokens,
        "spec_verify_tokens": state.spec_verify_tokens,
        "spec_accepted_tokens": state.spec_accepted_tokens,
        "avg_accept_length": avg_accept,
        "spec_by_request": spec_by_request,
        "peak_running_seqs": state.peak_running_seqs,
        "peak_kv_pages_used": state.peak_kv_pages_used,
        "peak_kv_pool_pages_used": state.peak_kv_pool_pages_used,
        "peak_active_kv_tokens": state.peak_active_kv_tokens,
        "requests": requests,
    }
    if use_draft:
        out["spec_draft_passes"] = state.spec_draft_passes
    if use_cache:
        out.update(
            swapped_out_reqs=state.swapped_out_reqs,
            swapped_tokens=state.swapped_tokens,
            cache_l1_hits=state.cache_l1_hits,
            cache_l2_restores=state.cache_l2_restores,
            cache_misses=state.cache_misses,
            cache_matched_tokens=state.cache_matched_tokens,
            cache_evict_requests=state.cache_evict_requests,
        )
    return out
