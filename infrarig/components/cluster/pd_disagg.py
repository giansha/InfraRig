"""Disaggregated xPyD prefill-decode router and per-instance endpoint adapters."""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any

from infrarig.assembly import Binding
from infrarig.components.device.batching import validate_request, validate_request_done
from infrarig.core.events import Emit, Message

_ROUTING_POLICIES = frozenset({"round_robin", "least_inflight", "prefix_affinity"})


def _pos_int(value: Any) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def validate_routed_pd_req(payload: Any) -> None:
    """Validate a ``routed_pd_req@1`` 3-tuple ``(instance_id, req_6tuple, xfer_bytes)``."""
    if (
        not isinstance(payload, tuple)
        or len(payload) != 3
        or not _nonneg_int(payload[0])
        or not _nonneg_int(payload[2])
    ):
        raise ValueError("expected (instance_id>=0, request@1, xfer_bytes>=0)")
    validate_request(payload[1])


def validate_routed_pd_done(payload: Any) -> None:
    """Validate a ``routed_pd_done@1`` 2-tuple ``(instance_id, request_done_6tuple)``."""
    if not isinstance(payload, tuple) or len(payload) != 2 or not _nonneg_int(payload[0]):
        raise ValueError("expected (instance_id>=0, request_done@1)")
    validate_request_done(payload[1])


def _parse_radix_page_segments(prefix_key: str) -> tuple[tuple[str, int], ...] | None:
    """Parse '/'-delimited '#pages' path into cumulative (ancestor_key, seg_pages) entries."""
    if "/" not in prefix_key:
        if "#" not in prefix_key:
            return None
        _, raw = prefix_key.rsplit("#", 1)
        if not raw.isdigit() or int(raw) < 1:
            return None
        return ((prefix_key, int(raw)),)
    parts = prefix_key.split("/")
    out: list[tuple[str, int]] = []
    acc = ""
    for seg in parts:
        if not seg or "#" not in seg:
            return None
        _, raw = seg.rsplit("#", 1)
        if not raw.isdigit() or int(raw) < 1:
            return None
        acc = seg if not acc else f"{acc}/{seg}"
        out.append((acc, int(raw)))
    return tuple(out)


def _evict_lru_dir(
    entries: tuple[tuple[str, int], ...],
    capacity_pages: int,
    *,
    hierarchical: bool,
) -> tuple[tuple[tuple[str, int], ...], int]:
    """Evict oldest entries (leaf-first for hierarchical keys) until resident pages <= capacity."""
    if capacity_pages <= 0:
        return entries, 0
    cur = list(entries)
    evicted = 0
    while sum(pg for _, pg in cur) > capacity_pages and cur:
        if hierarchical:
            keys = [k for k, _ in cur]
            victim_idx = None
            for idx, (k, _) in enumerate(cur):
                prefix = f"{k}/"
                if not any(other.startswith(prefix) for other in keys):
                    victim_idx = idx
                    break
            if victim_idx is None:
                victim_idx = 0
        else:
            victim_idx = 0
        cur.pop(victim_idx)
        evicted += 1
    return tuple(cur), evicted


def _update_d_prefix_dir(
    entries: tuple[tuple[str, int], ...],
    *,
    prefix_key: str,
    prompt_tokens: int,
    page_size: int,
    d_prefix_max_tokens: int,
    d_cache_capacity_pages: int,
) -> tuple[int, tuple[tuple[str, int], ...], int]:
    """Match and update one D instance's prefix directory; return (matched_tokens, new_dir, evictions)."""
    if not prefix_key or prompt_tokens < page_size:
        return 0, entries, 0
    max_cacheable_pages = (prompt_tokens - 1) // page_size
    if max_cacheable_pages <= 0:
        return 0, entries, 0

    entry_map = dict(entries)
    radix_segs = _parse_radix_page_segments(prefix_key)
    if radix_segs is not None:
        matched_pages = 0
        for anc_key, seg_pages in radix_segs:
            if anc_key in entry_map:
                matched_pages += entry_map[anc_key]
            else:
                break
        matched_pages = min(matched_pages, max_cacheable_pages)

        # Refresh existing ancestors and insert new segments in root->leaf order.
        seg_keys = {k for k, _ in radix_segs}
        updated = [(k, pg) for k, pg in entries if k not in seg_keys]
        for anc_key, seg_pages in radix_segs:
            if d_cache_capacity_pages > 0 and seg_pages > d_cache_capacity_pages:
                break
            updated.append((anc_key, entry_map.get(anc_key, seg_pages)))
        trimmed, evictions = _evict_lru_dir(
            tuple(updated), d_cache_capacity_pages, hierarchical=True
        )
        return matched_pages * page_size, trimmed, evictions

    # Flat prefix key path.
    cap_tokens = (
        min(d_prefix_max_tokens, prompt_tokens - 1)
        if d_prefix_max_tokens > 0
        else (prompt_tokens - 1)
    )
    shareable_pages = cap_tokens // page_size
    if prefix_key in entry_map:
        matched_pages = min(entry_map[prefix_key], max_cacheable_pages)
        new_pages = max(entry_map[prefix_key], shareable_pages)
        updated = [(k, pg) for k, pg in entries if k != prefix_key]
        if d_cache_capacity_pages == 0 or new_pages <= d_cache_capacity_pages:
            updated.append((prefix_key, new_pages))
        trimmed, evictions = _evict_lru_dir(
            tuple(updated), d_cache_capacity_pages, hierarchical=False
        )
        return matched_pages * page_size, trimmed, evictions

    updated = list(entries)
    if shareable_pages > 0 and (
        d_cache_capacity_pages == 0 or shareable_pages <= d_cache_capacity_pages
    ):
        updated.append((prefix_key, shareable_pages))
    trimmed, evictions = _evict_lru_dir(
        tuple(updated), d_cache_capacity_pages, hierarchical=False
    )
    return 0, trimmed, evictions


def _select_instance(
    policy: str,
    inflight: tuple[int, ...],
    rr_idx: int,
    prefix_key: str,
    max_skew: int,
) -> tuple[int, int]:
    """Select target instance index and return (chosen_idx, next_rr_idx)."""
    n = len(inflight)
    if policy == "round_robin":
        return rr_idx % n, rr_idx + 1
    if policy == "prefix_affinity" and prefix_key:
        root = prefix_key.split("/")[0]
        hashed = zlib.crc32(root.encode("utf-8")) % n
        if inflight[hashed] <= min(inflight) + max_skew:
            return hashed, rr_idx
    chosen = min(range(n), key=lambda i: (inflight[i], i))
    return chosen, rr_idx


@dataclass(frozen=True)
class _RouterState:
    p_inflight: tuple[int, ...] = ()
    d_inflight: tuple[int, ...] = ()
    p_dispatched: tuple[int, ...] = ()
    d_dispatched: tuple[int, ...] = ()
    p_rr: int = 0
    d_rr: int = 0
    d_dirs: tuple[tuple[tuple[str, int], ...], ...] = ()
    d_cache_evictions: int = 0
    pending_p: dict[str, tuple[Fraction, tuple, int]] = field(default_factory=dict)
    pending_d: dict[str, tuple[Fraction, Fraction, tuple, int, int, int, int]] = field(
        default_factory=dict
    )
    completed: dict[str, dict[str, Any]] = field(default_factory=dict)
    single_token_bypasses: int = 0
    total_xfer_bytes: int = 0
    total_matched_prefix_tokens: int = 0


def pd_router(ctx: Binding):
    """Disaggregated ``xPyD`` cluster router with prefix affinity, D-cache tracking, and goodput.

    Mathematical Model:
        Routes each incoming ``request@1 = (req_id, prompt, orig_max_new, prefix, b_tok, slo_ns)``
        arriving at ``t_arr`` to one of ``num_p`` Prefill instances using ``p_policy``
        (``'round_robin' | 'least_inflight' | 'prefix_affinity'``) with ``max_new_tokens=1``:
        - **Prefix Affinity** (cross-process deterministic): for non-empty ``prefix``, takes root
          segment ``root = prefix.split('/')[0]`` and computes
          ``h = zlib.crc32(root.encode('utf-8')) % N``. Routes to ``h`` iff
          ``inflight[h] <= min(inflight) + affinity_max_load_skew``, else overflows to
          ``argmin_i (inflight[i], i)``.
        - **Single-Token Direct Bypass**: if ``orig_max_new == 1``, completes immediately on
          ``p_done`` at ``t_p_done`` without emitting ``d_dispatch`` or touching ``kv_transfer``.
        - **Multi-Token Decode & D-side Shared Prefix Directory**: if ``orig_max_new > 1``,
          selects Decode instance ``d_idx`` via ``d_policy``. When ``d_shared_prefix_caching=True``,
          tracks per-instance resident pages in a bounded LRU directory
          (``d_cache_capacity_pages``; ``0`` = unbounded) supporting both ``'/'``-delimited
          ``#pages`` radix keys and flat keys capped by ``d_prefix_max_tokens``, always retaining
          at least 1 unshared suffix token (``matched_pages <= (prompt - 1) // page_size``).
          Transfers ``xfer_bytes = max(0, prompt - matched_tokens) * b_tok`` and executes
          ``remaining = orig_max_new - 1`` decode tokens on ``D``.
        - **Transparent Latency Breakdown & Joint Goodput**:
          ``prefill_only_ttft_ns = t_p_done - t_arr``,
          ``kv_handoff_ns = t_xfer_done - t_p_done``,
          ``e2e_ttft_ns = t_xfer_done - t_arr``,
          ``decode_tpot_ns = (t_d_done - t_xfer_done) / (orig_max_new - 1)``.
          A request counts toward ``goodput_requests`` iff
          ``(ttft_slo_ns == 0 or e2e_ttft_ns <= ttft_slo_ns) and (tpot_slo_ns == 0 or decode_tpot_ns <= tpot_slo_ns)``.

    Reference(s):
        - Zhong et al., DistServe (OSDI 2024) disaggregated prefill-decode serving.
        - Qin et al., Mooncake (FAST 2025) KV-cache-centric PD disaggregation & prefix sharing.
        - InfraRig ``ARCHITECTURE_V05B.md`` §3.3.2.

    Applicability:
        Arbitrary ``xPyD`` serving clusters evaluating P/D sizing ratios, burst sensitivity,
        RDMA brownouts, prefix-affinity skew, and D-side shared-prefix caching tradeoffs.

    Simplifications & Omissions:
        - Router prefix directory approximates D-side cache residency in zero time upon dispatch
          rather than running synchronous remote metadata RPCs against D's radix cache.
        - Assumes P->D transfer is triggered strictly after full prefill completion (``p_done``)
          rather than overlapping layer-by-layer streaming during prefill.
        - Zero router CPU queueing/serialization latency.
    """
    required = {"num_p", "num_d", "p_policy", "d_policy", "d_shared_prefix_caching"}
    optional = {
        "affinity_max_load_skew",
        "page_size",
        "d_prefix_max_tokens",
        "d_cache_capacity_pages",
        "ttft_slo_ns",
        "tpot_slo_ns",
    }
    p = ctx.params
    if not required.issubset(p.keys()) or not set(p.keys()).issubset(required | optional):
        raise ValueError("invalid pd_router parameter keys")

    num_p = p["num_p"]
    num_d = p["num_d"]
    p_policy = p["p_policy"]
    d_policy = p["d_policy"]
    d_shared = p["d_shared_prefix_caching"]
    max_skew = p.get("affinity_max_load_skew", 2)
    page_size = p.get("page_size", 16)
    d_prefix_max_tokens = p.get("d_prefix_max_tokens", 0)
    d_cache_cap = p.get("d_cache_capacity_pages", 0)
    ttft_slo_ns = p.get("ttft_slo_ns", 0)
    tpot_slo_ns = p.get("tpot_slo_ns", 0)

    if (
        not _pos_int(num_p)
        or not _pos_int(num_d)
        or p_policy not in _ROUTING_POLICIES
        or d_policy not in _ROUTING_POLICIES
        or type(d_shared) is not bool
        or not _nonneg_int(max_skew)
        or not _pos_int(page_size)
        or not _nonneg_int(d_prefix_max_tokens)
        or not _nonneg_int(d_cache_cap)
        or not _nonneg_int(ttft_slo_ns)
        or not _nonneg_int(tpot_slo_ns)
    ):
        raise ValueError("invalid pd_router parameters")

    def _init_state() -> _RouterState:
        return _RouterState(
            p_inflight=(0,) * num_p,
            d_inflight=(0,) * num_d,
            p_dispatched=(0,) * num_p,
            d_dispatched=(0,) * num_d,
            d_dirs=((),) * num_d,
        )

    def react(state: _RouterState | None, event, view):
        cur = _init_state() if state is None else state

        if isinstance(event, Message) and event.port == "arrive":
            req_id, prompt, orig_max_new, prefix_key, kv_bpt, slo_ns = event.payload
            if req_id in cur.pending_p or req_id in cur.pending_d or req_id in cur.completed:
                raise ValueError(f"duplicate request id {req_id!r}")
            p_idx, next_p_rr = _select_instance(
                p_policy, cur.p_inflight, cur.p_rr, prefix_key, max_skew
            )
            p_inf = list(cur.p_inflight)
            p_inf[p_idx] += 1
            p_disp = list(cur.p_dispatched)
            p_disp[p_idx] += 1
            pending_p = {**cur.pending_p, req_id: (view.now, event.payload, p_idx)}
            cur = replace(
                cur,
                p_inflight=tuple(p_inf),
                p_dispatched=tuple(p_disp),
                p_rr=next_p_rr,
                pending_p=pending_p,
            )
            p_req = (req_id, prompt, 1, prefix_key, kv_bpt, slo_ns)
            return cur, (Emit("p_dispatch", (p_idx, p_req, 0)),)

        if isinstance(event, Message) and event.port == "p_done":
            p_idx, req_done = event.payload
            req_id, prompt, _, prefix_key, _, t_p_done = req_done
            if req_id not in cur.pending_p:
                raise RuntimeError(f"unexpected p_done for {req_id!r}")
            pending_p = dict(cur.pending_p)
            t_arr, orig_req, expected_p = pending_p.pop(req_id)
            if p_idx != expected_p:
                raise RuntimeError(f"p_done instance mismatch for {req_id!r}: {p_idx} != {expected_p}")
            p_inf = list(cur.p_inflight)
            p_inf[p_idx] -= 1
            _, _, orig_max_new, _, kv_bpt, slo_ns = orig_req

            if orig_max_new == 1:
                prefill_ttft = t_p_done - t_arr
                rec = {
                    "arrival_ns": t_arr,
                    "p_idx": p_idx,
                    "d_idx": None,
                    "prompt_tokens": prompt,
                    "generated_tokens": 1,
                    "matched_prefix_tokens": 0,
                    "xfer_bytes": 0,
                    "prefill_only_ttft_ns": prefill_ttft,
                    "kv_handoff_ns": Fraction(0),
                    "e2e_ttft_ns": prefill_ttft,
                    "decode_tpot_ns": Fraction(0),
                    "first_token_ns": t_p_done,
                    "completed_ns": t_p_done,
                }
                cur = replace(
                    cur,
                    p_inflight=tuple(p_inf),
                    pending_p=pending_p,
                    completed={**cur.completed, req_id: rec},
                    single_token_bypasses=cur.single_token_bypasses + 1,
                )
                return cur, (Emit("completed", (req_id, prompt, 1, prefix_key, t_p_done, t_p_done)),)

            d_idx, next_d_rr = _select_instance(
                d_policy, cur.d_inflight, cur.d_rr, prefix_key, max_skew
            )
            d_inf = list(cur.d_inflight)
            d_inf[d_idx] += 1
            d_disp = list(cur.d_dispatched)
            d_disp[d_idx] += 1
            d_dirs = list(cur.d_dirs)
            evictions = 0
            matched_tokens = 0
            if d_shared:
                matched_tokens, new_dir, evictions = _update_d_prefix_dir(
                    d_dirs[d_idx],
                    prefix_key=prefix_key,
                    prompt_tokens=prompt,
                    page_size=page_size,
                    d_prefix_max_tokens=d_prefix_max_tokens,
                    d_cache_capacity_pages=d_cache_cap,
                )
                d_dirs[d_idx] = new_dir
            xfer_bytes = max(0, prompt - matched_tokens) * kv_bpt
            pending_d = {
                **cur.pending_d,
                req_id: (t_arr, t_p_done, orig_req, p_idx, d_idx, matched_tokens, xfer_bytes),
            }
            cur = replace(
                cur,
                p_inflight=tuple(p_inf),
                d_inflight=tuple(d_inf),
                d_dispatched=tuple(d_disp),
                d_rr=next_d_rr,
                d_dirs=tuple(d_dirs),
                d_cache_evictions=cur.d_cache_evictions + evictions,
                pending_p=pending_p,
                pending_d=pending_d,
                total_xfer_bytes=cur.total_xfer_bytes + xfer_bytes,
                total_matched_prefix_tokens=cur.total_matched_prefix_tokens + matched_tokens,
            )
            d_req = (req_id, prompt, orig_max_new - 1, prefix_key, kv_bpt, slo_ns)
            return cur, (Emit("d_dispatch", (d_idx, d_req, xfer_bytes)),)

        if isinstance(event, Message) and event.port == "d_done":
            d_idx, req_done = event.payload
            req_id, prompt, _, prefix_key, t_xfer_done, t_d_done = req_done
            if req_id not in cur.pending_d:
                raise RuntimeError(f"unexpected d_done for {req_id!r}")
            pending_d = dict(cur.pending_d)
            t_arr, t_p_done, orig_req, p_idx, expected_d, matched_tokens, xfer_bytes = pending_d.pop(
                req_id
            )
            if d_idx != expected_d:
                raise RuntimeError(f"d_done instance mismatch for {req_id!r}: {d_idx} != {expected_d}")
            d_inf = list(cur.d_inflight)
            d_inf[d_idx] -= 1
            orig_max_new = orig_req[2]
            prefill_ttft = t_p_done - t_arr
            kv_handoff = t_xfer_done - t_p_done
            e2e_ttft = t_xfer_done - t_arr
            decode_tpot = (t_d_done - t_xfer_done) / (orig_max_new - 1)
            rec = {
                "arrival_ns": t_arr,
                "p_idx": p_idx,
                "d_idx": d_idx,
                "prompt_tokens": prompt,
                "generated_tokens": orig_max_new,
                "matched_prefix_tokens": matched_tokens,
                "xfer_bytes": xfer_bytes,
                "prefill_only_ttft_ns": prefill_ttft,
                "kv_handoff_ns": kv_handoff,
                "e2e_ttft_ns": e2e_ttft,
                "decode_tpot_ns": decode_tpot,
                "first_token_ns": t_xfer_done,
                "completed_ns": t_d_done,
            }
            cur = replace(
                cur,
                d_inflight=tuple(d_inf),
                pending_d=pending_d,
                completed={**cur.completed, req_id: rec},
            )
            return cur, (
                Emit("completed", (req_id, prompt, orig_max_new, prefix_key, t_xfer_done, t_d_done)),
            )

        raise RuntimeError(f"unexpected pd_router event {event!r} for {ctx.actor}")

    return react


def pd_router_report(state: _RouterState | None, params: dict) -> dict:
    """Verify all routed requests drained and report phase latencies and joint SLA goodput."""
    num_p = params["num_p"]
    num_d = params["num_d"]
    ttft_slo_ns = params.get("ttft_slo_ns", 0)
    tpot_slo_ns = params.get("tpot_slo_ns", 0)
    if state is None:
        return {
            "p_dispatched": [0] * num_p,
            "d_dispatched": [0] * num_d,
            "single_token_bypasses": 0,
            "total_xfer_bytes": 0,
            "total_matched_prefix_tokens": 0,
            "d_cache_evictions": 0,
            "goodput_requests": 0,
            "goodput_pct": Fraction(0),
            "goodput_qps": Fraction(0),
            "requests": {},
        }
    if state.pending_p or state.pending_d:
        raise RuntimeError(
            f"pd_router did not drain: pending_p={sorted(state.pending_p)}, "
            f"pending_d={sorted(state.pending_d)}"
        )
    reqs = dict(sorted(state.completed.items()))
    total = len(reqs)
    goodput = 0
    for rec in reqs.values():
        ttft_ok = ttft_slo_ns == 0 or rec["e2e_ttft_ns"] <= ttft_slo_ns
        tpot_ok = tpot_slo_ns == 0 or rec["decode_tpot_ns"] <= tpot_slo_ns
        rec["goodput_met"] = ttft_ok and tpot_ok
        if rec["goodput_met"]:
            goodput += 1
    goodput_pct = Fraction(goodput * 100, total) if total > 0 else Fraction(0)
    if total > 0:
        min_arr = min(rec["arrival_ns"] for rec in reqs.values())
        max_end = max(rec["completed_ns"] for rec in reqs.values())
        span_ns = max_end - min_arr
        goodput_qps = Fraction(goodput * 1_000_000_000) / span_ns if span_ns > 0 else Fraction(0)
    else:
        goodput_qps = Fraction(0)
    return {
        "p_dispatched": list(state.p_dispatched),
        "d_dispatched": list(state.d_dispatched),
        "single_token_bypasses": state.single_token_bypasses,
        "total_xfer_bytes": state.total_xfer_bytes,
        "total_matched_prefix_tokens": state.total_matched_prefix_tokens,
        "d_cache_evictions": state.d_cache_evictions,
        "goodput_requests": goodput,
        "goodput_pct": goodput_pct,
        "goodput_qps": goodput_qps,
        "requests": reqs,
    }


def pd_prefill_endpoint(ctx: Binding):
    """Per-instance Prefill endpoint adapter filtering fan-out ``routed_pd_req@1`` by ID.

    Mathematical Model:
        Zero-time demultiplexer for Prefill worker ``instance_id``: ignores routed requests where
        ``target_id != instance_id``, rewrites matching requests to ``max_new_tokens=1`` before
        forwarding to the local Prefill batcher, and wraps ``request_done@1`` receipts as
        ``(instance_id, req_done)`` on ``done``.

    Reference(s):
        InfraRig ``ARCHITECTURE_V05B.md`` §3.3.2.

    Applicability:
        Wiring arbitrary numbers of Prefill workers behind a single ``pd_router@1`` fan-out port.

    Simplifications & Omissions:
        Zero network or RPC serialization overhead between router and endpoint adapter.
    """
    p = ctx.params
    if p.keys() != {"instance_id"} or not _nonneg_int(p["instance_id"]):
        raise ValueError("pd_prefill_endpoint requires instance_id >= 0")
    instance_id = p["instance_id"]

    def react(state, event, view):
        if isinstance(event, Message) and event.port == "dispatch":
            target_id, req, _ = event.payload
            if target_id != instance_id:
                return state, ()
            req_id, prompt, _, prefix_key, kv_bpt, slo_ns = req
            return state, (Emit("to_batcher", (req_id, prompt, 1, prefix_key, kv_bpt, slo_ns)),)
        if isinstance(event, Message) and event.port == "batcher_done":
            return state, (Emit("done", (instance_id, event.payload)),)
        raise RuntimeError(f"unexpected pd_prefill_endpoint event {event!r} for {ctx.actor}")

    return react


def pd_decode_endpoint(ctx: Binding):
    """Per-instance Decode endpoint adapter sequencing ``kv_transfer@1`` before Decode batching.

    Mathematical Model:
        Zero-time orchestrator for Decode worker ``instance_id``:
        - Filters incoming ``routed_pd_req@1`` matching ``instance_id``, holds ``req_6tuple``, and
          emits ``comm_op@1 = (req_id, xfer_bytes)`` to the local ``kv_transfer@1`` actor.
        - On ``xfer_done`` at timestamp ``t_xfer_done``, records ``t_xfer_done`` and forwards
          ``req_6tuple`` to the local ``assume_prefilled=True`` Decode batcher.
        - On ``batcher_done``, substitutes ``first_token_ns = t_xfer_done`` so ``pd_router@1``
          receives exact ``kv_handoff_ns`` and ``decode_tpot_ns`` boundaries.

    Reference(s):
        InfraRig ``ARCHITECTURE_V05B.md`` §3.3.2.

    Applicability:
        Wiring arbitrary numbers of Decode workers with independent ``kv_transfer@1`` queues and
        ``kv_pool`` resources behind a single ``pd_router@1``.

    Simplifications & Omissions:
        Zero adapter control-plane latency between ``xfer_done`` and Decode batcher enqueue.
    """
    p = ctx.params
    if p.keys() != {"instance_id"} or not _nonneg_int(p["instance_id"]):
        raise ValueError("pd_decode_endpoint requires instance_id >= 0")
    instance_id = p["instance_id"]

    def react(state, event, view):
        pending_xfer, in_batcher = state or ({}, {})
        if isinstance(event, Message) and event.port == "dispatch":
            target_id, req, xfer_bytes = event.payload
            if target_id != instance_id:
                return state, ()
            req_id = req[0]
            if req_id in pending_xfer or req_id in in_batcher:
                raise ValueError(f"duplicate decode request id {req_id!r}")
            return ({**pending_xfer, req_id: req}, in_batcher), (Emit("to_xfer", (req_id, xfer_bytes)),)
        if isinstance(event, Message) and event.port == "xfer_done":
            op_id, _ = event.payload
            if op_id not in pending_xfer:
                raise RuntimeError(f"unexpected xfer_done for {op_id!r} on {ctx.actor}")
            px = dict(pending_xfer)
            req = px.pop(op_id)
            if req[2] == 0:
                prompt, prefix_key = req[1], req[3]
                nxt = (px, in_batcher) if (px or in_batcher) else None
                return nxt, (
                    Emit("done", (instance_id, (op_id, prompt, 0, prefix_key, view.now, view.now))),
                )
            return (px, {**in_batcher, op_id: view.now}), (Emit("to_batcher", req),)
        if isinstance(event, Message) and event.port == "batcher_done":
            req_id, prompt, gen_d, prefix_key, _, t_d_done = event.payload
            if req_id not in in_batcher:
                raise RuntimeError(f"unexpected batcher_done for {req_id!r} on {ctx.actor}")
            ib = dict(in_batcher)
            t_xfer_done = ib.pop(req_id)
            nxt = (pending_xfer, ib) if (pending_xfer or ib) else None
            return nxt, (
                Emit("done", (instance_id, (req_id, prompt, gen_d, prefix_key, t_xfer_done, t_d_done))),
            )
        raise RuntimeError(f"unexpected pd_decode_endpoint event {event!r} for {ctx.actor}")

    return react
