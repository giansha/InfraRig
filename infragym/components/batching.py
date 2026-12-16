"""Continuous batching scheduler with unified token budgets and KV preemption."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction

from infragym.assembly import Binding
from infragym.core.capacity import Acquire, Allocate, Denied, Granted, ObjectRef, Release, Retire
from infragym.core.events import Emit, Message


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
        or len(payload) != 6
        or not _id_str(payload[0])
        or not all(_nonneg_int(v) for v in payload[1:])
        or payload[1] + payload[2] < 1
        or payload[4] < 1
        or payload[5] < payload[1] + payload[2] + payload[3]
    ):
        raise ValueError(
            "expected (batch_id, prefill, decode, cached, active_seqs>=1, total_kv_tokens)"
        )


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
            "prefix_key, ttft_ns>=0, completed_ns>=0)"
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


@dataclass(frozen=True, slots=True)
class _InFlight:
    batch_id: str
    entries: tuple[_Entry, ...]


@dataclass(frozen=True, slots=True)
class _State:
    waiting: tuple[_Req, ...] = ()
    running: tuple[_Req, ...] = ()
    completed: dict[str, _Req] = field(default_factory=dict)
    in_flight: _InFlight | None = None
    pending_acquire: _PendingAcquire | None = None
    steps: int = 0
    attempts: int = 0
    preemptions: int = 0
    recomputed_tokens: int = 0


def _pages_for(tokens: int, page_size: int) -> int:
    return (tokens + page_size - 1) // page_size


def _make_batch_payload(batch_id: str, entries: tuple[_Entry, ...]) -> tuple:
    prefill = sum(e.take for e in entries if e.kind == "prefill")
    decode = sum(e.take for e in entries if e.kind == "decode")
    cached = sum(e.cached for e in entries if e.kind == "prefill")
    total_kv = sum(e.end_kv for e in entries)
    return (batch_id, prefill, decode, cached, len(entries), total_kv)


def _plan_entries(
    waiting: tuple[_Req, ...],
    running: tuple[_Req, ...],
    *,
    max_tokens: int,
    max_seqs: int,
    chunked_prefill: bool,
    policy: str,
    allow_new: bool,
) -> tuple[tuple[_Entry, ...], tuple[str, ...]]:
    budget = max_tokens
    entries: list[_Entry] = []
    admit_ids: list[str] = []

    def schedule_decodes():
        nonlocal budget
        for req in running:
            if budget < 1:
                break
            if req.computed >= req.target_prompt:
                entries.append(_Entry(req.req_id, "decode", 1, 0, req.computed + 1))
                budget -= 1

    def schedule_running_prefills():
        nonlocal budget
        for req in running:
            if budget < 1:
                break
            if req.computed < req.target_prompt:
                rem = req.target_prompt - req.computed
                if chunked_prefill:
                    take = min(rem, budget)
                elif rem <= budget or not entries:
                    take = rem
                else:
                    continue
                entries.append(
                    _Entry(req.req_id, "prefill", take, req.computed, req.computed + take)
                )
                budget = max(0, budget - take)

    def schedule_waiting():
        nonlocal budget
        if not allow_new:
            return
        active = len(running)
        for req in waiting:
            if active >= max_seqs or budget < 1:
                break
            rem = req.target_prompt - req.computed
            if chunked_prefill:
                take = min(rem, budget)
            elif rem <= budget or not entries:
                take = rem
            else:
                break
            entries.append(_Entry(req.req_id, "prefill", take, req.computed, req.computed + take))
            admit_ids.append(req.req_id)
            active += 1
            budget = max(0, budget - take)
            if not chunked_prefill and take >= max_tokens:
                break

    if policy == "decode_first":
        schedule_decodes()
        schedule_running_prefills()
        schedule_waiting()
    else:
        schedule_running_prefills()
        schedule_waiting()
        schedule_decodes()

    return tuple(entries), tuple(admit_ids)


def continuous_batcher(ctx: Binding):
    """Unified token-budget batching scheduler backed by kernel capacity pools."""
    return _build_batcher(ctx, emit_completed=False)


def serving_batcher(ctx: Binding):
    """Composable continuous batcher accepting internal request@1 streams and emitting completions."""
    return _build_batcher(ctx, emit_completed=True)


def _build_batcher(ctx: Binding, *, emit_completed: bool):
    expected = {
        "max_num_batched_tokens",
        "max_num_seqs",
        "page_size",
        "chunked_prefill",
        "policy",
        "preemption",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["max_num_batched_tokens"])
        or not _pos_int(p["max_num_seqs"])
        or not _pos_int(p["page_size"])
        or type(p["chunked_prefill"]) is not bool
        or p["policy"] not in ("decode_first", "prefill_first")
        or p["preemption"] != "recompute"
    ):
        raise ValueError("invalid continuous_batcher parameters")

    max_tokens = p["max_num_batched_tokens"]
    max_seqs = p["max_num_seqs"]
    page_size = p["page_size"]
    chunked_prefill = p["chunked_prefill"]
    policy = p["policy"]
    kv_pool = ctx.resources["kv_pool"]

    def _dispatch_or_acquire(state: _State, *, allow_new: bool, wait_if_busy: bool):
        entries, admit_ids = _plan_entries(
            state.waiting,
            state.running,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            chunked_prefill=chunked_prefill,
            policy=policy,
            allow_new=allow_new,
        )
        if not entries:
            return state, ()

        by_id = {req.req_id: req for req in (*state.running, *state.waiting)}
        alloc_reqs: list[tuple[str, int]] = []
        for entry in entries:
            req = by_id[entry.req_id]
            needed = _pages_for(entry.end_kv, page_size) - req.held_pages
            if needed > 0:
                alloc_reqs.append((entry.req_id, needed))

        step_num = state.steps + 1
        batch_id = f"step{step_num}"
        if not alloc_reqs:
            admit_set = set(admit_ids)
            admitted = tuple(r for r in state.waiting if r.req_id in admit_set)
            waiting = tuple(r for r in state.waiting if r.req_id not in admit_set)
            running = state.running + admitted
            new_state = replace(
                state,
                waiting=waiting,
                running=running,
                in_flight=_InFlight(batch_id, entries),
                steps=step_num,
            )
            return new_state, (Emit("dispatch", _make_batch_payload(batch_id, entries)),)

        attempt_num = state.attempts + 1
        attempt = (f"{ctx.actor}:kv", attempt_num)
        claims = tuple(Allocate(kv_pool, delta) for _, delta in alloc_reqs)
        on_busy = "WAIT" if (wait_if_busy or not state.running) else "REJECT"
        pending = _PendingAcquire(
            attempt=attempt,
            batch_id=batch_id,
            entries=entries,
            admit_ids=admit_ids,
            alloc_reqs=tuple(alloc_reqs),
            allow_new=allow_new,
        )
        new_state = replace(state, pending_acquire=pending, attempts=attempt_num)
        return new_state, (Acquire(attempt, claims, mode="ATOMIC", on_busy=on_busy),)

    def _release_effects(req: _Req) -> list:
        effects = []
        for ref, lease, _ in req.allocs:
            effects.append(Release(lease))
            effects.append(Retire(ref))
        return effects

    def react(state: _State | None, event, view):
        cur = state or _State()

        if isinstance(event, Message) and event.port == "arrive":
            req_id, prompt, max_new, prefix_key, kv_bytes, slo_ns = event.payload
            known = {r.req_id for r in (*cur.waiting, *cur.running)} | cur.completed.keys()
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
            )
            cur = replace(cur, waiting=(*cur.waiting, req))
            if cur.in_flight is None and cur.pending_acquire is None:
                return _dispatch_or_acquire(cur, allow_new=True, wait_if_busy=False)
            return cur, ()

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
            new_state = replace(
                cur,
                waiting=waiting,
                running=running,
                in_flight=_InFlight(pending.batch_id, pending.entries),
                pending_acquire=None,
                steps=cur.steps + 1,
            )
            return new_state, (
                Emit("dispatch", _make_batch_payload(pending.batch_id, pending.entries)),
            )

        if isinstance(event, Denied):
            pending = cur.pending_acquire
            if pending is None or event.attempt != pending.attempt:
                raise RuntimeError(f"unexpected Denied {event!r} for {ctx.actor}")
            if event.reason == "IMPOSSIBLE":
                raise RuntimeError(f"{ctx.actor}: kv_pool capacity insufficient for step")
            cur = replace(cur, pending_acquire=None)
            if pending.allow_new and cur.running:
                return _dispatch_or_acquire(cur, allow_new=False, wait_if_busy=False)

            pool_cap = view.pool(kv_pool).capacity
            by_id = {r.req_id: r for r in cur.running}
            for req_id, delta in pending.alloc_reqs:
                if req_id in by_id and by_id[req_id].held_pages + delta > pool_cap:
                    raise RuntimeError(f"{ctx.actor}: request {req_id!r} exceeds kv_pool capacity")

            if len(cur.running) > 1:
                victim = cur.running[-1]
                effects = _release_effects(victim)
                new_target = (
                    victim.prompt_tokens + victim.generated
                    if victim.generated > 0
                    else victim.prompt_tokens
                )
                reset_victim = replace(
                    victim,
                    target_prompt=new_target,
                    computed=0,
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
                next_state, more = _dispatch_or_acquire(cur, allow_new=False, wait_if_busy=False)
                return next_state, (*effects, *more)

            # Only one running request (or none), and its total pages fit in pool capacity:
            # another actor sharing kv_pool holds the remaining pages, so wait on kernel queue.
            return _dispatch_or_acquire(cur, allow_new=not cur.running, wait_if_busy=True)

        if isinstance(event, Message) and event.port == "step_done":
            batch_id, status = event.payload
            flight = cur.in_flight
            if flight is None or flight.batch_id != batch_id:
                raise ValueError(f"unexpected step_done {event.payload!r} for {ctx.actor}")
            cur = replace(cur, in_flight=None)
            effects: list = []
            if status == "ok":
                by_id = {r.req_id: r for r in cur.running}
                completed = dict(cur.completed)
                finished_ids: set[str] = set()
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
                        req = replace(
                            req,
                            computed=req.computed + 1,
                            generated=req.generated + 1,
                            last_token_ns=view.now,
                            itl_ns=(*req.itl_ns, view.now - req.last_token_ns),
                        )

                    if req.generated == req.max_new_tokens:
                        effects.extend(_release_effects(req))
                        if emit_completed:
                            assert req.first_token_ns is not None
                            effects.append(
                                Emit(
                                    "completed",
                                    (
                                        req.req_id,
                                        req.prompt_tokens,
                                        req.generated,
                                        req.prefix_key,
                                        req.first_token_ns - req.arrival_ns,
                                        view.now,
                                    ),
                                )
                            )
                        completed[req.req_id] = replace(
                            req, completed_ns=view.now, allocs=(), held_pages=0
                        )
                        finished_ids.add(req.req_id)
                    else:
                        by_id[req.req_id] = req

                running = tuple(
                    by_id[r.req_id] for r in cur.running if r.req_id not in finished_ids
                )
                cur = replace(cur, running=running, completed=completed)

            if cur.running or cur.waiting:
                next_state, more = _dispatch_or_acquire(cur, allow_new=True, wait_if_busy=False)
                return next_state, (*effects, *more)
            return cur, tuple(effects)

        raise RuntimeError(f"unexpected event {event!r} for {ctx.actor}")

    return react


def batcher_report(state: _State | None, params: dict) -> dict:
    """Verify all requests drained and summarize TTFT, ITL, TPOT and preemptions."""
    if state is None:
        return {"steps": 0, "preemptions": 0, "recomputed_tokens": 0, "requests": {}}
    if state.waiting or state.running or state.in_flight or state.pending_acquire:
        raise RuntimeError("continuous batcher did not drain")
    requests = {}
    for req_id, req in sorted(state.completed.items()):
        assert req.first_token_ns is not None and req.completed_ns is not None
        ttft = req.first_token_ns - req.arrival_ns
        itl = list(req.itl_ns)
        max_itl = max(itl) if itl else Fraction(0)
        tpot = (req.completed_ns - req.first_token_ns) / len(itl) if itl else Fraction(0)
        requests[req_id] = {
            "arrival_ns": req.arrival_ns,
            "first_token_ns": req.first_token_ns,
            "completed_ns": req.completed_ns,
            "ttft_ns": ttft,
            "itl_ns": itl,
            "max_itl_ns": max_itl,
            "tpot_ns": tpot,
            "slo_met": (req.completed_ns - req.arrival_ns <= req.slo_ns)
            if req.slo_ns > 0
            else True,
        }
    return {
        "steps": state.steps,
        "preemptions": state.preemptions,
        "recomputed_tokens": state.recomputed_tokens,
        "requests": requests,
    }
