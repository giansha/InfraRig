"""Configurable open-loop, closed-loop multi-turn and trace-replay workload sources."""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.core.events import Emit, Finished, Fixed, Message, Start


def _id_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def validate_session(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 9
        or not _id_str(payload[0])
        or not _pos_int(payload[1])
        or not _pos_int(payload[2])
        or not _nonneg_int(payload[3])
        or not _pos_int(payload[4])
        or not _nonneg_int(payload[5])
        or not isinstance(payload[6], str)
        or not _pos_int(payload[7])
        or not _nonneg_int(payload[8])
    ):
        raise ValueError(
            "expected (session_id, turns>=1, base_prompt>=1, new_prompt_per_turn>=0, "
            "max_new_tokens>=1, think_time_ns>=0, prefix_key, kv_bytes_per_token>=1, slo_ns>=0)"
        )


def request_source(ctx: Binding):
    """Exact trace-replay workload driver for external ``request@1`` streams with SLO accounting.

    Mathematical Model:
        Forwards externally scheduled ``request@1`` arrivals at ``view.now + delta_in``, where the
        optional per-request client-side ingress delay (e.g. tokenization / JSON deserialization) is:

            delta_in = prompt_tokens * ingress_ns_per_token

        When ``ingress_ns_per_token == 0`` (default), ``delta_in = 0`` and ``send`` is emitted
        immediately at ``view.now``. Upon ``done``, records exact end-to-end metrics relative to
        source entry time ``t_arr``:

            ttft_ns    = first_token_ns - t_arr
            latency_ns = completed_ns - t_arr
            timed_out  = (slo_ns > 0) and (latency_ns > slo_ns)

    Reference(s):
        InfraRig open-loop trace-replay contract (``MODEL_LIBRARY.md`` & ``WORKSPACE.md``).

    Applicability:
        Replaying real captured timestamped arrival traces against ``request_ingress`` /
        ``state_pool_gate`` / serving batchers, with optional client-side ingress delay modeled
        separately from engine compute.

    Simplifications & Omissions:
        - No client-side concurrency limits or cancellation/abandonment upon SLO expiration.
        - Models optional ingress delay as independent per-request ``prompt_tokens * ingress_ns_per_token``
          without contending on a shared host CPU tokenizer thread pool.
    """
    if not set(ctx.params.keys()).issubset({"ingress_ns_per_token"}):
        raise ValueError("unexpected request_source parameters")
    ingress_ns_per_token = ctx.params.get("ingress_ns_per_token", 0)
    if not _nonneg_int(ingress_ns_per_token):
        raise ValueError("ingress_ns_per_token must be a nonnegative integer")

    def react(state, event, view):
        pending, done = state or ({}, {})
        if isinstance(event, Message) and event.port == "arrive":
            req_id, prompt_tokens, _, _, _, slo_ns = event.payload
            if req_id in pending or req_id in done:
                raise ValueError(f"duplicate request id {req_id!r}")
            delay_ns = prompt_tokens * ingress_ns_per_token if ingress_ns_per_token > 0 else 0
            effect = (
                Emit("send", event.payload, delay=delay_ns)
                if delay_ns > 0
                else Emit("send", event.payload)
            )
            return ({**pending, req_id: (view.now, slo_ns)}, done), (effect,)
        if isinstance(event, Message) and event.port == "done":
            req_id, prompt, gen, _, first_token_ns, completed_ns = event.payload
            if req_id not in pending:
                return state, ()
            nxt = dict(pending)
            arrival_ns, slo_ns = nxt.pop(req_id)
            ttft_ns = first_token_ns - arrival_ns
            latency_ns = completed_ns - arrival_ns
            timed_out = slo_ns > 0 and latency_ns > slo_ns
            rec = {
                "arrival_ns": arrival_ns,
                "completed_ns": completed_ns,
                "ttft_ns": ttft_ns,
                "latency_ns": latency_ns,
                "prompt_tokens": prompt,
                "generated_tokens": gen,
                "timed_out": timed_out,
            }
            return (nxt, {**done, req_id: rec}), ()
        raise RuntimeError(f"unexpected request_source event {event!r}")

    return react


def request_source_report(state, params: dict) -> dict:
    pending, done = state or ({}, {})
    if pending:
        raise RuntimeError(f"unfinished requests in request_source: {sorted(pending)}")
    total = len(done)
    timeouts = sum(1 for rec in done.values() if rec["timed_out"])
    return {
        "total_requests": total,
        "slo_violations": timeouts,
        "timeout_rate": Fraction(timeouts, total) if total else Fraction(0),
        "requests": done,
    }


def _validate_profiles(profiles) -> tuple[tuple[int, int, int, int, int], ...]:
    if not isinstance(profiles, list) or not profiles:
        raise ValueError(
            "profiles must be a nonempty list of [weight, prompt, max_new, kv_bytes, slo_ns]"
        )
    parsed = []
    for row in profiles:
        if (
            not isinstance(row, list)
            or len(row) != 5
            or not _pos_int(row[0])
            or not _pos_int(row[1])
            or not _pos_int(row[2])
            or not _pos_int(row[3])
            or not _nonneg_int(row[4])
        ):
            raise ValueError(
                "each profile must be [weight>=1, prompt>=1, max_new>=1, kv_bytes>=1, slo_ns>=0]"
            )
        parsed.append(tuple(row))
    return tuple(parsed)


def _validate_phases(phases) -> tuple[tuple[int, int, int], ...]:
    if not isinstance(phases, list):
        raise ValueError("phases must be a list of [start_ns, interval_ns, count]")
    parsed = []
    for row in phases:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or not _nonneg_int(row[0])
            or not _pos_int(row[1])
            or not _pos_int(row[2])
        ):
            raise ValueError("each phase must be [start_ns>=0, interval_ns>=1, count>=1]")
        parsed.append(tuple(row))
    return tuple(parsed)


def _pick_profile(rng: random.Random, profiles: tuple[tuple[int, int, int, int, int], ...]):
    total_weight = sum(row[0] for row in profiles)
    draw = rng.randrange(total_weight)
    acc = 0
    for row in profiles:
        acc += row[0]
        if draw < acc:
            return row
    return profiles[-1]


def open_workload(ctx: Binding):
    """Deterministic open-loop request generator supporting constant, Poisson, and tidal phases.

    Mathematical Model:
        Triggered once on ``begin@1`` using deterministic PRNG seeded by ``seed``:
        - Arrival offsets ``Delta_k``:
          - ``'constant'``: ``t_k = k * interval_ns`` for ``k = 0 .. count-1``.
          - ``'poisson'``: ``t_0 = 0``, ``t_k = t_{k-1} + max(1, round(Exp(1 / interval_ns)))``
            (quantized integer nanosecond Poisson arrival process).
          - ``'phases'``: union of ``start_ns + i * interval_ns`` over all ``[start_ns, interval_ns,
            count]`` windows, sorted ascending (burst / diurnal tidal traffic).
        - Request attributes drawn independently per arrival from weighted ``profiles``
          ``[weight, prompt, max_new, kv_bytes, slo_ns]`` (probability ``weight / sum(weights)``)
          and uniform sampling from ``prefix_pool``.

    Reference(s):
        Standard M/G/1 and piecewise-nonstationary open-loop serving arrivals
        (``INFERENCE_SIMULATION_PRINCIPLES.md``, Vidur / ServeGen workload patterns).

    Applicability:
        Open-loop throughput saturation, burst queue-buildup, TTFT/ITL tail latency, and
        multi-profile short+long request interference sweeps.

    Simplifications & Omissions:
        - Pre-materializes all arrival events on ``begin`` (requires finite ``count`` / ``phases``).
        - Draws ``max(1, round(Exp(...)))`` so two quantized Poisson arrivals never share exact 0 ns
          gap (unless equalized by ``phases`` timestamps); ignores heavy-tailed self-similar bursts
          except via explicit multi-phase windows.
    """
    expected = {"mode", "seed", "count", "interval_ns", "phases", "profiles", "prefix_pool"}
    p = ctx.params
    if (
        p.keys() != expected
        or p["mode"] not in ("constant", "poisson", "phases")
        or not _nonneg_int(p["seed"])
        or not _nonneg_int(p["count"])
        or not _pos_int(p["interval_ns"])
        or not isinstance(p["prefix_pool"], list)
        or any(not isinstance(k, str) for k in p["prefix_pool"])
    ):
        raise ValueError("invalid open_workload parameters")

    mode = p["mode"]
    seed = p["seed"]
    count = p["count"]
    interval_ns = p["interval_ns"]
    phases = _validate_phases(p["phases"])
    profiles = _validate_profiles(p["profiles"])
    prefix_pool = tuple(p["prefix_pool"])
    if mode == "phases" and not phases:
        raise ValueError("mode='phases' requires at least one phase")
    if mode in ("constant", "poisson") and count < 1:
        raise ValueError(f"mode={mode!r} requires count >= 1")

    def _schedule_times(rng: random.Random) -> list[int]:
        if mode == "constant":
            return [i * interval_ns for i in range(count)]
        if mode == "poisson":
            times = [0]
            cursor = 0
            for _ in range(count - 1):
                gap = max(1, round(rng.expovariate(1.0 / interval_ns)))
                cursor += gap
                times.append(cursor)
            return times
        times = []
        for start_ns, step_ns, phase_count in phases:
            for i in range(phase_count):
                times.append(start_ns + i * step_ns)
        times.sort()
        return times

    def react(state, event, view):
        started, pending, done = state or (False, {}, {})
        if isinstance(event, Message) and event.port == "begin":
            if started:
                raise ValueError(f"duplicate begin signal for {ctx.actor}")
            rng = random.Random(seed)
            offsets = _schedule_times(rng)
            nxt_pending = dict(pending)
            effects = []
            for idx, offset_ns in enumerate(offsets):
                _, prompt, max_new, kv_bytes, slo_ns = _pick_profile(rng, profiles)
                prefix_key = rng.choice(prefix_pool) if prefix_pool else ""
                req_id = f"{ctx.actor}_r{idx}"
                payload = (req_id, prompt, max_new, prefix_key, kv_bytes, slo_ns)
                nxt_pending[req_id] = (view.now + offset_ns, slo_ns)
                effects.append(Emit("send", payload, delay=offset_ns))
            return (True, nxt_pending, done), tuple(effects)

        if isinstance(event, Message) and event.port == "done":
            req_id, prompt, gen, _, first_token_ns, completed_ns = event.payload
            if req_id not in pending:
                return state, ()
            nxt_pending = dict(pending)
            arrival_ns, slo_ns = nxt_pending.pop(req_id)
            ttft_ns = first_token_ns - arrival_ns
            latency_ns = completed_ns - arrival_ns
            timed_out = slo_ns > 0 and latency_ns > slo_ns
            rec = {
                "arrival_ns": arrival_ns,
                "completed_ns": completed_ns,
                "ttft_ns": ttft_ns,
                "latency_ns": latency_ns,
                "prompt_tokens": prompt,
                "generated_tokens": gen,
                "timed_out": timed_out,
            }
            return (started, nxt_pending, {**done, req_id: rec}), ()

        raise RuntimeError(f"unexpected open_workload event {event!r}")

    return react


def open_workload_report(state, params: dict) -> dict:
    started, pending, done = state or (False, {}, {})
    if pending:
        raise RuntimeError(f"unfinished open_workload requests: {sorted(pending)}")
    total = len(done)
    timeouts = sum(1 for rec in done.values() if rec["timed_out"])
    return {
        "started": started,
        "generated": total,
        "slo_violations": timeouts,
        "timeout_rate": Fraction(timeouts, total) if total else Fraction(0),
        "requests": done,
    }


@dataclass(frozen=True, slots=True)
class _SessionState:
    session_id: str
    turns: int
    base_prompt_tokens: int
    new_prompt_per_turn: int
    max_new_tokens: int
    think_time_ns: int
    prefix_key: str
    kv_bytes_per_token: int
    slo_ns: int
    arrival_ns: Fraction
    turn: int
    turn_start_ns: Fraction
    total_think_ns: int = 0
    clamped_turns: int = 0
    completed_ns: Fraction | None = None
    turn_records: tuple[dict, ...] = ()


@dataclass(frozen=True, slots=True)
class _ClosedLoopState:
    active: dict[str, _SessionState] = field(default_factory=dict)
    completed: dict[str, _SessionState] = field(default_factory=dict)
    inflight_req: dict[str, str] = field(default_factory=dict)  # req_id -> session_id
    thinking: dict[str, tuple[str, int, bool, int]] = field(
        default_factory=dict
    )  # activity_id -> (session_id, next_prompt, clamped, wait_ns)


def closed_loop_source(ctx: Binding):
    """Closed-loop multi-turn conversational and agentic session workload generator.

    Mathematical Model:
        Each external ``session@1 = (sid, turns, base_prompt, new_per_turn, max_new, think_ns,
        prefix_key, kv_bytes, slo_ns)`` executes sequentially over rounds ``k = 1 .. turns``.
        Upon completion of round ``k`` returning ``(p_k, g_k)``:
        - Turn latency ``L_k = completed_ns - turn_start_ns``, ``timed_out_k = (slo_ns > 0) and (L_k > slo_ns)``.
        - Next-round prompt length (optional clamping at ``C_max = max_context_tokens > 0``):
              raw_prompt_{k+1} = (p_k + g_k + new_per_turn) if accumulate_context else base_prompt
              p_{k+1}          = min(raw_prompt_{k+1}, C_max) if C_max > 0 else raw_prompt_{k+1}
        - Closed-loop think / tool-wait interval seeded deterministically by ``(seed, sid, k)``:
              wait_k = 0  if think_jitter_ns == 0 and think_ns == 0
                     ~ UniformInt(max(0, think_ns - J), think_ns + J)  with J = think_jitter_ns
        Emits next turn strictly after ``Fixed(wait_k)`` completes (so system slowdown delays all
        future arrivals) and reports both turn-level ``turn_timeout_rate`` and session-level
        ``session_timeout_rate`` (fraction of sessions experiencing >= 1 timed-out turn).

    Reference(s):
        AgentServeSim (arXiv:2606.09613) closed-loop multi-turn / tool-call causal workload modeling;
        ``INFERENCE_SIMULATION_PRINCIPLES.md`` (causal feedback under closed-loop sessions).

    Applicability:
        Agentic tool loops, multi-turn chat prefix reuse, and mixed open+closed co-located serving.

    Simplifications & Omissions:
        - Think/tool wait uses deterministic uniform integer jitter around ``think_time_ns`` rather than
          heavy-tailed external tool latency distributions (log-normal/Pareto).
        - Continues through all ``turns`` even after a turn violates SLO (omits client timeout
          abandonment or early conversation abort), and when ``accumulate_context=False`` resets
          prompt directly to ``base_prompt`` (ignoring ``new_prompt_per_turn``).
    """
    expected = {"accumulate_context", "max_context_tokens", "think_jitter_ns", "seed", "stage"}
    p = ctx.params
    if (
        p.keys() != expected
        or type(p["accumulate_context"]) is not bool
        or not _nonneg_int(p["max_context_tokens"])
        or not _nonneg_int(p["think_jitter_ns"])
        or not _nonneg_int(p["seed"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid closed_loop_source parameters")

    accumulate = p["accumulate_context"]
    max_ctx = p["max_context_tokens"]
    jitter = p["think_jitter_ns"]
    seed = p["seed"]
    stage = p["stage"]
    actor = ctx.actor

    def _clamp(prompt: int) -> tuple[int, bool]:
        if max_ctx > 0 and prompt > max_ctx:
            return max_ctx, True
        return prompt, False

    def _sample_think(session_id: str, turn: int, base_think: int) -> int:
        if jitter == 0:
            return base_think
        lo = max(0, base_think - jitter)
        hi = base_think + jitter
        return random.Random(f"{seed}:{session_id}:{turn}").randint(lo, hi)

    def react(state: _ClosedLoopState | None, event, view):
        cur = state or _ClosedLoopState()

        if isinstance(event, Message) and event.port == "arrive":
            (
                session_id,
                turns,
                base_prompt,
                new_per_turn,
                max_new,
                think_ns,
                prefix_key,
                kv_bytes,
                slo_ns,
            ) = event.payload
            if session_id in cur.active or session_id in cur.completed:
                raise ValueError(f"duplicate session id {session_id!r}")
            p1, clamped = _clamp(base_prompt)
            req_id = f"{actor}_{session_id}_t1"
            sess = _SessionState(
                session_id=session_id,
                turns=turns,
                base_prompt_tokens=base_prompt,
                new_prompt_per_turn=new_per_turn,
                max_new_tokens=max_new,
                think_time_ns=think_ns,
                prefix_key=prefix_key,
                kv_bytes_per_token=kv_bytes,
                slo_ns=slo_ns,
                arrival_ns=view.now,
                turn=1,
                turn_start_ns=view.now,
                clamped_turns=1 if clamped else 0,
            )
            nxt = replace(
                cur,
                active={**cur.active, session_id: sess},
                inflight_req={**cur.inflight_req, req_id: session_id},
            )
            payload = (req_id, p1, max_new, prefix_key, kv_bytes, slo_ns)
            return nxt, (Emit("send", payload),)

        if isinstance(event, Message) and event.port == "done":
            req_id, prompt_tok, gen_tok, _, first_token_ns, completed_ns = event.payload
            if req_id not in cur.inflight_req:
                return cur, ()
            inflight = dict(cur.inflight_req)
            session_id = inflight.pop(req_id)
            active = dict(cur.active)
            sess = active[session_id]
            ttft_ns = first_token_ns - sess.turn_start_ns
            latency_ns = completed_ns - sess.turn_start_ns
            timed_out = sess.slo_ns > 0 and latency_ns > sess.slo_ns
            turn_rec = {
                "turn": sess.turn,
                "req_id": req_id,
                "prompt_tokens": prompt_tok,
                "generated_tokens": gen_tok,
                "ttft_ns": ttft_ns,
                "latency_ns": latency_ns,
                "completed_ns": completed_ns,
                "timed_out": timed_out,
            }
            sess = replace(sess, turn_records=(*sess.turn_records, turn_rec))

            if sess.turn == sess.turns:
                del active[session_id]
                completed = {**cur.completed, session_id: replace(sess, completed_ns=view.now)}
                return replace(cur, active=active, completed=completed, inflight_req=inflight), ()

            raw_next = (
                prompt_tok + gen_tok + sess.new_prompt_per_turn
                if accumulate
                else sess.base_prompt_tokens
            )
            next_prompt, clamped = _clamp(raw_next)
            wait_ns = _sample_think(session_id, sess.turn, sess.think_time_ns)
            if wait_ns > 0:
                active[session_id] = sess
                think_id = f"{actor}:{session_id}_t{sess.turn}:{stage}"
                thinking = {**cur.thinking, think_id: (session_id, next_prompt, clamped, wait_ns)}
                return (
                    replace(cur, active=active, inflight_req=inflight, thinking=thinking),
                    (Start(think_id, Fixed(wait_ns), correlation_ids=(session_id,)),),
                )

            next_turn = sess.turn + 1
            next_req_id = f"{actor}_{session_id}_t{next_turn}"
            active[session_id] = replace(
                sess,
                turn=next_turn,
                turn_start_ns=view.now,
                clamped_turns=sess.clamped_turns + (1 if clamped else 0),
            )
            inflight[next_req_id] = session_id
            payload = (
                next_req_id,
                next_prompt,
                sess.max_new_tokens,
                sess.prefix_key,
                sess.kv_bytes_per_token,
                sess.slo_ns,
            )
            return replace(cur, active=active, inflight_req=inflight), (Emit("send", payload),)

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            thinking = dict(cur.thinking)
            item = thinking.pop(event.activity_id, None)
            if item is None:
                raise RuntimeError(f"unexpected Finished {event!r} for {actor}")
            session_id, next_prompt, clamped, wait_ns = item
            active = dict(cur.active)
            sess = active[session_id]
            next_turn = sess.turn + 1
            next_req_id = f"{actor}_{session_id}_t{next_turn}"
            active[session_id] = replace(
                sess,
                turn=next_turn,
                turn_start_ns=view.now,
                total_think_ns=sess.total_think_ns + wait_ns,
                clamped_turns=sess.clamped_turns + (1 if clamped else 0),
            )
            inflight = {**cur.inflight_req, next_req_id: session_id}
            payload = (
                next_req_id,
                next_prompt,
                sess.max_new_tokens,
                sess.prefix_key,
                sess.kv_bytes_per_token,
                sess.slo_ns,
            )
            return replace(cur, active=active, inflight_req=inflight, thinking=thinking), (
                Emit("send", payload),
            )

        raise RuntimeError(f"unexpected closed_loop_source event {event!r} for {actor}")

    return react


def closed_loop_report(state: _ClosedLoopState | None, params: dict) -> dict:
    if state is None:
        return {
            "sessions_total": 0,
            "sessions_with_timeout": 0,
            "session_timeout_rate": Fraction(0),
            "turns_total": 0,
            "turn_timeouts": 0,
            "turn_timeout_rate": Fraction(0),
            "sessions": {},
        }
    if state.active or state.inflight_req or state.thinking:
        raise RuntimeError("closed_loop_source did not drain")

    sessions = {}
    sessions_with_timeout = 0
    turns_total = 0
    turn_timeouts = 0
    for sid, sess in sorted(state.completed.items()):
        assert sess.completed_ns is not None
        n_turns = len(sess.turn_records)
        s_timeouts = sum(1 for rec in sess.turn_records if rec["timed_out"])
        if s_timeouts > 0:
            sessions_with_timeout += 1
        turns_total += n_turns
        turn_timeouts += s_timeouts
        sessions[sid] = {
            "arrival_ns": sess.arrival_ns,
            "completed_ns": sess.completed_ns,
            "total_session_ns": sess.completed_ns - sess.arrival_ns,
            "total_think_ns": sess.total_think_ns,
            "turns_completed": n_turns,
            "clamped_turns": sess.clamped_turns,
            "slo_violations": s_timeouts,
            "slo_violation_rate": Fraction(s_timeouts, n_turns) if n_turns else Fraction(0),
            "session_timed_out": s_timeouts > 0,
            "turns": list(sess.turn_records),
        }

    n_sessions = len(sessions)
    return {
        "sessions_total": n_sessions,
        "sessions_with_timeout": sessions_with_timeout,
        "session_timeout_rate": (
            Fraction(sessions_with_timeout, n_sessions) if n_sessions else Fraction(0)
        ),
        "turns_total": turns_total,
        "turn_timeouts": turn_timeouts,
        "turn_timeout_rate": (Fraction(turn_timeouts, turns_total) if turns_total else Fraction(0)),
        "sessions": sessions,
    }
