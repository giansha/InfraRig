"""Tests for chunked prefill stall guards, budget separation, page alignment, and heterogeneous spec accept."""

from __future__ import annotations

from dataclasses import replace
from fractions import Fraction

import pytest

from infrarig import Emit
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, components, device, replay
from infrarig.library.blocks import (
    cached_serving_batcher,
    curve_op,
    prefix_cache,
    request_source,
    serving_batcher,
    state_pool_gate,
)
from infrarig.library.workspace import Block


def _with_params(blk: Block, **extra) -> Block:
    params = dict(blk.params)
    params.update(extra)
    return Block(blk.kind, params, blk.bind)


def _capture_dispatches(model, actor_kind: str = "serving_batcher@1"):
    kinds = components()
    orig = kinds[actor_kind]
    dispatches: list[tuple] = []

    def attach(binding):
        react = orig.factory(binding)

        def step(state, event, view):
            updated, effects = react(state, event, view)
            dispatches.extend(
                e.payload for e in effects if isinstance(e, Emit) and e.port == "dispatch"
            )
            return updated, effects

        return step

    kinds[actor_kind] = replace(orig, factory=attach)
    result = model.build(kinds).run()
    return result, dispatches


def _make_serving_ws(
    *,
    max_tokens: int = 64,
    max_seqs: int = 4,
    page_size: int = 16,
    chunked_prefill: bool = True,
    policy: str = "prefill_first",
    allow_mixed_batch: bool = True,
    kv_pages: int = 128,
    extra_params: dict | None = None,
):
    w = Workspace(stages=["compute"])
    dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
    kv = w.pool("kv", "page", kv_pages)
    src = w.add("src", request_source())
    base_blk = serving_batcher(
        kv,
        max_num_batched_tokens=max_tokens,
        max_num_seqs=max_seqs,
        page_size=page_size,
        chunked_prefill=chunked_prefill,
        policy=policy,
        allow_mixed_batch=allow_mixed_batch,
    )
    sched_blk = _with_params(base_blk, **(extra_params or {}))
    sched = w.add("sched", sched_blk, scope="gpu0")
    op = w.add(
        "op",
        curve_op(dev.compute(), ref_compute_rate=100, base_ns=10, stage="compute"),
        scope="gpu0",
    )
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.connect(sched["completed"], src["done"])
    return w, src


def test_stall_guard_non_mixed_forces_pure_decode_after_m_prefill_steps():
    # r_dec (prompt=4, max_new=5) completes prefill in step 1 (pure prefill, budget=8).
    # r_pre (prompt=64, max_new=1) arrives at t=5 (while step 1 is still running at base_ns=10).
    # Under prefill_first + allow_mixed_batch=False:
    # - max_consecutive_prefill_steps=0: r_pre runs all 8 prefill chunks (64/8) before r_dec decodes.
    # - max_consecutive_prefill_steps=2: after 2 pure-prefill steps, emits pure decode for r_dec,
    #   resets counter to 0, and repeats.
    def run_case(guard: int):
        w, src = _make_serving_ws(
            max_tokens=8,
            max_seqs=2,
            page_size=4,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=False,
            extra_params={"max_consecutive_prefill_steps": guard},
        )
        w.send(0, src["arrive"], ["r_dec", 4, 5, "", 16, 0])
        w.send(5, src["arrive"], ["r_pre", 64, 1, "", 16, 0])
        model = w.compile()
        result, dispatches = _capture_dispatches(model)
        assert result.reason == "Completed"
        return model, dispatches

    _, disp_legacy = run_case(0)
    model_guarded, disp_guarded = run_case(2)

    # All steps are phase-pure under allow_mixed_batch=False.
    assert all(not (p > 0 and d > 0) for _, p, d, _, _, _ in disp_legacy)
    assert all(not (p > 0 and d > 0) for _, p, d, _, _, _ in disp_guarded)

    # Legacy starves r_dec across all 9 consecutive prefill steps (step 1 + 8 chunks of r_pre).
    legacy_kinds = ["P" if p > 0 else "D" for _, p, d, _, _, _ in disp_legacy]
    assert legacy_kinds[:9] == ["P"] * 9

    # Guarded emits D after 2 consecutive P steps: P, P, D, P, P, D, P, P, D, ...
    guarded_kinds = ["P" if p > 0 else "D" for _, p, d, _, _, _ in disp_guarded]
    assert guarded_kinds[:9] == ["P", "P", "D", "P", "P", "D", "P", "P", "D"]
    # Never more than 2 consecutive P steps while r_dec is decoding.
    assert "".join(guarded_kinds[:12]).count("PPP") == 0
    assert model_guarded is not None


def test_stall_guard_mixed_batch_prioritizes_decode_and_no_deadlock_without_decode():
    # Review Focus #2:
    # 1) allow_mixed_batch=True: after max_consecutive_prefill_steps=1 pure-prefill step,
    #    the next step switches to decode_first, scheduling decode BEFORE prefill.
    #    With budget=8, spec_draft_tokens=0, r_dec takes 1 decode token and r_pre takes remaining 7
    #    (instead of prefill_first taking all 8 for r_pre and starving r_dec).
    w, src = _make_serving_ws(
        max_tokens=8,
        max_seqs=2,
        page_size=4,
        chunked_prefill=True,
        policy="prefill_first",
        allow_mixed_batch=True,
        extra_params={"max_consecutive_prefill_steps": 1},
    )
    w.send(0, src["arrive"], ["r_dec", 8, 4, "", 16, 0])
    w.send(5, src["arrive"], ["r_pre", 32, 1, "", 16, 0])
    model = w.compile()
    result, dispatches = _capture_dispatches(model)
    assert result.reason == "Completed"
    # Step 1: r_dec prefill (8, 0) -> consecutive_prefill_steps=1.
    # Step 2: guard fires -> decode_first mixed: r_dec decode (1) + r_pre prefill (7).
    assert (dispatches[0][1], dispatches[0][2]) == (8, 0)
    assert (dispatches[1][1], dispatches[1][2]) == (7, 1)

    # 2) Zero running decode sequences: guard must NOT deadlock, prefill continues to completion.
    w_nd, src_nd = _make_serving_ws(
        max_tokens=8,
        max_seqs=2,
        page_size=4,
        chunked_prefill=True,
        policy="prefill_first",
        allow_mixed_batch=False,
        extra_params={"max_consecutive_prefill_steps": 1},
    )
    w_nd.send(0, src_nd["arrive"], ["r_only", 40, 2, "", 16, 0])
    model_nd = w_nd.compile()
    res_nd, disp_nd = _capture_dispatches(model_nd)
    assert res_nd.reason == "Completed"
    assert [p for _, p, d, _, _, _ in disp_nd if p > 0] == [8, 8, 8, 8, 8]
    assert [d for _, p, d, _, _, _ in disp_nd if d > 0] == [1]


def test_max_prefill_tokens_separates_chunk_cap_and_admission_budget():
    # chunked_prefill=True, max_num_batched_tokens=64, max_prefill_tokens=128:
    # 1) Single 256-token prompt still chunks at 64 per step.
    w_single, src_single = _make_serving_ws(
        max_tokens=64,
        max_seqs=4,
        page_size=16,
        chunked_prefill=True,
        policy="prefill_first",
        extra_params={"max_prefill_tokens": 128},
    )
    w_single.send(0, src_single["arrive"], ["r_long", 256, 1, "", 16, 0])
    _, disp_single = _capture_dispatches(w_single.compile())
    assert [p for _, p, d, _, _, _ in disp_single] == [64, 64, 64, 64]

    # 2) Running 256-token prompt + waiting 32-token prompt co-pack (64 + 32 = 96 <= 128) in step 2
    #    (step 1 starts immediately on r_long's arrival at t=0; r_short queues behind it).
    w_co, src_co = _make_serving_ws(
        max_tokens=64,
        max_seqs=4,
        page_size=16,
        chunked_prefill=True,
        policy="prefill_first",
        extra_params={"max_prefill_tokens": 128},
    )
    w_co.send(0, src_co["arrive"], ["r_long", 256, 1, "", 16, 0])
    w_co.send(0, src_co["arrive"], ["r_short", 32, 1, "", 16, 0])
    model_co = w_co.compile()
    _, disp_co = _capture_dispatches(model_co)
    assert (disp_co[0][1], disp_co[0][4]) == (64, 1)
    assert (disp_co[1][1], disp_co[1][4]) == (96, 2)

    # 3) chunked_prefill=False allows unchunked prefill admission up to max_prefill_tokens=128.
    w_nc, src_nc = _make_serving_ws(
        max_tokens=64,
        max_seqs=4,
        page_size=16,
        chunked_prefill=False,
        policy="prefill_first",
        extra_params={"max_prefill_tokens": 128},
    )
    # r_hold occupies step 1 (t=0..10) so r_a (96), r_b (32), r_c (32) all queue together in waiting.
    w_nc.send(0, src_nc["arrive"], ["r_hold", 16, 1, "", 16, 0])
    w_nc.send(1, src_nc["arrive"], ["r_a", 96, 1, "", 16, 0])
    w_nc.send(1, src_nc["arrive"], ["r_b", 32, 1, "", 16, 0])
    w_nc.send(1, src_nc["arrive"], ["r_c", 32, 1, "", 16, 0])
    _, disp_nc = _capture_dispatches(w_nc.compile())
    # Step 1: r_hold (16, 1). Step 2: r_a (96) + r_b (32) = 128 admitted together; r_c waits for step 3.
    assert (disp_nc[0][1], disp_nc[0][4]) == (16, 1)
    assert (disp_nc[1][1], disp_nc[1][4]) == (128, 2)
    assert (disp_nc[2][1], disp_nc[2][4]) == (32, 1)

    # 4) Mixed batch with speculative decode: decode <= max_num_batched_tokens (64)
    #    and decode + prefill <= max_prefill_tokens (128).
    w_mix, src_mix = _make_serving_ws(
        max_tokens=64,
        max_seqs=12,
        page_size=16,
        chunked_prefill=True,
        policy="decode_first",
        allow_mixed_batch=True,
        extra_params={
            "max_prefill_tokens": 128,
            "spec_draft_tokens": 7,
            "spec_accept_weights": [0, 0, 0, 0, 0, 0, 0, 1],
        },
    )
    # 10 requests with prompt=8 finish prefill in step 1 (10 * 8 = 80 <= 128, each <= 64).
    # Wait — step 1 is pure prefill (80 tokens); r_big arrives at t=5 (prompt=200).
    # In step 2 (decode_first): 10 decodes want 10*8=80 verify tokens, capped at max_tokens=64!
    # r_big gets min(200, max_tokens=64, remaining=128-64=64) = 64. Total=128, decode=64!
    for i in range(10):
        w_mix.send(0, src_mix["arrive"], [f"d{i}", 8, 16, "", 16, 0])
    w_mix.send(5, src_mix["arrive"], ["r_big", 200, 1, "", 16, 0])
    model_mix = w_mix.compile()
    _, disp_mix = _capture_dispatches(model_mix)
    for _, pre, dec, _, _, _ in disp_mix:
        assert dec <= 64
        assert pre + dec <= 128
    assert any(dec == 64 and pre == 64 for _, pre, dec, _, _, _ in disp_mix)
    assert model_co is not None and model_mix is not None


def test_chunk_align_pages_rounds_partial_splits_without_shrinking_tail_or_tiny_chunks():
    # page_size=16, max_num_batched_tokens=70, prompt=100:
    # - chunk_align_pages=False -> 70, 30
    # - chunk_align_pages=True  -> 64, 36 (tail 36 untouched)
    def run_align(align: bool, max_toks: int, prompt: int):
        w, src = _make_serving_ws(
            max_tokens=max_toks,
            max_seqs=2,
            page_size=16,
            chunked_prefill=True,
            policy="prefill_first",
            extra_params={"chunk_align_pages": align},
        )
        w.send(0, src["arrive"], ["r0", prompt, 1, "", 16, 0])
        model = w.compile()
        _, dispatches = _capture_dispatches(model)
        return model, [p for _, p, _, _, _, _ in dispatches]

    _, chunks_off = run_align(False, 70, 100)
    model_on, chunks_on = run_align(True, 70, 100)
    assert chunks_off == [70, 30]
    assert chunks_on == [64, 36]

    # When take < page_size (10 < 16), never shrink below 1.
    _, chunks_tiny = run_align(True, 10, 25)
    assert chunks_tiny == [10, 10, 5]
    assert model_on is not None


def test_heterogeneous_spec_accept_precedence_and_prefix_boundary_matching():
    # Review Focus #5:
    # spec_draft_tokens=3 -> verify_width=4, weights length=4 -> accepts in {1, 2, 3, 4}.
    # - global weights:      [1, 0, 0, 0] -> always accept 1
    # - prefix "":           [0, 1, 0, 0] -> always accept 2 (cold/untagged only)
    # - prefix "repo":       [0, 0, 1, 0] -> always accept 3 (matches "repo", "repo/a", NOT "repo2/a")
    # - prefix "repo/deep":  [0, 0, 0, 1] -> always accept 4 (longest prefix beats "repo")
    # - req "r_override":    [0, 0, 0, 1] -> always accept 4 (req_id beats prefix "repo" & global)
    w, src = _make_serving_ws(
        max_tokens=128,
        max_seqs=8,
        page_size=16,
        policy="fcfs",
        extra_params={
            "spec_draft_tokens": 3,
            "spec_accept_weights": [1, 0, 0, 0],
            "spec_accept_by_prefix": {
                "": [0, 1, 0, 0],
                "repo": [0, 0, 1, 0],
                "repo/deep": [0, 0, 0, 1],
            },
            "spec_accept_by_req": {
                "r_override": [0, 0, 0, 1],
            },
            "seed": 123,
        },
    )
    # Each request generates 13 tokens total: 1 from prefill + 12 from decode.
    w.send(0, src["arrive"], ["r_cold", 16, 13, "", 16, 0])  # prefix "" -> acc=2 -> 6 steps
    w.send(0, src["arrive"], ["r_repo", 16, 13, "repo", 16, 0])  # exact "repo" -> acc=3 -> 4 steps
    w.send(
        0, src["arrive"], ["r_sub", 16, 13, "repo/a", 16, 0]
    )  # child "repo/a" -> acc=3 -> 4 steps
    w.send(
        0, src["arrive"], ["r_deep", 16, 13, "repo/deep/x", 16, 0]
    )  # "repo/deep" -> acc=4 -> 3 steps
    w.send(
        0, src["arrive"], ["r_sib", 16, 13, "repo2/a", 16, 0]
    )  # NOT "repo" -> global acc=1 -> 12 steps
    w.send(
        0, src["arrive"], ["r_other", 16, 13, "misc", 16, 0]
    )  # NOT "" -> global acc=1 -> 12 steps
    w.send(
        0, src["arrive"], ["r_override", 16, 13, "repo2/a", 16, 0]
    )  # req override -> acc=4 -> 3 steps

    model = w.compile()
    out = replay(model, scheduler=HeapScheduler)
    srep = out["actor_reports"]["sched"]
    spec_by_req = srep["spec_by_request"]

    assert spec_by_req == {
        "r_cold": {"steps": 6, "accepted_tokens": 12},
        "r_repo": {"steps": 4, "accepted_tokens": 12},
        "r_sub": {"steps": 4, "accepted_tokens": 12},
        "r_deep": {"steps": 3, "accepted_tokens": 12},
        "r_sib": {"steps": 12, "accepted_tokens": 12},
        "r_other": {"steps": 12, "accepted_tokens": 12},
        "r_override": {"steps": 3, "accepted_tokens": 12},
    }
    assert sum(v["accepted_tokens"] for v in spec_by_req.values()) == srep["spec_accepted_tokens"]
    # Existing per-request report keys are unchanged (no extra keys injected into requests[id]).
    expected_req_keys = {
        "prompt_tokens",
        "generated_tokens",
        "arrival_ns",
        "first_token_ns",
        "completed_ns",
        "ttft_ns",
        "itl_ns",
        "max_itl_ns",
        "tpot_ns",
        "cached_prefix_tokens",
        "slo_met",
    }
    for req_entry in srep["requests"].values():
        assert set(req_entry.keys()) == expected_req_keys


def test_state_pool_gate_disable_prefix_cache_interacts_with_spec_accept_by_prefix():
    # Review Focus #5: upstream state_pool_gate@1(allow_prefix_cache=False) strips prefix_key -> "".
    # spec_accept_by_prefix sees "" (falling back to "" key if configured, else global weights),
    # while spec_accept_by_req still matches by req_id.
    def run_gated(prefix_map: dict):
        w = Workspace(stages=["compute"])
        dev = w.add("gpu0", device(GPU(compute=100, memory=100)))
        kv = w.pool("kv", "page", 64)
        state_pool = w.pool("state", "slot", 4)
        src = w.add("src", request_source())
        gate = w.add(
            "gate",
            state_pool_gate(state_pool, slots_per_req=1, allow_prefix_cache=False),
            scope="gpu0",
        )
        cache = w.add("cache", prefix_cache(kv), scope="gpu0")
        base_sched = cached_serving_batcher(
            kv,
            max_num_batched_tokens=64,
            max_num_seqs=4,
            page_size=16,
            policy="fcfs",
            spec_draft_tokens=3,
            spec_accept_weights=[1, 0, 0, 0],  # global = 1
        )
        sched = w.add(
            "sched",
            _with_params(
                base_sched,
                spec_accept_by_prefix=prefix_map,
                spec_accept_by_req={"r_req": [0, 0, 0, 1]},  # 4
            ),
            scope="gpu0",
        )
        op = w.add("op", curve_op(dev.compute(), ref_compute_rate=100, base_ns=10), scope="gpu0")
        w.connect(src["send"], gate["arrive"])
        w.connect(gate["admitted"], sched["arrive"])
        w.connect(sched["completed"], gate["release"])
        w.connect(sched["completed"], src["done"])
        w.connect(sched["cache_req"], cache["request"])
        w.connect(cache["result"], sched["cache_res"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["done"], sched["step_done"])
        # Both carry prefix "repo" before the gate strips it to "".
        w.send(0, src["arrive"], ["r_pref", 16, 13, "repo", 16, 0])
        w.send(0, src["arrive"], ["r_req", 16, 13, "repo", 16, 0])
        return w.run()["actor_reports"]["sched"]["spec_by_request"]

    # Without "" key: r_pref falls back to global (acc=1 -> 12 steps), r_req still matches by id (acc=4 -> 3 steps).
    no_empty = run_gated({"repo": [0, 0, 1, 0]})
    assert no_empty["r_pref"] == {"steps": 12, "accepted_tokens": 12}
    assert no_empty["r_req"] == {"steps": 3, "accepted_tokens": 12}

    # With "" key: r_pref hits "" (acc=2 -> 6 steps), r_req still matches by id (acc=4 -> 3 steps).
    with_empty = run_gated({"": [0, 1, 0, 0], "repo": [0, 0, 1, 0]})
    assert with_empty["r_pref"] == {"steps": 6, "accepted_tokens": 12}
    assert with_empty["r_req"] == {"steps": 3, "accepted_tokens": 12}


def test_validation_and_ar_spec_by_request_empty_and_legacy_parity():
    # Invalid parameter combinations must raise ValueError.
    bad_cases = [
        {"max_consecutive_prefill_steps": -1},
        {"max_consecutive_prefill_steps": True},
        {"max_prefill_tokens": -1},
        {"max_prefill_tokens": True},
        {"max_prefill_tokens": 32},  # < max_num_batched_tokens=64
        {"chunk_align_pages": 1},
        {"spec_accept_by_req": {"r0": [1]}},  # non-empty when spec_draft_tokens == 0
        {"spec_accept_by_prefix": {"repo": [1]}},  # non-empty when spec_draft_tokens == 0
        {"spec_draft_tokens": 2, "spec_accept_by_req": {"r0": [1, 1]}},  # wrong length
        {"spec_draft_tokens": 2, "spec_accept_by_req": {"r0": [0, 0, 0]}},  # zero sum
        {"spec_draft_tokens": 2, "spec_accept_by_req": {"r0": [1, -1, 1]}},  # negative
        {"spec_draft_tokens": 2, "spec_accept_by_req": {"": [1, 0, 0]}},  # empty req_id
        {"spec_draft_tokens": 2, "spec_accept_by_req": {"a:b": [1, 0, 0]}},  # colon req_id
        {"spec_draft_tokens": 2, "spec_accept_by_prefix": {"repo": [1, 0]}},  # wrong length
        {"spec_draft_tokens": 2, "spec_accept_by_prefix": "bad"},  # not dict
    ]
    for bad in bad_cases:
        w, src = _make_serving_ws(max_tokens=64, extra_params=bad)
        w.send(0, src["arrive"], ["r0", 16, 2, "", 16, 0])
        with pytest.raises(ValueError):
            w.run()

    # Legacy omitted params vs explicit defaults produce bit-exact identical reports,
    # and AR mode reports spec_by_request == {}.
    w_omit, src_omit = _make_serving_ws(max_tokens=32, page_size=16, policy="prefill_first")
    w_omit.send(0, src_omit["arrive"], ["r0", 64, 4, "p", 16, 0])
    out_omit = w_omit.run()

    w_def, src_def = _make_serving_ws(
        max_tokens=32,
        page_size=16,
        policy="prefill_first",
        extra_params={
            "max_consecutive_prefill_steps": 0,
            "max_prefill_tokens": 0,
            "chunk_align_pages": False,
            "spec_accept_by_req": {},
            "spec_accept_by_prefix": {},
        },
    )
    w_def.send(0, src_def["arrive"], ["r0", 64, 4, "p", 16, 0])
    out_def = w_def.run()

    assert {k: v for k, v in out_omit.items() if k != "sha256"} == {
        k: v for k, v in out_def.items() if k != "sha256"
    }
    assert out_omit["actor_reports"]["sched"]["spec_by_request"] == {}
    assert out_omit["actor_reports"]["sched"]["avg_accept_length"] == Fraction(1)


def test_longctx_invariants_heap_simpy_parity():
    pytest.importorskip("simpy")
    # 1) Non-mixed stall guard
    w1, s1 = _make_serving_ws(
        max_tokens=8,
        max_seqs=2,
        page_size=4,
        chunked_prefill=True,
        policy="prefill_first",
        allow_mixed_batch=False,
        extra_params={"max_consecutive_prefill_steps": 2},
    )
    w1.send(0, s1["arrive"], ["r_dec", 4, 5, "", 16, 0])
    w1.send(5, s1["arrive"], ["r_pre", 64, 1, "", 16, 0])
    m1 = w1.compile()
    assert replay(m1, scheduler=HeapScheduler) == replay(m1, scheduler=SimPyScheduler)

    # 2) Mixed stall guard + separated budget + page-aligned chunk cuts
    w2, s2 = _make_serving_ws(
        max_tokens=70,
        max_seqs=4,
        page_size=16,
        chunked_prefill=True,
        policy="prefill_first",
        allow_mixed_batch=True,
        extra_params={
            "max_consecutive_prefill_steps": 1,
            "max_prefill_tokens": 128,
            "chunk_align_pages": True,
        },
    )
    w2.send(0, s2["arrive"], ["r_dec", 16, 4, "", 16, 0])
    w2.send(5, s2["arrive"], ["r_pre", 100, 1, "", 16, 0])
    m2 = w2.compile()
    assert replay(m2, scheduler=HeapScheduler) == replay(m2, scheduler=SimPyScheduler)

    # 3) Heterogeneous speculative acceptance
    w3, s3 = _make_serving_ws(
        max_tokens=128,
        max_seqs=4,
        page_size=16,
        policy="fcfs",
        extra_params={
            "spec_draft_tokens": 3,
            "spec_accept_weights": [1, 0, 0, 0],
            "spec_accept_by_prefix": {"": [0, 1, 0, 0], "repo": [0, 0, 1, 0]},
            "spec_accept_by_req": {"r_override": [0, 0, 0, 1]},
            "seed": 123,
        },
    )
    w3.send(0, s3["arrive"], ["r_cold", 16, 13, "", 16, 0])
    w3.send(0, s3["arrive"], ["r_repo", 16, 13, "repo/a", 16, 0])
    w3.send(0, s3["arrive"], ["r_sib", 16, 13, "repo2/a", 16, 0])
    w3.send(0, s3["arrive"], ["r_override", 16, 13, "repo2/a", 16, 0])
    m3 = w3.compile()
    assert replay(m3, scheduler=HeapScheduler) == replay(m3, scheduler=SimPyScheduler)
