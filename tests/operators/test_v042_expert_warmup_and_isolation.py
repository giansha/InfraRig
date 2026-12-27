"""RED-GREEN-REFACTOR tests for v0.4.2 Task 2: expert cache warming, link isolation & MoE sector rounding."""

from __future__ import annotations

import math
from fractions import Fraction

import pytest

from infrarig.assembly import ComponentType, Port
from infrarig.components.operators.moe import _expected_active_experts, _expert_cache_hit_rate
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, NPU, TPU, Workspace, components, device
from infrarig.library.runner import _run
from infrarig.library.workspace import Block

_BATCH_PORT = Port(
    "batch@1",
    "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
)
_GO_PORT = Port("go@1", "sig", external=True)


def _harness_specs():
    def src_react(state, event, _view):
        from infrarig.core.events import Emit

        return state, (Emit("next", event.payload),)

    def cap_react(state, event, _view):
        items = list(state or [])
        items.append(event.payload)
        return tuple(items), ()

    def cap_report(state, _params):
        return {"received": list(state or [])}

    return {
        "test_source@1": ComponentType(
            factory=lambda _ctx: src_react,
            inputs={"go": _GO_PORT},
            outputs={"next": _BATCH_PORT},
            requires={},
        ),
        "test_capture@1": ComponentType(
            factory=lambda _ctx: cap_react,
            inputs={"work": _BATCH_PORT},
            outputs={},
            requires={},
            finish=cap_report,
        ),
    }


def _replay_extra(model, *, scheduler=HeapScheduler):
    return _run(model, {**components(), **_harness_specs()}, scheduler=scheduler)


def _run_batches_through_block(
    block_fn,
    batches,
    *,
    dev_spec=None,
    link_rate: int | str = 10,
    stage: str = "stage",
    extra_setup=None,
    verify_simpy: bool = True,
):
    w = Workspace(stages=[stage], extra=_harness_specs())
    dev = w.add("dev0", device(dev_spec or GPU(compute=100, memory=100)))
    h2d = w.flow("h2d", "B/ns", link_rate)
    src = w.add("src", Block("test_source@1", {}, {}), scope="dev0")
    op = w.add("op", block_fn(dev, h2d), scope="dev0")
    cap = w.add("cap", Block("test_capture@1", {}, {}), scope="dev0")
    w.connect(src["next"], op["work"])
    w.connect(op["next"], cap["work"])
    if extra_setup is not None:
        extra_setup(w, dev, h2d)
    for idx, batch in enumerate(batches):
        w.send(idx, src["go"], batch)
    model = w.compile()
    rep_heap = _replay_extra(model, scheduler=HeapScheduler)
    if verify_simpy:
        rep_simpy = _replay_extra(model, scheduler=SimPyScheduler)
        assert rep_heap["simulation_end_ns"] == rep_simpy["simulation_end_ns"]
        if "op" in rep_heap["actor_reports"]:
            assert rep_heap["actor_reports"]["op"] == rep_simpy["actor_reports"]["op"]
        assert rep_heap["actor_reports"]["cap"] == rep_simpy["actor_reports"]["cap"]
    return rep_heap


def _base_moe_params(**overrides):
    params = dict(
        hidden_size=16,
        moe_intermediate_size=8,
        num_experts=8,
        top_k=2,
        shared_intermediate_size=0,
        matrices_per_expert=3,
        layers=2,
        weight_bits=16,
        act_bits=16,
        routing_skew_bps=0,
        precision_mult=1,
        mfu_bps=10_000,
        mbu_bps=10_000,
        streams=1,
        stage="moe",
    )
    params.update(overrides)
    return params


def _base_cache_params(**overrides):
    params = dict(
        num_experts=64,
        top_k=4,
        cache_slots=16,
        expert_weight_bytes=1000,
        layers=4,
        routing_skew_bps=0,
        miss_overhead_ns=0,
        streams=1,
        stage="xfer",
    )
    params.update(overrides)
    return params


def test_grouped_moe_sector_rounding_and_7tuple_passthrough():
    # Exact multiple: exp_act_b = 3 * (2 * 2 / 4) * (16 + 8) * 2 = 144 B.
    # For sector_bytes=48, 144 is exact multiple so zero rounding amplification.
    # For sector_bytes=128, ceil(144/128)*128 = 256 B per active expert per layer.
    p7 = ("b1", 2, 0, 0, 1, 2, ((1, 0), (1, 0)))

    rep0 = _run_batches_through_block(
        lambda dev, _h2d: Block(
            "grouped_moe_op@1",
            _base_moe_params(num_experts=4, top_k=2, routing_skew_bps=0),
            {"compute": dev.compute(), "memory": dev.memory()},
        ),
        [p7],
        dev_spec=GPU(compute=1_000_000, memory=100),  # strongly memory-bound
        stage="moe",
    )
    rep_exact = _run_batches_through_block(
        lambda dev, _h2d: Block(
            "grouped_moe_op@1",
            _base_moe_params(num_experts=4, top_k=2, routing_skew_bps=0, sector_bytes=48),
            {"compute": dev.compute(), "memory": dev.memory()},
        ),
        [p7],
        dev_spec=GPU(compute=1_000_000, memory=100),
        stage="moe",
    )
    rep_amp = _run_batches_through_block(
        lambda dev, _h2d: Block(
            "grouped_moe_op@1",
            _base_moe_params(num_experts=4, top_k=2, routing_skew_bps=0, sector_bytes=128),
            {"compute": dev.compute(), "memory": dev.memory()},
        ),
        [p7],
        dev_spec=GPU(compute=1_000_000, memory=100),
        stage="moe",
    )
    assert rep0["actor_reports"]["cap"]["received"] == [p7]
    assert rep_exact["simulation_end_ns"] == rep0["simulation_end_ns"]

    active = _expected_active_experts(4, 2, 2, 0)
    exp_act_b = Fraction(3 * 2 * 2, 1) / active * (16 + 8) * 2
    amplified_act_b = Fraction(math.ceil(exp_act_b / 128) * 128) * active * 2
    weight_b = Fraction(2 * 3 * 16, 1) * active * 8 * 2
    assert rep_amp["simulation_end_ns"] == (weight_b + amplified_act_b) / 100
    assert rep_amp["simulation_end_ns"] > rep0["simulation_end_ns"]


def test_grouped_moe_sector_rounding_with_shared_expert_and_validation():
    rep = _run_batches_through_block(
        lambda dev, _h2d: Block(
            "grouped_moe_op@1",
            _base_moe_params(
                num_experts=4,
                top_k=2,
                shared_intermediate_size=12,
                routing_skew_bps=10_000,
                sector_bytes=128,
            ),
            {"compute": dev.compute(), "memory": dev.memory()},
        ),
        [("b1", 1, 0, 0, 1, 1)],
        dev_spec=GPU(compute=1_000_000, memory=100),
        stage="moe",
    )
    # active = top_k = 2, routed exp_act_b = 3 * (1*2/2) * (16+8) * 2 = 144 -> 256 per active expert
    routed_act = Fraction(256) * 2 * 2
    shared_act = Fraction(2 * 3 * 1 * (16 + 12) * 2)
    weight_b = Fraction(2 * 3 * 16 * (2 * 8 + 12) * 2)
    assert rep["simulation_end_ns"] == (weight_b + routed_act + shared_act) / 100

    for bad in (-1, True, 1.5, "32"):
        with pytest.raises(ValueError):
            w = Workspace(stages=["moe"])
            dev = w.add("dev0", device(GPU(compute=100, memory=100)))
            w.add(
                "op",
                Block(
                    "grouped_moe_op@1",
                    _base_moe_params(sector_bytes=bad),
                    {"compute": dev.compute(), "memory": dev.memory()},
                ),
                scope="dev0",
            )
            w.compile().build({})


def test_expert_cache_stateless_default_and_7tuple_passthrough():
    p7 = ("b1", 0, 2, 0, 1, 2, ())
    rep_base = _run_batches_through_block(
        lambda _dev, h2d: Block("expert_cache_op@1", _base_cache_params(), {"link": h2d}),
        [p7],
        link_rate=10,
        stage="xfer",
    )
    rep_explicit = _run_batches_through_block(
        lambda _dev, h2d: Block(
            "expert_cache_op@1",
            _base_cache_params(stateful_warmup=False, initial_resident_slots=0),
            {"link": h2d},
        ),
        [p7],
        link_rate=10,
        stage="xfer",
    )
    assert rep_base["actor_reports"]["cap"]["received"] == [p7]
    assert rep_base["simulation_end_ns"] == rep_explicit["simulation_end_ns"]
    assert rep_base["actor_reports"]["op"] == rep_explicit["actor_reports"]["op"]
    assert "final_resident_slots" not in rep_base["actor_reports"]["op"]
    assert "warmup_complete" not in rep_base["actor_reports"]["op"]


def test_expert_cache_validation_rejects_invalid_v042_params():
    bad_cases = [
        dict(initial_resident_slots=17),  # > cache_slots (16)
        dict(initial_resident_slots=-1),
        dict(stateful_warmup="true"),
        dict(max_inflight_bytes=1000, link_latency_ns=0),
        dict(max_inflight_bytes=0, link_latency_ns=100),
        dict(max_inflight_bytes=-1, link_latency_ns=100),
        dict(cold_max_rate=0),
        dict(cold_max_rate="0/5"),
        dict(max_rate=-2),
        dict(flow_weight=0),
        dict(flow_weight=False),
    ]
    for extra in bad_cases:
        w = Workspace(stages=["xfer"])
        h2d = w.flow("h2d", "B/ns", 10)
        w.add("op", Block("expert_cache_op@1", _base_cache_params(**extra), {"link": h2d}))
        with pytest.raises(ValueError):
            _replay_extra(w.compile())


def test_expert_cache_stateful_warmup_monotonic_and_cold_max_rate():
    # Step 1 (t=0): tokens=1, S_occ=0 -> hit=0 (even with override!), active=4, miss/layer=4
    #   cold_fill = min(4, 10 - 0) = 4 == miss/layer -> effective_cap = cold_max_rate = 2 B/ns
    #   step_bytes = 2 layers * 4 * 1000 = 8000 B -> duration = 8000 / 2 = 4000 ns
    #   next_resident = 4
    w_single_cold = Workspace(stages=["xfer"], extra=_harness_specs())
    h2d = w_single_cold.flow("h2d", "B/ns", 20)
    src_cold = w_single_cold.add("src", Block("test_source@1", {}, {}))
    op = w_single_cold.add(
        "op",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=32,
                top_k=4,
                cache_slots=10,
                expert_weight_bytes=1000,
                layers=2,
                routing_skew_bps=5000,
                prefill_hit_bps=8000,
                decode_hit_bps=9000,
                stateful_warmup=True,
                initial_resident_slots=0,
                cold_max_rate=2,
            ),
            {"link": h2d},
        ),
    )
    cap = w_single_cold.add("cap", Block("test_capture@1", {}, {}))
    w_single_cold.connect(src_cold["next"], op["work"])
    w_single_cold.connect(op["next"], cap["work"])
    w_single_cold.send(0, src_cold["go"], ("c1", 1, 0, 0, 1, 1))
    rep_cold_h = _replay_extra(w_single_cold.compile(), scheduler=HeapScheduler)
    rep_cold_s = _replay_extra(w_single_cold.compile(), scheduler=SimPyScheduler)
    assert rep_cold_h["simulation_end_ns"] == rep_cold_s["simulation_end_ns"] == 4000
    orec = rep_cold_h["actor_reports"]["op"]
    assert orec["effective_hit_rate"] == Fraction(0)
    assert orec["total_h2d_bytes"] == Fraction(8000)
    assert orec["final_resident_slots"] == Fraction(4)
    assert orec["warmup_complete"] is False

    # Multi-step partial cold -> warm transition:
    # initial_resident_slots=8, cache_slots=10, tokens=1, layers=2, skew=0, link=20, cold_max_rate=2
    # Step 1 (t=0): S_occ=8, h=8/32=1/4, miss/layer=4*(3/4)=3
    #   cold_fill = min(3, 10-8) = 2, miss/layer = 3
    #   cold_cap = 2 * (3/2) = 3 B/ns (< link 20)
    #   step1_bytes = 2 * 3 * 1000 = 6000 -> duration1 = 6000 / 3 = 2000 ns (== cold_bytes / 2 = 4000 / 2!)
    #   next_resident = min(10, 8+3) = 10 -> warmup_complete=True
    # Step 2 (t=2000): S_occ=10, h=10/32=5/16, miss/layer=4*(11/16)=11/4
    #   cold_fill = 0 -> full link 20 B/ns!
    #   step2_bytes = 2 * (11/4) * 1000 = 5500 -> duration2 = 5500 / 20 = 275 ns
    #   Total end = 2000 + 275 = 2275 ns!
    w_trans = Workspace(stages=["xfer"], extra=_harness_specs())
    h2d_t = w_trans.flow("h2d", "B/ns", 20)
    src_t = w_trans.add("src", Block("test_source@1", {}, {}))
    op_t = w_trans.add(
        "op",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=32,
                top_k=4,
                cache_slots=10,
                expert_weight_bytes=1000,
                layers=2,
                routing_skew_bps=0,
                stateful_warmup=True,
                initial_resident_slots=8,
                cold_max_rate=2,
            ),
            {"link": h2d_t},
        ),
    )
    cap_t = w_trans.add("cap", Block("test_capture@1", {}, {}))
    w_trans.connect(src_t["next"], op_t["work"])
    w_trans.connect(op_t["next"], cap_t["work"])
    w_trans.send(0, src_t["go"], ("s1", 0, 1, 0, 1, 1))
    w_trans.send(2000, src_t["go"], ("s2", 0, 1, 0, 1, 2))
    rep_t_h = _replay_extra(w_trans.compile(), scheduler=HeapScheduler)
    rep_t_s = _replay_extra(w_trans.compile(), scheduler=SimPyScheduler)
    assert rep_t_h["simulation_end_ns"] == rep_t_s["simulation_end_ns"] == 2275
    assert rep_t_h["actor_reports"]["op"]["final_resident_slots"] == Fraction(10)
    assert rep_t_h["actor_reports"]["op"]["warmup_complete"] is True
    assert rep_t_h["actor_reports"]["op"]["effective_hit_rate"] > Fraction(1, 4)

    # Edge case: cache_slots == 0 with stateful_warmup=True
    rep_zero = _run_batches_through_block(
        lambda _dev, h2d: Block(
            "expert_cache_op@1",
            _base_cache_params(
                cache_slots=0,
                stateful_warmup=True,
                initial_resident_slots=0,
                cold_max_rate=5,
            ),
            {"link": h2d},
        ),
        [("z1", 0, 1, 0, 1, 1)],
        link_rate=10,
        stage="xfer",
    )
    zrep = rep_zero["actor_reports"]["op"]
    assert zrep["effective_hit_rate"] == Fraction(0)
    assert zrep["final_resident_slots"] == Fraction(0)
    assert zrep["warmup_complete"] is True


def test_expert_cache_littles_law_and_explicit_max_rate_caps():
    # cache_slots=0, num_experts=8, top_k=2, layers=1, tokens=1, expert_weight_bytes=500 -> 1000 B
    # Link is 20 B/ns.
    # Little's Law cap = 1000 / 200 = 5 B/ns -> 1000 / 5 = 200 ns
    rep_ll = _run_batches_through_block(
        lambda _dev, h2d: Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=8,
                top_k=2,
                cache_slots=0,
                layers=1,
                expert_weight_bytes=500,
                max_inflight_bytes=1000,
                link_latency_ns=200,
            ),
            {"link": h2d},
        ),
        [("b1", 0, 1, 0, 1, 1)],
        link_rate=20,
        stage="xfer",
    )
    assert rep_ll["simulation_end_ns"] == 200

    # Both set: min(8, 5) = 5 -> 200 ns
    rep_both_ll = _run_batches_through_block(
        lambda _dev, h2d: Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=8,
                top_k=2,
                cache_slots=0,
                layers=1,
                expert_weight_bytes=500,
                max_rate=8,
                max_inflight_bytes=1000,
                link_latency_ns=200,
            ),
            {"link": h2d},
        ),
        [("b1", 0, 1, 0, 1, 1)],
        link_rate=20,
        stage="xfer",
    )
    assert rep_both_ll["simulation_end_ns"] == 200

    # Both set: min(4, 5) = 4 -> 250 ns
    rep_both_exp = _run_batches_through_block(
        lambda _dev, h2d: Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=8,
                top_k=2,
                cache_slots=0,
                layers=1,
                expert_weight_bytes=500,
                max_rate=4,
                max_inflight_bytes=1000,
                link_latency_ns=200,
            ),
            {"link": h2d},
        ),
        [("b1", 0, 1, 0, 1, 1)],
        link_rate=20,
        stage="xfer",
    )
    assert rep_both_exp["simulation_end_ns"] == 250


def test_demand_vs_prefetch_link_isolation():
    # Two flows sharing 10 B/ns link, each needing 900 B (cache_slots=0, top_k=1, layers=1, weight=900)
    # fg weight=9, bg weight=1 -> fg gets 9 B/ns (finishes at 100 ns), bg gets 1 B/ns for 100 ns (100 B)
    # then full 10 B/ns for remaining 800 B (80 ns) -> bg finishes at 180 ns!
    w = Workspace(stages=["fg", "bg"], extra=_harness_specs())
    link = w.flow("pcie", "B/ns", 10)
    src_fg = w.add("src_fg", Block("test_source@1", {}, {}))
    src_bg = w.add("src_bg", Block("test_source@1", {}, {}))
    fg = w.add(
        "fg",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=4, top_k=1, cache_slots=0, layers=1, expert_weight_bytes=900,
                flow_weight=9, stage="fg",
            ),
            {"link": link},
        ),
    )
    bg = w.add(
        "bg",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=4, top_k=1, cache_slots=0, layers=1, expert_weight_bytes=900,
                flow_weight=1, stage="bg",
            ),
            {"link": link},
        ),
    )
    cap_fg = w.add("cap_fg", Block("test_capture@1", {}, {}))
    cap_bg = w.add("cap_bg", Block("test_capture@1", {}, {}))
    w.connect(src_fg["next"], fg["work"])
    w.connect(src_bg["next"], bg["work"])
    w.connect(fg["next"], cap_fg["work"])
    w.connect(bg["next"], cap_bg["work"])
    w.send(0, src_fg["go"], ("d1", 0, 1, 0, 1, 1))
    w.send(0, src_bg["go"], ("p1", 0, 1, 0, 1, 1))
    model = w.compile()
    rep_h = _replay_extra(model, scheduler=HeapScheduler)
    rep_s = _replay_extra(model, scheduler=SimPyScheduler)
    assert rep_h["simulation_end_ns"] == rep_s["simulation_end_ns"] == 180
    assert rep_h["global"]["busy_ns"]["fg"] == 100
    assert rep_h["global"]["busy_ns"]["bg"] == 180

    # Background rate cap max_rate=2 protects equal-weight foreground at 8 B/ns!
    w2 = Workspace(stages=["fg", "bg"], extra=_harness_specs())
    link2 = w2.flow("pcie", "B/ns", 10)
    src_fg2 = w2.add("src_fg", Block("test_source@1", {}, {}))
    src_bg2 = w2.add("src_bg", Block("test_source@1", {}, {}))
    fg2 = w2.add(
        "fg",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=4, top_k=1, cache_slots=0, layers=1, expert_weight_bytes=800,
                flow_weight=1, stage="fg",
            ),
            {"link": link2},
        ),
    )
    bg2 = w2.add(
        "bg",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=4, top_k=1, cache_slots=0, layers=1, expert_weight_bytes=800,
                flow_weight=1, max_rate=2, stage="bg",
            ),
            {"link": link2},
        ),
    )
    w2.connect(src_fg2["next"], fg2["work"])
    w2.connect(src_bg2["next"], bg2["work"])
    w2.connect(fg2["next"], w2.add("cap_fg", Block("test_capture@1", {}, {}))["work"])
    w2.connect(bg2["next"], w2.add("cap_bg", Block("test_capture@1", {}, {}))["work"])
    w2.send(0, src_fg2["go"], ("d1", 0, 1, 0, 1, 1))
    w2.send(0, src_bg2["go"], ("p1", 0, 1, 0, 1, 1))
    rep2_h = _replay_extra(w2.compile(), scheduler=HeapScheduler)
    rep2_s = _replay_extra(w2.compile(), scheduler=SimPyScheduler)
    # fg gets 8 B/ns -> finishes at 100 ns; bg moved 200 B in 100 ns, remaining 600 B capped at 2 B/ns -> 300 ns (end 400)
    assert rep2_h["global"]["busy_ns"]["fg"] == rep2_s["global"]["busy_ns"]["fg"] == 100
    assert rep2_h["simulation_end_ns"] == rep2_s["simulation_end_ns"] == 400


@pytest.mark.parametrize(
    "spec",
    [
        GPU(compute=100, memory=50),
        NPU(cube=100, vector=40, memory=50),
        TPU(mxu=100, vpu=40, memory=50),
    ],
)
def test_heterogeneous_device_parity_for_moe_and_expert_cache(spec):
    w = Workspace(stages=["moe", "xfer"], extra=_harness_specs())
    dev = w.add("dev0", device(spec))
    link = w.flow("h2d", "B/ns", 10)
    src = w.add("src", Block("test_source@1", {}, {}), scope="dev0")
    moe = w.add(
        "moe",
        Block(
            "grouped_moe_op@1",
            _base_moe_params(sector_bytes=64),
            {"compute": dev.compute(), "memory": dev.memory()},
        ),
        scope="dev0",
    )
    ec = w.add(
        "ec",
        Block(
            "expert_cache_op@1",
            _base_cache_params(
                num_experts=16, top_k=2, cache_slots=4, layers=2, expert_weight_bytes=500,
                stateful_warmup=True, initial_resident_slots=0, cold_max_rate=5,
            ),
            {"link": link},
        ),
        scope="dev0",
    )
    cap = w.add("cap", Block("test_capture@1", {}, {}), scope="dev0")
    w.connect(src["next"], moe["work"])
    w.connect(moe["next"], ec["work"])
    w.connect(ec["next"], cap["work"])
    w.send(0, src["go"], ("b1", 2, 0, 0, 1, 2))
    w.send(500, src["go"], ("b2", 0, 2, 2, 1, 4))
    model = w.compile()
    rh = _replay_extra(model, scheduler=HeapScheduler)
    rs = _replay_extra(model, scheduler=SimPyScheduler)
    assert rh["simulation_end_ns"] == rs["simulation_end_ns"]
    assert rh["actor_reports"]["ec"] == rs["actor_reports"]["ec"]


def test_derive_two_phase_offload_params_exact_recovery_and_clamping():
    from infrarig.library.research import derive_two_phase_offload_params

    # Exact rational cold rate (non-integer)
    res_frac = derive_two_phase_offload_params(
        cold_transfer_bytes=1000,
        cold_observed_ns=300,
        warm_decode_tokens=1,
        num_experts=64,
        top_k=4,
        cache_slots=16,
        expert_weight_bytes=1000,
        layers=4,
        warm_link_rate=10,
        warm_transfer_ns=0,
    )
    assert res_frac["cold_max_rate"] == "10/3"
    assert res_frac["decode_hit_bps"] == 10_000
    assert res_frac["routing_skew_bps"] == 10_000

    # Round-trip recovery from actual expert_cache_op simulation
    for tokens, skew_bps in ((1, 6000), (8, 5500)):
        num_e, top_k, slots, w_b, layers, rate = 64, 4, 16, 1000, 4, 10
        rep = _run_batches_through_block(
            lambda _dev, h2d: Block(
                "expert_cache_op@1",
                _base_cache_params(
                    num_experts=num_e,
                    top_k=top_k,
                    cache_slots=slots,
                    expert_weight_bytes=w_b,
                    layers=layers,
                    routing_skew_bps=skew_bps,
                ),
                {"link": h2d},
            ),
            [("w1", 0, tokens, 0, 1, tokens)],
            link_rate=rate,
            stage="xfer",
            verify_simpy=False,
        )
        warm_ns = rep["simulation_end_ns"]
        if isinstance(warm_ns, Fraction) and warm_ns.denominator != 1:
            warm_rate: int | Fraction = Fraction(rate, warm_ns.denominator)
            warm_ns_int = warm_ns.numerator
        else:
            warm_rate = rate
            warm_ns_int = int(warm_ns)
        derived = derive_two_phase_offload_params(
            cold_transfer_bytes=4000,
            cold_observed_ns=1000,
            warm_decode_tokens=tokens,
            num_experts=num_e,
            top_k=top_k,
            cache_slots=slots,
            expert_weight_bytes=w_b,
            layers=layers,
            warm_link_rate=warm_rate,
            warm_transfer_ns=warm_ns_int,
        )
        assert derived["cold_max_rate"] == 4
        assert abs(derived["routing_skew_bps"] - skew_bps) <= 1
        expected_active = _expected_active_experts(num_e, top_k, tokens, skew_bps)
        expected_hit = _expert_cache_hit_rate(
            num_experts=num_e,
            cache_slots=slots,
            active_experts=expected_active,
            routing_skew_bps=skew_bps,
            is_prefill=False,
            prefill_hit_bps=None,
            decode_hit_bps=None,
        )
        assert abs(derived["decode_hit_bps"] - round(expected_hit * 10_000)) <= 1

    # Clamping when warm transfer is worse than uniform (thrashing)
    thrash = derive_two_phase_offload_params(
        cold_transfer_bytes=2000,
        cold_observed_ns=1000,
        warm_decode_tokens=8,
        num_experts=64,
        top_k=4,
        cache_slots=16,
        expert_weight_bytes=1000,
        layers=4,
        warm_link_rate=10,
        warm_transfer_ns=100_000,
    )
    assert thrash["routing_skew_bps"] == 0
    assert thrash["decode_hit_bps"] == 0
    assert thrash["cold_max_rate"] == 2

    # Invalid inputs rejected
    with pytest.raises(ValueError):
        derive_two_phase_offload_params(
            cold_transfer_bytes=0,
            cold_observed_ns=100,
            warm_decode_tokens=1,
            num_experts=8,
            top_k=2,
            cache_slots=4,
            expert_weight_bytes=100,
            layers=1,
            warm_link_rate=10,
            warm_transfer_ns=50,
        )
    with pytest.raises(ValueError):
        derive_two_phase_offload_params(
            cold_transfer_bytes=100,
            cold_observed_ns=100,
            warm_decode_tokens=1,
            num_experts=8,
            top_k=2,
            cache_slots=9,
            expert_weight_bytes=100,
            layers=1,
            warm_link_rate=10,
            warm_transfer_ns=50,
        )
