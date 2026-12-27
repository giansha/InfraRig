"""Tests for v0.4.2 sector alignment, Little's Law caps, batch_transfer_op, and GraphCaptureMemorySpec."""

from __future__ import annotations

import json
import math
from fractions import Fraction

import pytest

from infrarig import ComponentType, Port
from infrarig.core.events import Emit, Message
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    NPU,
    NVFP4,
    TPU,
    Block,
    GraphCaptureMemorySpec,
    MemoryBudget,
    ModelArch,
    QuantPolicy,
    Workspace,
    derive_layer_params,
    estimate_graph_capture_bytes,
    estimate_memory_budget,
    replay,
)
from infrarig.library.blocks import (
    request_source,
    serving_batcher,
    step_finish,
)


def test_sector_amplified_bytes_exact_rational_and_validation():
    from infrarig.components.operators import sector_amplified_bytes

    # Disabled sector rounding and zero logical traffic return exact Fraction.
    assert sector_amplified_bytes(1024, 16, 0) == Fraction(1024)
    assert isinstance(sector_amplified_bytes(1024, 16, 0), Fraction)
    assert sector_amplified_bytes(0, 16, 32) == Fraction(0)
    assert sector_amplified_bytes(0, 0, 32) == Fraction(0)

    # Exact sector multiples incur 1x traffic.
    assert sector_amplified_bytes(1024, 32, 32) == Fraction(1024)
    assert sector_amplified_bytes(1024, 64, 32) == Fraction(1024)

    # Sub-sector and straddling accesses amplify strictly by ceil(g / s) * s / g.
    assert sector_amplified_bytes(1024, 16, 32) == Fraction(2048)
    assert sector_amplified_bytes(512, 8, 32) == Fraction(2048)
    assert sector_amplified_bytes(96, 48, 32) == Fraction(128)
    assert sector_amplified_bytes(Fraction(17, 2), Fraction(17, 2), 32) == Fraction(32)
    assert sector_amplified_bytes(Fraction(100, 3), 16, 32) == Fraction(200, 3)

    # Validation checks.
    for bad_sector in (-1, True, 32.0, "32"):
        with pytest.raises(ValueError):
            sector_amplified_bytes(64, 16, bad_sector)  # type: ignore[arg-type]
    for bad_logical in (-1, True, 64.0, "64"):
        with pytest.raises(ValueError):
            sector_amplified_bytes(bad_logical, 16, 32)  # type: ignore[arg-type]
    for bad_gran in (0, -8, True, 16.0, "16"):
        with pytest.raises(ValueError):
            sector_amplified_bytes(64, bad_gran, 32)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        sector_amplified_bytes(0, -1, 32)


def test_inflight_bandwidth_cap_littles_law_and_validation():
    from infrarig.components.operators import inflight_bandwidth_cap

    assert inflight_bandwidth_cap() is None
    assert inflight_bandwidth_cap(max_rate=16) == Fraction(16)
    assert inflight_bandwidth_cap(max_rate="33/2") == Fraction(33, 2)
    assert inflight_bandwidth_cap(max_rate=Fraction(7, 4)) == Fraction(7, 4)

    # Little's Law: max_inflight_bytes / link_latency_ns.
    assert inflight_bandwidth_cap(max_inflight_bytes=2000, link_latency_ns=500) == Fraction(4)
    assert inflight_bandwidth_cap(max_inflight_bytes=1500, link_latency_ns=400) == Fraction(15, 4)

    # Tighter bound wins when both explicit max_rate and Little's Law cap are given.
    assert inflight_bandwidth_cap(
        max_rate=10, max_inflight_bytes=2000, link_latency_ns=500
    ) == Fraction(4)
    assert inflight_bandwidth_cap(
        max_rate=3, max_inflight_bytes=2000, link_latency_ns=500
    ) == Fraction(3)
    assert inflight_bandwidth_cap(
        max_rate="7/2", max_inflight_bytes=1500, link_latency_ns=400
    ) == Fraction(7, 2)

    # Partial non-zero specification must fail loudly.
    with pytest.raises(ValueError):
        inflight_bandwidth_cap(max_inflight_bytes=1024, link_latency_ns=0)
    with pytest.raises(ValueError):
        inflight_bandwidth_cap(max_inflight_bytes=0, link_latency_ns=100)

    # Invalid types and non-positive values fail.
    for bad in (-1, True, 0, "10", "0/1", "1/0", Fraction(0)):
        with pytest.raises(ValueError):
            inflight_bandwidth_cap(max_rate=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        inflight_bandwidth_cap(max_inflight_bytes=-10, link_latency_ns=10)
    with pytest.raises(ValueError):
        inflight_bandwidth_cap(max_inflight_bytes=10, link_latency_ns=-10)
    with pytest.raises(ValueError):
        inflight_bandwidth_cap(max_inflight_bytes=True, link_latency_ns=1)  # type: ignore[arg-type]


_BATCH_UNIT = "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens"
_BATCH_PORT = Port("batch@1", _BATCH_UNIT)


def _batch_source_type() -> ComponentType:
    def make(ctx):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "in":
                return state, (Emit("out", event.payload),)
            return state, ()

        return react

    return ComponentType(
        make,
        {"in": Port("batch@1", "step", external=True)},
        {"out": _BATCH_PORT},
    )


def _batch_sink_type() -> ComponentType:
    def make(ctx):
        def react(state, event, view):
            seen = list(state or ())
            if isinstance(event, Message) and event.port == "work":
                seen.append(event.payload)
                return tuple(seen), ()
            return state, ()

        return react

    return ComponentType(
        make,
        {"work": _BATCH_PORT},
        {},
        finish=lambda state, params: {"batches": list(state or ())},
    )


def _make_batch_workspace() -> Workspace:
    return Workspace(
        extra={"batch_src@1": _batch_source_type(), "batch_sink@1": _batch_sink_type()}
    )


def _batch_transfer_block(link, *, alpha_ns=0, token_mode="all", stage="xfer", **extra_params):
    params = {
        "fixed_bytes": 0,
        "bytes_per_token": 100,
        "bytes_per_seq": 0,
        "token_mode": token_mode,
        "alpha_ns": alpha_ns,
        "streams": 1,
        "stage": stage,
        **extra_params,
    }
    return Block("batch_transfer_op@1", params, {"link": link})


@pytest.mark.parametrize("alpha_ns", [0, 15])
@pytest.mark.parametrize("scheduler_cls", [HeapScheduler, SimPyScheduler])
def test_batch_transfer_op_littles_law_cap_and_7tuple_passthrough(alpha_ns, scheduler_cls):
    w = _make_batch_workspace()
    # Physical link capacity is 100 B/ns, far above Little's Law cap = 2000/100 = 20 B/ns.
    link = w.flow("pcie", "B/ns", 100)
    src = w.add("src", Block("batch_src@1"), scope="client")
    xfer = w.add(
        "xfer",
        _batch_transfer_block(
            link,
            bytes_per_token=100,
            alpha_ns=alpha_ns,
            max_rate=50,
            max_inflight_bytes=2000,
            link_latency_ns=100,
            stage="capped_h2d",
        ),
        scope="d0",
    )
    sink = w.add("sink", Block("batch_sink@1"), scope="d0")
    w.connect(src["out"], xfer["work"])
    w.connect(xfer["next"], sink["work"])
    # 7-tuple batch@1 payload with prefill_slices as element 6.
    batch_7 = ("b0", 10, 0, 2, 1, 12, ((10, 2),))
    w.send(0, src["in"], batch_7)
    # 1000 B at capped rate min(50, 2000/100)=20 B/ns => 50 ns (+ alpha_ns).
    rep = w.run(scheduler=scheduler_cls)
    assert rep["simulation_end_ns"] == 50 + alpha_ns
    assert rep["by_scope"]["d0"]["busy_ns"]["capped_h2d"] == 50
    if alpha_ns > 0:
        assert rep["by_scope"]["d0"]["busy_ns"]["capped_h2d_alpha"] == alpha_ns
    assert rep["actor_reports"]["sink"]["batches"] == [batch_7]


def test_batch_transfer_op_7tuple_preserved_and_zero_bypass():
    for alpha_ns in (0, 7):
        w = _make_batch_workspace()
        link = w.flow("pcie", "B/ns", 10)
        src = w.add("src", Block("batch_src@1"), scope="client")
        xfer = w.add(
            "xfer",
            _batch_transfer_block(
                link,
                bytes_per_token=50,
                token_mode="prefill_only",
                alpha_ns=alpha_ns,
                stage="p_h2d",
            ),
            scope="d0",
        )
        sink = w.add("sink", Block("batch_sink@1"), scope="d0")
        w.connect(src["out"], xfer["work"])
        w.connect(xfer["next"], sink["work"])

        b_pref = ("b1", 4, 0, 2, 1, 6, ((2, 1), (2, 1)))
        b_dec = ("b2", 0, 3, 0, 3, 30, ())
        w.send(0, src["in"], b_pref)
        w.send(100, src["in"], b_dec)
        rep = w.run(scheduler=HeapScheduler)
        # Prefill: 4*50 = 200 B / 10 B/ns = 20 ns (+ alpha_ns).
        # Decode (prefill_only): bypassed in 0 ns at t=100.
        assert rep["simulation_end_ns"] == 100
        assert rep["by_scope"]["d0"]["busy_ns"]["p_h2d"] == 20
        assert rep["actor_reports"]["sink"]["batches"] == [b_pref, b_dec]


@pytest.mark.parametrize("scheduler_cls", [HeapScheduler, SimPyScheduler])
def test_batch_transfer_op_flow_weight_contention_parity(scheduler_cls):
    w = _make_batch_workspace()
    # Shared link capacity = 40 B/ns. Two concurrent 4000 B transfers with weights 3 and 1:
    # Phase 1: rates are 30 B/ns (fg) and 10 B/ns (bg).
    # fg finishes at 4000/30 = 400/3 ns; bg has done 4000/3 B, remaining 8000/3 B.
    # Phase 2: bg gets full 40 B/ns, finishes in (8000/3)/40 = 200/3 ns.
    # Total end time = 400/3 + 200/3 = 200 ns.
    link = w.flow("shared_pcie", "B/ns", 40)
    src_fg = w.add("src_fg", Block("batch_src@1"), scope="client")
    src_bg = w.add("src_bg", Block("batch_src@1"), scope="client")
    fg = w.add(
        "fg",
        _batch_transfer_block(link, bytes_per_token=100, flow_weight=3, stage="fg_xfer"),
        scope="d0",
    )
    bg = w.add(
        "bg",
        _batch_transfer_block(link, bytes_per_token=100, flow_weight=1, stage="bg_xfer"),
        scope="d0",
    )
    sink_fg = w.add("sink_fg", Block("batch_sink@1"), scope="d0")
    sink_bg = w.add("sink_bg", Block("batch_sink@1"), scope="d0")
    w.connect(src_fg["out"], fg["work"])
    w.connect(fg["next"], sink_fg["work"])
    w.connect(src_bg["out"], bg["work"])
    w.connect(bg["next"], sink_bg["work"])
    w.send(0, src_fg["in"], ("bfg", 40, 0, 0, 1, 40))
    w.send(0, src_bg["in"], ("bbg", 40, 0, 0, 1, 40))
    rep = w.run(scheduler=scheduler_cls)
    assert rep["simulation_end_ns"] == 200
    assert math.isclose(rep["by_scope"]["d0"]["busy_ns"]["fg_xfer"], 400 / 3, rel_tol=1e-9, abs_tol=1e-6)
    assert rep["by_scope"]["d0"]["busy_ns"]["bg_xfer"] == 200


def test_batch_transfer_op_validation_rejects_partial_or_unknown():
    def _build(params):
        w = _make_batch_workspace()
        link = w.flow("pcie", "B/ns", 10)
        src = w.add("src", Block("batch_src@1"), scope="client")
        x = w.add("x", _batch_transfer_block(link, **params), scope="d0")
        sink = w.add("sink", Block("batch_sink@1"), scope="d0")
        w.connect(src["out"], x["work"])
        w.connect(x["next"], sink["work"])
        return w

    with pytest.raises(ValueError, match="both be 0 or both be >= 1"):
        _build({"max_inflight_bytes": 1000, "link_latency_ns": 0}).run()
    with pytest.raises(ValueError, match="both be 0 or both be >= 1"):
        _build({"max_inflight_bytes": 0, "link_latency_ns": 50}).run()
    with pytest.raises(ValueError, match="expected positive integer or 'p/q'"):
        _build({"flow_weight": 0}).run()
    with pytest.raises(ValueError, match="expected positive integer or 'p/q'"):
        _build({"flow_weight": "0/1"}).run()
    with pytest.raises(ValueError, match="invalid batch_transfer_op parameters"):
        _build({"unexpected_param": 1}).run()


def test_batch_transfer_op_explicit_max_rate_tighter_than_littles_law():
    w = _make_batch_workspace()
    link = w.flow("pcie", "B/ns", 100)
    src = w.add("src", Block("batch_src@1"), scope="client")
    xfer = w.add(
        "xfer",
        _batch_transfer_block(
            link,
            bytes_per_token=100,
            max_rate="5/2",
            max_inflight_bytes=2000,
            link_latency_ns=100,
            stage="explicit_cap",
        ),
        scope="d0",
    )
    sink = w.add("sink", Block("batch_sink@1"), scope="d0")
    w.connect(src["out"], xfer["work"])
    w.connect(xfer["next"], sink["work"])
    # 100 B at min(5/2, 20) = 5/2 B/ns => 40 ns.
    w.send(0, src["in"], ("b0", 1, 0, 0, 1, 1))
    rep = w.run(scheduler=HeapScheduler)
    assert rep["simulation_end_ns"] == 40


def test_batch_transfer_op_with_serving_batcher():
    w = Workspace()
    link = w.flow("pcie", "B/ns", 20)
    kv = w.pool("kv", "page", 64)
    src = w.add("src", request_source(), scope="client")
    sched = w.add(
        "sched",
        serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=1, page_size=16),
        scope="gpu0",
    )
    xfer = w.add(
        "xfer",
        _batch_transfer_block(
            link,
            bytes_per_token=100,
            max_inflight_bytes=500,
            link_latency_ns=50,  # 10 B/ns cap < 20 B/ns physical link
            flow_weight="3/2",
            stage="dma_h2d",
        ),
        scope="gpu0",
    )
    fin = w.add("fin", step_finish(), scope="gpu0")
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], xfer["work"])
    w.connect(xfer["next"], fin["work"])
    w.connect(fin["done"], sched["step_done"])
    w.send(0, src["arrive"], ["r0", 8, 2, "", 64, 0])
    rep = replay(w.compile(), scheduler=HeapScheduler)
    r0 = rep["actor_reports"]["sched"]["requests"]["r0"]
    # Prefill 8*100=800 B / 10 B/ns = 80 ns; decode 1*100=100 B / 10 B/ns = 10 ns.
    assert r0["ttft_ns"] == 80
    assert r0["itl_ns"] == [10]


@pytest.mark.parametrize(
    "dev_factory",
    [
        lambda: GPU(compute=200_000, memory=1_792, memory_bytes=32 * 1024**3),
        lambda: NPU(cube=200_000, vector=200_000, memory=1_600, memory_bytes=64 * 1024**3),
        lambda: TPU(mxu=200_000, vpu=200_000, memory=1_600, memory_bytes=32 * 1024**3),
    ],
)
def test_graph_capture_memory_spec_and_budget_across_devices(dev_factory):
    dev = dev_factory()
    arch = ModelArch(
        hidden_size=4096,
        num_layers=8,
        num_q_heads=32,
        num_kv_heads=8,
        head_dim=128,
        intermediate_size=12288,
        vocab_size=32_000,
    )
    quant = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16, recurrent_state=BF16)
    summary = derive_layer_params(arch, dev, quant)["summary"]

    assert summary["hidden_size"] == 4096
    assert summary["peak_ffn_width"] == 12288
    assert summary["act_bytes_per_elem"] == 2
    json.dumps(summary, allow_nan=False)

    spec = GraphCaptureMemorySpec(
        num_buckets=32,
        max_capture_tokens=256,
        per_bucket_fixed_bytes=1024,
        activation_buffer_factor=4,
        per_bucket_replay_factor="1/4",
    )
    breakdown = estimate_graph_capture_bytes(spec, summary)
    expected_shared = 256 * 12288 * 2 * 4
    expected_per_bucket_replay = 256 * 4096 * 2 // 4
    expected_buckets = 32 * (1024 + expected_per_bucket_replay)
    assert breakdown == {
        "num_buckets": 32,
        "max_capture_tokens": 256,
        "shared_pool_bytes": expected_shared,
        "bucket_buffers_bytes": expected_buckets,
        "total_bytes": expected_shared + expected_buckets,
    }

    base_rt = 100 * 1024**2
    base = estimate_memory_budget(
        summary, dev, kv_total_tokens=4096, graph_and_runtime_bytes=base_rt
    )
    assert base.graph_capture_bytes == 0
    assert base.graph_capture_breakdown is None

    with_gc = estimate_memory_budget(
        summary,
        dev,
        kv_total_tokens=4096,
        graph_and_runtime_bytes=base_rt,
        graph_capture=spec,
    )
    assert isinstance(with_gc, MemoryBudget)
    assert with_gc.graph_capture_bytes == breakdown["total_bytes"]
    assert with_gc.graph_capture_breakdown == breakdown
    assert with_gc.graph_and_runtime_bytes == base_rt + breakdown["total_bytes"]
    assert with_gc.total_required_bytes - base.total_required_bytes == breakdown["total_bytes"]
    assert base.headroom_bytes is not None and with_gc.headroom_bytes is not None
    assert base.headroom_bytes - with_gc.headroom_bytes == breakdown["total_bytes"]

    as_dict = json.loads(json.dumps(with_gc.to_dict(), allow_nan=False))
    assert as_dict["graph_capture_bytes"] == breakdown["total_bytes"]
    assert as_dict["graph_capture_breakdown"] == breakdown
    assert as_dict["graph_and_runtime_bytes"] == base_rt + breakdown["total_bytes"]


def test_graph_capture_summary_moe_fractional_act_and_minimal_fallback():
    gpu = GPU(compute=100_000, memory=1000, memory_bytes=32 * 1024**3)
    moe_arch = ModelArch(
        hidden_size=2048,
        num_layers=4,
        num_q_heads=16,
        num_kv_heads=4,
        head_dim=128,
        num_experts=8,
        top_k=2,
        moe_intermediate_size=1536,
        shared_intermediate_size=3072,
    )
    quant_nvfp4 = QuantPolicy(weight=NVFP4, activation=NVFP4, kv_cache=FP8, recurrent_state=BF16)
    summary = derive_layer_params(moe_arch, gpu, quant_nvfp4)["summary"]
    assert summary["hidden_size"] == 2048
    assert summary["peak_ffn_width"] == 3072
    assert summary["act_bytes_per_elem"] == "9/16"
    json.dumps(summary, allow_nan=False)

    # Non-integer intermediate products must round up using exact Fraction arithmetic.
    spec = GraphCaptureMemorySpec(
        num_buckets=3,
        max_capture_tokens=5,
        per_bucket_fixed_bytes=100,
        activation_buffer_factor="3/2",
        per_bucket_replay_factor="1/3",
    )
    res = estimate_graph_capture_bytes(spec, summary)
    expected_shared = math.ceil(Fraction(5 * 3072) * Fraction(9, 16) * Fraction(3, 2))
    expected_replay = math.ceil(Fraction(5 * 2048) * Fraction(9, 16) * Fraction(1, 3))
    assert res["shared_pool_bytes"] == expected_shared
    assert res["bucket_buffers_bytes"] == 3 * (100 + expected_replay)
    assert res["total_bytes"] == expected_shared + 3 * (100 + expected_replay)

    # Minimal summary dict fallback (missing hidden_size, peak_ffn_width, act_bytes_per_elem).
    minimal_res = estimate_graph_capture_bytes(spec, {"total_weight_bytes": 1000})
    assert minimal_res["shared_pool_bytes"] == 0
    assert minimal_res["bucket_buffers_bytes"] == 3 * 100
    assert minimal_res["total_bytes"] == 300

    # Summary with hidden_size only falls back peak_ffn_width -> hidden_size and act_bpe -> 2.
    h_only_res = estimate_graph_capture_bytes(
        GraphCaptureMemorySpec(num_buckets=2, max_capture_tokens=16),
        {"total_weight_bytes": 1000, "hidden_size": 1024},
    )
    assert h_only_res["shared_pool_bytes"] == 16 * 1024 * 2 * 4
    assert h_only_res["bucket_buffers_bytes"] == 2 * (16 * 1024 * 2 // 4)

    # Zero buckets / zero tokens.
    z_tok = estimate_graph_capture_bytes(
        GraphCaptureMemorySpec(num_buckets=4, max_capture_tokens=0, per_bucket_fixed_bytes=256),
        summary,
    )
    assert z_tok["shared_pool_bytes"] == 0
    assert z_tok["bucket_buffers_bytes"] == 1024
    assert z_tok["total_bytes"] == 1024

    z_bkt = estimate_graph_capture_bytes(
        GraphCaptureMemorySpec(num_buckets=0, max_capture_tokens=16),
        summary,
    )
    assert z_bkt["bucket_buffers_bytes"] == 0
    assert z_bkt["total_bytes"] == z_bkt["shared_pool_bytes"]


def test_graph_capture_spec_validation():
    for bad in (-1, True, 1.5, "4"):
        with pytest.raises(ValueError):
            GraphCaptureMemorySpec(num_buckets=bad, max_capture_tokens=16)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            GraphCaptureMemorySpec(num_buckets=1, max_capture_tokens=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            GraphCaptureMemorySpec(
                num_buckets=1, max_capture_tokens=16, per_bucket_fixed_bytes=bad  # type: ignore[arg-type]
            )
    for bad_act in (0, -1, Fraction(1, 2), "3/4", True):
        with pytest.raises(ValueError):
            GraphCaptureMemorySpec(
                num_buckets=1, max_capture_tokens=16, activation_buffer_factor=bad_act  # type: ignore[arg-type]
            )
    for bad_rep in (-1, "-1/2", Fraction(-1, 4), True, "abc"):
        with pytest.raises(ValueError):
            GraphCaptureMemorySpec(
                num_buckets=1, max_capture_tokens=16, per_bucket_replay_factor=bad_rep  # type: ignore[arg-type]
            )


def test_v042_builders_omit_defaults_and_match_catalog_param_specs():
    from infrarig.library import describe
    from infrarig.library.blocks import (
        attention_op,
        batch_transfer_op,
        cached_serving_batcher,
        expert_cache_op,
        gqa_attention_op,
        grouped_moe_op,
    )

    # Default builder calls MUST omit v0.4.2 optional keys to preserve frozen Model JSON hashes.
    b_attn = attention_op(
        "c", "m", flops_per_token=10, attention_flops_per_kv_token=2, weight_bytes=100, kv_bytes_per_token=4
    )
    assert "multi_req_prefill_mode" not in b_attn.params

    b_gqa = gqa_attention_op("c", "m", num_q_heads=8, num_kv_heads=2, head_dim=64)
    assert "sector_bytes" not in b_gqa.params
    assert "multi_req_prefill_mode" not in b_gqa.params

    b_moe = grouped_moe_op(
        "c", "m", hidden_size=128, moe_intermediate_size=256, num_experts=8, top_k=2
    )
    assert "sector_bytes" not in b_moe.params

    b_ec = expert_cache_op(
        "l", num_experts=8, top_k=2, cache_slots=4, expert_weight_bytes=1024
    )
    for k in (
        "stateful_warmup",
        "initial_resident_slots",
        "cold_max_rate",
        "max_rate",
        "max_inflight_bytes",
        "link_latency_ns",
        "flow_weight",
    ):
        assert k not in b_ec.params

    b_xfer = batch_transfer_op("l", bytes_per_token=64)
    for k in ("max_rate", "max_inflight_bytes", "link_latency_ns", "flow_weight"):
        assert k not in b_xfer.params

    b_sched = cached_serving_batcher("kv", max_num_batched_tokens=128, max_num_seqs=4)
    assert "watermark_pages" not in b_sched.params
    assert "emit_prefill_slices" not in b_sched.params

    # Non-default invocations forward every v0.4.2 parameter cleanly.
    b_gqa2 = gqa_attention_op(
        "c",
        "m",
        num_q_heads=8,
        num_kv_heads=2,
        head_dim=64,
        sector_bytes=32,
        multi_req_prefill_mode="balanced",
    )
    assert b_gqa2.params["sector_bytes"] == 32
    assert b_gqa2.params["multi_req_prefill_mode"] == "balanced"

    b_ec2 = expert_cache_op(
        "l",
        num_experts=8,
        top_k=2,
        cache_slots=4,
        expert_weight_bytes=1024,
        stateful_warmup=True,
        initial_resident_slots=1,
        cold_max_rate="3/4",
        max_rate=16,
        max_inflight_bytes=4096,
        link_latency_ns=512,
        flow_weight=3,
    )
    assert b_ec2.params["stateful_warmup"] is True
    assert b_ec2.params["cold_max_rate"] == "3/4"
    assert b_ec2.params["flow_weight"] == 3

    b_xfer2 = batch_transfer_op(
        "l", bytes_per_token=64, max_rate=12, max_inflight_bytes=2048, link_latency_ns=256, flow_weight=2
    )
    assert b_xfer2.params["max_inflight_bytes"] == 2048
    assert b_xfer2.params["flow_weight"] == 2

    # Verify catalog param_specs document every new v0.4.2 field.
    cat = describe()
    assert {"sector_bytes", "multi_req_prefill_mode"} <= cat["gqa_attention_op@1"]["param_specs"].keys()
    assert "multi_req_prefill_mode" in cat["attention_op@1"]["param_specs"]
    assert "sector_bytes" in cat["grouped_moe_op@1"]["param_specs"]
    assert {
        "stateful_warmup",
        "initial_resident_slots",
        "cold_max_rate",
        "max_rate",
        "max_inflight_bytes",
        "link_latency_ns",
        "flow_weight",
    } <= cat["expert_cache_op@1"]["param_specs"].keys()
    assert {
        "max_rate",
        "max_inflight_bytes",
        "link_latency_ns",
        "flow_weight",
    } <= cat["batch_transfer_op@1"]["param_specs"].keys()
    assert {
        "watermark_pages",
        "emit_prefill_slices",
        "preemption_mode",
    } <= cat["cached_serving_batcher@1"]["param_specs"].keys()
