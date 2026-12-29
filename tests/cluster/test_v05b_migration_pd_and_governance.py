"""Wave 1 tests for v0.5b multi-scale packages, live KV migration (C12-C14), escalation (C15), and PD disaggregation."""

from dataclasses import replace
from fractions import Fraction
import importlib.util

import pytest

from infrarig import SimPyScheduler
from infrarig.assembly import ComponentType, Port
from infrarig.components import device as dev_comp
from infrarig.components.device.batching import validate_request, validate_request_done
from infrarig.library import Workspace
from infrarig.library.blocks.cluster import (
    fault_profile,
    live_kv_migrator,
    pd_decode_endpoint,
    pd_prefill_endpoint,
    pd_router,
    qos_escalation_controller,
)
from infrarig.library.blocks.comm import kv_transfer
from infrarig.library.blocks.device import (
    cached_serving_batcher,
    radix_prefix_cache,
    serving_batcher,
    spec_batcher,
    spec_serving_batcher,
)
from infrarig.library.blocks.operators import gqa_attention_op
from infrarig.library.blocks.workloads import comm_driver, migration_driver, request_source
from infrarig.library import components as builtin_components
from infrarig.library.runner import _run_detailed

_HAS_SIMPY = importlib.util.find_spec("simpy") is not None


def _extra_v05b_types():
    """All 6 v0.5b blocks are registered in the built-in 62-block catalog."""
    return {}


def _pool_state(res, name):
    pools, _, _, _ = res["result"].capacity
    for pname, pstate, _ in pools:
        if pname == name:
            return pstate
    raise KeyError(name)


def _run_dual(model, extra=None, *, physical=False):
    registry = {**builtin_components(), **(extra or {})}
    heap_res = _run_detailed(model, registry)
    if _HAS_SIMPY:
        simpy_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
        assert simpy_res["result"].now == heap_res["result"].now
        assert simpy_res["report"]["actor_reports"] == heap_res["report"]["actor_reports"]
    return heap_res


def test_multiscale_package_exports_and_compat_shim():
    import infrarig.components as comps
    from infrarig.components import cluster, workloads
    from infrarig.components.comm import cluster_control

    assert comps.cluster is cluster
    for name in (
        "qos_controller",
        "qos_controller_report",
        "fault_profile",
        "fault_profile_report",
        "validate_qos_signal",
        "validate_fault_arm",
    ):
        assert getattr(cluster_control, name) is getattr(cluster, name)
        assert getattr(cluster_control, name) is getattr(cluster.control, name)
    assert cluster.control.control is not None

    for name in (
        "qos_escalation_controller",
        "qos_escalation_report",
        "live_kv_migrator",
        "live_kv_migrator_report",
        "validate_migration_req",
        "pd_router",
        "pd_router_report",
        "pd_prefill_endpoint",
        "pd_decode_endpoint",
        "validate_routed_pd_req",
        "validate_routed_pd_done",
    ):
        assert hasattr(cluster, name)

    for name in (
        "request_source",
        "open_workload",
        "closed_loop_source",
        "operator_source",
        "cache_driver",
        "comm_driver",
        "migration_driver",
    ):
        assert callable(getattr(workloads, name))


def test_assume_prefilled_default_omission_and_zero_prefill_flops():
    """Default assume_prefilled=False is omitted from Block.params; True skips prefill compute."""
    for builder in (serving_batcher, cached_serving_batcher, spec_batcher, spec_serving_batcher):
        b_def = builder("kv", max_num_batched_tokens=64, max_num_seqs=4, page_size=16)
        assert "assume_prefilled" not in b_def.params
        b_on = builder(
            "kv",
            max_num_batched_tokens=64,
            max_num_seqs=4,
            page_size=16,
            assume_prefilled=True,
        )
        assert b_on.params["assume_prefilled"] is True

    # Verify assume_prefilled=True executes zero prefill tokens and records first_token_ns on decode step 1.
    seen_batches = []
    orig_op = dev_comp.continuous_batcher  # unused; check via simple stub operator

    def stub_op(ctx):
        from infrarig.core.events import Emit, Finished, Fixed, Message, Start

        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                bid, prefill, decode, cached, active, total_kv = event.payload[:6]
                seen_batches.append((bid, prefill, decode))
                return bid, (Start(f"{ctx.actor}:{bid}", Fixed(10)),)
            if isinstance(event, Finished):
                return None, (Emit("done", (state, "ok")),)
            raise RuntimeError(event)

        return react

    batch_port = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    step_done_port = Port("step_done@1", "batch_id,status")
    extra = {
        "stub_step@1": ComponentType(
            stub_op, {"work": batch_port}, {"done": step_done_port}
        )
    }
    from infrarig.library.workspace import Block

    w = Workspace(extra=extra)
    kv = w.pool("kv", "page", 32)
    src = w.add("src", request_source())
    sched = w.add(
        "sched",
        serving_batcher(
            kv,
            max_num_batched_tokens=64,
            max_num_seqs=4,
            page_size=16,
            assume_prefilled=True,
        ),
    )
    op = w.add("op", Block("stub_step@1"))
    w.connect(src["send"], sched["arrive"])
    w.connect(sched["dispatch"], op["work"])
    w.connect(op["done"], sched["step_done"])
    w.connect(sched["completed"], src["done"])
    w.send(0, src["arrive"], ("r1", 128, 3, "", 16, 0))
    model = w.compile()
    seen_batches.clear()
    registry = {**builtin_components(), **extra}
    res = _run_detailed(model, registry)
    assert len(seen_batches) == 3
    assert all(p == 0 and d == 1 for _, p, d in seen_batches)
    if _HAS_SIMPY:
        seen_batches.clear()
        simpy_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
        assert len(seen_batches) == 3
        assert all(p == 0 and d == 1 for _, p, d in seen_batches)
        assert simpy_res["result"].now == res["result"].now
        assert simpy_res["report"]["actor_reports"] == res["report"]["actor_reports"]
    r1 = res["report"]["actor_reports"]["sched"]["requests"]["r1"]
    assert r1["first_token_ns"] == Fraction(10)
    assert r1["completed_ns"] == Fraction(30)
    assert r1["tpot_ns"] == Fraction(10)


def _run_migration(
    kv_tokens,
    *,
    max_precopy_rounds,
    remaining_tokens=32,
    kv_bytes_per_token=100,
    link_bw=1000,
    src_step_ns=1000,
    stop_copy_threshold_pages=2,
    alpha_ns=0,
    stage2_alpha_ns=0,
    aux_state_bytes=0,
    src_cap=None,
    dst_cap=None,
    abort_timeout_ns=0,
    dst_on_busy="WAIT",
    fault_schedule=None,
    page_size=16,
    physical=False,
):
    extra = _extra_v05b_types()
    w = Workspace(extra=extra)
    src_pages = (kv_tokens + remaining_tokens + page_size - 1) // page_size + 4 if src_cap is None else src_cap
    dst_pages = (kv_tokens + remaining_tokens + page_size - 1) // page_size + 4 if dst_cap is None else dst_cap
    src_kv = w.pool("src_kv", "page", src_pages)
    dst_kv = w.pool("dst_kv", "page", dst_pages)
    rdma = w.flow("rdma", "B/ns", link_bw)
    drv = w.add("drv", migration_driver())
    mig = w.add(
        "mig",
        live_kv_migrator(
            src_kv,
            dst_kv,
            link=rdma,
            page_size=page_size,
            src_step_ns=src_step_ns,
            max_precopy_rounds=max_precopy_rounds,
            stop_copy_threshold_pages=stop_copy_threshold_pages,
            alpha_ns=alpha_ns,
            stage2_alpha_ns=stage2_alpha_ns,
            dst_on_busy=dst_on_busy,
            abort_timeout_ns=abort_timeout_ns,
        ),
    )
    w.connect(drv["send"], mig["arrive"])
    w.connect(mig["handoff"], drv["handoff"])
    w.connect(mig["fallback"], drv["fallback"])
    if fault_schedule is not None:
        fp = w.add("fp", fault_profile(rdma, schedule=fault_schedule))
        w.send(0, fp["arm"], "arm")
    w.send(0, drv["arrive"], ("m1", kv_tokens, remaining_tokens, "", kv_bytes_per_token, 0, aux_state_bytes))
    res = _run_dual(w.compile(), extra, physical=physical)
    return res, res["report"]["actor_reports"]["mig"]["migrations"]["m1"]


def test_c12_llumnix_precopy_constant_downtime_vs_stop_copy_linear():
    """C12: Stage-2 downtime is O(1) with pre-copy vs 16x linear with stop-and-copy; aux charges Stage 2."""
    # Stop-and-copy (max_precopy_rounds=0): 4096 -> 65536 (16x) scales downtime exactly 16x.
    _, sc_4k = _run_migration(4096, max_precopy_rounds=0, kv_bytes_per_token=100, link_bw=1000)
    _, sc_64k = _run_migration(65536, max_precopy_rounds=0, kv_bytes_per_token=100, link_bw=1000)
    assert sc_4k["downtime_ns"] == Fraction(4096 * 100, 1000)
    assert sc_64k["downtime_ns"] == Fraction(65536 * 100, 1000)
    assert sc_64k["downtime_ns"] == 16 * sc_4k["downtime_ns"]

    # Pre-copy (max_precopy_rounds=3): Stage-1 runs concurrently with decode (src_step_ns=10000 ns/tok,
    # round 1 takes 409.6ns / 6553.6ns, plus alpha_ns included in dt_r!).
    res_4k, pc_4k = _run_migration(
        4096, max_precopy_rounds=3, kv_bytes_per_token=100, link_bw=1000, src_step_ns=10000
    )
    res_64k, pc_64k = _run_migration(
        65536, max_precopy_rounds=3, kv_bytes_per_token=100, link_bw=1000, src_step_ns=10000
    )
    assert pc_4k["outcome"] == "handoff" and pc_64k["outcome"] == "handoff"
    assert pc_4k["downtime_ns"] == 0
    assert pc_64k["downtime_ns"] == 0
    # Token-exact byte conservation across Stage 1 + Stage 2
    assert pc_64k["stage1_bytes"] + pc_64k["stage2_kv_bytes"] == pc_64k["final_kv_tokens"] * 100
    assert _pool_state(res_4k, "src_kv").allocated == 0
    assert _pool_state(res_64k, "dst_kv").allocated == 0

    # Stage 1 dt_r MUST include alpha_ns (alpha_ns=10000 generates 1 token during handshake).
    _, pc_alpha = _run_migration(
        4096,
        max_precopy_rounds=3,
        kv_bytes_per_token=100,
        link_bw=10000,
        src_step_ns=10000,
        alpha_ns=10000,
        stop_copy_threshold_pages=1,
    )
    assert pc_alpha["final_kv_tokens"] == 4097
    assert pc_alpha["stage1_bytes"] + pc_alpha["stage2_kv_bytes"] == 4097 * 100
    assert pc_alpha["downtime_ns"] == Fraction(100, 10000)

    # aux_state_bytes charges strictly in Stage 2 (not Stage 1).
    _, pc_aux = _run_migration(
        4096,
        max_precopy_rounds=3,
        kv_bytes_per_token=100,
        link_bw=1000,
        src_step_ns=100000,
        aux_state_bytes=5000,
    )
    assert pc_aux["stage1_bytes"] == 4096 * 100
    assert pc_aux["stage2_kv_bytes"] == 0
    assert pc_aux["aux_state_bytes"] == 5000
    assert pc_aux["downtime_ns"] == Fraction(5000, 1000)
    assert pc_aux["peak_tpot_ns"] == Fraction(100000) + Fraction(5)

    # Full src_pool during Stage 1 incremental append (on_busy="REJECT") jumps early to Stage 2.
    # 1024 tokens / 16 = 64 pages exactly; src_cap = 64 allows initial pin, denies incremental append.
    res_full, pc_full = _run_migration(
        1024,
        max_precopy_rounds=3,
        remaining_tokens=32,
        kv_bytes_per_token=100,
        link_bw=1000,
        src_step_ns=50,
        src_cap=64,
        dst_cap=70,
    )
    assert pc_full["outcome"] == "handoff"
    assert pc_full["early_stage2_src_full"] is True
    assert _pool_state(res_full, "src_kv").allocated == 0
    assert _pool_state(res_full, "dst_kv").allocated == 0


def test_c13_migration_and_foreground_kv_transfer_weighted_sharing():
    """C13: Low-weight Stage-1 migration (1/4) yields RDMA bandwidth to foreground kv_transfer (1)."""
    extra = _extra_v05b_types()
    w = Workspace(extra=extra)
    src_kv = w.pool("src_kv", "page", 200)
    dst_kv = w.pool("dst_kv", "page", 200)
    fg_kv = w.pool("fg_kv", "page", 64)
    tx = w.flow("tx", "B/ns", 1000)
    fab = w.flow("fab", "B/ns", 1000)
    rx = w.flow("rx", "B/ns", 1000)

    mig_drv = w.add("mig_drv", migration_driver())
    mig = w.add(
        "mig",
        live_kv_migrator(
            src_kv,
            dst_kv,
            tx=tx,
            fabric=fab,
            rx=rx,
            src_step_ns=100000,
            max_precopy_rounds=1,
            flow_weight="1/4",
        ),
    )
    fg_drv = w.add("fg_drv", comm_driver())
    fg_xfer = w.add("fg_xfer", kv_transfer(kv_pool=fg_kv, tx=tx, fabric=fab, rx=rx, bytes_per_page=1000))

    w.connect(mig_drv["send"], mig["arrive"])
    w.connect(mig["handoff"], mig_drv["handoff"])
    w.connect(mig["fallback"], mig_drv["fallback"])
    w.connect(fg_drv["send"], fg_xfer["work"])
    w.connect(fg_xfer["done"], fg_drv["done"])

    # Foreground needs 10_000 B; migration needs 50_000 B.
    # Weights: fg=1, mig=1/4 -> shares 4/5 (800 B/ns) and 1/5 (200 B/ns).
    # fg finishes at 10_000 / 800 = 12.5 ns (25/2 ns); mig completes remaining 47_500 B at 1000 B/ns -> 60 ns!
    w.send(0, mig_drv["arrive"], ("m1", 1000, 16, "", 50, 0, 0))
    w.send(0, fg_drv["arrive"], ("fg1", 10000))
    res = _run_dual(w.compile(), extra)
    assert res["report"]["actor_reports"]["fg_drv"]["completed_ns"]["fg1"] == Fraction(25, 2)
    assert res["report"]["actor_reports"]["mig_drv"]["completed_ns"]["m1"] == Fraction(60)


def test_c14_timeout_tie_handoff_wins_and_outage_zero_leak_fallback():
    """C14 & Review Focus #3: Exact tie wins handoff; outage timeout & dst_busy rollback with zero leaks."""
    # Exact tie: 10000 B / 1000 B/ns = 10 ns == abort_timeout_ns=10 -> handoff wins!
    res_tie, m_tie = _run_migration(
        100,
        max_precopy_rounds=0,
        kv_bytes_per_token=100,
        link_bw=1000,
        abort_timeout_ns=10,
    )
    assert m_tie["outcome"] == "handoff"
    assert _pool_state(res_tie, "src_kv").allocated == 0
    assert _pool_state(res_tie, "src_kv").reserved_pending == 0
    assert _pool_state(res_tie, "dst_kv").allocated == 0
    assert _pool_state(res_tie, "dst_kv").reserved_pending == 0

    # Strict timeout under fault_profile outage (0 B/ns at t=5): fallback with zero leaks!
    res_out, m_out = _run_migration(
        100,
        max_precopy_rounds=0,
        kv_bytes_per_token=100,
        link_bw=1000,
        abort_timeout_ns=20,
        fault_schedule=[[5, 0], [100, 1000]],
        physical=True,
    )
    assert m_out["outcome"] == "fallback"
    assert m_out["abort_reason"] == "timeout"
    assert "m1" in res_out["report"]["actor_reports"]["drv"]["fallbacks"]
    assert _pool_state(res_out, "src_kv").allocated == 0
    assert _pool_state(res_out, "src_kv").reserved_pending == 0
    assert _pool_state(res_out, "dst_kv").allocated == 0
    assert _pool_state(res_out, "dst_kv").reserved_pending == 0

    # Target pool busy with dst_on_busy="REJECT": immediate zero-leak fallback.
    extra = _extra_v05b_types()
    w = Workspace(extra=extra)
    src_kv = w.pool("src_kv", "page", 32)
    dst_kv = w.pool("dst_kv", "page", 10)
    rdma = w.flow("rdma", "B/ns", 1000)
    fg_tx = w.flow("fg_tx", "B/ns", 1000)
    fg_fab = w.flow("fg_fab", "B/ns", 1000)
    fg_rx = w.flow("fg_rx", "B/ns", 1000)
    fg_drv = w.add("fg_drv", comm_driver())
    # Hold 8 pages of dst_kv until t=8 ns so migration needing 8 pages is rejected at t=1 ns.
    fg_hold = w.add("fg_hold", kv_transfer(kv_pool=dst_kv, tx=fg_tx, fabric=fg_fab, rx=fg_rx, bytes_per_page=1000))
    mig_drv = w.add("mig_drv", migration_driver())
    mig = w.add(
        "mig",
        live_kv_migrator(src_kv, dst_kv, link=rdma, src_step_ns=100, dst_on_busy="REJECT"),
    )
    w.connect(fg_drv["send"], fg_hold["work"])
    w.connect(fg_hold["done"], fg_drv["done"])
    w.connect(mig_drv["send"], mig["arrive"])
    w.connect(mig["handoff"], mig_drv["handoff"])
    w.connect(mig["fallback"], mig_drv["fallback"])
    w.send(0, fg_drv["arrive"], ("hold", 8000))
    w.send(1, mig_drv["arrive"], ("m_busy", 100, 16, "", 100, 0, 0))
    res_busy = _run_dual(w.compile(), extra)
    m_busy = res_busy["report"]["actor_reports"]["mig"]["migrations"]["m_busy"]
    assert m_busy["outcome"] == "fallback"
    assert m_busy["abort_reason"] == "dst_busy"
    assert _pool_state(res_busy, "src_kv").allocated == 0
    assert _pool_state(res_busy, "dst_kv").allocated == 0


def test_c15_qos_escalation_cooldown_prevents_overmigration():
    """C15: Strict > high_watermark, saturated breach_streak, cooldown k+1..k+K suppression."""
    def run_esc(cooldown):
        def _sink(ctx):
            def react(state, event, view):
                return (*((state or ())), event.payload), ()
            return react

        req_port = Port(
            "request@1",
            "req_id,prompt_tokens,max_new_tokens,prefix_key,kv_bytes_per_token,slo_ns",
            external=False,
            fanin=True,
        )
        extra = {
            **_extra_v05b_types(),
            "req_sink@1": ComponentType(
                _sink,
                {"in": req_port},
                {},
                finish=lambda s, p: {"received": list(s or ())},
            ),
        }
        from infrarig.library.workspace import Block

        w = Workspace(extra=extra)
        src_kv = w.pool("src_kv", "page", 64)
        dst_kv = w.pool("dst_kv", "page", 64)
        be = w.flow("be", "B/ns", 100)
        rdma = w.flow("rdma", "B/ns", 1000)
        plan = [
            ["e1", 64, 16, "", 10, 0, 0],
            ["e2", 64, 16, "", 10, 0, 0],
            ["e3", 64, 16, "", 10, 0, 0],
            ["e4", 64, 16, "", 10, 0, 0],
        ]
        esc = w.add(
            "esc",
            qos_escalation_controller(
                be,
                source_id="mon",
                metric_key="tpot",
                interval_ns=10,
                horizon_ns=60,
                nominal_capacity=100,
                min_capacity=20,
                high_watermark=100,
                low_watermark=80,
                suppress_bps=5000,
                restore_bps=2500,
                escalate_after_ticks=2,
                escalate_cooldown_ticks=cooldown,
                migration_plan=plan,
            ),
        )
        mig = w.add("mig", live_kv_migrator(src_kv, dst_kv, link=rdma, src_step_ns=100))
        sink = w.add("sink", Block("req_sink@1"))
        w.connect(esc["escalate"], mig["arrive"])
        w.connect(mig["handoff"], sink["in"])
        w.connect(mig["fallback"], sink["in"])

        # t=0 (tick 0): None -> streak 0
        # t=10 (tick 1): 100 (equal to high_watermark -> NOT breach!) -> streak 0
        # t=20 (tick 2): 120 -> streak 1
        # t=30 (tick 3): 120 -> streak 2 -> FIRE #1 (tick 3)
        # t=40 (tick 4): 120 (lagged telemetry) -> streak 3 -> K=0 fires, K=2 suppressed
        # t=50 (tick 5): 120 -> streak 4 -> K=0 fires, K=2 suppressed
        # t=60 (tick 6): 120 -> streak 5 -> K=0 fires, K=2 FIRE #2 (tick 3+2+1=6!)
        w.observe("mon", "tpot", 100, sampled_at=5, delivered_at=5, version=1)
        w.observe("mon", "tpot", 120, sampled_at=15, delivered_at=15, version=2)
        w.send(0, esc["control"], "start")
        res = _run_dual(w.compile(), extra)
        return res["report"]["actor_reports"]["esc"]

    r0 = run_esc(0)
    r2 = run_esc(2)
    assert r0["escalation_ticks"] == [3, 4, 5, 6]
    assert r0["escalations_emitted"] == 4
    assert r2["escalation_ticks"] == [3, 6]
    assert r2["escalations_emitted"] == 2
    assert r2["remaining_plan"] == 2


def _build_xpyd_workspace(*, num_p=1, num_d=1, d_shared_prefix_caching=False, page_size=256,
                          d_prefix_max_tokens=0, d_cache_capacity_pages=0, xfer_bw=1000,
                          xfer_alpha_ns=50, p_step_ns=10, d_step_ns=5, d_policy="least_inflight",
                          affinity_max_load_skew=2, ttft_slo_ns=0, tpot_slo_ns=0):
    batch_port = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    step_done_port = Port("step_done@1", "batch_id,status")

    def make_fixed_op(step_ns):
        def op(ctx):
            from infrarig.core.events import Emit, Finished, Fixed, Message, Start

            def react(state, event, view):
                if isinstance(event, Message) and event.port == "work":
                    bid = event.payload[0]
                    return bid, (Start(f"{ctx.actor}:{bid}", Fixed(step_ns)),)
                if isinstance(event, Finished):
                    return None, (Emit("done", (state, "ok")),)
                raise RuntimeError(event)

            return react

        return op

    extra = {
        **_extra_v05b_types(),
        "p_stub@1": ComponentType(make_fixed_op(p_step_ns), {"work": batch_port}, {"done": step_done_port}),
        "d_stub@1": ComponentType(make_fixed_op(d_step_ns), {"work": batch_port}, {"done": step_done_port}),
    }
    from infrarig.library.workspace import Block

    w = Workspace(extra=extra)
    tx = w.flow("tx", "B/ns", xfer_bw)
    fab = w.flow("fab", "B/ns", xfer_bw)
    rx = w.flow("rx", "B/ns", xfer_bw)

    wl = w.add("wl", request_source())
    router = w.add(
        "router",
        pd_router(
            num_p=num_p,
            num_d=num_d,
            d_policy=d_policy,
            affinity_max_load_skew=affinity_max_load_skew,
            d_shared_prefix_caching=d_shared_prefix_caching,
            page_size=page_size,
            d_prefix_max_tokens=d_prefix_max_tokens,
            d_cache_capacity_pages=d_cache_capacity_pages,
            ttft_slo_ns=ttft_slo_ns,
            tpot_slo_ns=tpot_slo_ns,
        ),
    )
    w.connect(wl["send"], router["arrive"])
    w.connect(router["completed"], wl["done"])

    for i in range(num_p):
        p_kv = w.pool(f"p_kv_{i}", "page", 2048)
        pe = w.add(f"pe_{i}", pd_prefill_endpoint(i))
        pb = w.add(f"pb_{i}", serving_batcher(p_kv, max_num_batched_tokens=200000, max_num_seqs=8, page_size=page_size))
        po = w.add(f"po_{i}", Block("p_stub@1"))
        w.connect(router["p_dispatch"], pe["dispatch"])
        w.connect(pe["to_batcher"], pb["arrive"])
        w.connect(pb["dispatch"], po["work"])
        w.connect(po["done"], pb["step_done"])
        w.connect(pb["completed"], pe["batcher_done"])
        w.connect(pe["done"], router["p_done"])

    for j in range(num_d):
        d_kv = w.pool(f"d_kv_{j}", "page", 4096)
        d_l2 = w.pool(f"d_l2_{j}", "page", 4096)
        d_pcie = w.flow(f"d_pcie_{j}", "B/ns", 10000)
        de = w.add(f"de_{j}", pd_decode_endpoint(j))
        kvx = w.add(
            f"kvx_{j}",
            kv_transfer(kv_pool=d_kv, tx=tx, fabric=fab, rx=rx, bytes_per_page=page_size * 10, alpha_ns=xfer_alpha_ns),
        )
        if d_shared_prefix_caching:
            rc = w.add(f"rc_{j}", radix_prefix_cache(d_kv, d_l2, d_pcie))
            db = w.add(
                f"db_{j}",
                cached_serving_batcher(
                    d_kv,
                    max_num_batched_tokens=200000,
                    max_num_seqs=8,
                    page_size=page_size,
                    assume_prefilled=True,
                ),
            )
            w.connect(db["cache_req"], rc["request"])
            w.connect(rc["result"], db["cache_res"])
        else:
            db = w.add(
                f"db_{j}",
                serving_batcher(
                    d_kv,
                    max_num_batched_tokens=200000,
                    max_num_seqs=8,
                    page_size=page_size,
                    assume_prefilled=True,
                ),
            )
        do = w.add(f"do_{j}", Block("d_stub@1"))
        w.connect(router["d_dispatch"], de["dispatch"])
        w.connect(de["to_xfer"], kvx["work"])
        w.connect(kvx["done"], de["xfer_done"])
        w.connect(de["to_batcher"], db["arrive"])
        w.connect(db["dispatch"], do["work"])
        w.connect(do["done"], db["step_done"])
        w.connect(db["completed"], de["batcher_done"])
        w.connect(de["done"], router["d_done"])

    return w, wl, extra


def test_pd_router_single_token_bypasses_decode_and_kv_transfer():
    """Review Focus #4: orig_max_new_tokens == 1 completes at t_p_done without touching D or kv_transfer."""
    w, wl, extra = _build_xpyd_workspace(xfer_alpha_ns=500, p_step_ns=12, d_step_ns=5)
    w.send(0, wl["arrive"], ("p_only", 1024, 1, "", 10, 0))
    res = _run_dual(w.compile(), extra)
    rrep = res["report"]["actor_reports"]["router"]
    assert rrep["single_token_bypasses"] == 1
    assert rrep["total_xfer_bytes"] == 0
    rec = rrep["requests"]["p_only"]
    assert rec["prefill_only_ttft_ns"] == Fraction(12)
    assert rec["kv_handoff_ns"] == Fraction(0)
    assert rec["e2e_ttft_ns"] == Fraction(12)
    assert rec["completed_ns"] == Fraction(12)
    assert rec["d_idx"] is None


def test_pd_router_shared_prefix_partial_suffix_and_lru_eviction():
    """Review Focus #5: 90% shared prefix transfers exact 10% suffix (never 0 B) and evicts under LRU."""
    # Case A: hierarchical '/' '#pages' keys (102400 tok = 400 pages @ 256 tok/page; 360 shared + 40 suffix).
    w1, wl1, extra1 = _build_xpyd_workspace(
        d_shared_prefix_caching=True,
        page_size=256,
        d_cache_capacity_pages=500,
        xfer_bw=1024,
        xfer_alpha_ns=0,
        p_step_ns=10,
        d_step_ns=5,
        ttft_slo_ns=100000,
        tpot_slo_ns=10,
    )
    w1.send(0, wl1["arrive"], ("r1", 102400, 3, "doc90k#360/q1#40", 1, 0))
    w1.send(500, wl1["arrive"], ("r2", 102400, 3, "doc90k#360/q2#40", 1, 0))
    # Unrelated 340-page prompt evicts doc90k#360 (400 + 40 + 340 = 780 > 500).
    w1.send(1000, wl1["arrive"], ("r3", 87040, 3, "other#300/x#40", 1, 0))
    w1.send(1500, wl1["arrive"], ("r4", 102400, 3, "doc90k#360/q3#40", 1, 0))
    res1 = _run_dual(w1.compile(), extra1)
    reqs1 = res1["report"]["actor_reports"]["router"]["requests"]
    assert reqs1["r1"]["xfer_bytes"] == 102400
    assert reqs1["r2"]["xfer_bytes"] == 10240
    assert reqs1["r2"]["matched_prefix_tokens"] == 92160
    assert reqs1["r2"]["kv_handoff_ns"] == Fraction(10240, 1024)
    assert reqs1["r2"]["e2e_ttft_ns"] == Fraction(20)
    assert reqs1["r2"]["decode_tpot_ns"] == Fraction(5)
    assert reqs1["r4"]["xfer_bytes"] == 102400  # evicted by r3!
    assert res1["report"]["actor_reports"]["router"]["goodput_requests"] == 4
    assert res1["report"]["actor_reports"]["router"]["goodput_pct"] == Fraction(100)

    # Case B: flat prefix key with d_prefix_max_tokens=92160 and bounded LRU capacity 500 pages.
    w2, wl2, extra2 = _build_xpyd_workspace(
        d_shared_prefix_caching=True,
        page_size=256,
        d_prefix_max_tokens=92160,
        d_cache_capacity_pages=500,
        xfer_bw=1024,
        xfer_alpha_ns=0,
        p_step_ns=10,
        d_step_ns=5,
    )
    w2.send(0, wl2["arrive"], ("f1", 102400, 2, "docA", 1, 0))
    w2.send(500, wl2["arrive"], ("f2", 102400, 2, "docA", 1, 0))
    w2.send(1000, wl2["arrive"], ("f3", 102400, 2, "docB", 1, 0))
    w2.send(1500, wl2["arrive"], ("f4", 102400, 2, "docA", 1, 0))
    res2 = _run_dual(w2.compile(), extra2)
    reqs2 = res2["report"]["actor_reports"]["router"]["requests"]
    assert reqs2["f1"]["xfer_bytes"] == 102400
    assert reqs2["f2"]["xfer_bytes"] == 10240
    assert reqs2["f2"]["matched_prefix_tokens"] == 92160
    assert reqs2["f4"]["xfer_bytes"] == 102400  # evicted by docB!

    # Default omission check on pd_router Block.params
    rb_def = pd_router(num_p=1, num_d=2)
    for k in (
        "affinity_max_load_skew",
        "page_size",
        "d_prefix_max_tokens",
        "d_cache_capacity_pages",
        "ttft_slo_ns",
        "tpot_slo_ns",
    ):
        assert k not in rb_def.params


def test_pd_router_prefix_affinity_crc32_and_skew_overflow():
    """Deterministic zlib.crc32 prefix affinity routes same root to same D until skew overflows."""
    import zlib

    w, wl, extra = _build_xpyd_workspace(
        num_p=1,
        num_d=2,
        d_policy="prefix_affinity",
        affinity_max_load_skew=1,
        xfer_alpha_ns=0,
        xfer_bw=100000,
        p_step_ns=1,
        d_step_ns=100,
    )
    key = "tenantA/session1"
    target = zlib.crc32(b"tenantA") % 2
    other = 1 - target
    # 3 concurrent requests with same root arriving before D finishes:
    # req1: inflight (0,0) -> target (inflight becomes target=1, other=0)
    # req2: inflight target=1 <= min(0)+1 -> target (inflight becomes target=2, other=0)
    # req3: inflight target=2 > min(0)+1 -> OVERFLOW to other!
    for idx in range(3):
        w.send(0, wl["arrive"], (f"a{idx}", 64, 4, key, 1, 0))
    res = _run_dual(w.compile(), extra)
    reqs = res["report"]["actor_reports"]["router"]["requests"]
    assert reqs["a0"]["d_idx"] == target
    assert reqs["a1"]["d_idx"] == target
    assert reqs["a2"]["d_idx"] == other


def test_v05b_catalog_62_blocks_param_specs_and_json_roundtrip(tmp_path):
    """Built-in catalog exposes 62 blocks with complete param_specs and JSON-only replay."""
    from infrarig import Model
    from infrarig.library import describe, replay

    desc = describe()
    assert len(desc) == 62
    for name in (
        "live_kv_migrator@1",
        "qos_escalation_controller@1",
        "pd_router@1",
        "pd_prefill_endpoint@1",
        "pd_decode_endpoint@1",
    ):
        assert desc[name]["layer"] == "cluster"
        assert set(desc[name]["needs"]) <= set(desc[name]["param_specs"])
    assert desc["migration_driver@1"]["layer"] == "workload"
    assert "assume_prefilled" in desc["serving_batcher@1"]["param_specs"]
    assert "straggler_factor" in desc["grouped_moe_op@1"]["param_specs"]
    assert "protocol_steps" in desc["all_reduce@1"]["param_specs"]
    assert "straggler_factor" in desc["hier_collective@1"]["param_specs"]

    w = Workspace()
    src_pool = w.pool("src_kv", "page", 64)
    dst_pool = w.pool("dst_kv", "page", 64)
    nic = w.flow("rdma", "B/ns", 100)
    drv = w.add("drv", migration_driver())
    mig = w.add(
        "mig",
        live_kv_migrator(
            src_pool,
            dst_pool,
            link=nic,
            page_size=16,
            src_step_ns=100,
            max_precopy_rounds=2,
            stop_copy_threshold_pages=2,
        ),
    )
    w.connect(drv["send"], mig["arrive"])
    w.connect(mig["handoff"], drv["handoff"])
    w.connect(mig["fallback"], drv["fallback"])
    w.send(0, drv["arrive"], ("m0", 64, 4, "", 100, 0, 0))
    model = w.compile()
    path = tmp_path / "v05b_mig.json"
    model.save(path)
    reloaded = Model.load(path)
    assert reloaded.sha256 == model.sha256
    rep = replay(reloaded)
    assert rep["actor_reports"]["mig"]["committed_migrations"] == 1
    assert list(rep["actor_reports"]["drv"]["handoffs"]) == ["m0"]

