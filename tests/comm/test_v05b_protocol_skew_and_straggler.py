"""Tests for v0.5b M5b-1 (protocol steps, rank skew, ACK overhead, straggler) and M5b-2a (kv_transfer_report)."""

from __future__ import annotations

from fractions import Fraction
import importlib.util

import pytest

from infrarig.assembly import Binding, ComponentType
from infrarig.components.comm import comm_ops
from infrarig.components.operators.moe import _expected_active_experts, grouped_moe_op
from infrarig.core.events import Finished, Fixed, Message, Start
from infrarig.core.rates import Flow
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import GPU, Workspace, device
from infrarig.library.blocks.comm import (
    all_reduce,
    all_reduce_compute,
    hier_collective,
    rdma_compute_path,
)
from infrarig.library.blocks.operators import grouped_moe_op as grouped_moe_block
from infrarig.library.blocks.operators import roofline_op
from infrarig.library.blocks.workloads import comm_driver, operator_source
from typing import NamedTuple
from infrarig.library.inference import _BANDWIDTH, _COMM


class _Plan(NamedTuple):
    batch_id: str
    width: int = 1000
    traffic: tuple = ((0, 1), (0, 0))
    phase: str = "routed"
from infrarig.library.runner import replay_with_artifacts
from infrarig.library.workspace import Block


def test_protocol_steps_and_rank_skew_on_all_reduce():
    """Eager (<64 KiB) vs Rendezvous (>=64 KiB) alpha step + rank_skew_ns once when ranks > 1."""
    steps = comm_ops._validate_protocol_steps([[65536, 15000], [1048576, 40000]])
    assert comm_ops._protocol_alpha_ns(2000, steps, 0) == 2000
    assert comm_ops._protocol_alpha_ns(2000, steps, 65535) == 2000
    assert comm_ops._protocol_alpha_ns(2000, steps, 65536) == 15000
    assert comm_ops._protocol_alpha_ns(2000, steps, 200000) == 15000
    assert comm_ops._protocol_alpha_ns(2000, steps, 1048576) == 40000
    assert comm_ops._protocol_alpha_ns(2000, (), 1048576) == 2000

    for bad in (
        "not-a-list",
        [[0, 100]],
        [[64, -1]],
        [[64, 10], [64, 20]],
        [[128, 10], [64, 20]],
        [[True, 10]],
        [[64, False]],
        [[64]],
    ):
        with pytest.raises(ValueError):
            comm_ops._validate_protocol_steps(bad)

    w = Workspace()
    link = w.flow("link", "B/ns", 100)
    drv = w.add("drv", comm_driver())
    ar = w.add(
        "ar",
        all_reduce(
            link,
            ranks=4,
            algo="flat",
            alpha_ns=2000,
            protocol_steps=[[65536, 15000]],
            rank_skew_ns=3000,
        ),
    )
    w.connect(drv["send"], ar["work"])
    w.connect(ar["done"], drv["done"])
    # Small eager message: 2000 + 3000 + 1000/100 = 5010 ns.
    w.send(0, drv["arrive"], ("small", 1000))
    # Large rendezvous message: 15000 + 3000 + 65536/100 = 18655.36 ns.
    w.send(10000, drv["arrive"], ("large", 65536))
    done = w.run()["actor_reports"]["drv"]["completed_ns"]
    assert done["small"] == Fraction(5010)
    assert done["large"] == Fraction(10000) + Fraction(18000) + Fraction(65536, 100)

    # Single-rank bypass ignores protocol_steps and rank_skew_ns.
    w1 = Workspace()
    link1 = w1.flow("link", "B/ns", 100)
    drv1 = w1.add("drv", comm_driver())
    ar1 = w1.add(
        "ar",
        all_reduce(
            link1,
            ranks=1,
            algo="flat",
            alpha_ns=2000,
            protocol_steps=[[1, 15000]],
            rank_skew_ns=3000,
        ),
    )
    w1.connect(drv1["send"], ar1["work"])
    w1.connect(ar1["done"], drv1["done"])
    w1.send(0, drv1["arrive"], ("solo", 65536))
    assert w1.run()["actor_reports"]["drv"]["completed_ns"]["solo"] == Fraction(0)

    # Zero-byte zero-alpha bypass does not charge rank_skew_ns.
    w0 = Workspace()
    link0 = w0.flow("link", "B/ns", 100)
    drv0 = w0.add("drv", comm_driver())
    ar0 = w0.add("ar", all_reduce(link0, ranks=4, algo="flat", alpha_ns=0, rank_skew_ns=3000))
    w0.connect(drv0["send"], ar0["work"])
    w0.connect(ar0["done"], drv0["done"])
    w0.send(0, drv0["arrive"], ("empty", 0))
    assert w0.run()["actor_reports"]["drv"]["completed_ns"]["empty"] == Fraction(0)


def test_ack_overhead_scales_wire_only_not_compute_sms():
    """Reverse NIC ACK overhead inflates link demand only, never GPU reduction SM FLOPs."""

    def run_ar_compute(link_bw, compute_bw, fpb, ack_bps):
        w = Workspace(stages=["compute", "all_reduce"], overlap=["compute", "all_reduce"])
        dev = w.add("gpu", device(GPU(compute=compute_bw, memory=10_000)))
        link = w.flow("link", "B/ns", link_bw)
        drv = w.add("drv", comm_driver())
        ar = w.add(
            "ar",
            all_reduce_compute(
                link,
                dev.compute(),
                ranks=2,
                algo="flat",
                compute_flops_per_byte=fpb,
                ack_overhead_bps=ack_bps,
            ),
            scope="gpu",
        )
        w.connect(drv["send"], ar["work"])
        w.connect(ar["done"], drv["done"])
        w.send(0, drv["arrive"], ("op", 1000))
        return w.run()["actor_reports"]["drv"]["completed_ns"]["op"]

    # Link-bound: 1000 B @ 10 B/ns = 100 ns; with 2000 bps ACK overhead -> 120 ns.
    assert run_ar_compute(10, 1000, 50, 0) == Fraction(100)
    assert run_ar_compute(10, 1000, 50, 2000) == Fraction(120)

    # Compute-bound: 1000 B * 50 FLOP/B = 50_000 FLOP @ 1000 FLOP/ns = 50 ns (invariant!).
    assert run_ar_compute(1000, 1000, 50, 0) == Fraction(50)
    assert run_ar_compute(1000, 1000, 50, 2000) == Fraction(50)

    # Concurrent SM contention: comm uses 25 B/ns * 1000 FLOP/B = 25_000 FLOP/ns (NOT 30_000!)
    # even with ack_overhead_bps=2000 because wire link = 30 B/ns -> effective payload rate = 25 B/ns.
    w = Workspace(stages=["compute", "all_reduce"], overlap=["compute", "all_reduce"])
    dev = w.add("gpu", device(GPU(compute=100_000, memory=10_000)))
    link = w.flow("link", "B/ns", 30)  # 30 / 1.2 = 25 payload B/ns
    osrc = w.add("osrc", operator_source())
    op = w.add("op", roofline_op(dev.compute(), dev.memory(), stage="compute"), scope="gpu")
    csrc = w.add("csrc", comm_driver())
    ar = w.add(
        "ar",
        all_reduce_compute(
            link,
            dev.compute(),
            ranks=2,
            algo="flat",
            compute_flops_per_byte=1000,
            ack_overhead_bps=2000,
        ),
        scope="gpu",
    )
    w.connect(osrc["send"], op["work"])
    w.connect(op["done"], osrc["result"])
    w.connect(csrc["send"], ar["work"])
    w.connect(ar["done"], csrc["done"])
    # During [0, 1000], comm transfers 25_000 payload B (30_000 wire B) and consumes 25_000 FLOP/ns.
    # Remaining 75_000 FLOP/ns finishes 75_000_000 FLOP at exact t = 1000 ns.
    w.send(0, osrc["arrive"], ("gemm", 75_000_000, 0))
    w.send(0, csrc["arrive"], ("ep", 25_000))
    out = w.run()
    assert out["actor_reports"]["csrc"]["completed_ns"]["ep"] == Fraction(1000)
    assert out["actor_reports"]["osrc"]["completed_ns"]["gemm"] == Fraction(1000)

    # rdma_compute_path: protocol_steps + wire-only ack_overhead_bps.
    plan = _Plan("b0")
    react = comm_ops.rdma_compute_path(
        Binding(
            "p01",
            {
                "src": 0,
                "dst": 1,
                "phase": "dispatch",
                "alpha_ns": 10,
                "compute_flops_per_byte": 50,
                "protocol_steps": [[1000, 500]],
                "ack_overhead_bps": 2000,
            },
            {"tx": "tx", "fabric": "fab", "rx": "rx", "compute": "sm"},
            {},
            {},
        )
    )
    st, (s_alpha,) = react(None, Message("work", plan), None)
    assert isinstance(s_alpha, Start) and s_alpha.work == Fixed(500)
    _, (s_flow,) = react(st, Finished(s_alpha.activity_id, "COMPLETED"), None)
    assert isinstance(s_flow.work, Flow)
    assert s_flow.work.remaining == Fraction(1000)
    assert dict(s_flow.work.demands) == {
        "tx": Fraction(6, 5),
        "fab": Fraction(6, 5),
        "rx": Fraction(6, 5),
        "sm": 50,
    }
    assert s_flow.work.weight == Fraction(1, 50)


def test_hier_collective_rank_skew_applied_once_across_chunks():
    """rank_skew_ns applies once per collective op (not multiplied by chunks=K)."""

    def run_hier(
        *,
        collective="all_reduce",
        size_bytes=800,
        chunks=4,
        alpha_intra_ns=0,
        alpha_inter_ns=0,
        protocol_steps_intra=(),
        protocol_steps_inter=(),
        ack_overhead_bps=0,
        rank_skew_ns=0,
        straggler_factor=1,
        inter_traffic_scale=1,
    ):
        w = Workspace()
        intra = w.flow("nvlink", "B/ns", 100)
        inter = w.flow("ib", "B/ns", 25)
        drv = w.add("drv", comm_driver())
        hc = w.add(
            "hc",
            hier_collective(
                intra,
                inter,
                collective=collective,
                intra_ranks=4,
                inter_ranks=2,
                chunks=chunks,
                alpha_intra_ns=alpha_intra_ns,
                alpha_inter_ns=alpha_inter_ns,
                protocol_steps_intra=protocol_steps_intra,
                protocol_steps_inter=protocol_steps_inter,
                ack_overhead_bps=ack_overhead_bps,
                rank_skew_ns=rank_skew_ns,
                straggler_factor=straggler_factor,
                inter_traffic_scale=inter_traffic_scale,
            ),
        )
        w.connect(drv["send"], hc["work"])
        w.connect(hc["done"], drv["done"])
        w.send(0, drv["arrive"], ("op0", size_bytes))
        model = w.compile()
        return model, replay_with_artifacts(model)["report"]["actor_reports"]["drv"]["completed_ns"]["op0"]

    _, t_no_skew = run_hier(chunks=4, alpha_intra_ns=200, rank_skew_ns=0)
    _, t_skew = run_hier(chunks=4, alpha_intra_ns=200, rank_skew_ns=1000)
    # Must add 1000 ns ONCE, not 4000 ns.
    assert t_skew == t_no_skew + Fraction(1000)

    # Single-chunk exact math with straggler_factor="3/2", inter_traffic_scale="1/2", ack=2500 bps (1.25x):
    # S=800, intra=4, inter=2 -> RS=600, inter_AR=200, AG=600.
    # straggler 3/2: RS=900, inter_AR=300, AG=900.
    # inter_traffic_scale 1/2: inter_AR=150.
    # ack 1.25x: intra = (900+900)*1.25/100 = 22.5 ns; inter = 150*1.25/25 = 7.5 ns. Total = 30 ns.
    m_full, t_full = run_hier(
        chunks=1,
        straggler_factor="3/2",
        inter_traffic_scale="1/2",
        ack_overhead_bps=2500,
    )
    assert t_full == Fraction(30)
    if importlib.util.find_spec("simpy") is not None:
        assert replay_with_artifacts(m_full, scheduler=SimPyScheduler)["result"].now == t_full

    # inter_traffic_scale=0 with alpha_inter_ns=0 bypasses inter phase completely.
    # Only intra RS (600/100=6) + AG (600/100=6) = 12 ns.
    _, t_local = run_hier(chunks=1, inter_traffic_scale=0, alpha_inter_ns=0)
    assert t_local == Fraction(12)

    # protocol_steps_inter lookup uses ceil(S / (K * N_intra)) for all_reduce (800/(1*4)=200)
    # and ceil(S / K) for all_to_all (800/1=800).
    _, t_ar_step = run_hier(
        chunks=1,
        protocol_steps_inter=[[200, 100], [500, 900]],
    )
    # Base 20 ns + 100 ns inter step = 120 ns.
    assert t_ar_step == Fraction(120)

    _, t_a2a_step = run_hier(
        collective="all_to_all",
        chunks=1,
        protocol_steps_inter=[[200, 100], [500, 900]],
    )
    # all_to_all intra = 800 * 3/8 / 100 = 3 ns; inter = 800 * 4/8 / 25 = 16 ns; step @ 800 = 900 ns.
    assert t_a2a_step == Fraction(919)

    # Reject invalid parameters.
    for kwargs in (
        {"straggler_factor": "1/2"},
        {"inter_traffic_scale": "5/2"},
        {"ack_overhead_bps": 10001},
        {"rank_skew_ns": -1},
    ):
        with pytest.raises(ValueError):
            run_hier(**kwargs)


def test_grouped_moe_straggler_factor_scales_routed_only():
    """straggler_factor scales routed expert FLOPs/activations only; shared expert stays 1x."""

    def eval_flow(tokens, straggler_factor=1, shared_inter=512, calib_points=()):
        params = {
            "hidden_size": 1024,
            "moe_intermediate_size": 256,
            "num_experts": 8,
            "top_k": 2,
            "shared_intermediate_size": shared_inter,
            "matrices_per_expert": 3,
            "layers": 1,
            "weight_bits": 16,
            "act_bits": 16,
            "routing_skew_bps": 0,
            "precision_mult": 1,
            "mfu_bps": 10_000,
            "mbu_bps": 10_000,
            "streams": 1,
            "stage": "moe",
        }
        if straggler_factor != 1:
            params["straggler_factor"] = straggler_factor
        if calib_points:
            params["calib_points"] = [list(r) for r in calib_points]
            params["calib_ref_compute_rate"] = 1_000_000
            params["calib_ref_memory_rate"] = 1_000
        react = grouped_moe_op(
            Binding("moe", params, {"compute": "c", "memory": "m"}, {}, {})
        )

        class _View:
            actor = "moe"

        _, (start,) = react(None, Message("work", ("b0", tokens, 0, 0, 1, tokens)), _View())
        assert isinstance(start.work, Flow)
        return start.work

    f1 = eval_flow(10, straggler_factor=1, shared_inter=512)
    f_strag = eval_flow(10, straggler_factor="3/2", shared_inter=512)
    # Routed FLOPs for T=10, K=2, I_moe=256: 3*2*1024*(10*2*256) = 31_457_280
    # Shared FLOPs for T=10, I_shared=512:   3*2*1024*(10*512)   = 31_457_280
    # Total @ 1x = 62_914_560; @ 3/2x = 1.5*routed + 1.0*shared = 78_643_200.
    assert f1.remaining == Fraction(62_914_560)
    assert f_strag.remaining == Fraction(78_643_200)

    # T <= 1 guard on _expected_active_experts and fractional T_routed clamp E_active <= T_routed * K.
    assert _expected_active_experts(8, 2, Fraction(1, 2), 0) == Fraction(2)
    f_t1 = eval_flow(1, straggler_factor="3/2", shared_inter=0)
    # Weight bytes must reflect E_active <= T_routed * K = 3 (with H=1024, I=256, M=3, 2 B/elem):
    # W_bytes <= 3 * 1024 * 3 * 256 * 2 = 4_718_592; A_routed = 3 * 1.5 * 2 * (1024+256) * 2 = 23_040.
    mem_bytes = f_t1.remaining * dict(f_t1.demands)["m"]
    assert mem_bytes <= Fraction(4_718_592 + 23_040)

    # 1D calib_points anchors at T_routed (shared_inter=0, T=10, strag=2 -> T_routed=20 -> 7777 ns).
    f_cal = eval_flow(10, straggler_factor=2, shared_inter=0, calib_points=[(20, 7777)])
    t_c = f_cal.remaining / 1_000_000
    t_m = (f_cal.remaining * dict(f_cal.demands)["m"]) / 1_000
    assert max(t_c, t_m) == Fraction(7777)

    # Default optional params omitted from Block.params for frozen Model JSON SHA-256 invariance.
    assert set(all_reduce("link", ranks=2).params) == {"ranks", "algo", "alpha_ns", "bw_curve", "stage"}
    assert set(all_reduce_compute("link", "c", ranks=2, compute_flops_per_byte=10).params) == {
        "ranks", "algo", "alpha_ns", "bw_curve", "stage", "compute_flops_per_byte",
    }
    assert set(rdma_compute_path("dispatch", 0, 1, tx="a", fabric="b", rx="c", compute="s").params) == {
        "src", "dst", "phase", "alpha_ns", "compute_flops_per_byte",
    }
    assert set(hier_collective("in", "ex").params) == {
        "collective", "intra_ranks", "inter_ranks", "chunks",
        "alpha_intra_ns", "alpha_inter_ns", "bw_curve_intra", "bw_curve_inter", "stage",
    }
    assert set(
        grouped_moe_block("c", "m", hidden_size=64, moe_intermediate_size=32, num_experts=4, top_k=2).params
    ) == {
        "hidden_size", "moe_intermediate_size", "num_experts", "top_k",
        "shared_intermediate_size", "matrices_per_expert", "layers",
        "weight_bits", "act_bits", "routing_skew_bps", "precision_mult",
        "mfu_bps", "mbu_bps", "streams", "stage",
    }

    # Invalid straggler_factor values rejected.
    for bad in ("1/2", 0, False, 1.5, -2):
        with pytest.raises(ValueError):
            eval_flow(4, straggler_factor=bad)


def test_kv_transfer_report_splits_prealloc_and_transfer_queues():
    """kv_transfer_report splits prealloc_wait_ns (pool queue) from transfer_ns (alpha + RDMA)."""
    # Empty state report.
    assert comm_ops.kv_transfer_report(None, {}) == {
        "completed_ops": 0,
        "total_bytes": 0,
        "total_prealloc_wait_ns": Fraction(0),
        "max_prealloc_wait_ns": Fraction(0),
        "total_transfer_ns": Fraction(0),
        "max_transfer_ns": Fraction(0),
        "peak_prealloc_queue": 0,
        "peak_transfer_queue": 0,
        "ops": {},
    }

    extra = {
        "kv_transfer_v05b@1": ComponentType(
            comm_ops.kv_transfer,
            {"work": _COMM},
            {"done": _COMM},
            {"tx": _BANDWIDTH, "fabric": _BANDWIDTH, "rx": _BANDWIDTH, "kv_pool": ("pool", "page")},
            ("transfer",),
            finish=comm_ops.kv_transfer_report,
        )
    }
    w = Workspace(extra=extra)
    tx = w.flow("tx", "B/ns", 100)
    fab = w.flow("fab", "B/ns", 100)
    rx = w.flow("rx", "B/ns", 100)
    pool = w.pool("kv", "page", 64)
    drv = w.add("drv", comm_driver())
    xfer = w.add(
        "xfer",
        Block(
            "kv_transfer_v05b@1",
            {"bytes_per_page": 1000, "alpha_ns": 100, "stage": "kv_transfer"},
            {"tx": tx, "fabric": fab, "rx": rx, "kv_pool": pool},
        ),
    )
    w.connect(drv["send"], xfer["work"])
    w.connect(xfer["done"], drv["done"])
    # Three 32-page (32000 B) transfers at t=0 on a 64-page pool:
    # - op1 & op2 admitted immediately (peak_transfer_queue == 2), share 100 B/ns -> 50 B/ns each:
    #   alpha=100 ns + 32000/50=640 ns -> transfer_ns=740 ns each, done at t=740.
    # - op3 waits in prealloc_queue (peak_prealloc_queue == 1) until t=740:
    #   prealloc_wait_ns=740 ns, then solo alpha=100 ns + 32000/100=320 ns -> transfer_ns=420 ns, done at t=1160.
    # - op4 arrives AFTER actor drains (t=2000) to verify drained state keeps attempts & metrics.
    for oid in ("op1", "op2", "op3"):
        w.send(0, drv["arrive"], (oid, 32000))
    w.send(2000, drv["arrive"], ("op4", 10000))

    from infrarig.library.catalog import components as builtin_components

    model = w.compile()
    registry = {**builtin_components(), **extra}
    sim_heap = model.build(registry, scheduler=HeapScheduler)
    res_heap = sim_heap.run()
    assert res_heap.reason == "Completed"
    rpt = comm_ops.kv_transfer_report(res_heap.states["xfer"], {})
    assert rpt["completed_ops"] == 4
    assert rpt["total_bytes"] == 106000
    assert rpt["peak_prealloc_queue"] == 1
    assert rpt["peak_transfer_queue"] == 2
    assert rpt["max_prealloc_wait_ns"] == Fraction(740)
    assert rpt["total_prealloc_wait_ns"] == Fraction(740)
    assert rpt["max_transfer_ns"] == Fraction(740)
    assert rpt["total_transfer_ns"] == Fraction(740 + 740 + 420 + 200)
    assert rpt["ops"]["op1"] == {
        "bytes": 32000,
        "pages": 32,
        "prealloc_wait_ns": Fraction(0),
        "transfer_ns": Fraction(740),
    }
    assert rpt["ops"]["op3"] == {
        "bytes": 32000,
        "pages": 32,
        "prealloc_wait_ns": Fraction(740),
        "transfer_ns": Fraction(420),
    }
    assert rpt["ops"]["op4"] == {
        "bytes": 10000,
        "pages": 10,
        "prealloc_wait_ns": Fraction(0),
        "transfer_ns": Fraction(200),
    }

    if importlib.util.find_spec("simpy") is not None:
        sim_sp = model.build(registry, scheduler=SimPyScheduler)
        res_sp = sim_sp.run()
        assert res_sp.reason == "Completed"
        assert comm_ops.kv_transfer_report(res_sp.states["xfer"], {}) == rpt

    # Non-drained state must raise RuntimeError in kv_transfer_report.
    react = comm_ops.kv_transfer(
        __import__("infrarig.assembly", fromlist=["Binding"]).Binding(
            "x",
            {"bytes_per_page": 1000, "alpha_ns": 100, "stage": "kv_transfer"},
            {"tx": "tx", "fabric": "fab", "rx": "rx", "kv_pool": "kv"},
            {},
            {},
        )
    )

    class _FakePool:
        capacity = 64

    class _FakeView:
        now = Fraction(0)

        def pool(self, name):
            return _FakePool()

    undrained, _ = react(None, Message("work", ("op_hang", 1000)), _FakeView())
    with pytest.raises(RuntimeError):
        comm_ops.kv_transfer_report(undrained, {})
