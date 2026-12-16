"""Tests for Batch 3 collective blocks, DeepEP SM contention (E-04) and PD KV transfer (E-05)."""

import json
import subprocess
import sys
from fractions import Fraction

import pytest

from infragym import Model
from infragym.core.schedulers import HeapScheduler, SimPyScheduler
from infragym.library import GPU, NodeSpec, TokenBatch, Workspace, describe, device, node, replay
from infragym.library.blocks import (
    all_reduce,
    all_reduce_compute,
    barrier,
    comm_driver,
    expert_stage,
    kv_transfer,
    loopback,
    operator_source,
    rate_control,
    rdma_compute_path,
    roofline_op,
    topk_router,
)


def test_catalog_exposes_batch3_collective_and_transfer_blocks():
    catalog = describe()
    assert {
        "comm_driver@1",
        "all_reduce@1",
        "all_reduce_compute@1",
        "rdma_compute_path@1",
        "kv_transfer@1",
    } <= catalog.keys()
    assert catalog["all_reduce@1"]["inputs"]["work"]["schema"] == "comm_op@1"
    assert set(catalog["all_reduce_compute@1"]["requires"]) == {"link", "compute"}
    assert set(catalog["rdma_compute_path@1"]["requires"]) == {"tx", "fabric", "rx", "compute"}
    assert set(catalog["kv_transfer@1"]["requires"]) == {"tx", "fabric", "rx", "kv_pool"}


def test_all_reduce_exact_ring_alpha_beta_and_bw_curve():
    # H100-like 8-rank Ring AllReduce: factor = 2*(8-1)/8 = 7/4.
    # link busbw = 400 B/ns, alpha = 5000 ns, bw_curve = [[64, 10], [1024, 50], [32768, 100]].
    # Op 1 (small 64 B): eff = 10% -> eff_bytes = 64*(7/4)/(1/10) = 1120 B -> xfer = 1120/400 = 14/5 ns.
    #   Total = 5000 + 14/5 = 25014/5 ns (alpha-dominated!).
    # Op 2 (large 40000 B): eff = 100% -> eff_bytes = 40000*(7/4) = 70000 B -> xfer = 70000/400 = 175 ns.
    #   Started at t=10000 -> finishes at 10000 + 5000 + 175 = 15175 ns.
    w = Workspace(stages=["alpha", "all_reduce"])
    nvlink = w.flow("nvlink", "B/ns", 400)
    drv = w.add("drv", comm_driver())
    ar = w.add(
        "ar",
        all_reduce(
            nvlink,
            ranks=8,
            algo="ring",
            alpha_ns=5000,
            bw_curve=[[64, 10], [1024, 50], [32768, 100]],
        ),
        scope="node0",
    )
    w.connect(drv["send"], ar["work"])
    w.connect(ar["done"], drv["done"])
    w.send(0, drv["arrive"], ["small", 64])
    w.send(10000, drv["arrive"], ["large", 40000])

    out = w.run()
    done = out["actor_reports"]["drv"]["completed_ns"]
    assert done["small"] == Fraction(25014, 5)
    assert done["large"] == 15175


def test_evidence_e04_sm_contention_exact_slowdown_and_tbo_reversal():
    # GPU sm = 100_000 FLOP/ns, hbm = 10_000 B/ns, link = 50 B/ns.
    # DeepEP high-throughput mode: occupies 25% SMs (25_000 FLOP/ns at 50 B/ns -> sm_flops_per_byte=500).
    # Concurrent compute (75_000_000 FLOP) + comm (50_000 B, flat algo -> takes 1000 ns at 50 B/ns):
    #   During [0, 1000], comm uses 25_000 FLOP/ns -> compute runs at exact 75_000 FLOP/ns ->
    #   completes 75_000_000 FLOP in exact 1000 ns (vs 750 ns with 0 SM contention!).
    def run_overlap(compute_fpb):
        w = Workspace(stages=["compute", "all_reduce"], overlap=["compute", "all_reduce"])
        dev = w.add("gpu0", device(GPU(compute=100_000, memory=10_000)))
        rdma = w.flow("rdma", "B/ns", 50)
        osrc = w.add("osrc", operator_source())
        op = w.add("op", roofline_op(dev.compute(), dev.memory(), stage="compute"), scope="gpu0")
        csrc = w.add("csrc", comm_driver())
        comm = w.add(
            "comm",
            all_reduce_compute(
                rdma, dev.compute(), ranks=2, algo="flat", compute_flops_per_byte=compute_fpb
            ),
            scope="gpu0",
        )
        w.connect(osrc["send"], op["work"])
        w.connect(op["done"], osrc["result"])
        w.connect(csrc["send"], comm["work"])
        w.connect(comm["done"], csrc["done"])
        w.send(0, osrc["arrive"], ["gemm", 75_000_000, 0])
        w.send(0, csrc["arrive"], ["ep", 50_000])
        return w.run()

    no_sm = run_overlap(0)
    with_sm = run_overlap(500)
    assert no_sm["actor_reports"]["osrc"]["completed_ns"]["gemm"] == 750
    assert no_sm["actor_reports"]["csrc"]["completed_ns"]["ep"] == 1000
    assert with_sm["actor_reports"]["osrc"]["completed_ns"]["gemm"] == 1000
    assert with_sm["actor_reports"]["csrc"]["completed_ns"]["ep"] == 1000
    assert with_sm["by_scope"]["gpu0"]["overlap_ns"] == 1000


def test_rdma_sm_path_integrates_into_moe_ep_and_slows_concurrent_expert_compute():
    # Two-node 2-GPU EP (1 GPU per node), two overlapping batches: b0 at t=0, b1 at t=100.
    # While b1 dispatches across RDMA using rdma_sm_path(sm_flops_per_byte=500),
    # b0's expert_stage on the same GPU shares sm and slows down compared to sm_flops_per_byte=0.
    def run_ep(compute_fpb):
        w = Workspace(stages=["dispatch", "expert_gemm", "combine"])
        spec = NodeSpec(
            devices=(GPU(compute=100_000, memory=10_000),), local=400, tx=50, rx=50, host=4
        )
        n0 = w.add("n0", node(spec))
        n1 = w.add("n1", node(spec))
        devices = [n0.devices[0], n1.devices[0]]
        owners = [n0, n1]
        fabric = w.flow("fabric", "B/ns", 100)

        router = w.add("router", topk_router(ranks=2, placement=(0, 1), top_k=1))
        d_join = w.add("d_join", barrier("dispatch", 2))
        c_join = w.add("c_join", barrier("combine", 2))
        e_join = w.add("e_join", barrier("expert_gemm", 2))

        for phase, incoming, join in (
            ("dispatch", router["routed"], d_join),
            ("combine", e_join["ready"], c_join),
        ):
            for src in (0, 1):
                for dst in (0, 1):
                    sender, receiver = (src, dst) if phase == "dispatch" else (dst, src)
                    if sender == receiver:
                        blk = loopback(phase, src, dst)
                    else:
                        blk = rdma_compute_path(
                            phase,
                            src,
                            dst,
                            tx=owners[sender].tx,
                            fabric=fabric,
                            rx=owners[receiver].rx,
                            compute=devices[sender].compute(),
                            alpha_ns=50,
                            compute_flops_per_byte=compute_fpb,
                        )
                    lane = w.add(f"{phase}_{src}_{dst}", blk, scope=f"gpu{dst}")
                    w.connect(incoming, lane["work"])
                    w.connect(lane["done"], join["ack"])

        for r in (0, 1):
            st = w.add(
                f"gpu{r}",
                expert_stage(
                    devices[r].compute("moe"),
                    devices[r].memory(),
                    rank=r,
                    flops_per_token=2_000_000,
                    weight_bytes=0,
                    streams=2,
                ),
                scope=f"gpu{r}",
            )
            w.connect(d_join["ready"], st["work"])
            w.connect(st["done"], e_join["ack"])
        w.connect(c_join["ready"], router["done"])
        w.send(0, router["arrive"], TokenBatch("b0", (10, 10), 1000).payload())
        w.send(100, router["arrive"], TokenBatch("b1", (10, 10), 1000).payload())
        return w.run()

    zero_sm = run_ep(0)
    heavy_sm = run_ep(1000)
    assert (
        heavy_sm["actor_reports"]["router"]["batches"]["b0"]["latency_ns"]
        > zero_sm["actor_reports"]["router"]["batches"]["b0"]["latency_ns"]
    )


def test_evidence_e05_kv_transfer_lease_backpressure_and_nic_degradation(tmp_path):
    # kv_pool = 2 pages (bytes_per_page = 1000). Three 2000 B KV transfers arrive at t=0.
    # Each holds 2 pages -> strictly serialized by kv_pool backpressure!
    # At t=0 rx=20 B/ns -> kv1 takes 10 ns alpha + 2000/20 = 100 ns -> finishes at 110 ns.
    # At t=120 rate_control degrades rx from 20 -> 10 B/ns while kv2 is in-flight!
    # kv2: alpha [110, 120], then at t=120 rx=10 -> 2000/10 = 200 ns -> finishes at 320 ns.
    # kv3: waits until t=320, alpha [320, 330], 2000/10 = 200 ns -> finishes at 530 ns.
    w = Workspace(stages=["alpha", "kv_transfer"])
    tx = w.flow("tx", "B/ns", 50)
    fabric = w.flow("fabric", "B/ns", 50)
    rx = w.flow("rx", "B/ns", 20)
    kv_pool = w.pool("pd_kv_buf", "page", 2)

    drv = w.add("drv", comm_driver())
    xfer = w.add(
        "xfer",
        kv_transfer(tx=tx, fabric=fabric, rx=rx, kv_pool=kv_pool, bytes_per_page=1000, alpha_ns=10),
        scope="pd_link",
    )
    ctrl = w.add("fault", rate_control(rx))
    w.connect(drv["send"], xfer["work"])
    w.connect(xfer["done"], drv["done"])
    for name in ("kv1", "kv2", "kv3"):
        w.send(0, drv["arrive"], [name, 2000])
    w.send(120, ctrl["capacity"], 10)

    model = w.compile()
    path = tmp_path / "pd_xfer.json"
    model.save(path)

    loaded = Model.load(path)
    heap_out = replay(loaded, scheduler=HeapScheduler)
    assert heap_out["actor_reports"]["drv"]["completed_ns"] == {
        "kv1": 110,
        "kv2": 320,
        "kv3": 530,
    }

    cli_out = json.loads(
        subprocess.check_output([sys.executable, "-m", "infragym", str(path)], text=True)
    )
    assert cli_out["actor_reports"]["drv"]["completed_ns"]["kv3"] == 530


def test_kv_transfer_heap_simpy_equivalence():
    pytest.importorskip("simpy")
    w = Workspace()
    tx = w.flow("tx", "B/ns", 50)
    fabric = w.flow("fabric", "B/ns", 50)
    rx = w.flow("rx", "B/ns", 20)
    kv_pool = w.pool("pd_kv_buf", "page", 2)

    drv = w.add("drv", comm_driver())
    xfer = w.add(
        "xfer",
        kv_transfer(tx=tx, fabric=fabric, rx=rx, kv_pool=kv_pool, bytes_per_page=1000, alpha_ns=10),
        scope="pd_link",
    )
    ctrl = w.add("fault", rate_control(rx))
    w.connect(drv["send"], xfer["work"])
    w.connect(xfer["done"], drv["done"])
    for name in ("kv1", "kv2", "kv3"):
        w.send(0, drv["arrive"], [name, 2000])
    w.send(120, ctrl["capacity"], 10)
    model = w.compile()
    assert replay(model, scheduler=HeapScheduler) == replay(model, scheduler=SimPyScheduler)


def test_validation_rejects_bad_comm_params_and_oversized_kv_transfer():
    w = Workspace()
    link = w.flow("link", "B/ns", 10)
    drv = w.add("drv", comm_driver())
    ar = w.add("ar", all_reduce(link, ranks=2, bw_curve=[[64, 10], [64, 50]]))
    w.connect(drv["send"], ar["work"])
    w.connect(ar["done"], drv["done"])
    with pytest.raises(ValueError, match="strictly increasing"):
        w.compile()

    w2 = Workspace()
    tx, fab, rx = w2.flow("tx", "B/ns", 10), w2.flow("fab", "B/ns", 10), w2.flow("rx", "B/ns", 10)
    pool = w2.pool("kv", "page", 1)
    d2 = w2.add("d2", comm_driver())
    x2 = w2.add("x2", kv_transfer(tx=tx, fabric=fab, rx=rx, kv_pool=pool, bytes_per_page=100))
    w2.connect(d2["send"], x2["work"])
    w2.connect(x2["done"], d2["done"])
    w2.send(0, d2["arrive"], ["huge", 500])
    with pytest.raises(RuntimeError, match="exceeds kv_pool capacity"):
        w2.run()
