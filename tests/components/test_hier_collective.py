"""Unit and integration tests for 2D hier_collective@1 (ASTRA-sim chunk pipelining)."""

from fractions import Fraction
import importlib.util

import pytest

from infrarig import Model, SimPyScheduler
from infrarig.library import Workspace
from infrarig.library.blocks.comm import hier_collective
from infrarig.library.blocks.workloads import comm_driver
from infrarig.library.runner import replay_with_artifacts


def _run_hier(
    *,
    collective,
    size_bytes,
    intra_bw,
    inter_bw,
    intra_ranks=4,
    inter_ranks=2,
    chunks=1,
    alpha_intra_ns=0,
    alpha_inter_ns=0,
    bw_curve_intra=(),
    bw_curve_inter=(),
    inter_sharing="shared",
    inter_curve=(),
):
    w = Workspace()
    intra = w.flow("nvlink", "B/ns", intra_bw)
    inter = w.flow("ib", "B/ns", inter_bw, sharing=inter_sharing, concurrency_curve=inter_curve)
    drv = w.add("drv", comm_driver())
    hc = w.add(
        "hc",
        hier_collective(
            intra,
            inter,
            collective=collective,
            intra_ranks=intra_ranks,
            inter_ranks=inter_ranks,
            chunks=chunks,
            alpha_intra_ns=alpha_intra_ns,
            alpha_inter_ns=alpha_inter_ns,
            bw_curve_intra=bw_curve_intra,
            bw_curve_inter=bw_curve_inter,
        ),
    )
    w.connect(drv["send"], hc["work"])
    w.connect(hc["done"], drv["done"])
    w.send(0, drv["arrive"], ("op0", size_bytes))
    model = w.compile()
    return model, replay_with_artifacts(model)


def test_2d_all_reduce_single_chunk_exact_rs_ar_ag():
    """Single chunk 2D AllReduce (4x2 ranks): RS(nvlink) + AR(ib) + AG(nvlink) exact sum."""
    # S = 800 B, intra_ranks=4 (NVLink 100 B/ns), inter_ranks=2 (IB 25 B/ns):
    # Phase 0 (intra RS): 800 * 3/4 = 600 B @ 100 B/ns = 6 ns
    # Phase 1 (inter AR): (800/4) * 2*(1/2) = 200 B @ 25 B/ns = 8 ns
    # Phase 2 (intra AG): 800 * 3/4 = 600 B @ 100 B/ns = 6 ns
    # Total = 20 ns.
    _, res = _run_hier(
        collective="all_reduce",
        size_bytes=800,
        intra_bw=100,
        inter_bw=25,
        intra_ranks=4,
        inter_ranks=2,
        chunks=1,
    )
    assert res["report"]["actor_reports"]["drv"]["completed_ns"]["op0"] == Fraction(20)


def test_2d_all_reduce_chunk_pipelining_speeds_up_over_single_chunk():
    """Pipelining into 4 chunks overlaps intra_up/inter/intra_down and strictly cuts latency."""
    _, r1 = _run_hier(
        collective="all_reduce",
        size_bytes=800,
        intra_bw=100,
        inter_bw=25,
        intra_ranks=4,
        inter_ranks=2,
        chunks=1,
    )
    model4, r4 = _run_hier(
        collective="all_reduce",
        size_bytes=800,
        intra_bw=100,
        inter_bw=25,
        intra_ranks=4,
        inter_ranks=2,
        chunks=4,
    )
    t1 = r1["report"]["actor_reports"]["drv"]["completed_ns"]["op0"]
    t4 = r4["report"]["actor_reports"]["drv"]["completed_ns"]["op0"]
    # Lower bound on intra_link alone is 12 ns (6+6); inter_link alone is 8 ns;
    # pipelined 4 chunks overlaps inter behind intra so t4 < t1 and t4 >= 12 ns.
    assert Fraction(12) <= t4 < t1
    if importlib.util.find_spec("simpy") is not None:
        r4_simpy = replay_with_artifacts(model4, scheduler=SimPyScheduler)
        assert r4_simpy["result"].now == r4["result"].now


def test_2d_reduce_scatter_plus_all_gather_matches_all_reduce_volume():
    """For 1 chunk with zero alpha, RS + AG on (4x2) equals exact 2D AllReduce traffic."""
    # RS: intra 600/100 = 6 ns, inter (200 * 1/2)/25 = 4 ns -> 10 ns.
    # AG: inter (200 * 1/2)/25 = 4 ns, intra 600/100 = 6 ns -> 10 ns.
    # RS + AG = 20 ns == 2D AllReduce!
    _, rs = _run_hier(
        collective="reduce_scatter",
        size_bytes=800,
        intra_bw=100,
        inter_bw=25,
        intra_ranks=4,
        inter_ranks=2,
        chunks=1,
    )
    _, ag = _run_hier(
        collective="all_gather",
        size_bytes=800,
        intra_bw=100,
        inter_bw=25,
        intra_ranks=4,
        inter_ranks=2,
        chunks=1,
    )
    assert rs["report"]["actor_reports"]["drv"]["completed_ns"]["op0"] == Fraction(10)
    assert ag["report"]["actor_reports"]["drv"]["completed_ns"]["op0"] == Fraction(10)


def test_2d_all_to_all_exact_split_and_bw_curve_and_json_roundtrip(tmp_path):
    """MoE EP 2D All-to-All splits intra (N_in-1)/N_tot and inter (N_tot-N_in)/N_tot."""
    # S = 800 B, intra=4, inter=2 -> N_tot=8:
    # intra = 800 * 3/8 = 300 B @ 100 B/ns (50% eff -> 600 eff B) = 6 ns + 1 ns alpha = 7 ns
    # inter = 800 * 4/8 = 400 B @ 50 B/ns (100% eff) = 8 ns + 2 ns alpha = 10 ns
    # Total = 17 ns.
    model, res = _run_hier(
        collective="all_to_all",
        size_bytes=800,
        intra_bw=100,
        inter_bw=50,
        intra_ranks=4,
        inter_ranks=2,
        chunks=1,
        alpha_intra_ns=1,
        alpha_inter_ns=2,
        bw_curve_intra=((0, 50),),
    )
    assert res["report"]["actor_reports"]["drv"]["completed_ns"]["op0"] == Fraction(17)
    out = tmp_path / "hier_a2a.json"
    model.save(out)
    reloaded = Model.load(out)
    assert reloaded.sha256 == model.sha256
    assert replay_with_artifacts(reloaded)["result"].now == Fraction(17)


def test_hier_collective_single_rank_zero_cost_and_validation():
    _, res = _run_hier(
        collective="all_reduce",
        size_bytes=1024,
        intra_bw=100,
        inter_bw=50,
        intra_ranks=1,
        inter_ranks=1,
    )
    assert res["report"]["actor_reports"]["drv"]["completed_ns"]["op0"] == Fraction(0)

    w = Workspace()
    a = w.flow("a", "B/ns", 100)
    b = w.flow("b", "B/ns", 50)
    drv = w.add("drv", comm_driver())
    hc = w.add("hc", hier_collective(a, b, collective="bad_op"))
    w.connect(drv["send"], hc["work"])
    w.connect(hc["done"], drv["done"])
    with pytest.raises(ValueError):
        w.compile()
