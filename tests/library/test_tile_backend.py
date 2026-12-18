"""Optional integration with the pinned TileSight checkout (CPU only)."""

import json
from fractions import Fraction as F
import pytest

from infrarig.library import Workspace, replay, analytical as a

ts = pytest.importorskip("tilesight")


def test_t0b_ghz_in_hz_field_is_not_silently_accepted():
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling.program.examples import gemm_program
    from infrarig.library import tile_backend as tb

    arch = H200_SXM().set_to_microbench()
    arch.max_freq = 1.73
    with pytest.raises(ValueError, match="Hz"):
        tb.materialize(gemm_program(m=128, n=128, k=64), arch)


def test_memo_separates_clocks_and_options():
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling.program.examples import gemm_program
    from infrarig.library import tile_backend as tb

    memo = {}
    p = gemm_program(m=128, n=128, k=64)
    arch = H200_SXM().set_to_microbench()
    _, plans = tb.materialize(p, arch, memo=memo)
    _, identical = tb.materialize(p, arch, memo=memo)
    assert plans == identical and len(memo) == 1
    _, no_launch = tb.materialize(p, arch, memo=memo, options=ts.Options(kernel_launch_s=0))
    assert len(memo) == 2 and no_launch[0].launch_ns == 0
    arch.max_freq *= 0.9
    tb.materialize(p, arch, memo=memo)
    assert len(memo) == 3


def test_reject_unaudited_5090_defaults():
    from tilesight.arch.rtx5090 import RTX5090
    from tilesight.modeling.program.examples import gemm_program
    from infrarig.library import tile_backend as tb

    with pytest.raises(ValueError, match="L2"):
        tb.materialize(gemm_program(m=128, n=128, k=64), RTX5090())


def test_t0a_mixed_accumulators_need_distinct_issue_rates():
    from tilesight.arch.h200_sxm import H200_SXM
    from infrarig.library import tile_backend as tb

    arch = H200_SXM().set_to_microbench()
    half = a.ComputeSignature("tensor", "mma", "fp16", "fp16", "fp16", "fp16")
    full = a.ComputeSignature("tensor", "mma", "fp16", "fp16", "fp32", "fp16")
    peaks = {half: 400000, full: 200000}
    op, policy = tb.mma_proxy("test", [(half, 1024), (full, 1024)], peaks)
    prog = ts.Program(launches=(ts.Launch("main", ts.Sequence((op,)), (ts.WorkAxis("x", 1),)),))
    restored = ts.program_from_snapshot(json.loads(json.dumps(ts.program_to_snapshot(prog))))
    options = ts.Options(throughput_fallback=policy)
    before = ts.analyze(prog, arch, options=options)
    after = ts.analyze(restored, arch, options=options)
    assert before.input_digest == after.input_digest
    assert after.ops["main/test"].executed_flops == 4096
    assert after.launches["main"].kernel_body_s == pytest.approx(2.02752e-9, abs=1e-17)
    with pytest.raises(ts.modeling.program.UnsupportedError):
        ts.analyze(restored, arch)


@pytest.mark.parametrize(
    "split,cold,expected",
    [
        (1, 5308416, 36.706),
        (2, 2101248, 27.734),
        (4, 4202496, 23.017),
        (8, 8404992, 25.902),
        (16, 16809984, 38.930),
    ],
)
def test_t2_and_warm_reads(split, cold, expected, tmp_path):
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling.program.examples import flashmla_decode_program
    from infrarig.library import tile_backend as tb

    arch = H200_SXM().set_to_microbench()
    prog = flashmla_decode_program(
        batch=4,
        heads=128,
        kv_len=1024,
        head_group=64,
        d_qk=576,
        d_v=512,
        block_n=64,
        num_splits=split,
    )
    for warm in [False, True] if split in (4, 8) else [False]:
        hw, plans = tb.materialize(
            prog,
            arch,
            options=ts.Options(ii_mode="periodic_best"),
            warm_reads=("combine/split/load_partial", "combine/split/load_lse") if warm else (),
        )
        assert len(plans) == (1 if split == 1 else 2)
        last = plans[-1]
        assert last.evidence == "calibrated"
        assert last.details["traffic"]["ddr_read_bytes"] == (0 if warm else cold)
        if warm:
            assert last.details["traffic"]["l2_read_request_bytes"] == cold
        w = Workspace()
        actor = w.add("test", a.execution_device(hw, plans))
        for p in plans:
            w.send(0, actor["submit"], p.key)
        model = w.compile()
        model.save(tmp_path / "test.json")
        report = replay(type(model).load(tmp_path / "test.json"))
        assert report["global"]["sum_ns"]["launch"] == len(plans) * 2000
        assert float(report["simulation_end_ns"]) / 1000 == pytest.approx(expected, abs=0.001)
        assert report["simulation_end_ns"] == sum(p.phases[0].solo_ns + p.launch_ns for p in plans)


def test_t1_gemm_shards_use_single_domain_cap_and_full_grid_traffic():
    from tilesight.arch.h200_sxm import H200_SXM
    from infrarig.library import tile_backend as tb

    hw, plan = tb.tiled_gemm(
        H200_SXM().set_to_microbench(), key="proj", shape=(256, 256, 128), tile=(128, 128, 64)
    )
    assert hw.domains == 132 and plan.groups == 4
    assert plan.space["smem"] == 98304
    assert plan.phases[0].service["tensor"] == 4194304
    assert plan.details["executed_flops"] >= 16777216
    assert plan.details["traffic"]["ddr_read_bytes"] + plan.details["traffic"][
        "ddr_write_bytes"
    ] == pytest.approx(float(plan.phases[0].service["memory"] * 4))
    w = Workspace()
    gpu = w.add("test", a.execution_device(hw, [plan]))
    w.send(0, gpu["submit"], "proj")
    r = w.run()
    assert len(r["actor_reports"]["test/scheduler"]["groups"]["proj"]) == 4
    assert r["simulation_end_ns"] == F(plan.details["launch_body_ns"])
    with pytest.raises(ValueError, match="tile"):
        tb.tiled_gemm(H200_SXM(), key="tail", shape=(129, 256, 128), tile=(128, 128, 64))
