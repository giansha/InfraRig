"""T5 retrospective evidence, operating regimes and ablation checks."""

import json
import pytest
from pathlib import Path
from experiments.qwen.pv import predict
from experiments.qwen.pv_study import study


@pytest.mark.parametrize("mode", ["fp16", "fp4"])
def test_t5_private_mma_pricing_only(mode):
    """Only cross-check tensor work and precision via the optional backend."""
    ts = pytest.importorskip("tilesight")
    from tilesight.arch.h200_sxm import H200_SXM
    from infrarig.library.analytical import ComputeSignature
    from infrarig.library.tile_backend import mma_proxy
    from experiments.qwen.pv import Scenario

    a = Scenario()
    fp4 = ComputeSignature("tensor", "mma", "fp4", "fp4", "fp32", "fp32", "ue4m3_16")
    half = ComputeSignature("tensor", "mma", "fp16", "fp16", "fp16", "fp16")
    c = predict(2048, 524288, mode, 3)["per_cta"]
    work = (
        [(fp4, c["qk"] // 2), (half, c["pv"] // 2)]
        if mode == "fp16"
        else [(fp4, (c["qk"] + c["pv"]) // 2)]
    )
    op, policy = mma_proxy("union", work, {fp4: a.fp4, half: a.fp16})
    ir = ts.Program(launches=(ts.Launch("main", ts.Sequence((op,)), (ts.WorkAxis("x", 1),)),))
    arch = H200_SXM()
    r = ts.analyze(ir, arch, options=ts.Options(throughput_fallback=policy))
    expected = c["qk"] / a.fp4 + c["pv"] / (a.fp16 if mode == "fp16" else a.fp4)
    assert r.launches["main"].kernel_body_s * 1e9 / arch.sm_count == pytest.approx(expected)


def test_operands_and_fusion():
    x, y = [predict(2048, 524288, m, 3) for m in ("fp16", "fp4")]
    assert (x["smem_bytes"], y["smem_bytes"]) == (45920, 39488)
    assert x["groups"] == y["groups"] == 512 and not y["split_proxy"]
    assert x["logical_flops"] == y["logical_flops"] == x["padded_flops"]
    short = predict(33, 2048, "fp16", 3)
    assert short["logical_flops"] < short["padded_flops"] and short["split_proxy"]
    a, b = x["per_cta"], y["per_cta"]
    assert b["pv"] == 4 * a["pv"] and a["qk"] == b["qk"] == 2 * a["pv"]
    assert b["scales"] and b["reorder"] and not a["quantize"]
    assert x["compact_ns"] == y["compact_ns"] > predict(2048, 16384, "fp4", 3)["compact_ns"]


def test_t5_keep_failed_magnitude_and_exclude_measurements():
    data = json.loads(Path("experiments/qwen/data/pv.json").read_text())
    original = study(data)
    rows = original["ablations"]
    assert not rows["B0"]["micro"][524288]["direction"]
    assert rows["B3"]["micro"][524288]["direction"]
    assert rows["B3"]["micro"][524288]["errors"][1] < -0.5
    assert not original["historical_v3"]["direction"]
    assert rows["B3"]["service"][509359]["direction"]
    for item in data["micro"]:
        item["ms"] *= 2
    for item in data["service"]:
        item["ttft_s"] *= 2
    changed = study(data)["ablations"]
    for key in rows:
        for target in ("service", "micro"):
            for n, point in rows[key][target].items():
                assert changed[key][target][n]["pred_ms"] == point["pred_ms"]
