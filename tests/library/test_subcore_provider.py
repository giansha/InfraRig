"""Tests for v0.2A subcore_analytical provider, materialize boundary, and DES replay parity."""

from fractions import Fraction
import importlib.util

import pytest

from experiments.grouped.forecast import LOADS, MAPPINGS
from experiments.grouped.subcore_model import (
    DEVICES,
    MAX_CTAS_PER_SM,
    kernel_loop_profile,
    subcore_estimate,
)
from infrarig import Model, SimPyScheduler
from infrarig.library import Workspace
from infrarig.library.analytical import (
    HardwareSpec,
    StaticLoopSummary,
    execution_device,
    parse_sass_loop,
    subcore_analytical,
)
from infrarig.library.matmul import GroupedMatmul, Matmul, materialize
from infrarig.library.runner import replay_with_artifacts


def _build_hw_and_plan(rows, m, variant, device):
    sms, ghz, subcores = DEVICES[device]
    freq = Fraction(str(ghz))
    task = GroupedMatmul(
        "grouped_proj",
        tuple(Matmul(i, r, 128, 256) for i, r in enumerate(rows)),
        dtype="fp32",
    )
    sig = task.signature("simt", "fma")
    max_res = MAX_CTAS_PER_SM[m]
    hw = HardwareSpec(
        sms,
        {"block": max_res, "smem": 102400},
        {"simt": 256 * freq, "lsu": freq},
        {"memory": 32 * sms * freq},
        {sig: 256 * freq},
        units={"lsu": "wf/ns"},
        source=f"subcore-{device}",
    )
    loop = kernel_loop_profile(m, variant)

    def provider(t):
        plan = subcore_analytical(
            t,
            hw,
            tile=(m, 16),
            loop=loop,
            warps_per_cta=m // 2,
            max_ctas_per_sm=max_res,
            clock_ghz=freq,
            subcores_per_sm=subcores,
            k_tile=16,
            engine="simt",
            op="fma",
            masked=True,
            space={"smem": 64 * (m + 16)},
            launch_ns=1_000,
        )
        return hw, plan

    return materialize(task, provider)


@pytest.mark.parametrize("device", ("4070", "5090d"))
@pytest.mark.parametrize("load", ("even", "skew"))
@pytest.mark.parametrize("variant", ("original", "staged", "prefetch", "vector"))
@pytest.mark.parametrize("m", MAPPINGS)
def test_subcore_analytical_des_parity_with_closed_form(device, load, variant, m):
    """DES execution_device replay of subcore_analytical matches subcore_estimate to <1e-6 ns."""
    rows = LOADS[load]
    hw, plan = _build_hw_and_plan(rows, m, variant, device)
    assert plan.details["backend"] == "subcore_analytical"
    w = Workspace()
    dev = w.add("gpu", execution_device(hw, [plan]))
    w.send(0, dev["submit"], plan.key)
    model = w.compile()
    res = replay_with_artifacts(model)
    des_ns = float(res["result"].now)
    closed_ns = subcore_estimate(rows, m, variant, device)
    assert abs(des_ns - closed_ns) < 1e-6


def test_subcore_analytical_json_roundtrip_and_simpy_equivalence(tmp_path):
    """Materialized subcore plan replays identically from zero-code JSON on Heap and SimPy."""
    hw, plan = _build_hw_and_plan(LOADS["even"], 4, "prefetch", "5090d")
    w = Workspace()
    dev = w.add("gpu", execution_device(hw, [plan]))
    w.send(0, dev["submit"], plan.key)
    model = w.compile()
    out = tmp_path / "subcore_5090d_m4.json"
    model.save(out)
    loaded = Model.load(out)
    assert loaded.sha256 == model.sha256

    heap_res = replay_with_artifacts(loaded)
    if importlib.util.find_spec("simpy") is not None:
        simpy_res = replay_with_artifacts(loaded, scheduler=SimPyScheduler)
        assert heap_res["result"].now == simpy_res["result"].now
        assert heap_res["report"]["actor_reports"] == simpy_res["report"]["actor_reports"]


def test_subcore_analytical_multiwave_backfill():
    """When groups/SM exceeds max_ctas_per_sm, DES serializes across waves via block leases."""
    # 30 groups on 1 SM with max_ctas_per_sm=12 -> 3 waves (12 + 12 + 6).
    task = GroupedMatmul("wide", (Matmul(0, 120, 16, 256),), dtype="fp32")
    freq = Fraction(2)
    sig = task.signature("simt", "fma")
    hw = HardwareSpec(
        1,
        {"block": 12},
        {"simt": 256 * freq, "lsu": freq},
        {"memory": 32 * freq},
        {sig: 256 * freq},
        units={"lsu": "wf/ns"},
    )
    loop = StaticLoopSummary(5, 10, 10, 24, 16, 2, 1, 15, 52)
    plan = subcore_analytical(
        task,
        hw,
        tile=(4, 16),
        loop=loop,
        warps_per_cta=2,
        max_ctas_per_sm=12,
        clock_ghz=freq,
        launch_ns=1_000,
    )
    assert plan.details["waves"] == 3
    w = Workspace()
    dev = w.add("gpu", execution_device(hw, [plan]))
    w.send(0, dev["submit"], plan.key)
    res = replay_with_artifacts(w.compile())
    assert res["report"]["actor_reports"]["gpu/scheduler"]["peak_residents"] == 12
    assert res["result"].now > 1_000


def test_parse_sass_loop_exported_from_analytical():
    sass = "LDG.E.128 R4, [R0.64];\nSTS [R2], R4;\nBAR.SYNC 0x0;\nFFMA R10, R10, R11, R12;"
    s = parse_sass_loop(sass, warps_per_cta=2)
    assert s.ldg_ops_per_warp == 1
    assert s.ldg_batches == 1
    assert s.bar_ops == 1
