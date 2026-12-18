"""Independent synthetic T0 and T1 oracles."""

from dataclasses import replace
from fractions import Fraction as F
import json
import pytest
from infrarig.library import analytical as a


def test_cost_cannot_be_replayed_with_different_device_peaks():
    from infrarig.library import Workspace

    sig = a.ComputeSignature("matrix", "mma", "bf16", "bf16", "fp32", "bf16")
    hw = a.HardwareSpec(100, {"block": 1}, {"matrix": 128}, {"memory": 1000}, peaks={sig: 128})
    plan = hw.gemm("matmul", sig, shape=(12801, 1, 500), tile=(128, 1, 1))
    w = Workspace()
    gpu = w.add("gpu", a.execution_device(hw, [plan]))
    w.send(0, gpu["submit"], plan.key)
    assert w.run()["simulation_end_ns"] == 2000
    with pytest.raises(ValueError, match="hardware"):
        w = Workspace()
        w.add("other", a.execution_device(replace(hw, peaks={sig: 64}), [plan]))
        w.compile()


def test_t0b_invalid_rate_units():
    with pytest.raises(ValueError):
        a.HardwareSpec(1, {"block": 1}, {"tensor": 128}, {}, units={"tensor": "GHz"})


def test_device_spec_bridge_requires_explicit_signature_key():
    from infrarig.library import GPU

    device = GPU(compute=1001, memory=400, compute_rates={"half_acc32": 600}, copy_bw=20)
    sig = a.ComputeSignature("compute", "mma", "fp16", "fp16", "fp32", "fp16")
    hw = a.from_device(device, domains=4, space={"block": 1}, signatures={sig: "half_acc32"})
    assert hw.local == {"compute": F(1001, 4)}
    assert hw.shared == {"memory": 400, "copy": 20}
    assert hw.roofline("compute", sig, 300).solo_ns == 2
    with pytest.raises(ValueError):
        a.from_device(device, domains=4, space={"block": 1}, signatures={sig: "missing"})


def test_t0a_precision_and_memory_bound():
    sig = a.ComputeSignature("matrix", "mma", "fp16", "fp16", "fp16", "fp16")
    wide = replace(sig, accumulator="fp32")
    hw = a.HardwareSpec(
        1, {"block": 1}, {"matrix": 400000}, {"memory": 1000}, peaks={sig: 400000, wide: 200000}
    )
    for key, duration in [(sig, 5000), (wide, 10000)]:
        c = hw.roofline("compute", key, 2_000_000_000)
        assert c.solo_ns == duration
        assert c.service["matrix"] == duration * 400000
        assert hw.roofline("compute", key, 2_000_000_000, {"memory": 20_000_000}).solo_ns == 20000
        plan = a.ExecutionPlan("gemm", (c,), space={"block": 1})
        saved = json.loads(json.dumps(plan.record()))
        assert a.ExecutionPlan.load(saved) == plan
        assert a.ExecutionPlan.load(saved).phases[0].signature == key
    with pytest.raises(ValueError, match="unsupported"):
        hw.roofline("compute", replace(sig, sparsity="2:4"), 20)


def test_t0b_rounding_and_illegal_placement():
    hw = a.HardwareSpec(
        2, {"block": 2, "smem": 100}, {}, {"memory": 1000}, granularity={"smem": 16}
    )
    assert hw.footprint({"smem": 33}) == {"block": 1, "smem": 48}
    with pytest.raises(ValueError, match="capacity"):
        hw.footprint({"smem": 99})
    with pytest.raises(ValueError):
        a.KernelCost("compute", 0, {"memory": 12})
    with pytest.raises(ValueError):
        a.KernelCost("compute", 1.1)
    with pytest.raises(ValueError):
        a.HardwareSpec(1, {"block": 1}, {"memory": 12}, {"memory": 12})
    assert a.seconds_to_ns(1.23456e-9) == F(1235, 1000)
    assert a.seconds_to_ns(1e-15) == F(1, 1000)
    with pytest.raises(ValueError):
        a.seconds_to_ns(float("inf"))


def test_t0c_weight_normalization_and_shards():
    from infrarig.core.rates import GlobalFractionRateSolver, RateProblem

    costs = [
        a.KernelCost("read", 10000, {"memory": 10_000_000}),
        a.KernelCost("read", 20000, {"memory": 20_000_000}),
    ]
    for k in [1, 2, 5]:
        for normalized in [False, True]:
            flows = {
                str(i): costs[0].flow({"memory": "dram"}, parts=k, normalized=normalized)
                for i in range(k)
            }
            flows["other"] = costs[1].flow({"memory": "dram"}, normalized=normalized)
            rates = GlobalFractionRateSolver().solve(RateProblem({"dram": F(1000)}, flows))
            assert flows["other"].remaining / rates["other"] == 40000
            assert all(flows[str(i)].remaining / rates[str(i)] == 20000 for i in range(k))


def test_t1_tiling_and_waves():
    sig = a.ComputeSignature("matrix", "mma", "bf16", "bf16", "fp32", "bf16")
    hw = a.HardwareSpec(100, {"block": 1}, {"matrix": 128}, {"memory": 1000}, peaks={sig: 128})
    for m, t, blocks in [(12800, 1000, 100), (12801, 2000, 101), (129, 1000, 2)]:
        p = hw.gemm("matmul", sig, shape=(m, 1, 500), tile=(128, 1, 1))
        assert p.groups == blocks
        assert p.phases[0].solo_ns == 1000
        assert p.details["useful_flops"] == m * 1000
        assert p.details["executed_flops"] == blocks * 128000
        assert p.details["compute_wave_ns"] == t
