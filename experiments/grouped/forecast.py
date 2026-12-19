"""T6 pre-measurement forecast. Does not import the measurement harness.

Mathematical Model:
    See matmul.analytical, with masked A/C, full FP32 B traffic, warm L2.
    Local FP32 rate = 128 FMA/cycle * 2 * GHz. L2 scenario = 32 bytes per
    domain cycle. Shared staging services include A/B writes, one A word
    per warp row and 16 B words per warp per K step (broadcast). Assume
    128 bytes per SM cycle. Group cap includes 32 barriers x 16 cycles
    and a four-cycle dependent FMA chain per K. Simultaneously resident
    blocks can hide stalls. Fixed baseline uses valid work and one read
    of each input at 50% compute and 75% L2. Both include 1 us dispatch.
Reference(s):
    benchmark.cu, CUDA Ada tuning guide sections on occupancy and throughput,
    CUDA 12.4 device properties and occupancy API for this compiled instance.
Applicability:
    Warm graph-replayed FP32 SIMT grouped projections, single local device.
Simplifications & Omissions:
    L2, barriers, launch, broadcast and dependency latency are explicit
    hypotheses. Static occupancy, no cache eviction, dual issue, compiler
    register reuse, DVFS prediction or host submission model. Sensitivity
    scenarios are not probability intervals. No target timing inputs.
"""

from dataclasses import replace
from fractions import Fraction as F
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from infrarig.library.matmul import Matmul, GroupedMatmul, analytical
from infrarig.library.analytical import HardwareSpec, execution_device
from infrarig.library import Workspace
from infrarig.library.runner import replay_with_artifacts

ROOT = Path(__file__).parent
STATIC = "NVIDIA GeForce RTX 4070 Laptop GPU|8 9 36 128 1980000 8001000 33554432 38 1280 24 38 1536 12 38 2048 6"
LOADS = {"even": [79, 77, 73, 71], "skew": [263, 19, 11, 7]}
MAPPINGS = (4, 8, 16)
SCENARIOS = {"central": ("1.98", 32, 1000), "fast": ("2.4", 64, 500), "slow": ("1.2", 16, 3000)}


def point(loads, bm, scenario):
    start = perf_counter()
    clock, l2, launch = SCENARIOS[scenario]
    freq = F(clock)
    task = GroupedMatmul(
        "product", tuple(Matmul(i, m, 128, 256) for i, m in enumerate(loads)), dtype="fp32"
    )
    sig = task.signature("simt", "fma")
    blocks = 96 // bm
    scratch = 64 * (bm + 16)
    hw = HardwareSpec(
        36,
        {"block": blocks, "smem": 102400},
        {"simt": 256 * freq, "scratch": 128 * freq},
        {"memory": l2 * 36 * freq},
        {sig: 256 * freq},
        units={"scratch": "B/ns"},
        source="sm89-warm-L2",
    )
    p = analytical(
        task,
        hw,
        tile=(bm, 16),
        engine="simt",
        op="fma",
        masked=True,
        space={"smem": scratch},
        launch_ns=launch,
    )
    staging = 4 * 256 * (bm + 16 + (bm // 2) * 18)
    chain = (32 * 16 + 4 * 256) / freq

    def price(i):
        c = p.costs(i)[0]
        return (
            replace(
                c,
                solo_ns=max(c.solo_ns, chain, staging / hw.local["scratch"]),
                service=c.service | {"scratch": staging},
            ),
        )

    plan = replace(
        p,
        phases=price(0),
        other_groups=tuple(price(i) for i in range(1, p.groups)),
        details=p.details | dict(memory_tier="warm_L2", scenario=scenario, barriers=32),
    )
    w = Workspace()
    dev = w.add("gpu", execution_device(hw, [plan]))
    w.send(0, dev["submit"], plan.key)
    model = w.compile()
    result = replay_with_artifacts(model)
    elapsed = perf_counter() - start
    total = sum(c[0].service["memory"] for c in (plan.phases, *plan.other_groups))
    useful_bytes = 4 * (sum(loads) * (256 + 128) + len(loads) * 256 * 128)
    baseline = launch + max(
        task.useful / (36 * 128 * freq), useful_bytes / (hw.shared["memory"] * F(3, 4))
    )
    lower = dict(
        fma=float(plan.details["executed_flops"] / (36 * 256 * freq)),
        l2=float(total / hw.shared["memory"]),
        shared=float(staging * p.groups / (36 * 128 * freq)),
        dependency=float(chain),
    )
    return dict(
        sha256=model.sha256,
        ns=float(result["result"].now),
        baseline_ns=float(baseline),
        solve_s=elapsed,
        deliveries=len(result["result"].deliveries),
        spans=len(result["result"].spans),
        peak_groups=result["report"]["actor_reports"]["gpu/scheduler"]["peak_residents"],
        issue_flops=plan.details["executed_flops"],
        useful_flops=task.useful,
        l2_bytes=int(total),
        bounds_ns=lower,
        largest_bound=max(lower, key=lower.get),
    )


def forecasts():
    return {
        case: {s: {str(m): point(loads, m, s) for m in MAPPINGS} for s in SCENARIOS}
        for case, loads in LOADS.items()
    }


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def freeze():
    data = dict(
        device=STATIC,
        loads=LOADS,
        scenarios=SCENARIOS,
        evidence="V2 target-zero-calibration",
        versions="CUDA 12.4.99, driver 621.40, MSVC 14.42, sm89 -O3 C++17, Python 3.12.4",
        sources={
            p: sha256((ROOT / p).read_bytes()).hexdigest()
            for p in ("benchmark.cu", "forecast.py", "reveal.py", "PROTOCOL.md", "HOLDOUT.md")
        },
        forecasts=forecasts(),
    )
    print(json.dumps(dict(sha256=digest(data), data=data), indent=2))


if __name__ == "__main__":
    freeze()
