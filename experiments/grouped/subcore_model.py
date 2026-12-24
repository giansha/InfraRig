"""GPGPU-Sim sub-core CTA barrier hiding, unified LSU wavefront, and static SASS scoreboard model.

Mathematical Model:
    Models one grouped FP32 SIMT GEMM launch (``K = 256``, ``N = 128``, 16 K-tiles of width 16,
    ``w = M / 2`` warps/CTA, ``P = 4`` sub-cores/SM) using static hardware geometry and static loop
    instruction summaries (zero runtime fitting):

    1. **Static SASS Scoreboard & Wavefront Extraction (``parse_sass_loop``):**
       Implements GPGPU-Sim ``Scoreboard::checkCollision`` over a static K-tile instruction block:
       each ``LDG`` / ``LDGSTS`` reserves its destination register(s) in ``longop_regs``; any
       subsequent consumer (``STS``, ``FFMA``, etc.) reading a reserved register or any ``BAR``
       instruction closes one serialized memory-load batch (incrementing ``ldg_batches``).
       Shared-memory ``LDS`` / ``STS`` instructions are counted in per-instruction wavefronts
       (``>= 1`` wavefront per warp instruction, ``2`` for 128-bit ``LDS.128`` across 32 four-byte
       banks) rather than dividing unique bytes by ``128 B/cycle``.

    2. **Unified L1TEX/LSU & SM Throughput Lower Bound:**
       For ``G = 8 * sum_e ceil(r_e / M)`` CTAs on ``S`` SMs with static hardware residency ceiling
       ``C_max(M)`` (24/12/6 for M=4/8/16), ``ctas_per_sm = ceil(G / S)``,
       ``res_ctas = min(C_max(M), ctas_per_sm)``, and ``waves = ceil(ctas_per_sm / res_ctas)``.
       Global L2 traffic uses the same warm-L2 sector volume as ``sufficiency.py`` at
       ``32 B/SM/cycle``. On the unified SM L1TEX/LSU datapath (1 wavefront/SM/cycle),
       ``lsu_wf_per_cta = ldg_wf_per_cta + sts_wf_per_cta + w * lds_wf_per_warp``.
       ``thru_cycles = max(l2_cycles, 16 * ctas_per_sm * max(lsu_wf_per_cta, issue_per_cta_sm, fma_per_cta_sm))``.

    3. **Sub-Core Distribution & CTA-Scoped Barrier Hiding (``shader.cc:264`` & ``barrier_set_t``):**
       Warps are distributed round-robin across ``P = 4`` sub-cores (``i % P``). A ``__syncthreads()``
       barrier scopes strictly to a single CTA, so only OTHER independent CTAs sharing the same
       sub-core can issue instructions during a CTA's barrier/load-tail stall window:
           c_sub            = max(1, (res_ctas * min(w, P)) // P)
           active_per_cta   = max(1, ceil(w / P)) * insts_per_warp
           hide_budget      = (c_sub - 1) * active_per_cta
           stall_full       = ldg_batches * mem_lat + bar_ops * bar_lat
           stall_overlapped = max(0, ldg_batches * mem_lat - consume_cyc) + bar_ops * bar_lat
           wave_cycles      = (16 - overlap_tiles) * (per_wave_active + max(0, stall_full - hide_budget))
                              + overlap_tiles * (per_wave_active + max(0, stall_overlapped - hide_budget))
       Total latency is ``dispatch_ns + max(thru_cycles, waves * wave_cycles) / GHz``.

Reference(s):
    - GPGPU-Sim ``src/gpgpu-sim/shader.cc`` (``create_schedulers``, ``scheduler_unit::cycle``,
      ``barrier_set_t``), ``src/gpgpu-sim/scoreboard.cc`` (``Scoreboard::checkCollision``),
      and ``src/abstract_hardware_model.cc`` (``warp_inst_t::generate_mem_accesses``).
    - Accel-Sim ``gpu-simulator/trace-driven/trace_driven.cc`` SASS opcode classification.
    - ``experiments/grouped/sufficiency.py``, ``evaluation.py``, ``v3_study.py``,
      ``docs/zh/T6_DIAGNOSIS.md``, ``docs/zh/PREFILL_CTA_DIAGNOSIS.md``, ``docs/zh/SIMULATOR_SURVEY.md``.

Applicability:
    Diagnostic retrospective evaluation on T6 (36 points across RTX 4070 Laptop and RTX 5090 D)
    and V3 (12 scalar/vector points on RTX 4070 Laptop) using only frozen hardware specs,
    static occupancy, and static loop instruction structure.

Simplifications & Omissions:
    - Uses frozen nominal device specs (36 SM / 1.98 GHz for 4070; 170 SM / 2.40 GHz for 5090 D;
      32 B/SM/cycle L2; 256-cycle load latency; 16-cycle barrier latency; 1000 ns dispatch) with
      zero post-hoc clock or L2 bandwidth fitting.
    - Assumes bank-conflict-free shared-memory access (verified by 5090 D NCU read-conflict=0);
      arbitrary unknown kernels with dynamic stride conflicts require symbolic bank factors.
    - Does not model dynamic clock boost/throttling, cache eviction thrashing, or sub-warp
      divergence beyond active warp counts in ``v3_vector.cu``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from itertools import combinations
from math import ceil
from statistics import mean
from time import perf_counter

from .diagnosis import interleaved
from .evaluation import metrics as eval_metrics
from .evaluation import subset_score
from .forecast import LOADS, MAPPINGS, ROOT
from .sufficiency import VARIANTS as T6_VARIANTS
from .sufficiency import estimate as baseline_estimate
from .v3_study import observations as v3_observations

# (SM count, nominal GHz, sub-cores per SM) — identical SM/GHz to sufficiency.py.
DEVICES = {"4070": (36, 1.98, 4), "5090d": (170, 2.40, 4)}
# Static hardware occupancy limit (max active CTAs per SM) from v3_frozen.json.
MAX_CTAS_PER_SM = {4: 24, 8: 12, 16: 6}

_INST_RE = re.compile(r"^(?:/\*[^*]*\*/\s*)?(?:@!?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*)$")
_REG_RE = re.compile(r"\bR(\d+)\b")


@dataclass(frozen=True)
class StaticLoopSummary:
    """Static per-K-tile warp/CTA instruction and dependency summary."""

    ldg_ops_per_warp: int
    ldg_wf_per_cta: int
    sts_wf_per_cta: int
    lds_wf_per_warp: int
    ffma_ops_per_warp: int
    bar_ops: int
    ldg_batches: int
    overlap_tiles: int
    insts_per_warp: int


def _reg_span(opcode: str, reg_num: int) -> set[str]:
    """Expand vector register destination (e.g. .128 -> 4 regs, .64 -> 2 regs)."""
    tokens = opcode.split(".")
    if "128" in tokens or "V4" in tokens:
        width = 4
    elif "64" in tokens or "V2" in tokens:
        width = 2
    else:
        width = 1
    return {f"R{reg_num + i}" for i in range(width)}


def parse_sass_loop(
    sass_text: str, *, warps_per_cta: int = 1, k_tiles: int = 16
) -> StaticLoopSummary:
    """Extract static MLP (``ldg_batches``), wavefront counts, and overlap from a SASS loop body.

    Applies GPGPU-Sim's ``Scoreboard::checkCollision`` rule across one K-tile basic block:
    global loads reserve destination registers in ``longop_regs``; the first consumer reading any
    reserved register or a ``BAR`` instruction closes an in-flight load batch.
    """
    longop_regs: set[str] = set()
    ldg_ops = 0
    ldg_batches = 0
    lds_wf = 0
    sts_wf = 0
    ffma_ops = 0
    bar_ops = 0
    inst_count = 0
    ffma_while_ldg_in_flight = 0

    for raw_line in sass_text.splitlines():
        line = raw_line.split("//", 1)[0].strip().rstrip(";").strip()
        if not line:
            continue
        match = _INST_RE.match(line)
        if not match:
            continue
        opcode, operands = match.group(1), match.group(2)
        op_root = opcode.split(".", 1)[0]
        parts = [p.strip() for p in operands.split(",") if p.strip()]
        inst_count += 1

        if op_root in ("LDG", "LDGSTS"):
            # Source address registers come from bracketed operand(s), destination from parts[0].
            src_text = " ".join(parts[1:]) if len(parts) > 1 else ""
            src_regs = {f"R{r}" for r in _REG_RE.findall(src_text)}
            if src_regs & longop_regs:
                ldg_batches += 1
                longop_regs.clear()
            ldg_ops += 1
            if op_root == "LDG" and parts:
                dst_nums = _REG_RE.findall(parts[0])
                if dst_nums:
                    longop_regs |= _reg_span(opcode, int(dst_nums[0]))
            continue

        if op_root == "BAR":
            bar_ops += 1
            if longop_regs:
                ldg_batches += 1
                longop_regs.clear()
            continue

        if op_root == "STS":
            # STS [smem_addr], Rsrc — stalling on the first pending load retires the in-flight wave.
            used_regs = {f"R{r}" for r in _REG_RE.findall(operands)}
            if used_regs & longop_regs:
                ldg_batches += 1
                longop_regs.clear()
            wf = 2 if "128" in opcode.split(".") else 1
            sts_wf += wf
            continue

        if op_root == "LDS":
            src_text = " ".join(parts[1:]) if len(parts) > 1 else ""
            src_regs = {f"R{r}" for r in _REG_RE.findall(src_text)}
            if src_regs & longop_regs:
                ldg_batches += 1
                longop_regs.clear()
            wf = 2 if "128" in opcode.split(".") else 1
            lds_wf += wf
            continue

        if op_root in ("FFMA", "FMA", "HFMA2", "HMMA", "DMMA"):
            src_text = " ".join(parts[1:]) if len(parts) > 1 else ""
            src_regs = {f"R{r}" for r in _REG_RE.findall(src_text)}
            if src_regs & longop_regs:
                ldg_batches += 1
                longop_regs.clear()
            elif longop_regs:
                ffma_while_ldg_in_flight += 1
            ffma_ops += 1
            continue

        # Any other instruction reading a pending longop register retires the in-flight load wave.
        src_text = " ".join(parts[1:]) if len(parts) > 1 else operands
        src_regs = {f"R{r}" for r in _REG_RE.findall(src_text)}
        if src_regs & longop_regs:
            ldg_batches += 1
            longop_regs.clear()

    if longop_regs:
        ldg_batches += 1

    # Prefetch keeps LDGs in flight across FMA instructions before the next tile's STS/BAR.
    overlap_tiles = max(0, k_tiles - 1) if ffma_while_ldg_in_flight >= 4 else 0
    return StaticLoopSummary(
        ldg_ops_per_warp=ldg_ops,
        ldg_wf_per_cta=warps_per_cta * ldg_ops,
        sts_wf_per_cta=warps_per_cta * sts_wf,
        lds_wf_per_warp=lds_wf,
        ffma_ops_per_warp=ffma_ops,
        bar_ops=bar_ops,
        ldg_batches=ldg_batches,
        overlap_tiles=overlap_tiles,
        insts_per_warp=max(1, inst_count),
    )


def kernel_loop_profile(m: int, variant: str) -> StaticLoopSummary:
    """Return static per-K-tile loop profile for T6/V3 CUDA kernels (zero runtime measurements)."""
    if m not in MAPPINGS:
        raise ValueError(f"unsupported tile height M={m!r}")
    warps_per_cta = m // 2
    # Verified from benchmark.cu / diagnostic.cu / v3_vector.cu:
    # A[y][0..15] contiguous (4x LDS.128 = 8 wf) + B[0..15][x] stride-16 (16x LDS.32 = 16 wf) = 24 wf.
    lds_wf_per_warp = 24
    ffma_ops_per_warp = 16
    bar_ops = 2

    if variant == "vector":
        # v3_vector.cu: lane < 4*M loads float4 A -> 4 STS; lane < 64 loads float4 B -> 4 STS.
        a_warps = ceil(4 * m / 32)
        b_warps = 2
        ldg_wf_per_cta = a_warps + b_warps
        sts_wf_per_cta = 4 * (a_warps + b_warps)
        return StaticLoopSummary(
            ldg_ops_per_warp=2,
            ldg_wf_per_cta=ldg_wf_per_cta,
            sts_wf_per_cta=sts_wf_per_cta,
            lds_wf_per_warp=lds_wf_per_warp,
            ffma_ops_per_warp=ffma_ops_per_warp,
            bar_ops=bar_ops,
            ldg_batches=2,
            overlap_tiles=0,
            insts_per_warp=2 + 8 + lds_wf_per_warp + ffma_ops_per_warp + bar_ops,
        )

    if variant not in ("original", "staged", "prefetch"):
        raise ValueError(f"unsupported kernel variant {variant!r}")

    loads_per_thread = 1 + 16 // m
    # Scoreboard::checkCollision:
    # - original: each LDG is immediately consumed by STS -> loads_per_thread serial batches.
    # - staged / prefetch: all loads target disjoint next_a / next_b[] registers -> 1 batch.
    ldg_batches = loads_per_thread if variant == "original" else 1
    overlap_tiles = 15 if variant == "prefetch" else 0
    return StaticLoopSummary(
        ldg_ops_per_warp=loads_per_thread,
        ldg_wf_per_cta=warps_per_cta * loads_per_thread,
        sts_wf_per_cta=warps_per_cta * loads_per_thread,
        lds_wf_per_warp=lds_wf_per_warp,
        ffma_ops_per_warp=ffma_ops_per_warp,
        bar_ops=bar_ops,
        ldg_batches=ldg_batches,
        overlap_tiles=overlap_tiles,
        insts_per_warp=2 * loads_per_thread + lds_wf_per_warp + ffma_ops_per_warp + bar_ops,
    )


def subcore_estimate(
    rows: list[int],
    m: int,
    variant: str,
    device: str,
    *,
    mem_lat: int = 256,
    bar_lat: int = 16,
    dispatch_ns: int = 1_000,
    profile: StaticLoopSummary | None = None,
) -> float:
    """Predict kernel latency [ns] with GPGPU-Sim sub-core CTA barrier hiding & unified LSU."""
    if device not in DEVICES:
        raise ValueError(f"unknown device {device!r}")
    if mem_lat < 0 or bar_lat < 0 or dispatch_ns < 0:
        raise ValueError("latencies must be non-negative")

    sms, ghz, subcores = DEVICES[device]
    prof = profile if profile is not None else kernel_loop_profile(m, variant)
    groups = 8 * sum(ceil(r / m) for r in rows)
    warps_per_cta = m // 2
    ctas_per_sm = ceil(groups / sms)
    max_res = MAX_CTAS_PER_SM[m]
    waves = ceil(ctas_per_sm / max_res)
    res_ctas = min(max_res, ctas_per_sm)

    # Warm-L2 global traffic bound (same physical traffic definition as sufficiency.py).
    n = sum(rows)
    traffic = 4 * (8 * n * (256 + 16) + groups * 256 * 16)
    l2_cycles = traffic / (32 * sms)

    # Unified L1TEX/LSU datapath (1 wavefront/SM/cycle) + sub-core issue + FP32 FMA throughput.
    lsu_wf_per_cta = (
        prof.ldg_wf_per_cta + prof.sts_wf_per_cta + warps_per_cta * prof.lds_wf_per_warp
    )
    issue_per_cta_sm = (warps_per_cta * prof.insts_per_warp) / subcores
    fma_per_cta_sm = 2 * m * 16 * 16 / 256
    thru_cycles = max(
        l2_cycles, 16 * ctas_per_sm * max(lsu_wf_per_cta, issue_per_cta_sm, fma_per_cta_sm)
    )

    # Sub-core warp distribution (i % subcores) & CTA-scoped barrier domain:
    c_sub = max(1, (res_ctas * min(warps_per_cta, subcores)) // subcores)
    active_per_cta_sub = max(1, ceil(warps_per_cta / subcores)) * prof.insts_per_warp
    consume_cyc = 4 * prof.ffma_ops_per_warp + prof.lds_wf_per_warp
    load_stall = prof.ldg_batches * mem_lat
    bar_stall = prof.bar_ops * bar_lat

    stall_full = load_stall + bar_stall
    stall_ovlp = max(0, load_stall - consume_cyc) + bar_stall

    hide_budget = (c_sub - 1) * active_per_cta_sub
    unhidden_full = max(0, stall_full - hide_budget)
    unhidden_ovlp = max(0, stall_ovlp - hide_budget)

    per_wave_active = max(
        res_ctas * lsu_wf_per_cta, res_ctas * issue_per_cta_sm, res_ctas * fma_per_cta_sm
    )
    wave_cycles = (16 - prof.overlap_tiles) * (per_wave_active + unhidden_full) + (
        prof.overlap_tiles * (per_wave_active + unhidden_ovlp)
    )
    total_cycles = max(thru_cycles, waves * wave_cycles)
    return dispatch_ns + total_cycles / ghz


def _score_t6() -> dict:
    """Compare subcore_estimate against sufficiency.py pipeline baseline on all 36 T6 points."""
    cases = {}
    all_subcore_err: list[float] = []
    all_pipeline_err: list[float] = []
    per_device_err: dict[str, dict[str, list[float]]] = {
        dev: {"subcore": [], "pipeline": []} for dev in DEVICES
    }
    joint_dir_sub = {"correct": 0, "incorrect": 0, "abstained": 0, "observed_ties": 0}
    joint_dir_pipe = {"correct": 0, "incorrect": 0, "abstained": 0, "observed_ties": 0}
    retained_total_sub = 0
    retained_hits_sub = 0

    for dev in DEVICES:
        graphs = interleaved(ROOT / "data" / f"interleaved_{dev}.csv")
        for i, (load, rows) in enumerate(LOADS.items()):
            actual_joint: dict[str, float] = {}
            pred_sub_joint: dict[str, float] = {}
            pred_pipe_joint: dict[str, float] = {}
            per_variant = {}

            for v, variant in enumerate(T6_VARIANTS):
                act = {
                    m: mean(w["ns"] for w in graphs[str(6 * v + 3 * i + j)][1:])
                    for j, m in enumerate(MAPPINGS)
                }
                p_sub = {m: subcore_estimate(rows, m, variant, dev) for m in MAPPINGS}
                p_pipe = {m: baseline_estimate(rows, m, variant, dev, "pipeline") for m in MAPPINGS}
                for m in MAPPINGS:
                    key = f"{variant}:{m}"
                    actual_joint[key] = act[m]
                    pred_sub_joint[key] = p_sub[m]
                    pred_pipe_joint[key] = p_pipe[m]
                    e_sub = abs(p_sub[m] / act[m] - 1) * 100
                    e_pipe = abs(p_pipe[m] / act[m] - 1) * 100
                    all_subcore_err.append(e_sub)
                    all_pipeline_err.append(e_pipe)
                    per_device_err[dev]["subcore"].append(e_sub)
                    per_device_err[dev]["pipeline"].append(e_pipe)
                per_variant[variant] = {
                    "observed_ns": act,
                    "subcore_ns": p_sub,
                    "pipeline_ns": p_pipe,
                    "subcore_mape_pct": mean(abs(p_sub[m] / act[m] - 1) * 100 for m in MAPPINGS),
                    "pipeline_mape_pct": mean(abs(p_pipe[m] / act[m] - 1) * 100 for m in MAPPINGS),
                    "subcore_best_m": min(MAPPINGS, key=p_sub.get),
                    "observed_best_m": min(MAPPINGS, key=act.get),
                }

            j_sub = eval_metrics(pred_sub_joint, actual_joint)
            j_pipe = eval_metrics(pred_pipe_joint, actual_joint)
            for k_dir in joint_dir_sub:
                joint_dir_sub[k_dir] += j_sub["direction"][k_dir]
                joint_dir_pipe[k_dir] += j_pipe["direction"][k_dir]
            retained_total_sub += j_sub["count"]
            retained_hits_sub += int(j_sub["hit"])

            order_sub = sorted(actual_joint, key=lambda x: (pred_sub_joint[x], x))
            top2_sub = subset_score(actual_joint, order_sub[:2])

            cases[f"{dev}/{load}"] = {
                "variants": per_variant,
                "joint_subcore": j_sub,
                "joint_pipeline": j_pipe,
                "joint_subcore_top2": top2_sub,
            }

    # Measure CPU evaluation cost across all 36 points.
    start = perf_counter()
    for _ in range(100):
        for dev in DEVICES:
            for rows in LOADS.values():
                for variant in T6_VARIANTS:
                    for m in MAPPINGS:
                        subcore_estimate(rows, m, variant, dev)
    us_per_point = (perf_counter() - start) * 1e6 / (100 * 36)

    decidable_sub = joint_dir_sub["correct"] + joint_dir_sub["incorrect"]
    decidable_pipe = joint_dir_pipe["correct"] + joint_dir_pipe["incorrect"]
    return {
        "overall_36pt_mape_pct": {
            "subcore": mean(all_subcore_err),
            "pipeline": mean(all_pipeline_err),
        },
        "per_device_mape_pct": {
            dev: {k: mean(v) for k, v in errs.items()} for dev, errs in per_device_err.items()
        },
        "joint_direction": {
            "subcore": {
                **joint_dir_sub,
                "decided_accuracy_pct": 100 * joint_dir_sub["correct"] / decidable_sub,
            },
            "pipeline": {
                **joint_dir_pipe,
                "decided_accuracy_pct": 100 * joint_dir_pipe["correct"] / decidable_pipe,
            },
        },
        "joint_3pct_screening_subcore": {
            "retained_of_36": retained_total_sub,
            "reduction_pct": 100 * (1 - retained_total_sub / 36),
            "groups_hitting_best": f"{retained_hits_sub}/4",
        },
        "us_per_point": us_per_point,
        "cases": cases,
    }


def _score_v3() -> dict:
    """Evaluate subcore_estimate on disclosed V3 scalar vs vector 4070 measurements."""
    cases = {}
    vec_errs: list[float] = []
    scalar_errs: list[float] = []
    pair_correct = 0
    pair_total = 0

    for load, rows in LOADS.items():
        actual, mad = v3_observations(ROOT / "data" / f"v3_{load}.txt")
        sub_pred = {
            var: {
                m: subcore_estimate(rows, m, "original" if var == "scalar" else "vector", "4070")
                for m in MAPPINGS
            }
            for var in ("scalar", "vector")
        }
        phys_pred = {
            m: baseline_estimate(rows, m, "original", "4070", "physical") for m in MAPPINGS
        }
        pairs = {}
        for m in MAPPINGS:
            a_s = actual["scalar", str(m)]
            a_v = actual["vector", str(m)]
            p_s = sub_pred["scalar"][m]
            p_v = sub_pred["vector"][m]
            vec_errs.append(abs(p_v / a_v - 1) * 100)
            scalar_errs.append(abs(p_s / a_s - 1) * 100)
            ok = (p_v < p_s) == (a_v < a_s)
            pair_correct += int(ok)
            pair_total += 1
            pairs[str(m)] = {
                "observed_scalar_ns": a_s,
                "observed_vector_ns": a_v,
                "subcore_scalar_ns": p_s,
                "subcore_vector_ns": p_v,
                "physical_ns": phys_pred[m],
                "vector_faster_direction_match": ok,
            }
        # Also check pairwise ordering within vector M=4/8/16.
        vec_order_pairs = sum(
            int(
                (sub_pred["vector"][a] < sub_pred["vector"][b])
                == (actual["vector", str(a)] < actual["vector", str(b)])
            )
            for a, b in combinations(MAPPINGS, 2)
        )
        cases[load] = {
            "vector_mape_pct": mean(
                abs(sub_pred["vector"][m] / actual["vector", str(m)] - 1) * 100 for m in MAPPINGS
            ),
            "physical_vector_mape_pct": mean(
                abs(phys_pred[m] / actual["vector", str(m)] - 1) * 100 for m in MAPPINGS
            ),
            "scalar_mape_pct": mean(
                abs(sub_pred["scalar"][m] / actual["scalar", str(m)] - 1) * 100 for m in MAPPINGS
            ),
            "scalar_m16_relative_mad_pct": 100 * mad["scalar", "16"],
            "vector_m_pair_matches": f"{vec_order_pairs}/3",
            "pairs": pairs,
        }

    return {
        "vector_6pt_mape_pct": mean(vec_errs),
        "scalar_6pt_mape_pct": mean(scalar_errs),
        "vector_vs_scalar_direction_matches": f"{pair_correct}/{pair_total}",
        "cases": cases,
    }


def study() -> dict:
    """Run full Direction B retrospective diagnostic comparison on T6 (36 pt) and V3 (12 pt)."""
    return {
        "evidence": "post-reveal retrospective diagnostic (zero runtime fitting)",
        "t6": _score_t6(),
        "v3": _score_v3(),
        "static_profiles": {
            f"{variant}:{m}": asdict(kernel_loop_profile(m, variant))
            for variant in ("original", "staged", "prefetch", "vector")
            for m in MAPPINGS
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
