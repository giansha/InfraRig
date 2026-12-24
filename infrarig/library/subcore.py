"""Static SASS scoreboard extractor and GPGPU-Sim sub-core CTA barrier v0.2A analytical provider.

Mathematical Model:
    Materializes a ``GroupedMatmul`` task onto a ``HardwareSpec`` as an exact rational
    ``v0.2A`` ``ExecutionPlan`` without runtime timing or counter fitting:

    1. **Static SASS Scoreboard & Wavefront Extraction (``parse_sass_loop``):**
       Applies GPGPU-Sim ``Scoreboard::checkCollision`` over a static K-tile instruction basic
       block. Each ``LDG`` / ``LDGSTS`` reserves its destination register span in ``longop_regs``
       (``1`` reg for 32-bit, ``2`` for ``.64``/``.V2``, ``4`` for ``.128``/``.V4``); the first
       consumer reading a reserved register or any ``BAR`` closes one serialized global-load wave
       (incrementing ``ldg_batches``). Shared-memory ``LDS`` / ``STS`` instructions are billed in
       per-instruction wavefronts (``>= 1`` per warp instruction, ``2`` for 128-bit ``.128`` across
       32 four-byte banks) rather than dividing unique bytes by ``128 B/cycle``.

    2. **Unified L1TEX/LSU, Sub-Core Issue, and SM Compute Lower Bounds:**
       Given ``G = len(strips)`` CTA groups across ``S = hw.domains`` SMs, tile ``(bM, bN)``,
       ``k_tiles = K / k_tile``, ``w = warps_per_cta``, ``P = subcores_per_sm``, static occupancy
       limit ``C_max = max_ctas_per_sm``, and nominal clock ``f = clock_ghz`` (GHz = cycles/ns):
           ctas_per_sm     = ceil(G / S)
           res_ctas        = min(C_max, ctas_per_sm)
           lsu_wf_per_cta  = ldg_wf_per_cta + sts_wf_per_cta + w * lds_wf_per_warp
           issue_per_cta   = (w * insts_per_warp) / P
           fma_per_cta     = (2 * bM * bN * k_tile) / (hw.peaks[sig] / f)
           per_wave_active = res_ctas * max(lsu_wf_per_cta, issue_per_cta, fma_per_cta)

    3. **Sub-Core Warp Distribution & CTA-Scoped Barrier Hiding:**
       Warps map round-robin across ``P`` sub-cores (``i % P``). A CTA-scoped barrier blocks only
       warps sharing ``cta_id``; other resident CTAs on the same sub-core supply eligible work:
           c_sub           = max(1, (res_ctas * min(w, P)) // P)
           active_cta_sub  = max(1, ceil(w / P)) * insts_per_warp
           consume_cyc     = 4 * ffma_ops_per_warp + lds_wf_per_warp
           load_stall      = ldg_batches * mem_lat
           bar_stall       = bar_ops * bar_lat
           hide_budget     = (c_sub - 1) * active_cta_sub
           unhidden_full   = max(0, load_stall + bar_stall - hide_budget)
           unhidden_ovlp   = max(0, max(0, load_stall - consume_cyc) + bar_stall - hide_budget)
           wave_cycles     = (k_tiles - overlap_tiles) * (per_wave_active + unhidden_full)
                             + overlap_tiles * (per_wave_active + unhidden_ovlp)

       Each CTA group's ``KernelCost`` sets ``solo_ns = max(roofline_solo_ns, wave_cycles / f)``
       and binds shared ``memory`` traffic (plus per-SM ``engine`` FLOPs and optional ``lsu``
       wavefronts when declared in ``hw.local``). Multi-wave launches naturally serialize across
       waves via ``DeviceExecutionScheduler`` block-pool leases while contending on shared
       ``memory`` in the DES ``FlowNetwork``.

Reference(s):
    - GPGPU-Sim ``src/gpgpu-sim/shader.cc`` (``create_schedulers``, ``scheduler_unit::cycle``,
      ``barrier_set_t``), ``src/gpgpu-sim/scoreboard.cc`` (``Scoreboard::checkCollision``),
      and ``src/abstract_hardware_model.cc`` (``warp_inst_t::generate_mem_accesses``).
    - Accel-Sim ``gpu-simulator/trace-driven/trace_driven.cc`` SASS opcode classification.
    - InfraRig ``ARCHITECTURE_V02A.md`` §1–2, ``infrarig/library/matmul.py``,
      ``docs/zh/SIMULATOR_SURVEY.md``.

Applicability:
    Zero-runtime-fitting analytical performance prediction for dense/grouped GEMM kernels on
    SIMT or partitioned-subcore accelerators where static loop structure, tile geometry, and
    static per-SM occupancy ceilings are known.

Simplifications & Omissions:
    - Assumes bank-conflict-free shared-memory access unless bank replay is folded into
      ``lds_wf_per_warp`` / ``sts_wf_per_cta``.
    - Uses fixed scenario parameters ``mem_lat``, ``bar_lat``, and nominal ``clock_ghz`` rather
      than predicting dynamic DVFS, L2/HBM miss queuing, or runtime warp divergence.
    - Multi-wave launches price each CTA's ``solo_ns`` using full-wave ``res_ctas`` residency;
      partial tail waves release earlier only via lower shared-resource contention unless
      explicitly repriced per wave.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from math import ceil

from infrarig.components.device.plans import ExecutionPlan, KernelCost, integer, quantity

from .matmul import _WIDTH, GroupedMatmul, strips

__all__ = [
    "StaticLoopSummary",
    "parse_sass_loop",
    "subcore_analytical",
]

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

    def __post_init__(self):
        for field_name in (
            "ldg_ops_per_warp",
            "ldg_wf_per_cta",
            "sts_wf_per_cta",
            "lds_wf_per_warp",
            "ffma_ops_per_warp",
            "bar_ops",
            "ldg_batches",
            "overlap_tiles",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer, got {val!r}")
        if type(self.insts_per_warp) is not int or self.insts_per_warp < 1:
            raise ValueError(f"insts_per_warp must be >= 1, got {self.insts_per_warp!r}")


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
    integer(warps_per_cta)
    integer(k_tiles)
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

        src_text = " ".join(parts[1:]) if len(parts) > 1 else operands
        src_regs = {f"R{r}" for r in _REG_RE.findall(src_text)}
        if src_regs & longop_regs:
            ldg_batches += 1
            longop_regs.clear()

    if longop_regs:
        ldg_batches += 1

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


def subcore_analytical(
    task: GroupedMatmul,
    hw,
    *,
    tile: tuple[int, int],
    loop: StaticLoopSummary,
    warps_per_cta: int,
    max_ctas_per_sm: int,
    clock_ghz: int | Fraction | str,
    subcores_per_sm: int = 4,
    k_tile: int = 16,
    mem_lat: int = 256,
    bar_lat: int = 16,
    engine: str = "simt",
    op: str = "fma",
    masked: bool = True,
    cache: int = 0,
    order=None,
    space=None,
    launch_ns: int = 0,
    evidence: str = "analytical",
) -> ExecutionPlan:
    """Materialize a ``GroupedMatmul`` with sub-core CTA barrier hiding and static LSU bounds."""
    bm, bn = tile
    integer(bm)
    integer(bn)
    integer(warps_per_cta)
    integer(max_ctas_per_sm)
    integer(subcores_per_sm)
    integer(k_tile)
    if type(mem_lat) is not int or mem_lat < 0 or type(bar_lat) is not int or bar_lat < 0:
        raise ValueError("mem_lat and bar_lat must be non-negative integers")
    freq = quantity(clock_ghz)
    if freq == 0:
        raise ValueError("clock_ghz must be positive")
    if "memory" not in hw.shared:
        raise ValueError("HardwareSpec requires shared 'memory' service")

    sig = task.signature(engine, op)
    if sig not in hw.peaks:
        raise ValueError(f"unsupported compute signature {sig!r}")
    if engine not in hw.local:
        raise ValueError(f"HardwareSpec requires local service {engine!r}")

    k = task.products[0].k
    if k % k_tile:
        raise ValueError(f"K={k} must be divisible by k_tile={k_tile}")
    k_tiles = k // k_tile
    if loop.overlap_tiles > k_tiles:
        raise ValueError("loop.overlap_tiles cannot exceed k_tiles")

    width = _WIDTH[task.dtype]
    rows = list(strips(task, bm, bn, cache=cache, order=order))
    groups = len(rows)
    sms = hw.domains
    ctas_per_sm = ceil(groups / sms)
    res_ctas = min(max_ctas_per_sm, ctas_per_sm)
    waves = ceil(ctas_per_sm / res_ctas)

    # Unified L1TEX/LSU wavefront, sub-core issue, and local compute throughput per K-tile.
    lsu_wf_per_cta = (
        loop.ldg_wf_per_cta + loop.sts_wf_per_cta + warps_per_cta * loop.lds_wf_per_warp
    )
    issue_per_cta = Fraction(warps_per_cta * loop.insts_per_warp, subcores_per_sm)
    flops_per_cycle_sm = hw.peaks[sig] / freq
    fma_per_cta = Fraction(2 * bm * bn * k_tile) / flops_per_cycle_sm
    per_wave_active = res_ctas * max(Fraction(lsu_wf_per_cta), issue_per_cta, fma_per_cta)

    # Sub-core round-robin warp distribution (i % subcores) & CTA-scoped barrier domain.
    c_sub = max(1, (res_ctas * min(warps_per_cta, subcores_per_sm)) // subcores_per_sm)
    active_cta_sub = max(1, ceil(warps_per_cta / subcores_per_sm)) * loop.insts_per_warp
    consume_cyc = 4 * loop.ffma_ops_per_warp + loop.lds_wf_per_warp
    load_stall = loop.ldg_batches * mem_lat
    bar_stall = loop.bar_ops * bar_lat

    stall_full = load_stall + bar_stall
    stall_ovlp = max(0, load_stall - consume_cyc) + bar_stall

    hide_budget = (c_sub - 1) * active_cta_sub
    unhidden_full = max(0, stall_full - hide_budget)
    unhidden_ovlp = max(0, stall_ovlp - hide_budget)

    wave_cycles = (k_tiles - loop.overlap_tiles) * (per_wave_active + unhidden_full) + (
        loop.overlap_tiles * (per_wave_active + unhidden_ovlp)
    )
    wave_ns = wave_cycles / freq

    has_lsu = "lsu" in hw.local
    lsu_work_per_cta = k_tiles * max(Fraction(lsu_wf_per_cta), issue_per_cta)
    group_flops = 2 * bm * bn * k

    costs = []
    for s in rows:
        io = (s.valid if masked else bm) * (k + bn)
        memory = width * (io + s.miss * k * bn)
        service: dict[str, int | Fraction] = {engine: group_flops, "memory": memory}
        bounds = [
            wave_ns,
            Fraction(group_flops) / hw.peaks[sig],
            Fraction(memory) / hw.shared["memory"],
        ]
        if has_lsu:
            service["lsu"] = lsu_work_per_cta
            bounds.append(lsu_work_per_cta / hw.local["lsu"])
        costs.append(
            (
                KernelCost(
                    "subcore_gemm",
                    max(bounds),
                    service,
                    signature=sig,
                ),
            )
        )

    plan_space = dict(space or {})
    return ExecutionPlan(
        task.key,
        costs[0],
        groups,
        plan_space,
        launch_ns=launch_ns,
        evidence=evidence,
        other_groups=tuple(costs[1:]),
        details=task.record()
        | dict(
            backend="subcore_analytical",
            tile=[bm, bn],
            k_tile=k_tile,
            cache_strips=cache,
            masked=masked,
            hardware_digest=hw.digest,
            warps_per_cta=warps_per_cta,
            max_ctas_per_sm=max_ctas_per_sm,
            subcores_per_sm=subcores_per_sm,
            ctas_per_sm=ctas_per_sm,
            res_ctas=res_ctas,
            waves=waves,
            c_sub=c_sub,
            lsu_wf_per_cta=lsu_wf_per_cta,
            hide_budget=hide_budget,
            unhidden_full=unhidden_full,
            unhidden_ovlp=unhidden_ovlp,
            wave_cycles=str(wave_cycles),
            loop_summary=asdict(loop),
            executed_flops=groups * group_flops,
            weight_ddr_bytes=sum(s.miss for s in rows) * width * k * bn,
        ),
    )
