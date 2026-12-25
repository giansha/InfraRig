"""Freeze, verify, cross-check, and score the unseen mixed-length cold-prefix serving holdout (Gate 3.3a).

Mathematical Model:
    Combines unmodified ``host_backpressure.py`` (work-conserving ``K``-segment pipelined
    Host-GPU actor pair coupled through ``command_ring_buffer@1``, ``D = 4``,
    ``sync_blocking = True``, ``allow_mixed_batch = False``, ``policy = "prefill_first"``,
    ``spec_accept_weights = [80, 20, 0, 0, 0, 0, 0, 0]``) with M2a's zero-fit SimGrid-style
    WDDM/WSL2 VRAM-spill transfer term for the unseen simultaneous 3-request cold-prefix
    workload ``[6144, 9216, 14336]`` (``output_tokens = 32``, ``admission_cap = 2``,
    ``max_total_tokens = 524288``):

    1. **Linear Allocator Scaling (Exact Rational, from M2a ``mt524288`` Telemetry):**
       From disclosed M2a ``p0_8192_clean_trace.json`` allocator peaks at
       ``B in {4096, 8192}`` under ``max_total_tokens = 524288``:

           W_chunk(B) = 872.41 + (1729.30 - 872.41) * (B - 4096) / 4096   [MiB]
           R_peak(B)  = 29284  + (30300   - 29284)  * (B - 4096) / 4096   [MiB]

       This yields ``(W_chunk, R_peak) = (443.965, 28776) MiB`` at ``B = 2048``,
       ``(872.41, 29284) MiB`` at ``B = 4096``, and ``(1729.30, 30300) MiB`` at ``B = 8192``.
       Zero target-workload measurements or fitted parameters enter these formulas.

    2. **Zero-Fit Overflow Spill Term (Exact Rational ``Fraction``):**
       For effective dedicated VRAM ceiling ``V_cap = alpha * V_total``
       (``V_total = 32,607 MiB`` on RTX 5090 D):

           f_spill(B, alpha) = clip((R_peak(B) - V_cap) / W_chunk(B), 0, 1)

       Using unmodified ``v3_burst.json`` constants (``L_moe = 40``, ``top_k = 8``,
       ``H = 2048``, BF16 ``2 B``, ``B_pcie = 50 B/ns``):

           B_moe_w2_out(p) = L_moe * top_k * H * 2 * p = 1,310,720 * p   [bytes]
           T_spill(p)      = f_spill(B, alpha) * B_moe_w2_out(p) / B_pcie [ns]

       The per-step GPU service duration is ``T_gpu'(batch) = T_gpu(batch) + T_spill(p)`` for
       prefill steps (``p > 0``) and ``T_gpu(batch)`` for decode steps (``p == 0``).
       Rational spill parameters are stored verbatim inside ``forward_gpu.params`` in the
       exported Schema v1 Model JSON so every ``(budget, scenario)`` has a distinct,
       self-describing ``model_sha256``.

    3. **Deterministic Sensitivity Scenarios (NOT Probability Intervals):**
       - ``strict_early_spill``: ``alpha = 89/100`` (``V_cap = 29,020.23 MiB``; matches M2a
         ``sens_res_0p89_vram_total`` to bracket the soft-cliff partial spill observed on
         ``4096 @ 524288``).
       - ``central``: ``alpha = 90/100`` (``V_cap = 29,346.30 MiB``; matches M2a primary
         zero-fit ``zero_fit_res_0p90_vram_total``).
       - ``mild_spill``: ``alpha = 92/100`` (``V_cap = 29,998.44 MiB``; matches M2a
         ``sens_res_0p92_vram_total``).
       - ``optimistic_no_spill``: ``alpha = 95/100`` (``V_cap = 30,976.65 MiB``; counterfactual
         headroom equivalent to ``mt131072`` with zero spill for all candidates).

    4. **SLO, Tie-Band, and Cross-Scenario Consensus / Abstention:**
       Per-request SLO passes iff ``ttft_ms <= 0.25 * prompt_tokens``
       (``1536 / 2304 / 3584 ms``) and ``tpot_ms <= 20.0 ms``. Goodput is
       ``passed_requests / (makespan_ms / 1000)``. Tie band is ``3.0%``.
       A unique consensus recommendation is emitted only when all scenarios in the
       declared bracket agree on the same unique winner outside the ``3.0%`` tie band;
       otherwise ``consensus_choice = null`` (honest abstention).

Reference(s):
    - ``experiments/qwen/SERVICE_MIXED_COLD_PROTOCOL.md`` (Gate 3.3a pre-registered protocol).
    - ``experiments/qwen/host_backpressure.py`` (unmodified gem5 ``AQLRingBuffer`` /
      ``BLOCKED_BBIT`` + Vidur-style decomposed host model).
    - ``experiments/qwen/prefill_8192_diagnosis.py`` & ``docs/zh/PREFILL_8192_DIAGNOSIS.md``
      (M2a clean-clock 2x2 causal diagnosis and SimGrid-style WDDM VRAM spill term).
    - ``infrarig/analysis/hybrid_replay.py`` (M2b Chakra-style hybrid trace replay, clock
      validation, and earliest-divergence locator).
    - ``experiments/qwen/data/p0_8192_clean_trace.json`` & ``experiments/qwen/data/v3_burst.json``.

Applicability:
    Offline deterministic freeze, verification, M2b x M2a cross-check, and post-freeze scoring
    for Gate 3.3a (``service-mixed-cold``) on RTX 5090 D WSL2 ``Ubuntu-Qwen4`` serving
    ``Qwen4-35B-A3B-NVFP4`` with ``max_total_tokens = 524288``, ``admission_cap = 2``, and
    ``chunked_prefill_size in {2048, 4096, 8192}``.

Simplifications & Omissions:
    - Reuses ``host_backpressure.py``'s uniform ``K = 10`` prefill segment split and fixed
      ``[80, 20, 0, 0, 0, 0, 0, 0]`` DFLASH acceptance weights rather than modeling stochastic
      per-token acceptance or layer-wise GQA/GDN asymmetry.
    - Linearly extrapolates M2a's ``{4096, 8192}`` ``peak_reserved_mib`` and
      ``working_set_delta_mib`` to ``B = 2048`` rather than running a pre-freeze measurement.
    - Models WDDM residency eviction with a sharp threshold ``V_cap`` per scenario rather than
      a fragmentation-aware soft curve; does not separately decompose ``QSA_Q_PREP``'s constant
      per-call slowdown or ``GEMM_even``'s ``tok = 8192``-only spill.
    - Sensitivity scenarios are deterministic structural brackets, not calibrated probability
      intervals.
"""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from infrarig import Model
from infrarig.assembly.contracts import ComponentType, Port
from infrarig.components.device import batching as device_batching
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components

from infrarig.analysis.hybrid_replay import (
    ObservedSlice,
    TraceWindow,
    locate_earliest_divergence,
    run_hybrid_replay,
    validate_observed_trace,
)

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
FROZEN_PATH = ROOT / "service_mixed_cold_frozen.json"
PROTOCOL_PATH = ROOT / "SERVICE_MIXED_COLD_PROTOCOL.md"

CANDIDATE_ID = "service-mixed-cold"
GATE = "3.3a"
PINNED_MAX_TOTAL_TOKENS = 524_288
ADMISSION_CAP = 2
PROMPT_TOKENS: tuple[int, ...] = (6144, 9216, 14336)
OUTPUT_TOKENS_EACH = 32
BUDGETS: tuple[int, ...] = (2048, 4096, 8192)
REQUIRED_MIN_BLOCKS = 6

# Pre-registered SLO bounds (unchanged from SERVICE_MIXED_COLD_PROTOCOL.md §5)
TTFT_MS_PER_PROMPT_TOKEN = Fraction(1, 4)  # 0.25 ms / token -> 1536, 2304, 3584 ms
MAX_TPOT_MS = Fraction(20, 1)
TIE_BAND = Fraction(3, 100)  # 3.0%
MAX_MAD_PCT = Fraction(10, 1)  # 10.0%
MAX_REGRET_PCT = Fraction(5, 1)  # 5.0%

# Explicit deterministic sensitivity scenarios (NOT probability intervals).
# Primary M2a mt524288 spill bracket mirrors prefill_8192_diagnosis.py {0.89, 0.90, 0.92};
# optimistic_no_spill (0.95) represents the unspilled / mt131072-equivalent counterfactual.
SCENARIO_SPECS: tuple[tuple[str, Fraction, str, bool], ...] = (
    (
        "strict_early_spill",
        Fraction(89, 100),
        "M2a sens_res_0p89_vram_total (brackets 4096@524288 partial soft-cliff spill)",
        True,
    ),
    (
        "central",
        Fraction(90, 100),
        "M2a primary zero_fit_res_0p90_vram_total (10% WDDM/CUDA driver reserve)",
        True,
    ),
    (
        "mild_spill",
        Fraction(92, 100),
        "M2a sens_res_0p92_vram_total (milder 8192 spill threshold)",
        True,
    ),
    (
        "optimistic_no_spill",
        Fraction(95, 100),
        "Counterfactual high-headroom no-spill regime (equivalent to mt131072)",
        False,
    ),
)

_BATCH_UNIT = "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens"
_STEP_DONE_UNIT = "batch_id,status"
_VRAM_TOTAL_MIB = Fraction(int(m2a.VRAM_TOTAL_MIB))
_MT524288_WS_4096 = Fraction(87241, 100)
_MT524288_WS_8192 = Fraction(172930, 100)
_MT524288_RES_4096 = Fraction(29284)
_MT524288_RES_8192 = Fraction(30300)
_HOST_CFG = hb.HostBackpressureConfig(
    segments_per_prefill=10,
    queue_depth=4,
    sync_blocking=True,
)


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest_payload(payload: Any) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _frac_pair(val: Fraction) -> list[int]:
    return [int(val.numerator), int(val.denominator)]


def _frac_str(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _ns_to_ms(val: int | Fraction) -> float:
    return float(Fraction(val) / Fraction(1_000_000))


def generate_cold_prefix_seed(block: int, budget: int, req_idx: int) -> str:
    """Return the canonical pre-registered cold-prefix seed string for ``(b, c, r)``."""
    return f"{CANDIDATE_ID}:b{block}:c{budget}:r{req_idx}"


def derive_cold_prefix_sha256(block: int, budget: int, req_idx: int) -> str:
    """Return SHA-256 hex digest of the canonical cold-prefix seed."""
    return sha256(generate_cold_prefix_seed(block, budget, req_idx).encode("utf-8")).hexdigest()


def allocator_estimate_mt524288(budget: int) -> tuple[Fraction, Fraction]:
    """Return exact rational ``(working_set_delta_mib, peak_reserved_mib)`` for ``mt524288``."""
    slope_frac = Fraction(budget - 4096, 4096)
    ws_mib = _MT524288_WS_4096 + (_MT524288_WS_8192 - _MT524288_WS_4096) * slope_frac
    res_mib = _MT524288_RES_4096 + (_MT524288_RES_8192 - _MT524288_RES_4096) * slope_frac
    return ws_mib, res_mib


def compute_spill_fraction(budget: int, cap_frac: Fraction) -> dict[str, Any]:
    """Compute exact rational WDDM spill fraction ``clip((R_peak - V_cap) / W_chunk, 0, 1)``."""
    ws_mib, res_mib = allocator_estimate_mt524288(budget)
    v_cap_mib = cap_frac * _VRAM_TOTAL_MIB
    if ws_mib <= 0 or res_mib <= v_cap_mib:
        f_spill = Fraction(0)
    else:
        f_spill = min(Fraction(1), (res_mib - v_cap_mib) / ws_mib)
    return {
        "working_set_delta_mib": ws_mib,
        "peak_reserved_mib": res_mib,
        "v_cap_mib": v_cap_mib,
        "f_spill": f_spill,
        "source_mode": "m2a_measured_mt524288" if budget in (4096, 8192) else "linear_extrapolation_from_4096_8192",
    }


def _make_spill_gpu_segment_type(base_oracle):
    """Create a self-describing ``gpu_spill_oracle@1`` component reading spill params from JSON."""

    def factory(ctx):
        p = ctx.params
        seg_prefill = p["segments_per_prefill"]
        seg_decode = p["segments_per_decode"]
        f_spill = Fraction(p["f_spill_num"], p["f_spill_den"])
        b_per_tok = int(p["b_moe_w2_out_per_tok_bytes"])
        pcie_bw = Fraction(p["pcie_bw_b_per_ns_num"], p["pcie_bw_b_per_ns_den"])
        actor = ctx.actor

        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                if state is not None:
                    raise RuntimeError(f"{actor}: overlapping GPU segment received")
                batch = event.payload
                seg_id, p_tok = batch[0], batch[1]
                k = seg_prefill if p_tok > 0 else seg_decode
                dur = base_oracle(batch)
                if p_tok > 0 and f_spill > 0:
                    dur += f_spill * Fraction(p_tok * b_per_tok) / pcie_bw
                seg_dur = dur / k
                aid = f"{actor}:{seg_id}:gpu"
                return (seg_id, aid), (Start(aid, Fixed(seg_dur), correlation_ids=(seg_id,)),)
            if isinstance(event, Finished) and event.outcome == "COMPLETED":
                if state is None or event.activity_id != state[1]:
                    raise RuntimeError(f"{actor}: unexpected Finished {event!r}")
                return None, (Emit("done", (state[0], "ok")),)
            raise RuntimeError(f"{actor}: unexpected event {event!r}")

        return react

    return ComponentType(
        factory,
        inputs={"work": Port("batch@1", _BATCH_UNIT, validate=device_batching.validate_batch)},
        outputs={
            "done": Port(
                "step_done@1", _STEP_DONE_UNIT, validate=device_batching.validate_step_done
            )
        },
        costs=("compute", "transfer"),
    )


def _prepare_mixed_doc(budget: int) -> dict[str, Any]:
    """Construct the unmodified Schema v1 base document for ``[6144, 9216, 14336]``."""
    doc = copy.deepcopy(hb.BASE.document)
    doc["inputs"] = doc["inputs"][: len(PROMPT_TOKENS)]
    for idx, (item, pt) in enumerate(zip(doc["inputs"], PROMPT_TOKENS)):
        item["at_ns"] = 0
        item["payload"][0] = f"r{idx}"
        item["payload"][1] = pt
        item["payload"][2] = OUTPUT_TOKENS_EACH
        item["payload"][3] = f"cold_k{idx}"
        item["payload"][4] = pt
        item["payload"][5] = 0
    doc["components"]["sched"]["params"].update(
        max_num_batched_tokens=budget,
        max_num_seqs=ADMISSION_CAP,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_accept_weights=list(hb.OBSERVED_SPEC12_WEIGHTS),
    )
    return doc


def simulate_candidate(
    budget: int,
    scenario_name: str,
    cap_frac: Fraction,
    *,
    scheduler: str = "heap",
) -> dict[str, Any]:
    """Run one ``(chunked_prefill_size, scenario)`` Schema v1 DES simulation."""
    if scheduler not in ("heap", "simpy"):
        raise ValueError(f"unsupported scheduler: {scheduler!r}")
    spill = compute_spill_fraction(budget, cap_frac)
    f_spill: Fraction = spill["f_spill"]
    doc = _prepare_mixed_doc(budget)
    patched, base_oracle = hb._replace_forward_with_ring(doc, _HOST_CFG)

    # Encode spill parameters directly inside Schema v1 Model JSON for distinct model_sha256.
    patched["metadata"]["scenario"] = f"{CANDIDATE_ID}:{scenario_name}:b{budget}"
    patched["metadata"]["max_total_tokens"] = PINNED_MAX_TOTAL_TOKENS
    patched["metadata"]["admission_cap"] = ADMISSION_CAP
    patched["metadata"]["spill_model"] = {
        "name": "m2a_simgrid_wddm_vram_spill_v1",
        "scenario": scenario_name,
        "vram_total_mib": _frac_str(_VRAM_TOTAL_MIB),
        "v_cap_frac": _frac_str(cap_frac),
        "v_cap_mib": _frac_str(spill["v_cap_mib"]),
        "peak_reserved_mib": _frac_str(spill["peak_reserved_mib"]),
        "working_set_delta_mib": _frac_str(spill["working_set_delta_mib"]),
        "f_spill": _frac_str(f_spill),
        "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
        "pcie_bw_b_per_ns": _frac_str(m2a.PCIE_BW_B_PER_NS),
        "allocator_source": spill["source_mode"],
    }
    patched["components"]["forward_gpu"] = {
        "type": "gpu_spill_oracle@1",
        "scope": "forward_gpu",
        "bind": {},
        "params": {
            "segments_per_prefill": _HOST_CFG.segments_per_prefill,
            "segments_per_decode": 1,
            "f_spill_num": int(f_spill.numerator),
            "f_spill_den": int(f_spill.denominator),
            "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
            "pcie_bw_b_per_ns_num": int(m2a.PCIE_BW_B_PER_NS.numerator),
            "pcie_bw_b_per_ns_den": int(m2a.PCIE_BW_B_PER_NS.denominator),
        },
    }

    registry = components()
    registry["gpu_spill_oracle@1"] = _make_spill_gpu_segment_type(base_oracle)
    sched_cls = HeapScheduler if scheduler == "heap" else SimPyScheduler
    model = Model(patched)
    result = model.build(registry, scheduler=sched_cls).run()
    if result.reason != "Completed":
        raise RuntimeError(f"simulation failed ({budget}, {scenario_name}): {result.reason}")

    reports = {
        actor: registry[node["type"]].finish(result.states[actor], node["params"])
        for actor, node in patched["components"].items()
        if registry[node["type"]].finish
    }
    raw_reqs = reports["client"]["requests"]
    fwd = reports["forward"]

    makespan_ns = max(Fraction(r["completed_ns"]) for r in raw_reqs.values())
    drain_ns = Fraction(result.now)
    per_request: list[dict[str, Any]] = []
    passed_count = 0
    for idx, pt in enumerate(PROMPT_TOKENS):
        rkey = f"r{idx}"
        r = raw_reqs[rkey]
        ttft_ns = Fraction(r["ttft_ns"])
        lat_ns = Fraction(r["latency_ns"])
        comp_ns = Fraction(r["completed_ns"])
        gen_tok = int(r["generated_tokens"])
        tpot_ns = (lat_ns - ttft_ns) / Fraction(gen_tok - 1)
        ttft_limit_ms = pt * TTFT_MS_PER_PROMPT_TOKEN
        ttft_ok = (ttft_ns / Fraction(1_000_000)) <= ttft_limit_ms
        tpot_ok = (tpot_ns / Fraction(1_000_000)) <= MAX_TPOT_MS
        slo_ok = bool(ttft_ok and tpot_ok)
        passed_count += int(slo_ok)
        per_request.append(
            {
                "id": rkey,
                "prompt_tokens": pt,
                "output_tokens": gen_tok,
                "ttft_ns": _frac_str(ttft_ns),
                "ttft_ms": round(_ns_to_ms(ttft_ns), 4),
                "ttft_limit_ms": float(ttft_limit_ms),
                "ttft_ok": ttft_ok,
                "tpot_ns": _frac_str(tpot_ns),
                "tpot_ms": round(_ns_to_ms(tpot_ns), 4),
                "tpot_limit_ms": float(MAX_TPOT_MS),
                "tpot_ok": tpot_ok,
                "completed_ns": _frac_str(comp_ns),
                "completed_ms": round(_ns_to_ms(comp_ns), 4),
                "slo_ok": slo_ok,
            }
        )

    goodput_rps = Fraction(passed_count * 1_000_000_000, 1) / makespan_ns
    total_prompt = sum(PROMPT_TOKENS)
    spill_total_ns = (
        f_spill * Fraction(total_prompt * m2a.B_MOE_W2_OUT_PER_TOK) / m2a.PCIE_BW_B_PER_NS
    )
    return {
        "budget": budget,
        "scenario": scenario_name,
        "scheduler": scheduler,
        "model_sha256": model.sha256,
        "v_cap_frac": _frac_str(cap_frac),
        "v_cap_mib": round(float(spill["v_cap_mib"]), 2),
        "peak_reserved_mib": round(float(spill["peak_reserved_mib"]), 2),
        "working_set_delta_mib": round(float(spill["working_set_delta_mib"]), 2),
        "allocator_source": spill["source_mode"],
        "f_spill": round(float(f_spill), 6),
        "f_spill_exact": _frac_str(f_spill),
        "spill_total_ms": round(_ns_to_ms(spill_total_ns), 4),
        "prefill_steps": int(fwd["prefill_steps"]),
        "decode_steps": int(fwd["decode_steps"]),
        "mixed_steps": int(fwd["mixed_steps"]),
        "total_gpu_ms": round(_ns_to_ms(fwd["total_gpu_ns"]), 4),
        "exposed_host_ms": round(_ns_to_ms(fwd["exposed_host_ns"]), 4),
        "sync_wait_ms": round(_ns_to_ms(fwd["sync_wait_ns"]), 4),
        "ring_backpressure_ms": round(_ns_to_ms(fwd["ring_backpressure_ns"]), 4),
        "makespan_ns": _frac_str(makespan_ns),
        "makespan_ms": round(_ns_to_ms(makespan_ns), 4),
        "drain_ms": round(_ns_to_ms(drain_ns), 4),
        "passed_requests": passed_count,
        "total_requests": len(PROMPT_TOKENS),
        "goodput_rps": round(float(goodput_rps), 6),
        "goodput_rps_exact": _frac_str(goodput_rps),
        "prefill_shapes": fwd["prefill_shapes"],
        "requests": per_request,
    }


def _evaluate_scenario_ranking(points: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compute exact 3% tie-band winners and unique selections for makespan and goodput."""
    makespans = {b: Fraction(p["makespan_ns"]) for b, p in points.items()}
    min_ms = min(makespans.values())
    ms_within_tie = sorted(
        int(b) for b, val in makespans.items() if val <= min_ms * (Fraction(1) + TIE_BAND)
    )
    ms_best = sorted(int(b) for b, val in makespans.items() if val == min_ms)

    goodputs = {b: Fraction(p["goodput_rps_exact"]) for b, p in points.items()}
    max_gp = max(goodputs.values())
    gp_within_tie = sorted(
        int(b)
        for b, val in goodputs.items()
        if max_gp > 0 and val >= max_gp * (Fraction(1) - TIE_BAND)
    )
    gp_best = sorted(int(b) for b, val in goodputs.items() if max_gp > 0 and val == max_gp)

    return {
        "makespan_best": ms_best,
        "makespan_within_3pct": ms_within_tie,
        "makespan_unique_winner": ms_within_tie[0] if len(ms_within_tie) == 1 else None,
        "goodput_best": gp_best,
        "goodput_within_3pct": gp_within_tie,
        "goodput_unique_winner": gp_within_tie[0] if len(gp_within_tie) == 1 else None,
    }


def _consensus_over(
    rankings: dict[str, dict[str, Any]],
    scenario_names: list[str],
    metric: str,
) -> dict[str, Any]:
    key = f"{metric}_unique_winner"
    tie_key = f"{metric}_within_3pct"
    per_sc = {name: rankings[name][key] for name in scenario_names}
    unique_vals = set(per_sc.values())
    if len(unique_vals) == 1 and next(iter(unique_vals)) is not None:
        choice = next(iter(unique_vals))
        abstained = False
        reason = f"all {len(scenario_names)} scenarios agree uniquely on budget={choice} outside 3% tie band"
    else:
        choice = None
        abstained = True
        reason = (
            f"scenarios disagree or tie within 3%: {per_sc}; "
            "honest abstention per pre-registered consensus rule"
        )
    common_excluded = [
        b
        for b in BUDGETS
        if all(b not in rankings[name][tie_key] for name in scenario_names)
    ]
    return {
        "scenarios": scenario_names,
        "per_scenario_unique_winner": per_sc,
        "consensus_choice": choice,
        "abstained": abstained,
        "commonly_excluded_budgets": common_excluded,
        "reason": reason,
    }


def _build_m2a_trace_window(entry: dict[str, Any], name: str) -> TraceWindow:
    cc = entry["clock_check"]
    slices: list[ObservedSlice] = []
    cursor_ns = 0
    for step_id, st in enumerate(entry["moe_and_qsa_steps"]):
        dur_ns = round(float(st["wall_ms"]) * 1_000_000)
        slices.append(
            ObservedSlice(
                step_id=step_id,
                scope="prefill",
                start_ns=cursor_ns,
                end_ns=cursor_ns + dur_ns,
                kind="step",
                metadata={
                    "nseq": int(st["nseq"]),
                    "ntok": int(st["ntok"]),
                    "kv": int(st["kv"]),
                    "ksum_ms": float(st["ksum_ms"]),
                },
            )
        )
        cursor_ns += dur_ns
    return TraceWindow(
        name=name,
        slices=tuple(slices),
        clock_domain="unified" if cc["passed"] else "skewed",
        batch_count=len(slices),
        token_count=sum(int(st["ntok"]) for st in entry["moe_and_qsa_steps"]),
        metadata={
            "clock_check": {
                "kernel_events": int(cc["total_kernels"]),
                "host_after_kernel_end": int(cc["runtime"]["host_after_kernel_end"]),
            },
            "cross_domain_order_check_passed": bool(cc["passed"]),
        },
    )


def run_m2b_m2a_crosscheck() -> dict[str, Any]:
    """Cross-check M2a clean ``nsys`` step summaries with M2b hybrid replay & divergence locator."""
    archive = m2a.load_archive()
    doc8 = hb._prepare_doc(
        "burst",
        8192,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_accept_weights=hb.OBSERVED_SPEC12_WEIGHTS,
    )
    _, base_oracle = hb._replace_forward_with_ring(doc8, _HOST_CFG)

    def predicted_step_wall_ns(meta: dict[str, Any], f_spill: Fraction) -> Fraction:
        p, nseq, kv = meta["ntok"], meta["nseq"], meta["kv"]
        t_gpu = base_oracle(("probe", p, 0, 0, nseq, kv))
        t_spill = (
            f_spill * Fraction(p * m2a.B_MOE_W2_OUT_PER_TOK) / m2a.PCIE_BW_B_PER_NS
            if f_spill > 0
            else Fraction(0)
        )
        sched_ns = _HOST_CFG.sched_fixed_ns + _HOST_CFG.sched_per_seq_ns * nseq
        prep_ns = _HOST_CFG.prep_fixed_ns + _HOST_CFG.prep_per_seq_ns * nseq
        launch_ns = _HOST_CFG.kernels_per_step * _HOST_CFG.eager_per_kernel_ns
        post_ns = _HOST_CFG.post_fixed_ns + _HOST_CFG.post_per_seq_ns * nseq
        return t_gpu + t_spill + sched_ns + prep_ns + launch_ns + post_ns

    cases: list[tuple[str, str, Fraction]] = [
        ("4096_mt131072", "no_spill_base", Fraction(0)),
        ("8192_mt131072", "no_spill_base", Fraction(0)),
        ("4096_mt524288", "no_spill_base", Fraction(0)),
        ("8192_mt524288", "no_spill_base", Fraction(0)),
        (
            "4096_mt524288",
            "central_0p90",
            compute_spill_fraction(4096, Fraction(90, 100))["f_spill"],
        ),
        (
            "8192_mt524288",
            "central_0p90",
            compute_spill_fraction(8192, Fraction(90, 100))["f_spill"],
        ),
        (
            "4096_mt524288",
            "strict_0p89",
            compute_spill_fraction(4096, Fraction(89, 100))["f_spill"],
        ),
        (
            "8192_mt524288",
            "strict_0p89",
            compute_spill_fraction(8192, Fraction(89, 100))["f_spill"],
        ),
    ]

    results: list[dict[str, Any]] = []
    for run_key, model_label, f_spill in cases:
        window = _build_m2a_trace_window(archive["runs"][run_key], run_key)
        val = validate_observed_trace(window, strict=True)
        replacements = {
            f"{sl.step_id}:prefill": predicted_step_wall_ns(sl.metadata, f_spill)
            for sl in window.slices
        }
        replay_heap = run_hybrid_replay(window, replacements=replacements, scheduler="heap")
        replay_simpy = run_hybrid_replay(window, replacements=replacements, scheduler="simpy")
        if replay_heap["total_ns"] != replay_simpy["total_ns"]:
            raise RuntimeError(f"M2b Heap/SimPy mismatch on {run_key}/{model_label}")
        div = locate_earliest_divergence(
            window,
            replay_heap["simulated_window"],
            rel_threshold=0.05,
            abs_threshold_ns=1_000_000,
        )
        conserved = (
            div["structural_delta_ns"]
            + div["step_service_delta_ns"]
            + div["exposed_wait_delta_ns"]
            == div["total_delta_ns"]
        )
        if not conserved:
            raise RuntimeError(f"M2b delta conservation failed on {run_key}/{model_label}")
        ed = div["earliest_divergence"]
        results.append(
            {
                "run_key": run_key,
                "model_label": model_label,
                "f_spill": round(float(f_spill), 6),
                "clock_passed": bool(val["passed"]),
                "clock_violations": int(val["violations"]),
                "kernel_events": int(val["kernel_events"]),
                "observed_prefill_ms": round(div["observed_total_ns"] / 1e6, 3),
                "simulated_prefill_ms": round(div["simulated_total_ns"] / 1e6, 3),
                "total_delta_ms": round(div["total_delta_ns"] / 1e6, 3),
                "step_service_delta_ms": round(div["step_service_delta_ns"] / 1e6, 3),
                "exposed_wait_delta_ms": round(div["exposed_wait_delta_ns"] / 1e6, 3),
                "structural_delta_ms": round(div["structural_delta_ns"] / 1e6, 3),
                "conservation_exact": conserved,
                "heap_simpy_match": True,
                "replay_model_sha256": replay_heap["model_sha256"],
                "divergent_steps": len(div["divergences"]),
                "earliest_divergence": (
                    {
                        "step_id": int(ed["step_id"]),
                        "observed_ms": round(ed["observed_ns"] / 1e6, 3),
                        "simulated_ms": round(ed["simulated_ns"] / 1e6, 3),
                        "delta_ms": round(ed["delta_ns"] / 1e6, 3),
                        "rel_delta_pct": round(ed["rel_delta"] * 100.0, 2),
                        "divergence_type": ed["divergence_type"],
                    }
                    if ed is not None
                    else None
                ),
            }
        )

    base_8k = next(r for r in results if r["run_key"] == "8192_mt524288" and r["model_label"] == "no_spill_base")
    cent_8k = next(r for r in results if r["run_key"] == "8192_mt524288" and r["model_label"] == "central_0p90")
    resolved_ms = base_8k["step_service_delta_ms"] - cent_8k["step_service_delta_ms"]
    resolved_pct = (
        round((1.0 - abs(cent_8k["step_service_delta_ms"]) / abs(base_8k["step_service_delta_ms"])) * 100.0, 1)
        if base_8k["step_service_delta_ms"] != 0
        else 0.0
    )
    return {
        "evidence": "M2b hybrid_replay cross-check over M2a clean nsys 2026.1.3 step summaries",
        "thresholds": {"rel_threshold": 0.05, "abs_threshold_ns": 1_000_000},
        "all_clocks_passed": all(r["clock_passed"] and r["clock_violations"] == 0 for r in results),
        "all_conservation_exact": all(r["conservation_exact"] for r in results),
        "all_heap_simpy_parity": all(r["heap_simpy_match"] for r in results),
        "spill_8192_delta_resolved_ms": round(-resolved_ms, 3),
        "spill_8192_delta_resolved_pct": resolved_pct,
        "cases": results,
    }


def build_frozen_data() -> dict[str, Any]:
    """Build the complete immutable Gate 3.3a forecast payload and verify Heap/SimPy parity."""
    scenarios_out: dict[str, Any] = {}
    rankings: dict[str, dict[str, Any]] = {}
    parity_checks: list[dict[str, Any]] = []

    for sc_name, cap_frac, desc, in_spill_bracket in SCENARIO_SPECS:
        points: dict[str, dict[str, Any]] = {}
        for budget in BUDGETS:
            heap_res = simulate_candidate(budget, sc_name, cap_frac, scheduler="heap")
            simpy_res = simulate_candidate(budget, sc_name, cap_frac, scheduler="simpy")
            parity_ok = (
                heap_res["model_sha256"] == simpy_res["model_sha256"]
                and heap_res["makespan_ns"] == simpy_res["makespan_ns"]
                and heap_res["prefill_steps"] == simpy_res["prefill_steps"]
                and heap_res["decode_steps"] == simpy_res["decode_steps"]
                and heap_res["goodput_rps_exact"] == simpy_res["goodput_rps_exact"]
                and heap_res["requests"] == simpy_res["requests"]
            )
            if not parity_ok:
                raise RuntimeError(f"Heap/SimPy parity mismatch for ({sc_name}, {budget})")
            parity_checks.append(
                {
                    "scenario": sc_name,
                    "budget": budget,
                    "model_sha256": heap_res["model_sha256"],
                    "match": True,
                }
            )
            points[str(budget)] = heap_res
        rank = _evaluate_scenario_ranking(points)
        rankings[sc_name] = rank
        scenarios_out[sc_name] = {
            "description": desc,
            "is_probability_interval": False,
            "in_mt524288_spill_bracket": in_spill_bracket,
            "v_cap_frac": _frac_str(cap_frac),
            "v_cap_mib": round(float(cap_frac * _VRAM_TOTAL_MIB), 2),
            "ranking": rank,
            "points": points,
        }

    spill_bracket_names = [name for name, _, _, in_b in SCENARIO_SPECS if in_b]
    all_names = [name for name, _, _, _ in SCENARIO_SPECS]
    consensus = {
        "mt524288_spill_bracket": {
            "makespan": _consensus_over(rankings, spill_bracket_names, "makespan"),
            "goodput": _consensus_over(rankings, spill_bracket_names, "goodput"),
        },
        "all_four_scenarios": {
            "makespan": _consensus_over(rankings, all_names, "makespan"),
            "goodput": _consensus_over(rankings, all_names, "goodput"),
        },
    }

    crosscheck = run_m2b_m2a_crosscheck()
    sources = {
        "experiments/qwen/host_backpressure.py": _sha256_lf(ROOT / "host_backpressure.py"),
        "experiments/qwen/prefill_8192_diagnosis.py": _sha256_lf(ROOT / "prefill_8192_diagnosis.py"),
        "experiments/qwen/data/p0_8192_clean_trace.json": _sha256_lf(
            ROOT / "data" / "p0_8192_clean_trace.json"
        ),
        "experiments/qwen/data/v3_burst.json": _sha256_lf(ROOT / "data" / "v3_burst.json"),
        "experiments/qwen/service_mixed_cold_study.py": _sha256_lf(
            ROOT / "service_mixed_cold_study.py"
        ),
        "infrarig/analysis/hybrid_replay.py": _sha256_lf(
            REPO_ROOT / "infrarig" / "analysis" / "hybrid_replay.py"
        ),
    }

    return {
        "schema": 1,
        "gate": GATE,
        "candidate_id": CANDIDATE_ID,
        "status": "frozen_awaiting_reveal",
        "evidence": (
            "pre-measurement Schema v1 DES freeze combining unmodified host_backpressure.py "
            "with M2a zero-fit WDDM VRAM-spill term (zero target-workload fitting)"
        ),
        "workload": {
            "arrival": "simultaneous_t0",
            "prompt_tokens": list(PROMPT_TOKENS),
            "total_prompt_tokens": sum(PROMPT_TOKENS),
            "output_tokens_each": OUTPUT_TOKENS_EACH,
            "admission_cap": ADMISSION_CAP,
            "prefix_isolation": {
                "seed_template": "service-mixed-cold:b{block}:c{budget}:r{req_idx}",
                "hash_fn": "sha256",
                "required_cached_tokens": 0,
                "min_blocks": REQUIRED_MIN_BLOCKS,
                "sample_block0_budget4096_sha256": [
                    derive_cold_prefix_sha256(0, 4096, i) for i in range(len(PROMPT_TOKENS))
                ],
            },
        },
        "serving_stack": {
            "device": "RTX 5090 D (32,607 MiB GDDR7, WSL2 Ubuntu-Qwen4 / Windows WDDM)",
            "model_path": "/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated",
            "sglang_tree": "/opt/qwen4/work/fp4-pv-prefill-sglang/python",
            "max_total_tokens": PINNED_MAX_TOTAL_TOKENS,
            "max_total_tokens_rationale": (
                "Matches unmodified /opt/qwen4/run_qwen4.sh and review/p0_serving_start.sh "
                "so Gate 3.3a directly tests the real WDDM spill regime on RTX 5090 D."
            ),
            "chunked_prefill_size_candidates": list(BUDGETS),
            "allow_mixed_batch": False,
            "policy": "prefill_first",
            "prefill_cuda_graph": False,
            "kv_cache": "fp4",
            "attention_pv": "exact_v_fp16_pv",
            "dflash_spec_decoding": True,
            "dflash_block_size": 8,
            "spec_accept_weights": list(hb.OBSERVED_SPEC12_WEIGHTS),
            "hicache_enabled": True,
            "host_ring_config": {
                "type": "command_ring_buffer@1",
                "segments_per_prefill": _HOST_CFG.segments_per_prefill,
                "queue_depth": _HOST_CFG.queue_depth,
                "sync_blocking": _HOST_CFG.sync_blocking,
            },
        },
        "slo_and_decision_rules": {
            "ttft_ms_per_prompt_token": float(TTFT_MS_PER_PROMPT_TOKEN),
            "ttft_limits_ms": {str(pt): float(pt * TTFT_MS_PER_PROMPT_TOKEN) for pt in PROMPT_TOKENS},
            "max_tpot_ms": float(MAX_TPOT_MS),
            "tie_band_pct": float(TIE_BAND * 100),
            "mad_instability_cap_pct": float(MAX_MAD_PCT),
            "regret_target_pct": float(MAX_REGRET_PCT),
            "naive_baselines": {
                "always_max_chunk": 8192,
                "always_min_chunk": 2048,
            },
        },
        "spill_constants": {
            "vram_total_mib": int(_VRAM_TOTAL_MIB),
            "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
            "pcie_bw_b_per_ns": _frac_str(m2a.PCIE_BW_B_PER_NS),
            "mt524288_allocator_anchors": {
                "4096": {"ws_delta_mib": "872.41", "peak_reserved_mib": "29284"},
                "8192": {"ws_delta_mib": "1729.30", "peak_reserved_mib": "30300"},
                "2048_extrapolated": {
                    "ws_delta_mib": _frac_str(allocator_estimate_mt524288(2048)[0]),
                    "peak_reserved_mib": _frac_str(allocator_estimate_mt524288(2048)[1]),
                },
            },
        },
        "heap_simpy_parity": {
            "all_matched": all(c["match"] for c in parity_checks),
            "count": len(parity_checks),
            "checks": parity_checks,
        },
        "m2b_m2a_crosscheck": crosscheck,
        "consensus": consensus,
        "scenarios": scenarios_out,
        "sources": sources,
    }


def write_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    data = build_frozen_data()
    digest = _digest_payload(data)
    envelope = {"sha256": digest, "data": data}
    path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    return envelope


def verify_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    recorded_sha = envelope["sha256"]
    data = envelope["data"]
    computed_sha = _digest_payload(data)
    if recorded_sha != computed_sha:
        raise ValueError(f"frozen payload SHA-256 mismatch: recorded={recorded_sha} computed={computed_sha}")

    # Verify pinned source hashes.
    for rel_path, expected_hash in data["sources"].items():
        actual_hash = _sha256_lf(REPO_ROOT / rel_path)
        if actual_hash != expected_hash:
            raise ValueError(f"source hash mismatch for {rel_path}: expected={expected_hash} actual={actual_hash}")

    # Re-run every (scenario, budget) and assert exact Heap/SimPy parity and frozen values.
    checked = 0
    for sc_name, cap_frac, _, _ in SCENARIO_SPECS:
        sc_points = data["scenarios"][sc_name]["points"]
        for budget in BUDGETS:
            exp = sc_points[str(budget)]
            got_h = simulate_candidate(budget, sc_name, cap_frac, scheduler="heap")
            got_s = simulate_candidate(budget, sc_name, cap_frac, scheduler="simpy")
            for label, got in (("heap", got_h), ("simpy", got_s)):
                for field in (
                    "model_sha256",
                    "makespan_ns",
                    "prefill_steps",
                    "decode_steps",
                    "passed_requests",
                    "goodput_rps_exact",
                    "f_spill_exact",
                ):
                    if got[field] != exp[field]:
                        raise ValueError(
                            f"replay mismatch ({sc_name}, b={budget}, {label}) field={field}: "
                            f"expected={exp[field]!r} got={got[field]!r}"
                        )
            checked += 1

    return {
        "verified": True,
        "sha256": recorded_sha,
        "sources_checked": len(data["sources"]),
        "candidate_scenarios_checked": checked,
        "heap_simpy_parity": True,
    }


def _relative_mad_pct(values: list[float]) -> float:
    if not values:
        return 0.0
    med = median(values)
    if med == 0:
        return 0.0
    mad = median([abs(v - med) for v in values])
    return (mad / abs(med)) * 100.0


def score_observed(observed_path: Path, frozen_path: Path = FROZEN_PATH) -> dict[str, Any]:
    """Score observed Gate 3.3a JSONL rows against the immutable frozen forecast."""
    verify_info = verify_freeze(frozen_path)
    data = json.loads(frozen_path.read_text(encoding="utf-8"))["data"]
    rows = [
        json.loads(line)
        for line in observed_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    valid_by_budget: dict[int, list[dict[str, Any]]] = {b: [] for b in BUDGETS}
    invalidated: list[dict[str, Any]] = []
    for row in rows:
        budget = int(row.get("chunked_prefill_size", row.get("budget")))
        reqs = row.get("requests", [])
        reasons: list[str] = []
        if row.get("excluded") or row.get("error"):
            reasons.append("row_marked_excluded_or_error")
        if len(reqs) != len(PROMPT_TOKENS):
            reasons.append(f"unexpected_request_count:{len(reqs)}")
        for req in reqs:
            if int(req.get("cached_tokens", -1)) != 0:
                reasons.append(f"nonzero_cached_tokens:{req.get('cached_tokens')}")
            if int(req.get("completion_tokens", -1)) != OUTPUT_TOKENS_EACH:
                reasons.append(f"bad_completion_tokens:{req.get('completion_tokens')}")
        if reasons:
            invalidated.append({"block": row.get("block"), "budget": budget, "reasons": reasons})
            continue

        if "makespan_ms" in row:
            makespan_ms = float(row["makespan_ms"])
        elif "wall_s" in row:
            makespan_ms = float(row["wall_s"]) * 1000.0
        else:
            makespan_ms = max(float(r["wall_s"]) * 1000.0 for r in reqs)

        passed = 0
        for req in reqs:
            pt = int(req["prompt_tokens"])
            ttft_ms = float(req["ttft_ms"]) if "ttft_ms" in req else float(req["ttft_s"]) * 1000.0
            tpot_ms = float(req["tpot_ms"]) if "tpot_ms" in req else float(req["tpot_proxy_s"]) * 1000.0
            if ttft_ms <= float(pt * TTFT_MS_PER_PROMPT_TOKEN) and tpot_ms <= float(MAX_TPOT_MS):
                passed += 1
        goodput_rps = float(row.get("goodput_rps", passed * 1000.0 / makespan_ms))
        valid_by_budget[budget].append(
            {
                "block": row.get("block"),
                "makespan_ms": makespan_ms,
                "goodput_rps": goodput_rps,
                "passed_requests": passed,
            }
        )

    obs_summary: dict[str, Any] = {}
    unstable_budgets: list[int] = []
    for b in BUDGETS:
        items = valid_by_budget[b]
        if not items:
            obs_summary[str(b)] = {"n_valid": 0}
            continue
        ms_vals = [x["makespan_ms"] for x in items]
        gp_vals = [x["goodput_rps"] for x in items]
        rel_mad = _relative_mad_pct(ms_vals)
        if rel_mad > float(MAX_MAD_PCT):
            unstable_budgets.append(b)
        obs_summary[str(b)] = {
            "n_valid": len(items),
            "makespan_med_ms": round(median(ms_vals), 3),
            "makespan_rel_mad_pct": round(rel_mad, 3),
            "goodput_med_rps": round(median(gp_vals), 4),
            "passed_med": median([x["passed_requests"] for x in items]),
        }

    measured_present = [b for b in BUDGETS if obs_summary[str(b)]["n_valid"] > 0]
    true_best_ms_b = (
        min(measured_present, key=lambda b: obs_summary[str(b)]["makespan_med_ms"])
        if measured_present
        else None
    )
    true_best_ms = obs_summary[str(true_best_ms_b)]["makespan_med_ms"] if true_best_ms_b else None
    true_best_gp_b = (
        max(measured_present, key=lambda b: obs_summary[str(b)]["goodput_med_rps"])
        if measured_present
        else None
    )
    true_best_gp = obs_summary[str(true_best_gp_b)]["goodput_med_rps"] if true_best_gp_b else None

    def ms_regret_pct(choice: int | None) -> float | None:
        if choice is None or true_best_ms is None or obs_summary[str(choice)]["n_valid"] == 0:
            return None
        return round((obs_summary[str(choice)]["makespan_med_ms"] - true_best_ms) / true_best_ms * 100.0, 3)

    def gp_regret_pct(choice: int | None) -> float | None:
        if choice is None or true_best_gp is None or true_best_gp == 0 or obs_summary[str(choice)]["n_valid"] == 0:
            return None
        return round((true_best_gp - obs_summary[str(choice)]["goodput_med_rps"]) / true_best_gp * 100.0, 3)

    scenario_metrics: dict[str, Any] = {}
    for sc_name, sc in data["scenarios"].items():
        errs = []
        for b in measured_present:
            obs_ms = obs_summary[str(b)]["makespan_med_ms"]
            pred_ms = sc["points"][str(b)]["makespan_ms"]
            errs.append(abs(pred_ms - obs_ms) / obs_ms * 100.0)
        decidable_pairs = 0
        correct_pairs = 0
        for i, b1 in enumerate(measured_present):
            for b2 in measured_present[i + 1 :]:
                o1 = obs_summary[str(b1)]["makespan_med_ms"]
                o2 = obs_summary[str(b2)]["makespan_med_ms"]
                gap_pct = abs(o1 - o2) / min(o1, o2) * 100.0
                mad_thr = max(
                    float(TIE_BAND * 100),
                    2.0 * max(obs_summary[str(b1)]["makespan_rel_mad_pct"], obs_summary[str(b2)]["makespan_rel_mad_pct"]),
                )
                if gap_pct > mad_thr:
                    decidable_pairs += 1
                    p1 = sc["points"][str(b1)]["makespan_ms"]
                    p2 = sc["points"][str(b2)]["makespan_ms"]
                    if (o1 < o2) == (p1 < p2):
                        correct_pairs += 1
        pick_ms = sc["ranking"]["makespan_unique_winner"]
        pick_gp = sc["ranking"]["goodput_unique_winner"]
        scenario_metrics[sc_name] = {
            "makespan_mape_pct": round(sum(errs) / len(errs), 3) if errs else None,
            "decidable_pairs": decidable_pairs,
            "correct_pairs": correct_pairs,
            "pairwise_accuracy_pct": round(correct_pairs / decidable_pairs * 100.0, 2) if decidable_pairs else None,
            "makespan_pick": pick_ms,
            "makespan_regret_pct": ms_regret_pct(pick_ms),
            "goodput_pick": pick_gp,
            "goodput_regret_pct": gp_regret_pct(pick_gp),
        }

    return {
        "freeze_verified": verify_info["verified"],
        "frozen_sha256": verify_info["sha256"],
        "observed_path": str(observed_path),
        "n_valid_total": sum(obs_summary[str(b)]["n_valid"] for b in BUDGETS),
        "n_invalidated": len(invalidated),
        "invalidated": invalidated,
        "unstable_budgets": unstable_budgets,
        "observed": obs_summary,
        "true_best": {"makespan_budget": true_best_ms_b, "goodput_budget": true_best_gp_b},
        "naive_baselines": {
            "always_max_8192": {
                "makespan_regret_pct": ms_regret_pct(8192),
                "goodput_regret_pct": gp_regret_pct(8192),
            },
            "always_min_2048": {
                "makespan_regret_pct": ms_regret_pct(2048),
                "goodput_regret_pct": gp_regret_pct(2048),
            },
        },
        "consensus": data["consensus"],
        "scenario_metrics": scenario_metrics,
    }


def _print_crosscheck(cc: dict[str, Any]) -> None:
    print("=== M2b x M2a Cross-Check (Clean nsys 2026.1.3 Step Summaries) ===")
    print(
        f"  clocks_passed={cc['all_clocks_passed']} conservation_exact={cc['all_conservation_exact']} "
        f"heap_simpy_parity={cc['all_heap_simpy_parity']}"
    )
    print(
        f"  8192_mt524288 step_service_delta resolved by central 0.90*V_total: "
        f"{cc['spill_8192_delta_resolved_ms']:+.3f} ms ({cc['spill_8192_delta_resolved_pct']:.1f}%)"
    )
    print(
        f"  {'Run':15s} {'Model':14s} {'f_spill':>7s} {'Obs':>8s} {'Sim':>8s} "
        f"{'Delta':>9s} {'Svc':>9s} {'Div':>4s} {'Earliest'}"
    )
    for r in cc["cases"]:
        ed = r["earliest_divergence"]
        ed_str = (
            f"s{ed['step_id']} ({ed['observed_ms']:.1f}->{ed['simulated_ms']:.1f}ms, {ed['rel_delta_pct']:.1f}%)"
            if ed
            else "none"
        )
        print(
            f"  {r['run_key']:15s} {r['model_label']:14s} {r['f_spill']:7.4f} "
            f"{r['observed_prefill_ms']:8.2f} {r['simulated_prefill_ms']:8.2f} "
            f"{r['total_delta_ms']:+9.2f} {r['step_service_delta_ms']:+9.2f} "
            f"{r['divergent_steps']:4d} {ed_str}"
        )


def _print_freeze_summary(envelope: dict[str, Any]) -> None:
    data = envelope["data"]
    print(f"FROZEN: {FROZEN_PATH}")
    print(f"SHA-256: {envelope['sha256']}")
    print(
        f"Heap/SimPy parity: {data['heap_simpy_parity']['all_matched']} "
        f"({data['heap_simpy_parity']['count']} points)"
    )
    print("\n=== Gate 3.3a Predicted Table ([6144, 9216, 14336], cap=2, max_total_tokens=524288) ===")
    for sc_name, sc in data["scenarios"].items():
        print(f"\n  [{sc_name}] V_cap={sc['v_cap_mib']:.2f} MiB ({sc['v_cap_frac']}*V_total)")
        print(
            f"    {'Budget':>6s} {'f_spill':>7s} {'Steps(P/D)':>10s} {'Makespan':>9s} "
            f"{'TTFT (r0/r1/r2)':>21s} {'TPOT (r0/r1/r2)':>20s} {'Goodput':>10s} {'SHA12':>12s}"
        )
        for b in BUDGETS:
            p = sc["points"][str(b)]
            tt = "/".join(f"{r['ttft_ms']:.1f}" for r in p["requests"])
            tp = "/".join(f"{r['tpot_ms']:.2f}" for r in p["requests"])
            print(
                f"    {b:6d} {p['f_spill']:7.4f} {p['prefill_steps']:4d}/{p['decode_steps']:<5d} "
                f"{p['makespan_ms']:9.2f} {tt:>21s} {tp:>20s} "
                f"{p['passed_requests']}/3={p['goodput_rps']:.3f} {p['model_sha256'][:12]:>12s}"
            )
        rk = sc["ranking"]
        print(
            f"    winner(3%): makespan={rk['makespan_unique_winner']} "
            f"(tie={rk['makespan_within_3pct']}), "
            f"goodput={rk['goodput_unique_winner']} (tie={rk['goodput_within_3pct']})"
        )
    print("\n=== Consensus / Honest Abstention ===")
    for br_name, br in data["consensus"].items():
        for metric in ("makespan", "goodput"):
            c = br[metric]
            print(
                f"  {br_name}.{metric}: choice={c['consensus_choice']} "
                f"abstained={c['abstained']} excluded={c['commonly_excluded_budgets']} "
                f"per_sc={c['per_scenario_unique_winner']}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 3.3a service-mixed-cold study CLI")
    parser.add_argument("--cross-check", action="store_true", help="Run M2b x M2a cross-check")
    parser.add_argument("--freeze", action="store_true", help="Build and write frozen forecast JSON")
    parser.add_argument("--verify", action="store_true", help="Verify frozen JSON SHA-256 and replay")
    parser.add_argument("--score", type=Path, help="Score observed JSONL against frozen forecast")
    args = parser.parse_args(argv)

    if not any((args.cross_check, args.freeze, args.verify, args.score)):
        parser.print_help()
        return 1

    if args.cross_check:
        _print_crosscheck(run_m2b_m2a_crosscheck())
    if args.freeze:
        env = write_freeze(FROZEN_PATH)
        _print_freeze_summary(env)
    if args.verify:
        info = verify_freeze(FROZEN_PATH)
        print(json.dumps(info, indent=2))
    if args.score is not None:
        report = score_observed(args.score, FROZEN_PATH)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
