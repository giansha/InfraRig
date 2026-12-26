"""Freeze, verify, and score the D3 prospective multi-dimensional RTX 5090 D serving DSE holdout.

Mathematical Model:
    Evaluates a 12-candidate 3D design space over the unseen simultaneous 4-request
    heterogeneous cold-prefix workload ``[4096, 8192, 12288, 16384]``
    (``total = 40,960`` prompt tokens, ``output_tokens = 32`` each, arrival ``t = 0``)
    via the native Layer-2 ``infrarig.library.dse.run_workspace_dse`` orchestrator:

    1. **Design Space (3 Axes, 12 Candidates):**
       - ``chunked_prefill_size`` in ``{2048, 4096, 8192}`` tokens
       - ``admission_cap`` in ``{1, 2}`` concurrent running requests
       - ``max_total_tokens`` in ``{131072, 524288}`` KV pool capacity tokens
       ``budget_k = 2`` yields a ``10/12 = 83.33%`` candidate retest reduction.

    2. **Pure-Catalog Schema v1 Model (Zero Custom Components, Zero Target Fitting):**
       Preserves unmodified ``v3_burst.json`` forward GPU operator nodes
       (``forward/ple_h2d -> ... -> forward/lm_head``) wrapped by standard catalog
       ``command_ring_buffer@1`` (``D = 4``, ``sync_blocking = True``,
       ``segments_per_prefill = 1``, ``segments_per_decode = 1``, Vidur-style decomposed
       host constants verbatim from ``host_backpressure.py``). Because
       ``sync_blocking = True`` serializes intra-step host submit and GPU execution,
       ``K = 1`` matches unmodified ``host_backpressure.py``'s ``K = 10`` step wall
       time identically while enabling native ``replay_with_artifacts`` and
       ``SimPyScheduler`` dual-backend parity without custom component registries.
       (``--verify`` checks ``|delta_makespan_ms| < 0.001 ms`` against ``K = 10``.)

       M2a's zero-fit SimGrid-style WDDM/WSL2 VRAM-spill term is encoded natively as
       a standard ``batch_transfer_op@1`` (``forward/wddm_spill``,
       ``token_mode = "prefill_only"``) bound to dedicated flow link
       ``wddm_spill_pcie`` (``50 B/ns`` from ``v3_burst.json`` ``pcie_d2h``):

           W_chunk(B) = 872.41 + (1729.30 - 872.41) * (B - 4096) / 4096    [MiB]
           R_524k(B)  = 29284  + (30300   - 29284)  * (B - 4096) / 4096    [MiB]
           R_peak(B, M) = R_524k(B)                  if M = 524288
                        = R_524k(B) - 2334           if M = 131072         [MiB]
           f_spill(B, M, alpha) = clip((R_peak(B, M) - alpha * 32607) / W_chunk(B), 0, 1)
           bytes_per_token = round(f_spill * L_moe * top_k * H * 2)        [B/tok]

       where ``2334 MiB = 29284 - 26950 = 30300 - 27966`` is the exact measured M2a
       allocator base offset between ``max_total_tokens = 524288`` and ``131072``
       (``2.2793 GiB``), and ``L_moe * top_k * H * 2 = 40 * 8 * 2048 * 2 = 1,310,720 B/tok``.

    3. **Deterministic Sensitivity Scenarios (NOT Probability Intervals):**
       Spans BOTH disclosed empirical DFLASH regimes and M2a WDDM ceilings:
       - ``low_spec_p0``: ``[80, 20, 0, 0, 0, 0, 0, 0]`` (mean accept length ``1.20``;
         disclosed ``p0_serving`` regime).
       - ``high_spec_gate33a``: ``[102, 13, 6, 4, 1, 0, 3, 201]`` (mean accept length
         ``5.4424``; exact aggregated histogram from disclosed Gate 3.3a
         ``service_mixed_cold_observed.jsonl``).
       - ``strict`` ceiling: ``alpha = 0.89`` (``V_cap = 29,020.23 MiB``; brackets
         ``4096 @ 524288`` partial soft-cliff spill).
       - ``central`` ceiling: ``alpha = 0.90`` (``V_cap = 29,346.30 MiB``; M2a primary
         10% WDDM/CUDA driver reserve).

       The four scenarios are ``s_low_spec_strict``, ``s_low_spec_central``,
       ``s_high_spec_strict``, and ``s_high_spec_central``.

    4. **Dual Objectives, Hard Constraints, and 1D Reversal Scans:**
       - Primary objective: ``makespan_ms`` (``lower``, ``tie_fraction = 0.03``).
       - Secondary objective: ``goodput_rps`` (``higher``, ``tie_fraction = 0.03``),
         where request ``i`` passes iff ``ttft_ms <= 0.25 * prompt_tokens[i]`` and
         ``tpot_ms <= 20.0 ms``.
       - Hard constraints: ``min_slo_pass_ratio >= 0.50`` (at least 2/4 requests pass
         TTFT & TPOT SLO) and ``max_req_tpot_ms <= 30.0`` ms (separates severe decode
         stalling under low-spec + spill from viable operating points).
       - Continuous 1D ``reversal_scans`` sweep ``v_cap_alpha in [0.87, 0.96]`` across
         ``chunked_prefill_size in {2048, 4096, 8192}`` at
         ``max_total_tokens = 524288, admission_cap = 2`` for both ``low_spec`` and
         ``high_spec`` central regimes to bisect ranking reversals and feasibility cliffs.

Reference(s):
    - ``docs/zh/ARCHITECTURE_V03A.md`` (Sections 4-6, D3 exit gate).
    - ``infrarig/library/dse.py`` (native ``DesignAxis``, ``DesignSpace``, ``run_workspace_dse``).
    - ``infrarig/analysis/dse.py`` (Pareto, Minimax-Regret shortlist, 1D boundary bisection).
    - ``experiments/qwen/host_backpressure.py`` (gem5 ``AQLRingBuffer`` / ``BLOCKED_BBIT`` +
      Vidur-style decomposed host model).
    - ``experiments/qwen/prefill_8192_diagnosis.py`` (M2a zero-fit SimGrid-style WDDM spill).
    - ``experiments/qwen/service_mixed_cold_study.py`` & ``data/service_mixed_cold_observed.jsonl``
      (disclosed Gate 3.3a calibration lesson on ``spec_accept_length``).
    - ``experiments/qwen/data/p0_8192_clean_trace.json`` & ``data/v3_burst.json``.

Applicability:
    Offline prospective freeze, replay verification, and post-reveal scoring for the
    D3 RTX 5090 D serving DSE blind test (``Qwen4-35B-A3B-NVFP4``, SGLang non-hybrid
    batching, FP4 KV, Exact-V FP16 PV, DFLASH, HiCache, cold prefixes with
    ``cached_tokens == 0``). Pure stdlib by default; ``simpy==4.1.2`` enables dual-backend
    ``HeapScheduler == SimPyScheduler`` parity verification.

Simplifications & Omissions:
    - Uses ``segments_per_prefill = 1`` in the standard catalog model to stay 100% inside
      ``infrarig.library.components()``; step wall times match ``K = 10, sync_blocking = True``
      to ``< 0.001 ms`` (verified in ``--verify``), but intra-step ``sync_wait_ns`` is folded
      into host submit rather than tracked separately.
    - Linearly extrapolates M2a ``{4096, 8192}`` allocator peaks to ``B = 2048`` and shifts
      ``peak_reserved_mib`` by the constant measured ``2334 MiB`` offset for ``mt131072``.
    - Uses sharp per-scenario ``V_cap`` thresholds rather than a fragmentation-aware soft curve
      and does not separately decompose ``QSA_Q_PREP`` constant call overhead or
      ``GEMM_even`` ``tok = 8192``-only spill.
    - Deterministic scenario envelopes are sensitivity brackets, NOT statistical confidence
      intervals; rounding ``bytes_per_token`` to integer bytes introduces ``< 0.01 ns/token``
      discretization error.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from infrarig import Model
from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    select_shortlist,
)
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import components
from infrarig.library.dse import DesignAxis, DesignSpace, run_workspace_dse

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a
from . import service_mixed_cold_study as smc

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
FROZEN_PATH = ROOT / "d3_multi_dim_dse_frozen.json"
PROTOCOL_PATH = ROOT / "D3_MULTI_DIM_DSE_PROTOCOL.md"

STUDY_ID = "d3-serving-dse"
MILESTONE = "D3"

# Unseen 4-request simultaneous heterogeneous cold-prefix workload.
PROMPT_TOKENS: tuple[int, ...] = (4096, 8192, 12288, 16384)
TOTAL_PROMPT_TOKENS = sum(PROMPT_TOKENS)  # 40,960
OUTPUT_TOKENS_EACH = 32

# 3D Design Space -> 3 x 2 x 2 = 12 candidates.
CHUNKS: tuple[int, ...] = (2048, 4096, 8192)
ADMISSION_CAPS: tuple[int, ...] = (1, 2)
MAX_TOTAL_TOKENS_OPTS: tuple[int, ...] = (131_072, 524_288)
BUDGET_K = 2

# Pre-registered live measurement design.
NUM_BLOCKS = 2
REPS_PER_SERVER = 3
TOTAL_COLD_SAMPLES_PER_CONFIG = NUM_BLOCKS * REPS_PER_SERVER  # 6

# Pre-registered SLO, tie-band, and D3 exit thresholds.
TTFT_MS_PER_PROMPT_TOKEN = Fraction(1, 4)  # 0.25 ms / token -> 1024, 2048, 3072, 4096 ms
MAX_TPOT_MS = Fraction(20, 1)
MIN_SLO_PASS_RATIO_LIMIT = 0.50
MAX_REQ_TPOT_MS_LIMIT = 30.0
TIE_FRACTION = 0.03
MAX_MAD_PCT = 10.0
MAX_REGRET_PCT = 5.0
MIN_REDUCTION_PCT = 50.0

# Exact M2a allocator delta between max_total_tokens=524288 and 131072 (p0_8192_clean_trace.json):
# 29284 - 26950 = 2334 MiB (B=4096); 30300 - 27966 = 2334 MiB (B=8192) = 2.2793 GiB.
MT_RESERVED_OFFSET_MIB = Fraction(2334)
VRAM_TOTAL_MIB = Fraction(int(m2a.VRAM_TOTAL_MIB))

# Disclosed empirical DFLASH acceptance-weight regimes (zero D3 target fitting).
LOW_SPEC_WEIGHTS: tuple[int, ...] = tuple(hb.OBSERVED_SPEC12_WEIGHTS)
HIGH_SPEC_WEIGHTS: tuple[int, ...] = (102, 13, 6, 4, 1, 0, 3, 201)

SCENARIOS: dict[str, dict[str, Any]] = {
    "s_low_spec_strict": {
        "v_cap_alpha": 0.89,
        "v_cap_alpha_exact": "89/100",
        "spec_regime": "low_spec_p0",
        "spec_accept_weights": list(LOW_SPEC_WEIGHTS),
        "description": "M2a strict 0.89*V_total soft-cliff bracket + p0_serving DFLASH (~1.20 accept)",
        "is_probability_interval": False,
    },
    "s_low_spec_central": {
        "v_cap_alpha": 0.90,
        "v_cap_alpha_exact": "90/100",
        "spec_regime": "low_spec_p0",
        "spec_accept_weights": list(LOW_SPEC_WEIGHTS),
        "description": "M2a primary 0.90*V_total reserve + p0_serving DFLASH (~1.20 accept)",
        "is_probability_interval": False,
    },
    "s_high_spec_strict": {
        "v_cap_alpha": 0.89,
        "v_cap_alpha_exact": "89/100",
        "spec_regime": "high_spec_gate33a",
        "spec_accept_weights": list(HIGH_SPEC_WEIGHTS),
        "description": "M2a strict 0.89*V_total soft-cliff bracket + Gate 3.3a DFLASH (~5.44 accept)",
        "is_probability_interval": False,
    },
    "s_high_spec_central": {
        "v_cap_alpha": 0.90,
        "v_cap_alpha_exact": "90/100",
        "spec_regime": "high_spec_gate33a",
        "spec_accept_weights": list(HIGH_SPEC_WEIGHTS),
        "description": "M2a primary 0.90*V_total reserve + Gate 3.3a DFLASH (~5.44 accept)",
        "is_probability_interval": False,
    },
}

OBJECTIVES: tuple[ObjectiveSpec, ...] = (
    ObjectiveSpec(
        name="makespan_ms",
        direction="lower",
        unit="ms",
        boundary="simultaneous_t0_last_client_done",
        tie_fraction=TIE_FRACTION,
    ),
    ObjectiveSpec(
        name="goodput_rps",
        direction="higher",
        unit="req/s",
        boundary="ttft<=0.25*prompt_ms_and_tpot<=20ms_div_makespan_s",
        tie_fraction=TIE_FRACTION,
    ),
)

CONSTRAINTS: tuple[ConstraintSpec, ...] = (
    ConstraintSpec(
        name="min_slo_pass_ratio",
        op=">=",
        limit=MIN_SLO_PASS_RATIO_LIMIT,
        unit="ratio",
        hard=True,
    ),
    ConstraintSpec(
        name="max_req_tpot_ms",
        op="<=",
        limit=MAX_REQ_TPOT_MS_LIMIT,
        unit="ms",
        hard=True,
    ),
)

_HOST_CFG_K1 = hb.HostBackpressureConfig(
    segments_per_prefill=1,
    queue_depth=4,
    sync_blocking=True,
)
_HOST_CFG_K10 = hb.HostBackpressureConfig(
    segments_per_prefill=10,
    queue_depth=4,
    sync_blocking=True,
)


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def _digest_payload(payload: Any) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _frac_str(val: Fraction) -> str:
    return str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"


def _mean_accept_length(weights: list[int] | tuple[int, ...]) -> float:
    total = sum(weights)
    return 1.0 + sum(i * w for i, w in enumerate(weights)) / total


def candidate_id(chunk: int, cap: int, max_total_tokens: int) -> str:
    """Return the canonical ``DesignSpace`` candidate ID string."""
    return (
        f"chunked_prefill_size={chunk}_admission_cap={cap}_max_total_tokens={max_total_tokens}"
    )


def generate_cold_prefix_seed(
    block: int, rep: int, cand_label: str, req_idx: int
) -> str:
    """Return the canonical pre-registered cold-prefix seed string for D3."""
    return f"{STUDY_ID}:b{block}:r{rep}:c{cand_label}:q{req_idx}"


def derive_cold_prefix_sha256(
    block: int, rep: int, cand_label: str, req_idx: int
) -> str:
    """Return SHA-256 hex digest of the canonical D3 cold-prefix seed."""
    return sha256(
        generate_cold_prefix_seed(block, rep, cand_label, req_idx).encode("utf-8")
    ).hexdigest()


def compute_spill_params(
    chunk: int, max_total_tokens: int, alpha: float | Fraction
) -> dict[str, Any]:
    """Compute exact rational WDDM spill fraction and integer ``bytes_per_token``."""
    ws_mib, res_524k_mib = smc.allocator_estimate_mt524288(chunk)
    if max_total_tokens == 524_288:
        res_mib = res_524k_mib
        source_mode = (
            "m2a_measured_mt524288"
            if chunk in (4096, 8192)
            else "linear_extrapolation_from_mt524288_4096_8192"
        )
    elif max_total_tokens == 131_072:
        res_mib = res_524k_mib - MT_RESERVED_OFFSET_MIB
        source_mode = (
            "m2a_measured_mt131072"
            if chunk in (4096, 8192)
            else "linear_extrapolation_from_mt131072_4096_8192"
        )
    else:
        raise ValueError(f"unsupported max_total_tokens: {max_total_tokens}")

    alpha_frac = alpha if isinstance(alpha, Fraction) else Fraction(str(alpha))
    v_cap_mib = alpha_frac * VRAM_TOTAL_MIB
    if ws_mib <= 0 or res_mib <= v_cap_mib:
        f_spill = Fraction(0)
    else:
        f_spill = min(Fraction(1), (res_mib - v_cap_mib) / ws_mib)
    bpt = int(round(f_spill * Fraction(m2a.B_MOE_W2_OUT_PER_TOK)))
    return {
        "working_set_delta_mib": ws_mib,
        "peak_reserved_mib": res_mib,
        "v_cap_mib": v_cap_mib,
        "v_cap_alpha": alpha_frac,
        "f_spill": f_spill,
        "bytes_per_token": bpt,
        "source_mode": source_mode,
    }


def make_design_space() -> DesignSpace:
    """Construct the declarative 3D 12-candidate D3 ``DesignSpace``."""
    return DesignSpace(
        axes=(
            DesignAxis("chunked_prefill_size", CHUNKS, unit="tokens"),
            DesignAxis("admission_cap", ADMISSION_CAPS, unit="reqs"),
            DesignAxis("max_total_tokens", MAX_TOTAL_TOKENS_OPTS, unit="tokens"),
        ),
        sampler="grid",
        reference_id=candidate_id(8192, 2, 524_288),
    )


def build_catalog_model(params: dict[str, Any], scenario: dict[str, Any]) -> Model:
    """Build a 100% pure-catalog Schema v1 ``Model`` for one ``(candidate, scenario)``."""
    chunk = int(params["chunked_prefill_size"])
    cap = int(params["admission_cap"])
    mt = int(params["max_total_tokens"])
    alpha = scenario["v_cap_alpha"]
    spec_weights = list(scenario["spec_accept_weights"])

    spill = compute_spill_params(chunk, mt, alpha)
    f_spill: Fraction = spill["f_spill"]
    bpt: int = spill["bytes_per_token"]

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
        max_num_batched_tokens=chunk,
        max_num_seqs=cap,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_accept_weights=spec_weights,
    )

    # Replace monolithic launch_overhead_op@1 with standard command_ring_buffer@1.
    doc["components"].pop("forward/launch")
    doc["costs"].pop("forward/launch", None)
    doc["metadata"]["analysis"]["scopes"].pop("forward/launch", None)
    doc["links"] = [
        lnk
        for lnk in doc["links"]
        if lnk[0].split(".")[0] != "forward/launch"
        and lnk[1].split(".")[0] != "forward/launch"
        and lnk[0] != "sched.dispatch"
        and lnk[1] != "sched.step_done"
        and not (lnk[0] == "forward/lm_head.next" and lnk[1] == "forward/finish.work")
    ]

    doc["resources"]["cmd_ring"] = {
        "kind": "pool",
        "capacity": _HOST_CFG_K1.queue_depth,
        "unit": "slot",
    }
    doc["resources"]["wddm_spill_pcie"] = {
        "kind": "flow",
        "capacity": int(m2a.PCIE_BW_B_PER_NS),
        "unit": "B/ns",
    }
    doc["components"]["forward"] = {
        "type": "command_ring_buffer@1",
        "scope": "forward",
        "bind": {"cmd_ring": "cmd_ring"},
        "params": {
            "segments_per_prefill": _HOST_CFG_K1.segments_per_prefill,
            "segments_per_decode": 1,
            "sync_blocking": _HOST_CFG_K1.sync_blocking,
            "sched_fixed_ns": _HOST_CFG_K1.sched_fixed_ns,
            "sched_per_seq_ns": _HOST_CFG_K1.sched_per_seq_ns,
            "prep_fixed_ns": _HOST_CFG_K1.prep_fixed_ns,
            "prep_per_seq_ns": _HOST_CFG_K1.prep_per_seq_ns,
            "post_fixed_ns": _HOST_CFG_K1.post_fixed_ns,
            "post_per_seq_ns": _HOST_CFG_K1.post_per_seq_ns,
            "kernels_per_step": _HOST_CFG_K1.kernels_per_step,
            "eager_per_kernel_ns": _HOST_CFG_K1.eager_per_kernel_ns,
            "graph_replay_ns": _HOST_CFG_K1.graph_replay_ns,
            "graph_max_tokens": 0,
            "graph_max_seqs": _HOST_CFG_K1.graph_max_seqs,
            "graph_prefill": _HOST_CFG_K1.graph_prefill,
            "stage": "cmd_ring",
        },
    }
    doc["costs"]["forward"] = ["submit"]
    doc["components"]["forward/wddm_spill"] = {
        "type": "batch_transfer_op@1",
        "scope": "forward/wddm_spill",
        "bind": {"link": "wddm_spill_pcie"},
        "params": {
            "fixed_bytes": 0,
            "bytes_per_token": bpt,
            "bytes_per_seq": 0,
            "token_mode": "prefill_only",
            "alpha_ns": 0,
            "streams": 1,
            "stage": "wddm_spill",
        },
    }
    doc["costs"]["forward/wddm_spill"] = ["transfer"]
    doc["links"].extend(
        [
            ["sched.dispatch", "forward.work"],
            ["forward.issue", "forward/ple_h2d.work"],
            ["forward/lm_head.next", "forward/wddm_spill.work"],
            ["forward/wddm_spill.next", "forward/finish.work"],
            ["forward/finish.done", "forward.segment_done"],
            ["forward.done", "sched.step_done"],
        ]
    )

    doc["metadata"]["analysis"]["scopes"]["forward"] = "host"
    doc["metadata"]["analysis"]["scopes"]["forward/wddm_spill"] = "pcie_spill"
    if "hierarchy" in doc["metadata"] and "forward" in doc["metadata"]["hierarchy"]:
        fwd_h = doc["metadata"]["hierarchy"]["forward"]
        fwd_h["components"] = [c for c in fwd_h["components"] if c != "forward/launch"]
        fwd_h["components"].append("forward/wddm_spill")
        fwd_h["exposed"] = {"work": "forward.work", "done": "forward.done"}

    doc["metadata"]["scenario"] = (
        f"{STUDY_ID}:{scenario.get('spec_regime', 'custom')}:a{float(alpha):.6f}"
        f":c{chunk}_cap{cap}_mt{mt}"
    )
    doc["metadata"]["max_total_tokens"] = mt
    doc["metadata"]["admission_cap"] = cap
    doc["metadata"]["spill_model"] = {
        "name": "m2a_simgrid_wddm_vram_spill_catalog_v1",
        "vram_total_mib": _frac_str(VRAM_TOTAL_MIB),
        "v_cap_alpha": _frac_str(spill["v_cap_alpha"]),
        "v_cap_mib": _frac_str(spill["v_cap_mib"]),
        "peak_reserved_mib": _frac_str(spill["peak_reserved_mib"]),
        "working_set_delta_mib": _frac_str(spill["working_set_delta_mib"]),
        "f_spill": _frac_str(f_spill),
        "bytes_per_token": bpt,
        "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
        "pcie_bw_b_per_ns": _frac_str(m2a.PCIE_BW_B_PER_NS),
        "allocator_source": spill["source_mode"],
    }
    return Model(doc)


def _compute_request_summary(raw_reqs: dict[str, Any]) -> tuple[float, float, int, float, list[dict[str, Any]]]:
    makespan_ns = max(Fraction(r["completed_ns"]) for r in raw_reqs.values())
    passed_count = 0
    max_tpot_ms = 0.0
    per_req: list[dict[str, Any]] = []
    for idx, pt in enumerate(PROMPT_TOKENS):
        rkey = f"r{idx}"
        r = raw_reqs[rkey]
        ttft_ns = Fraction(r["ttft_ns"])
        lat_ns = Fraction(r["latency_ns"])
        comp_ns = Fraction(r["completed_ns"])
        gen_tok = int(r["generated_tokens"])
        tpot_ns = (lat_ns - ttft_ns) / Fraction(gen_tok - 1)
        ttft_ms = float(ttft_ns / Fraction(1_000_000))
        tpot_ms = float(tpot_ns / Fraction(1_000_000))
        ttft_limit_ms = float(pt * TTFT_MS_PER_PROMPT_TOKEN)
        ttft_ok = ttft_ns <= Fraction(pt * 1_000_000) * TTFT_MS_PER_PROMPT_TOKEN
        tpot_ok = tpot_ns <= Fraction(1_000_000) * MAX_TPOT_MS
        slo_ok = bool(ttft_ok and tpot_ok)
        passed_count += int(slo_ok)
        if tpot_ms > max_tpot_ms:
            max_tpot_ms = tpot_ms
        per_req.append(
            {
                "id": rkey,
                "prompt_tokens": pt,
                "output_tokens": gen_tok,
                "ttft_ms": round(ttft_ms, 4),
                "ttft_limit_ms": ttft_limit_ms,
                "ttft_ok": ttft_ok,
                "tpot_ms": round(tpot_ms, 4),
                "tpot_limit_ms": float(MAX_TPOT_MS),
                "tpot_ok": tpot_ok,
                "completed_ms": round(float(comp_ns / Fraction(1_000_000)), 4),
                "slo_ok": slo_ok,
            }
        )
    makespan_ms = float(makespan_ns / Fraction(1_000_000))
    goodput_rps = float(Fraction(passed_count * 1_000_000_000, 1) / makespan_ns)
    return makespan_ms, goodput_rps, passed_count, max_tpot_ms, per_req


def extract_d3_metrics(
    artifacts: dict[str, Any], params: dict[str, Any], scenario: dict[str, Any]
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract D3 objectives and hard constraint metrics from replay artifacts."""
    raw_reqs = artifacts["report"]["actor_reports"]["client"]["requests"]
    makespan_ms, goodput_rps, passed_count, max_tpot_ms, _ = _compute_request_summary(raw_reqs)
    objs = {
        "makespan_ms": round(makespan_ms, 6),
        "goodput_rps": round(goodput_rps, 6),
    }
    metrics = {
        "min_slo_pass_ratio": passed_count / float(len(PROMPT_TOKENS)),
        "max_req_tpot_ms": round(max_tpot_ms, 6),
    }
    return objs, metrics


def _simulate_custom_k10(
    chunk: int, cap: int, mt: int, alpha: Fraction, spec_weights: list[int]
) -> float:
    """Reference K=10 ``host_backpressure.py`` + ``gpu_spill_oracle@1`` makespan (ms)."""
    spill = compute_spill_params(chunk, mt, alpha)
    f_spill: Fraction = spill["f_spill"]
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
        max_num_batched_tokens=chunk,
        max_num_seqs=cap,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_accept_weights=list(spec_weights),
    )
    patched, base_oracle = hb._replace_forward_with_ring(doc, _HOST_CFG_K10)
    patched["components"]["forward_gpu"] = {
        "type": "gpu_spill_oracle@1",
        "scope": "forward_gpu",
        "bind": {},
        "params": {
            "segments_per_prefill": _HOST_CFG_K10.segments_per_prefill,
            "segments_per_decode": 1,
            "f_spill_num": int(f_spill.numerator),
            "f_spill_den": int(f_spill.denominator),
            "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
            "pcie_bw_b_per_ns_num": int(m2a.PCIE_BW_B_PER_NS.numerator),
            "pcie_bw_b_per_ns_den": int(m2a.PCIE_BW_B_PER_NS.denominator),
        },
    }
    reg = components()
    reg["gpu_spill_oracle@1"] = smc._make_spill_gpu_segment_type(base_oracle)
    res = Model(patched).build(reg, scheduler=HeapScheduler).run()
    if res.reason != "Completed":
        raise RuntimeError(f"K=10 reference failed: {res.reason}")
    reqs = reg["request_source@1"].finish(
        res.states["client"], patched["components"]["client"]["params"]
    )["requests"]
    mk_ns = max(Fraction(r["completed_ns"]) for r in reqs.values())
    return float(mk_ns / Fraction(1_000_000))


def verify_k10_parity(dse_report: dict[str, Any]) -> dict[str, Any]:
    """Verify pure-catalog K=1 model matches unmodified K=10 ``host_backpressure`` < 0.001 ms."""
    max_delta_ms = 0.0
    checked = 0
    for ev in dse_report["evaluations"]:
        p = ev["params"]
        sc = SCENARIOS[ev["scenario_id"]]
        ref_ms = _simulate_custom_k10(
            int(p["chunked_prefill_size"]),
            int(p["admission_cap"]),
            int(p["max_total_tokens"]),
            Fraction(sc["v_cap_alpha_exact"]),
            sc["spec_accept_weights"],
        )
        cat_ms = float(ev["objectives"]["makespan_ms"])
        delta = abs(cat_ms - ref_ms)
        if delta > max_delta_ms:
            max_delta_ms = delta
        checked += 1
    passed = max_delta_ms < 0.001
    if not passed:
        raise ValueError(f"K=1 vs K=10 parity exceeded 0.001 ms: max_delta_ms={max_delta_ms}")
    return {"checked": checked, "max_abs_delta_ms": round(max_delta_ms, 6), "passed": passed}


def _collect_detailed_table(dse_report: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect per-(scenario, candidate) detailed breakdown including spill & per-request SLO."""
    from infrarig.library.runner import replay_with_artifacts

    rows: list[dict[str, Any]] = []
    for ev in dse_report["evaluations"]:
        p = ev["params"]
        sid = ev["scenario_id"]
        sc = SCENARIOS[sid]
        chunk = int(p["chunked_prefill_size"])
        cap = int(p["admission_cap"])
        mt = int(p["max_total_tokens"])
        spill = compute_spill_params(chunk, mt, sc["v_cap_alpha"])
        model = build_catalog_model(p, sc)
        art = replay_with_artifacts(model, scheduler=HeapScheduler)
        raw_reqs = art["report"]["actor_reports"]["client"]["requests"]
        fwd = art["report"]["actor_reports"]["forward"]
        mk_ms, gp_rps, passed_cnt, max_tpot_ms, per_req = _compute_request_summary(raw_reqs)

        scope_busy_ms: dict[str, float] = {}
        for scope_name, stats in art["report"]["by_scope"].items():
            b = stats["busy_ns"]
            total_b = sum(b.values()) if isinstance(b, dict) else b
            scope_busy_ms[scope_name] = round(float(Fraction(total_b) / Fraction(1_000_000)), 4)

        rows.append(
            {
                "scenario_id": sid,
                "candidate_id": ev["candidate_id"],
                "chunked_prefill_size": chunk,
                "admission_cap": cap,
                "max_total_tokens": mt,
                "model_sha256": model.sha256,
                "peak_reserved_mib": round(float(spill["peak_reserved_mib"]), 2),
                "working_set_delta_mib": round(float(spill["working_set_delta_mib"]), 2),
                "v_cap_mib": round(float(spill["v_cap_mib"]), 2),
                "f_spill": round(float(spill["f_spill"]), 6),
                "f_spill_exact": _frac_str(spill["f_spill"]),
                "bytes_per_token": int(spill["bytes_per_token"]),
                "allocator_source": spill["source_mode"],
                "prefill_steps": int(fwd["prefill_steps"]),
                "decode_steps": int(fwd["decode_steps"]),
                "mixed_steps": int(fwd["mixed_steps"]),
                "exposed_host_ms": round(float(Fraction(fwd["exposed_host_ns"]) / Fraction(1_000_000)), 4),
                "makespan_ms": round(mk_ms, 4),
                "goodput_rps": round(gp_rps, 6),
                "passed_requests": passed_cnt,
                "total_requests": len(PROMPT_TOKENS),
                "min_slo_pass_ratio": passed_cnt / float(len(PROMPT_TOKENS)),
                "max_req_tpot_ms": round(max_tpot_ms, 4),
                "status": ev["status"],
                "constraints": dict(ev["constraints"]),
                "scope_busy_ms": scope_busy_ms,
                "requests": per_req,
            }
        )
    return rows


def _secondary_goodput_shortlist(dse_report: dict[str, Any]) -> dict[str, Any]:
    """Compute exact secondary goodput_rps shortlist & consensus via Layer-1 ``select_shortlist``."""
    by_s: dict[str, list[EvaluationRecord]] = {}
    for ev in dse_report["evaluations"]:
        rec = EvaluationRecord(
            candidate_id=ev["candidate_id"],
            scenario_id=ev["scenario_id"],
            params=dict(ev["params"]),
            objectives=dict(ev["objectives"]),
            constraints=dict(ev["constraints"]),
            status=ev["status"],
            model_sha256=ev["model_sha256"],
            bottleneck=ev["bottleneck"],
            eval_wall_s=float(ev["eval_wall_s"]),
            fidelity=ev["fidelity"],
            evidence=ev["evidence"],
        )
        by_s.setdefault(ev["scenario_id"], []).append(rec)
    res = select_shortlist(
        by_s,
        OBJECTIVES,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="goodput_rps",
    )
    return {k: v for k, v in res.items() if k != "pareto_by_scenario"}


def build_frozen_data() -> dict[str, Any]:
    """Run native ``run_workspace_dse`` and assemble the complete immutable D3 freeze payload."""
    space = make_design_space()
    mt524k_cap2_cids = [candidate_id(ch, 2, 524_288) for ch in CHUNKS]

    reversal_scans = [
        {
            "param": "v_cap_alpha",
            "lo": 0.87,
            "hi": 0.96,
            "nominal": 0.90,
            "grid_points": 19,
            "tol": 1e-4,
            "max_iters": 20,
            "mode": "scenario",
            "scenario_id": "s_high_spec_central",
            "candidate_ids": mt524k_cap2_cids,
            "tie_fraction": TIE_FRACTION,
            "primary_objective": "makespan_ms",
        },
        {
            "param": "v_cap_alpha",
            "lo": 0.87,
            "hi": 0.96,
            "nominal": 0.90,
            "grid_points": 19,
            "tol": 1e-4,
            "max_iters": 20,
            "mode": "scenario",
            "scenario_id": "s_low_spec_central",
            "candidate_ids": mt524k_cap2_cids,
            "tie_fraction": TIE_FRACTION,
            "primary_objective": "makespan_ms",
        },
    ]

    dse_report = run_workspace_dse(
        space,
        build_catalog_model,
        extract_d3_metrics,
        scenarios=SCENARIOS,
        objectives=OBJECTIVES,
        constraints=CONSTRAINTS,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="makespan_ms",
        verify_simpy_sample=4,
        scheduler=HeapScheduler,
        evidence="workspace_des_pure_catalog_zero_fit",
        reversal_scans=reversal_scans,
    )

    if dse_report["simpy_parity"]["status"] != "passed":
        raise RuntimeError(
            f"SimPy parity did not pass: {dse_report['simpy_parity']}"
        )

    k10_parity = verify_k10_parity(dse_report)
    detailed_rows = _collect_detailed_table(dse_report)
    goodput_shortlist = _secondary_goodput_shortlist(dse_report)

    sources = {
        "experiments/qwen/host_backpressure.py": _sha256_lf(ROOT / "host_backpressure.py"),
        "experiments/qwen/prefill_8192_diagnosis.py": _sha256_lf(
            ROOT / "prefill_8192_diagnosis.py"
        ),
        "experiments/qwen/service_mixed_cold_study.py": _sha256_lf(
            ROOT / "service_mixed_cold_study.py"
        ),
        "experiments/qwen/data/p0_8192_clean_trace.json": _sha256_lf(
            ROOT / "data" / "p0_8192_clean_trace.json"
        ),
        "experiments/qwen/data/v3_burst.json": _sha256_lf(ROOT / "data" / "v3_burst.json"),
        "experiments/qwen/data/service_mixed_cold_observed.jsonl": _sha256_lf(
            ROOT / "data" / "service_mixed_cold_observed.jsonl"
        ),
        "experiments/qwen/d3_multi_dim_dse_study.py": _sha256_lf(
            ROOT / "d3_multi_dim_dse_study.py"
        ),
        "infrarig/library/dse.py": _sha256_lf(REPO_ROOT / "infrarig" / "library" / "dse.py"),
        "infrarig/analysis/dse.py": _sha256_lf(REPO_ROOT / "infrarig" / "analysis" / "dse.py"),
    }

    payload = {
        "schema": 1,
        "milestone": MILESTONE,
        "study_id": STUDY_ID,
        "status": "frozen_awaiting_reveal",
        "evidence": (
            "pre-measurement native infrarig.library.dse.run_workspace_dse freeze "
            "using pure-catalog Schema v1 Model (command_ring_buffer@1 + untouched "
            "v3_burst forward ops + batch_transfer_op@1 M2a WDDM spill, zero target fitting)"
        ),
        "workload": {
            "arrival": "simultaneous_t0",
            "prompt_tokens": list(PROMPT_TOKENS),
            "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
            "output_tokens_each": OUTPUT_TOKENS_EACH,
            "prefix_isolation": {
                "seed_template": f"{STUDY_ID}:b{{block}}:r{{rep}}:c{{cand}}:q{{req_idx}}",
                "hash_fn": "sha256",
                "required_cached_tokens": 0,
                "num_blocks": NUM_BLOCKS,
                "reps_per_server": REPS_PER_SERVER,
                "total_cold_samples_per_config": TOTAL_COLD_SAMPLES_PER_CONFIG,
                "sample_b0_r0_c8192_cap2_mt524288_sha256": [
                    derive_cold_prefix_sha256(0, 0, "8192_cap2_mt524288", i)
                    for i in range(len(PROMPT_TOKENS))
                ],
            },
        },
        "serving_stack": {
            "device": "RTX 5090 D (32,607 MiB GDDR7, WSL2 Ubuntu-Qwen4 / Windows WDDM)",
            "model_path": "/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated",
            "sglang_tree": "/opt/qwen4/work/fp4-pv-prefill-sglang/python",
            "varying_flags": [
                "--chunked-prefill-size",
                "--max-running-requests",
                "--max-total-tokens",
            ],
            "allow_mixed_batch": False,
            "policy": "prefill_first",
            "prefill_cuda_graph": False,
            "kv_cache": "fp4",
            "attention_pv": "exact_v_fp16_pv",
            "dflash_spec_decoding": True,
            "dflash_block_size": 8,
            "hicache_enabled": True,
            "endpoint": "127.0.0.1 (loopback)",
        },
        "spec_regimes": {
            "low_spec_p0": {
                "weights": list(LOW_SPEC_WEIGHTS),
                "mean_accept_length": round(_mean_accept_length(LOW_SPEC_WEIGHTS), 4),
                "source": "experiments/qwen/host_backpressure.py OBSERVED_SPEC12_WEIGHTS",
            },
            "high_spec_gate33a": {
                "weights": list(HIGH_SPEC_WEIGHTS),
                "mean_accept_length": round(_mean_accept_length(HIGH_SPEC_WEIGHTS), 4),
                "source": "experiments/qwen/data/service_mixed_cold_observed.jsonl aggregated histogram (n=330)",
            },
        },
        "exit_thresholds": {
            "budget_k": BUDGET_K,
            "min_reduction_pct": MIN_REDUCTION_PCT,
            "max_regret_pct": MAX_REGRET_PCT,
            "max_mad_pct": MAX_MAD_PCT,
            "tie_fraction": TIE_FRACTION,
            "ttft_ms_per_prompt_token": float(TTFT_MS_PER_PROMPT_TOKEN),
            "ttft_limits_ms": {
                str(pt): float(pt * TTFT_MS_PER_PROMPT_TOKEN) for pt in PROMPT_TOKENS
            },
            "max_tpot_ms": float(MAX_TPOT_MS),
            "hard_constraints": {
                "min_slo_pass_ratio": MIN_SLO_PASS_RATIO_LIMIT,
                "max_req_tpot_ms": MAX_REQ_TPOT_MS_LIMIT,
            },
        },
        "baselines": [
            "exhaustive_12",
            "always_524k_8192_cap2",
            "always_524k_2048_cap2",
            "always_131k_4096_cap1",
            "random_K2_exact_66_pairs",
        ],
        "k10_reference_parity": k10_parity,
        "goodput_secondary_shortlist": goodput_shortlist,
        "detailed_evaluations": detailed_rows,
        "dse_report": dse_report,
        "sources": sources,
    }
    # Strict JSON validation (zero NaN / Inf / Fraction).
    json.dumps(payload, sort_keys=True, allow_nan=False)
    return payload


def write_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    data = build_frozen_data()
    digest = _digest_payload(data)
    envelope = {"sha256": digest, "data": data}
    text = json.dumps(envelope, indent=2, sort_keys=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return envelope


def verify_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    envelope = json.loads(path.read_text(encoding="utf-8"))
    recorded_sha = envelope["sha256"]
    data = envelope["data"]
    computed_sha = _digest_payload(data)
    if recorded_sha != computed_sha:
        raise ValueError(
            f"frozen payload SHA-256 mismatch: recorded={recorded_sha} computed={computed_sha}"
        )

    for rel_path, expected_hash in data["sources"].items():
        actual_hash = _sha256_lf(REPO_ROOT / rel_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"source hash mismatch for {rel_path}: "
                f"expected={expected_hash} actual={actual_hash}"
            )

    # Replay native run_workspace_dse deterministically and compare space_digest & shortlist.
    mt524k_cap2_cids = [candidate_id(ch, 2, 524_288) for ch in CHUNKS]
    replayed = run_workspace_dse(
        make_design_space(),
        build_catalog_model,
        extract_d3_metrics,
        scenarios=SCENARIOS,
        objectives=OBJECTIVES,
        constraints=CONSTRAINTS,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="makespan_ms",
        verify_simpy_sample=4,
        scheduler=HeapScheduler,
        evidence="workspace_des_pure_catalog_zero_fit",
        reversal_scans=[
            {
                "param": "v_cap_alpha",
                "lo": 0.87,
                "hi": 0.96,
                "nominal": 0.90,
                "grid_points": 19,
                "tol": 1e-4,
                "max_iters": 20,
                "mode": "scenario",
                "scenario_id": "s_high_spec_central",
                "candidate_ids": mt524k_cap2_cids,
                "tie_fraction": TIE_FRACTION,
                "primary_objective": "makespan_ms",
            },
            {
                "param": "v_cap_alpha",
                "lo": 0.87,
                "hi": 0.96,
                "nominal": 0.90,
                "grid_points": 19,
                "tol": 1e-4,
                "max_iters": 20,
                "mode": "scenario",
                "scenario_id": "s_low_spec_central",
                "candidate_ids": mt524k_cap2_cids,
                "tie_fraction": TIE_FRACTION,
                "primary_objective": "makespan_ms",
            },
        ],
    )
    frozen_dse = data["dse_report"]
    if replayed["space_digest"] != frozen_dse["space_digest"]:
        raise ValueError(
            f"space_digest mismatch: frozen={frozen_dse['space_digest']} "
            f"replayed={replayed['space_digest']}"
        )
    if replayed["shortlist"]["shortlist_ids"] != frozen_dse["shortlist"]["shortlist_ids"]:
        raise ValueError("shortlist_ids mismatch on replay")
    if replayed["simpy_parity"]["status"] != "passed":
        raise ValueError(f"SimPy parity failed on verify: {replayed['simpy_parity']}")

    k10 = verify_k10_parity(replayed)
    return {
        "verified": True,
        "sha256": recorded_sha,
        "space_digest": replayed["space_digest"],
        "sources_checked": len(data["sources"]),
        "simpy_parity_status": replayed["simpy_parity"]["status"],
        "simpy_models_checked": replayed["simpy_parity"]["checked"],
        "k10_reference_parity": k10,
        "shortlist_ids": replayed["shortlist"]["shortlist_ids"],
        "reduction_ratio": replayed["shortlist"]["reduction_ratio"],
    }


def _relative_mad_pct(values: list[float]) -> float:
    if not values:
        return 0.0
    med = median(values)
    if med == 0:
        return 0.0
    return (median([abs(v - med) for v in values]) / abs(med)) * 100.0


def score_observed(observed_path: Path, frozen_path: Path = FROZEN_PATH) -> dict[str, Any]:
    """Score observed D3 JSONL rows against the immutable frozen forecast."""
    verify_info = verify_freeze(frozen_path)
    data = json.loads(frozen_path.read_text(encoding="utf-8"))["data"]
    dse = data["dse_report"]

    rows = [
        json.loads(line)
        for line in observed_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    all_cids = [c["candidate_id"] for c in dse["candidates"]]
    valid_by_cid: dict[str, list[dict[str, Any]]] = {cid: [] for cid in all_cids}
    invalidated: list[dict[str, Any]] = []

    for row in rows:
        chunk = int(row.get("chunked_prefill_size", row.get("budget", 0)))
        cap = int(row.get("admission_cap", row.get("max_running_requests", 0)))
        mt = int(row.get("max_total_tokens", 0))
        cid = row.get("candidate_id") or candidate_id(chunk, cap, mt)
        if cid not in valid_by_cid:
            invalidated.append(
                {
                    "block": row.get("block"),
                    "rep": row.get("rep"),
                    "candidate_id": cid,
                    "reasons": [f"unknown_candidate:{cid}"],
                }
            )
            continue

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
            invalidated.append(
                {
                    "block": row.get("block"),
                    "rep": row.get("rep"),
                    "candidate_id": cid,
                    "reasons": reasons,
                }
            )
            continue

        if "makespan_ms" in row:
            makespan_ms = float(row["makespan_ms"])
        elif "wall_s" in row:
            makespan_ms = float(row["wall_s"]) * 1000.0
        else:
            makespan_ms = max(float(r["wall_s"]) * 1000.0 for r in reqs)

        passed = 0
        max_tpot = 0.0
        for req in reqs:
            pt = int(req["prompt_tokens"])
            ttft_ms = float(req["ttft_ms"]) if "ttft_ms" in req else float(req["ttft_s"]) * 1000.0
            tpot_ms = (
                float(req["tpot_ms"])
                if "tpot_ms" in req
                else float(req["tpot_proxy_s"]) * 1000.0
            )
            if tpot_ms > max_tpot:
                max_tpot = tpot_ms
            if ttft_ms <= float(pt * TTFT_MS_PER_PROMPT_TOKEN) and tpot_ms <= float(MAX_TPOT_MS):
                passed += 1
        goodput_rps = float(row.get("goodput_rps", passed * 1000.0 / makespan_ms))
        valid_by_cid[cid].append(
            {
                "block": row.get("block"),
                "rep": row.get("rep"),
                "makespan_ms": makespan_ms,
                "goodput_rps": goodput_rps,
                "passed_requests": passed,
                "slo_pass_ratio": passed / float(len(PROMPT_TOKENS)),
                "max_req_tpot_ms": max_tpot,
            }
        )

    obs_summary: dict[str, Any] = {}
    unstable: list[str] = []
    for cid in all_cids:
        items = valid_by_cid[cid]
        if not items:
            obs_summary[cid] = {"n_valid": 0}
            continue
        ms_vals = [x["makespan_ms"] for x in items]
        gp_vals = [x["goodput_rps"] for x in items]
        sr_vals = [x["slo_pass_ratio"] for x in items]
        tp_vals = [x["max_req_tpot_ms"] for x in items]
        rel_mad = _relative_mad_pct(ms_vals)
        if rel_mad > MAX_MAD_PCT:
            unstable.append(cid)
        med_sr = median(sr_vals)
        med_tp = median(tp_vals)
        obs_metrics = {
            "min_slo_pass_ratio": med_sr,
            "max_req_tpot_ms": med_tp,
        }
        c_map, status = evaluate_constraints(obs_metrics, CONSTRAINTS)
        obs_summary[cid] = {
            "n_valid": len(items),
            "makespan_med_ms": round(median(ms_vals), 3),
            "makespan_rel_mad_pct": round(rel_mad, 3),
            "goodput_med_rps": round(median(gp_vals), 4),
            "passed_med": median([x["passed_requests"] for x in items]),
            "max_req_tpot_med_ms": round(med_tp, 3),
            "status": status,
            "constraints": c_map,
        }

    measured = [cid for cid in all_cids if obs_summary[cid]["n_valid"] > 0]
    feasible_obs = [cid for cid in measured if obs_summary[cid]["status"] == "feasible"]
    best_pool = feasible_obs if feasible_obs else measured
    true_best_ms_cid = (
        min(best_pool, key=lambda c: obs_summary[c]["makespan_med_ms"])
        if best_pool
        else None
    )
    true_best_ms = (
        obs_summary[true_best_ms_cid]["makespan_med_ms"] if true_best_ms_cid else None
    )
    true_best_gp_cid = (
        max(best_pool, key=lambda c: obs_summary[c]["goodput_med_rps"])
        if best_pool
        else None
    )
    true_best_gp = (
        obs_summary[true_best_gp_cid]["goodput_med_rps"] if true_best_gp_cid else None
    )

    def ms_regret_pct(cid: str | None) -> float | None:
        if cid is None or true_best_ms is None or obs_summary[cid]["n_valid"] == 0:
            return None
        return round((obs_summary[cid]["makespan_med_ms"] - true_best_ms) / true_best_ms * 100.0, 3)

    def subset_ms_regret_pct(cids: list[str]) -> float | None:
        present = [c for c in cids if c in feasible_obs]
        if not present or true_best_ms is None:
            return None
        best_in_set = min(obs_summary[c]["makespan_med_ms"] for c in present)
        return round((best_in_set - true_best_ms) / true_best_ms * 100.0, 3)

    def gp_regret_pct(cid: str | None) -> float | None:
        if (
            cid is None
            or true_best_gp is None
            or true_best_gp == 0
            or obs_summary[cid]["n_valid"] == 0
        ):
            return None
        return round((true_best_gp - obs_summary[cid]["goodput_med_rps"]) / true_best_gp * 100.0, 3)

    shortlist_ids = list(dse["shortlist"]["shortlist_ids"])
    shortlist_regret_pct = subset_ms_regret_pct(shortlist_ids)
    reduction_pct = round(float(dse["shortlist"]["reduction_ratio"]) * 100.0, 2)

    # Exact random_K=2 expectation over all C(12, 2) = 66 pairs (among feasible pairs & all pairs).
    all_pairs = list(itertools.combinations(measured, min(BUDGET_K, len(measured))))
    pair_regrets: list[float] = []
    pair_feas_count = 0
    for pair in all_pairs:
        r = subset_ms_regret_pct(list(pair))
        if r is not None:
            pair_feas_count += 1
            pair_regrets.append(r)
    random_k2_summary = {
        "total_pairs": len(all_pairs),
        "pairs_with_feasible_member": pair_feas_count,
        "feasible_coverage_pct": (
            round(pair_feas_count / len(all_pairs) * 100.0, 2) if all_pairs else None
        ),
        "conditional_mean_regret_pct": (
            round(sum(pair_regrets) / len(pair_regrets), 3) if pair_regrets else None
        ),
        "conditional_max_regret_pct": round(max(pair_regrets), 3) if pair_regrets else None,
    }

    # Reversal direction checks.
    c_131_8k = candidate_id(8192, 2, 131_072)
    c_131_4k = candidate_id(4096, 2, 131_072)
    c_524_2k = candidate_id(2048, 2, 524_288)
    c_524_8k = candidate_id(8192, 2, 524_288)

    def _dir_check(fast_cid: str, slow_cid: str, allow_tie: bool) -> dict[str, Any]:
        if obs_summary[fast_cid]["n_valid"] == 0 or obs_summary[slow_cid]["n_valid"] == 0:
            return {"measured": False, "passed": None}
        f_ms = obs_summary[fast_cid]["makespan_med_ms"]
        s_ms = obs_summary[slow_cid]["makespan_med_ms"]
        rel_diff = (f_ms - s_ms) / s_ms
        passed = (f_ms <= s_ms * (1.0 + TIE_FRACTION)) if allow_tie else (f_ms < s_ms)
        return {
            "measured": True,
            "fast_id": fast_cid,
            "slow_id": slow_cid,
            "fast_ms": f_ms,
            "slow_ms": s_ms,
            "rel_diff_pct": round(rel_diff * 100.0, 3),
            "allow_tie_3pct": allow_tie,
            "passed": passed,
        }

    reversal_checks = {
        "mt131072_8192_le_4096_or_tie": _dir_check(c_131_8k, c_131_4k, allow_tie=True),
        "mt524288_2048_lt_8192": _dir_check(c_524_2k, c_524_8k, allow_tie=False),
    }

    # Per-scenario MAPE and decidable pairwise directional accuracy.
    eval_lookup = {
        (ev["scenario_id"], ev["candidate_id"]): ev for ev in dse["evaluations"]
    }
    scenario_metrics: dict[str, Any] = {}
    for sid in dse["scenarios"]:
        errs = []
        for cid in measured:
            obs_ms = obs_summary[cid]["makespan_med_ms"]
            pred_ms = float(eval_lookup[(sid, cid)]["objectives"]["makespan_ms"])
            errs.append(abs(pred_ms - obs_ms) / obs_ms * 100.0)
        dec_pairs = 0
        ok_pairs = 0
        for i, c1 in enumerate(measured):
            for c2 in measured[i + 1 :]:
                o1 = obs_summary[c1]["makespan_med_ms"]
                o2 = obs_summary[c2]["makespan_med_ms"]
                gap_pct = abs(o1 - o2) / min(o1, o2) * 100.0
                thr = max(
                    TIE_FRACTION * 100.0,
                    2.0
                    * max(
                        obs_summary[c1]["makespan_rel_mad_pct"],
                        obs_summary[c2]["makespan_rel_mad_pct"],
                    ),
                )
                if gap_pct > thr:
                    dec_pairs += 1
                    p1 = float(eval_lookup[(sid, c1)]["objectives"]["makespan_ms"])
                    p2 = float(eval_lookup[(sid, c2)]["objectives"]["makespan_ms"])
                    if (o1 < o2) == (p1 < p2):
                        ok_pairs += 1
        scenario_metrics[sid] = {
            "makespan_mape_pct": round(sum(errs) / len(errs), 3) if errs else None,
            "decidable_pairs": dec_pairs,
            "correct_pairs": ok_pairs,
            "pairwise_accuracy_pct": (
                round(ok_pairs / dec_pairs * 100.0, 2) if dec_pairs else None
            ),
        }

    baseline_results = {
        "exhaustive_12": {"configs_tested": len(measured), "makespan_regret_pct": 0.0 if true_best_ms_cid else None},
        "always_524k_8192_cap2": {
            "candidate_id": c_524_8k,
            "makespan_regret_pct": ms_regret_pct(c_524_8k),
            "goodput_regret_pct": gp_regret_pct(c_524_8k),
            "status": obs_summary[c_524_8k].get("status"),
        },
        "always_524k_2048_cap2": {
            "candidate_id": c_524_2k,
            "makespan_regret_pct": ms_regret_pct(c_524_2k),
            "goodput_regret_pct": gp_regret_pct(c_524_2k),
            "status": obs_summary[c_524_2k].get("status"),
        },
        "always_131k_4096_cap1": {
            "candidate_id": candidate_id(4096, 1, 131_072),
            "makespan_regret_pct": ms_regret_pct(candidate_id(4096, 1, 131_072)),
            "goodput_regret_pct": gp_regret_pct(candidate_id(4096, 1, 131_072)),
            "status": obs_summary[candidate_id(4096, 1, 131_072)].get("status"),
        },
        "random_K2_exact_66_pairs": random_k2_summary,
    }

    gate_checks = {
        "regret_le_5pct": (
            shortlist_regret_pct is not None and shortlist_regret_pct <= MAX_REGRET_PCT
        ),
        "reduction_ge_50pct": reduction_pct >= MIN_REDUCTION_PCT,
        "reversal_mt131072_ok": reversal_checks["mt131072_8192_le_4096_or_tie"]["passed"],
        "reversal_mt524288_ok": reversal_checks["mt524288_2048_lt_8192"]["passed"],
        "mad_le_10pct": len(unstable) == 0,
    }

    report = {
        "freeze_verified": verify_info["verified"],
        "frozen_sha256": verify_info["sha256"],
        "observed_path": str(observed_path),
        "n_valid_total": sum(obs_summary[c]["n_valid"] for c in all_cids),
        "n_invalidated": len(invalidated),
        "invalidated": invalidated,
        "unstable_candidates": unstable,
        "true_best_feasible": {
            "makespan_candidate_id": true_best_ms_cid,
            "makespan_ms": true_best_ms,
            "goodput_candidate_id": true_best_gp_cid,
            "goodput_rps": true_best_gp,
        },
        "shortlist": {
            "shortlist_ids": shortlist_ids,
            "reduction_pct": reduction_pct,
            "observed_makespan_regret_pct": shortlist_regret_pct,
        },
        "reversal_checks": reversal_checks,
        "baselines": baseline_results,
        "scenario_metrics": scenario_metrics,
        "gate_checks": gate_checks,
        "observed": obs_summary,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_freeze_summary(envelope: dict[str, Any]) -> None:
    data = envelope["data"]
    dse = data["dse_report"]
    sl = dse["shortlist"]
    print(f"FROZEN: {FROZEN_PATH}")
    print(f"Envelope SHA-256: {envelope['sha256']}")
    print(f"space_digest:     {dse['space_digest']}")
    print(
        f"simpy_parity:     {dse['simpy_parity']['status']} "
        f"(checked={dse['simpy_parity']['checked']})"
    )
    print(f"k10_parity:       {data['k10_reference_parity']}")
    print(
        f"cost_accounting:  materialized={dse['cost_accounting']['total_materialized']} "
        f"unique_models={dse['cost_accounting']['unique_models']} "
        f"exact_runs={dse['cost_accounting']['exact_runs']} "
        f"cache_hits={dse['cost_accounting']['cache_hits']} "
        f"reversal_evals={dse['cost_accounting']['reversal_evals']} "
        f"wall_s={dse['cost_accounting']['total_wall_s']:.3f}"
    )
    print(f"consensus (K=1):  {dse['consensus_choice']} (abstention={dse['abstention_reason']})")
    print(
        f"shortlist (K={sl['budget_k']}, {sl['solver']}): {sl['shortlist_ids']} | "
        f"worst_regret={sl['worst_case_regret']:.6f} | reduction={sl['reduction_ratio']*100:.2f}%"
    )
    print(
        f"unanimous_excl:   {len(dse['unanimous_exclusions'])} -> "
        f"{[e['candidate_id'] for e in dse['unanimous_exclusions']]}"
    )
    gp = data["goodput_secondary_shortlist"]
    print(
        f"goodput K=1/K=2:  consensus={gp['consensus_choice']} ({gp['abstention_reason']}) | "
        f"shortlist={gp['shortlist_ids']} | worst_regret={gp['worst_case_regret']:.6f}"
    )
    print("\n=== 1D Reversal Scans (v_cap_alpha in [0.87, 0.96], mt=524288, cap=2) ===")
    for scan in dse["reversal_boundaries"]:
        print(f"  param={scan['param']} evals={scan['eval_count']}")
        for rev in scan["ranking_reversals"]:
            print(
                f"    REVERSAL: {rev['left_winner']} -> {rev['right_winner']} "
                f"@ {rev['threshold']:.5f} [{rev['lo']:.5f}, {rev['hi']:.5f}] "
                f"margin_abs={rev['margin_abs']:+.5f}"
            )
        for clf in scan["feasibility_cliffs"]:
            print(
                f"    CLIFF:    {clf['candidate_id']} {clf['left_status']} -> {clf['right_status']} "
                f"@ {clf['threshold']:.5f} [{clf['lo']:.5f}, {clf['hi']:.5f}] "
                f"changed={clf['changed_constraints']}"
            )
    print("\n=== 12-Candidate Predicted Table (grouped by scenario) ===")
    for sid in dse["scenarios"]:
        print(f"\n  [{sid}]")
        sub = [r for r in data["detailed_evaluations"] if r["scenario_id"] == sid]
        sub.sort(key=lambda r: (r["makespan_ms"], r["candidate_id"]))
        for r in sub:
            print(
                f"    ch={r['chunked_prefill_size']:4d} cap={r['admission_cap']} "
                f"mt={r['max_total_tokens']} | fs={r['f_spill']:.4f} bpt={r['bytes_per_token']:7d} | "
                f"mk={r['makespan_ms']:8.2f}ms gp={r['goodput_rps']:.4f} "
                f"pass={r['passed_requests']}/4 max_tpot={r['max_req_tpot_ms']:6.2f}ms "
                f"st={r['status']:10s} sha={r['model_sha256'][:10]}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="D3 prospective multi-dimensional RTX 5090 D serving DSE study CLI"
    )
    parser.add_argument("--freeze", action="store_true", help="Build and write frozen JSON")
    parser.add_argument("--verify", action="store_true", help="Verify frozen JSON and parity")
    parser.add_argument("--score", type=Path, help="Score observed JSONL against frozen JSON")
    args = parser.parse_args(argv)

    if not any((args.freeze, args.verify, args.score)):
        parser.print_help()
        return 1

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
