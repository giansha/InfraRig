"""Freeze, verify, and score the v0.3B live RTX 5090 D multi-optimization & probe study.

Mathematical Model:
    Evaluates 6 structurally distinct SGLang serving configurations on the unseen
    simultaneous 4-request heterogeneous cold-prefix workload ``[2048, 4096, 8192, 12288]``
    (``total = 27,648`` prompt tokens, ``output_tokens = 128`` each, arrival ``t = 0``,
    ``temperature = 0``, ``cached_tokens == 0``) using the Layer-2 ``v0.3B`` orchestrator
    ``infrarig.library.research.run_research_study``:

    1. **Pure-Catalog Heterogeneous Schema v1 Topologies (Zero Custom Components):**
       All 6 variants share byte-identical ``inputs`` and the identical physical resource
       pool/flow dict (zero ``input_workload_changed`` and zero
       ``duplicated_shared_resource`` flags in ``model_diff``), wrapped by standard
       ``command_ring_buffer@1`` (``D = 4``, ``sync_blocking = True``,
       ``segments_per_prefill = 1``, ``segments_per_decode = 1``, Vidur-style host
       constants verbatim from ``host_backpressure.py``) and the untouched 10-operator
       ``forward/*`` chain from ``experiments/qwen/data/v3_burst.json``:

       - **Autoregressive (``ar_*``, ``no_spec``):** switches ``sched`` to
         ``cached_serving_batcher@1`` (1 token/decode step) and removes the entire
         ``draft/*`` subsystem (4 components, 5 links, ``metadata.hierarchy["draft"]``).
       - **DFlash2 Speculative (``dflash_*``):** retains ``spec_serving_batcher@1``
         (``spec_draft_tokens = 7``, ``spec_draft_steps = 1``) and the explicit
         ``draft/*`` subsystem (``draft/launch -> draft/draft_proj -> draft/draft_attn
         -> draft/finish``) bound to the **same shared** ``gpu0/compute`` and
         ``gpu0/memory`` flows as ``forward/*``.

    2. **Zero-Fit WDDM VRAM Spill with Draft-Model Weight Offset:**
       Encodes M2a's SimGrid-style WDDM/WSL2 spill term natively as a standard
       ``batch_transfer_op@1`` (``forward/wddm_spill``, ``token_mode = "prefill_only"``)
       bound to ``wddm_spill_pcie`` (``50 B/ns``):

           W_chunk(B)     = 872.41 + (1729.30 - 872.41) * (B - 4096) / 4096   [MiB]
           R_dflash(B, M) = R_524k(B)                  if M = 524288
                          = R_524k(B) - 2334           if M = 131072          [MiB]
           R_peak(B, M, s)= R_dflash(B, M)             if s = dflash
                          = R_dflash(B, M) - D_weights if s = ar              [MiB]
           f_spill        = clip((R_peak - alpha * 32607) / W_chunk(B), 0, 1)
           bytes_per_tok  = round(f_spill * 1,310,720)                        [B/tok]

       where ``2334 MiB`` is the exact measured M2a allocator delta between
       ``max_total_tokens = 524288`` and ``131072``, and
       ``D_weights = 790,326,352 / 1,048,576 = 753.71 MiB`` is the exact read-only
       file size of ``/opt/qwen4/models/Qwen4-35B-A3B-Dflash2/model.safetensors``
       (conservative lower bound omitting the draft KV ring buffer). Primary WDDM
       ceiling uses M2a's central ``alpha = 90/100`` (``29,346.30 MiB``).

    3. **Competing Hypotheses & Value-of-Information Discriminating Probes:**
       Three pre-registered hypotheses span the uncertain DFlash2 acceptance regime on
       longer unseen ``output_tokens = 128`` cold generations:
       - ``H_high_accept``: Gate 3.3a histogram ``[102, 13, 6, 4, 1, 0, 3, 201]``
         (``E[accept] = 5.4424`` tok/step); predicts ``dflash_mt131k_c8192_cap2``.
       - ``H_mid_accept``: uniform ``[25, 25, 25, 25, 0, 0, 0, 0]``
         (``E[accept] = 2.5000`` tok/step); predicts ``dflash_mt131k_c8192_cap2``.
       - ``H_low_accept``: ``p0_serving`` histogram ``[80, 20, 0, 0, 0, 0, 0, 0]``
         (``E[accept] = 1.2000`` tok/step); predicts ``ar_mt131k_c4096_cap2`` (full
         autoregressive vs speculative decision reversal!).

       Three candidate probes (``probe_single_long_decode`` cost=1.0,
       ``probe_short_prefill_only`` cost=1.0, ``probe_spill_mt524k`` cost=1.5) are
       ranked by ``plan_discriminating_probes()`` using exact DES-simulated probe
       predictions (hypothesis-first nesting) to select the minimal Top-1 VoI probe
       BEFORE touching the live GPU.

    4. **Objectives, Constraints, Shortlist, and Exit Gates:**
       - Primary objective: ``makespan_ms`` (``lower``, ``tie_fraction = 0.03``).
       - Secondary objective: ``mean_tpot_ms`` (``lower``, ``tie_fraction = 0.03``).
       - Reported objective: ``goodput_rps`` (``higher``, ``tie_fraction = 0.03``;
         per-request SLO: ``ttft_ms <= 0.25 * prompt_tokens`` and ``tpot_ms <= 20.0 ms``).
       - Hard constraints: ``min_slo_pass_ratio >= 0.50`` and ``max_req_tpot_ms <= 20.0 ms``.
       - Budget: ``budget_k = 2`` (``4/6 = 66.67%`` reduction).

Reference(s):
    - ``docs/zh/ARCHITECTURE_V03B.md`` (Sections 3, 4, 6).
    - ``experiments/qwen/V03B_MULTI_OPT_PROTOCOL.md``.
    - ``infrarig/library/research.py`` (``VariantSpec``, ``run_research_study``).
    - ``infrarig/analysis/research.py`` (``HypothesisSpec``, ``ObservationAnchor``,
      ``ProbeCandidate``, ``evaluate_hypotheses``, ``plan_discriminating_probes``,
      ``model_diff``, ``export_research_markdown``, ``export_research_svg``).
    - ``experiments/qwen/host_backpressure.py`` (gem5 ``AQLRingBuffer`` / ``BLOCKED_BBIT``
      + Vidur-style host decomposition; unmodified).
    - ``experiments/qwen/prefill_8192_diagnosis.py`` (M2a SimGrid-style WDDM spill).
    - ``experiments/qwen/data/v3_burst.json`` & ``data/service_mixed_cold_observed.jsonl``.

Applicability:
    Pure-CPU prospective freeze, integrity verification (including ``SimPyScheduler``
    dual-backend parity), and post-reveal scoring of both probe observations
    (``v03b_multi_opt_probe_observed.jsonl``) and full randomized-block reveal
    observations (``v03b_multi_opt_reveal_observed.jsonl``) for RTX 5090 D serving
    ``Qwen4-35B-A3B-NVFP4-Abliterated`` with and without ``Qwen4-35B-A3B-Dflash2``.

Simplifications & Omissions:
    - Uses ``segments_per_prefill = 1`` in pure-catalog ``command_ring_buffer@1``;
      step wall time matches ``K = 10, sync_blocking = True`` identically when intra-step
      host/GPU execution is serialized.
    - Uses exact on-disk ``model.safetensors`` byte size (``753.71 MiB``) as a
      conservative lower-bound VRAM offset when disabling DFlash2, omitting the smaller
      draft KV ring buffer (``~10 MiB/seq`` at ``sliding_window = 2048``) and runtime
      CUDA workspace buffers.
    - Does not model an ``admission_cap`` VRAM offset (``cap=2`` vs ``cap=1``) or a
      soft fragmentation-aware WDDM eviction curve; primary ceiling is fixed at
      ``alpha = 0.90`` across the three acceptance hypotheses (with an ``alpha = 0.89``
      sensitivity table attached as read-only context).
    - Deterministic hypotheses and tolerance bands (``rel_tol = 0.15``) are structural
      falsification brackets, not calibrated Bayesian posteriors.
"""

from __future__ import annotations

import argparse
import copy
import json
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
from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
    evaluate_hypotheses,
    export_research_markdown,
    export_research_svg,
    plan_discriminating_probes,
)
from infrarig.core.schedulers import HeapScheduler
from infrarig.library.research import VariantSpec, run_research_study
from infrarig.library.runner import replay_with_artifacts

from . import host_backpressure as hb
from . import prefill_8192_diagnosis as m2a
from . import service_mixed_cold_study as smc

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
PROTOCOL_PATH = ROOT / "V03B_MULTI_OPT_PROTOCOL.md"
FROZEN_PATH = ROOT / "v03b_multi_opt_frozen.json"
DEFAULT_PROBE_OBS_PATH = ROOT / "data" / "v03b_multi_opt_probe_observed.jsonl"
DEFAULT_REVEAL_OBS_PATH = ROOT / "data" / "v03b_multi_opt_reveal_observed.jsonl"

STUDY_ID = "v03b-multi-opt"
MILESTONE = "v0.3B"
BASELINE_ID = "ar_mt131k_c4096_cap2"

# Unseen 4-request heterogeneous cold-prefix workload with longer generation.
PROMPT_TOKENS: tuple[int, ...] = (2048, 4096, 8192, 12288)
TOTAL_PROMPT_TOKENS = sum(PROMPT_TOKENS)  # 27,648
OUTPUT_TOKENS_EACH = 128

# Exact read-only reference hashes/sizes inspected from campus-target (zero GPU runs).
RUN_QWEN4_SH_SHA256 = "63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2"
DFLASH2_SAFETENSORS_BYTES = 790_326_352
DRAFT_WEIGHT_OFFSET_MIB = Fraction(DFLASH2_SAFETENSORS_BYTES, 1_048_576)  # 753.71 MiB
MT_RESERVED_OFFSET_MIB = Fraction(2334)
VRAM_TOTAL_MIB = Fraction(int(m2a.VRAM_TOTAL_MIB))
PRIMARY_V_CAP_ALPHA = Fraction(90, 100)
STRICT_V_CAP_ALPHA = Fraction(89, 100)

# Pre-registered SLOs, tolerances, and exit gates.
TTFT_MS_PER_PROMPT_TOKEN = Fraction(1, 4)  # 512, 1024, 2048, 3072 ms
MAX_TPOT_MS = Fraction(20, 1)
MIN_SLO_PASS_RATIO_LIMIT = 0.50
MAX_REQ_TPOT_MS_LIMIT = 20.0
TIE_FRACTION = 0.03
BUDGET_K = 2
MAX_REGRET_PCT = 5.0
MAX_MAD_PCT = 10.0
PROBE_REL_TOL = 0.15
PROBE_NOISE_FLOOR = 0.03

# Disclosed empirical and intermediate DFlash2 acceptance-weight regimes.
HIGH_SPEC_WEIGHTS: tuple[int, ...] = (102, 13, 6, 4, 1, 0, 3, 201)  # E[acc] = 5.4424
MID_SPEC_WEIGHTS: tuple[int, ...] = (25, 25, 25, 25, 0, 0, 0, 0)  # E[acc] = 2.5000
LOW_SPEC_WEIGHTS: tuple[int, ...] = tuple(hb.OBSERVED_SPEC12_WEIGHTS)  # E[acc] = 1.2000

VARIANT_DEFS: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "ar_mt131k_c4096_cap2",
        "label": "Autoregressive Baseline (no_spec, mt=131k, chunk=4096, cap=2)",
        "chunked_prefill_size": 4096,
        "admission_cap": 2,
        "max_total_tokens": 131_072,
        "spec_mode": "ar",
        "metric_focus": ("vram_headroom", "low_accept_robustness"),
        "assumptions": (
            "cached_serving_batcher@1 (no speculative draft subsystem, 1 tok/decode step)",
            "DFlash2 weights absent (753.71 MiB conservative VRAM offset)",
            "M2a exact mt=131072 offset (-2334 MiB)",
        ),
    },
    {
        "variant_id": "dflash_mt131k_c4096_cap2",
        "label": "DFlash2 Balanced (mt=131k, chunk=4096, cap=2)",
        "chunked_prefill_size": 4096,
        "admission_cap": 2,
        "max_total_tokens": 131_072,
        "spec_mode": "dflash2",
        "metric_focus": ("makespan_ms", "mean_tpot_ms"),
        "assumptions": (
            "spec_serving_batcher@1 + draft/* subsystem sharing gpu0/compute & gpu0/memory",
            "DFlash2 block_size=8 (spec_draft_tokens=7, draft_steps=1)",
            "M2a exact mt=131072 offset (-2334 MiB)",
        ),
    },
    {
        "variant_id": "dflash_mt131k_c8192_cap2",
        "label": "DFlash2 Large-Chunk (mt=131k, chunk=8192, cap=2)",
        "chunked_prefill_size": 8192,
        "admission_cap": 2,
        "max_total_tokens": 131_072,
        "spec_mode": "dflash2",
        "metric_focus": ("makespan_ms", "goodput_rps"),
        "assumptions": (
            "spec_serving_batcher@1 + draft/* subsystem sharing gpu0/compute & gpu0/memory",
            "chunked_prefill_size=8192 halves prefill step count vs 4096",
            "M2a exact mt=131072 offset (-2334 MiB, f_spill=0 at alpha=0.90)",
        ),
    },
    {
        "variant_id": "dflash_mt131k_c4096_cap1",
        "label": "DFlash2 Isolation (mt=131k, chunk=4096, cap=1)",
        "chunked_prefill_size": 4096,
        "admission_cap": 1,
        "max_total_tokens": 131_072,
        "spec_mode": "dflash2",
        "metric_focus": ("mean_tpot_ms", "per_request_isolation"),
        "assumptions": (
            "spec_serving_batcher@1 + draft/* subsystem sharing gpu0/compute & gpu0/memory",
            "admission_cap=1 eliminates cross-request decode interference",
            "M2a exact mt=131072 offset (-2334 MiB)",
        ),
    },
    {
        "variant_id": "ar_mt524k_c8192_cap2",
        "label": "Autoregressive High-KV (no_spec, mt=524k, chunk=8192, cap=2)",
        "chunked_prefill_size": 8192,
        "admission_cap": 2,
        "max_total_tokens": 524_288,
        "spec_mode": "ar",
        "metric_focus": ("vram_headroom", "spill_zone_without_draft"),
        "assumptions": (
            "cached_serving_batcher@1 (no speculative draft subsystem, 1 tok/decode step)",
            "DFlash2 weights absent (753.71 MiB offset lowers WDDM spill fraction)",
            "mt=524288 tests WDDM spill zone without draft model footprint",
        ),
    },
    {
        "variant_id": "dflash_mt524k_c8192_cap2",
        "label": "DFlash2 High-KV (mt=524k, chunk=8192, cap=2)",
        "chunked_prefill_size": 8192,
        "admission_cap": 2,
        "max_total_tokens": 524_288,
        "spec_mode": "dflash2",
        "metric_focus": ("kv_capacity", "spill_zone_with_draft"),
        "assumptions": (
            "spec_serving_batcher@1 + draft/* subsystem sharing gpu0/compute & gpu0/memory",
            "mt=524288 tests WDDM spill zone with full DFlash2 draft model footprint",
            "Matches default /opt/qwen4/run_qwen4.sh KV pool sizing",
        ),
    },
)

SCENARIOS: dict[str, dict[str, Any]] = {
    "H_high_accept": {
        "v_cap_alpha": float(PRIMARY_V_CAP_ALPHA),
        "v_cap_alpha_exact": "90/100",
        "spec_regime": "high_spec_gate33a",
        "spec_accept_weights": list(HIGH_SPEC_WEIGHTS),
        "description": "High DFlash2 acceptance (~5.44 tok/step, Gate 3.3a hist) + central WDDM alpha=0.90",
        "is_probability_interval": False,
    },
    "H_mid_accept": {
        "v_cap_alpha": float(PRIMARY_V_CAP_ALPHA),
        "v_cap_alpha_exact": "90/100",
        "spec_regime": "mid_spec_uniform",
        "spec_accept_weights": list(MID_SPEC_WEIGHTS),
        "description": "Moderate DFlash2 acceptance (~2.50 tok/step on 128-tok gen) + central WDDM alpha=0.90",
        "is_probability_interval": False,
    },
    "H_low_accept": {
        "v_cap_alpha": float(PRIMARY_V_CAP_ALPHA),
        "v_cap_alpha_exact": "90/100",
        "spec_regime": "low_spec_p0",
        "spec_accept_weights": list(LOW_SPEC_WEIGHTS),
        "description": "Low DFlash2 acceptance (~1.20 tok/step, p0_serving hist) + central WDDM alpha=0.90",
        "is_probability_interval": False,
    },
}

HYPOTHESES: tuple[HypothesisSpec, ...] = (
    HypothesisSpec(
        hypothesis_id="H_high_accept",
        description="DFlash2 sustains high acceptance (~5.44 tok/step, Gate 3.3a histogram) on 128-tok cold generation.",
        prior_weight=1.0,
        assumptions=("spec_accept_mean ~ 5.44", "v_cap_alpha = 0.90 (29,346.30 MiB)"),
        predicted_decision="dflash_mt131k_c8192_cap2",
    ),
    HypothesisSpec(
        hypothesis_id="H_mid_accept",
        description="DFlash2 decays to moderate acceptance (~2.50 tok/step) on longer 128-tok cold generation.",
        prior_weight=1.0,
        assumptions=("spec_accept_mean ~ 2.50", "v_cap_alpha = 0.90 (29,346.30 MiB)"),
        predicted_decision="dflash_mt131k_c8192_cap2",
    ),
    HypothesisSpec(
        hypothesis_id="H_low_accept",
        description="DFlash2 degrades to low acceptance (~1.20 tok/step, p0_serving histogram); autoregressive wins.",
        prior_weight=1.0,
        assumptions=("spec_accept_mean ~ 1.20", "v_cap_alpha = 0.90 (29,346.30 MiB)"),
        predicted_decision="ar_mt131k_c4096_cap2",
    ),
)

PROBES: tuple[ProbeCandidate, ...] = (
    ProbeCandidate(
        probe_id="probe_single_long_decode",
        description="1 req (prompt=2048, out=128) on dflash_mt131k_c4096_cap2; directly exposes 128-tok decode acceptance.",
        cost=1.0,
        metrics=("makespan_ms", "tpot_ms"),
        params={
            "variant_id": "dflash_mt131k_c4096_cap2",
            "chunked_prefill_size": 4096,
            "admission_cap": 2,
            "max_total_tokens": 131_072,
            "spec_mode": "dflash2",
            "prompt_tokens": [2048],
            "output_tokens": 128,
        },
    ),
    ProbeCandidate(
        probe_id="probe_short_prefill_only",
        description="1 req (prompt=4096, out=4) on dflash_mt131k_c4096_cap2; prefill-dominated control probe.",
        cost=1.0,
        metrics=("makespan_ms", "tpot_ms"),
        params={
            "variant_id": "dflash_mt131k_c4096_cap2",
            "chunked_prefill_size": 4096,
            "admission_cap": 2,
            "max_total_tokens": 131_072,
            "spec_mode": "dflash2",
            "prompt_tokens": [4096],
            "output_tokens": 4,
        },
    ),
    ProbeCandidate(
        probe_id="probe_spill_mt524k",
        description="1 req (prompt=8192, out=32) on dflash_mt524k_c8192_cap2; higher-cost spill-zone + short-decode probe.",
        cost=1.5,
        metrics=("makespan_ms", "tpot_ms"),
        params={
            "variant_id": "dflash_mt524k_c8192_cap2",
            "chunked_prefill_size": 8192,
            "admission_cap": 2,
            "max_total_tokens": 524_288,
            "spec_mode": "dflash2",
            "prompt_tokens": [8192],
            "output_tokens": 32,
        },
    ),
)

OBJECTIVES: tuple[ObjectiveSpec, ...] = (
    ObjectiveSpec(
        name="makespan_ms",
        direction="lower",
        unit="ms",
        boundary="simultaneous_t0_last_client_done",
        tie_fraction=TIE_FRACTION,
    ),
    ObjectiveSpec(
        name="mean_tpot_ms",
        direction="lower",
        unit="ms/tok",
        boundary="mean_per_request_decode_tpot",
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
_VARIANT_BY_ID: dict[str, dict[str, Any]] = {v["variant_id"]: v for v in VARIANT_DEFS}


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


def generate_cold_prefix_seed(block: int, rep: int, variant_id: str, req_idx: int) -> str:
    """Return canonical pre-registered cold-prefix seed string for a full reveal round."""
    return f"{STUDY_ID}:b{block}:r{rep}:v{variant_id}:q{req_idx}"


def derive_cold_prefix_sha256(block: int, rep: int, variant_id: str, req_idx: int) -> str:
    """Return SHA-256 hex digest of the canonical cold-prefix seed."""
    return sha256(
        generate_cold_prefix_seed(block, rep, variant_id, req_idx).encode("utf-8")
    ).hexdigest()


def generate_probe_seed(probe_id: str, rep: int, req_idx: int = 0) -> str:
    """Return canonical pre-registered cold-prefix seed string for a probe round."""
    return f"{STUDY_ID}-probe:p{probe_id}:r{rep}:q{req_idx}"


def compute_spill_params(
    chunk: int,
    max_total_tokens: int,
    spec_mode: str,
    alpha: float | Fraction,
) -> dict[str, Any]:
    """Compute exact rational WDDM spill fraction and integer ``bytes_per_token``."""
    ws_mib, res_524k_mib = smc.allocator_estimate_mt524288(chunk)
    if max_total_tokens == 524_288:
        res_mib = res_524k_mib
        mt_source = (
            "m2a_measured_mt524288"
            if chunk in (4096, 8192)
            else "linear_extrapolation_from_mt524288_4096_8192"
        )
    elif max_total_tokens == 131_072:
        res_mib = res_524k_mib - MT_RESERVED_OFFSET_MIB
        mt_source = (
            "m2a_measured_mt131072"
            if chunk in (4096, 8192)
            else "linear_extrapolation_from_mt131072_4096_8192"
        )
    else:
        raise ValueError(f"unsupported max_total_tokens: {max_total_tokens}")

    if spec_mode == "dflash2":
        draft_offset_mib = Fraction(0)
    elif spec_mode == "ar":
        res_mib = res_mib - DRAFT_WEIGHT_OFFSET_MIB
        draft_offset_mib = DRAFT_WEIGHT_OFFSET_MIB
    else:
        raise ValueError(f"unsupported spec_mode: {spec_mode!r}")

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
        "draft_offset_mib": draft_offset_mib,
        "v_cap_mib": v_cap_mib,
        "v_cap_alpha": alpha_frac,
        "f_spill": f_spill,
        "bytes_per_token": bpt,
        "source_mode": mt_source,
    }


def build_variant_model(
    variant_def: dict[str, Any],
    scenario: dict[str, Any],
    *,
    prompt_tokens: tuple[int, ...] = PROMPT_TOKENS,
    output_tokens: int = OUTPUT_TOKENS_EACH,
    alpha_override: Fraction | None = None,
) -> Model:
    """Build a pure-catalog Schema v1 ``Model`` for one heterogeneous variant and scenario."""
    chunk = int(variant_def["chunked_prefill_size"])
    cap = int(variant_def["admission_cap"])
    mt = int(variant_def["max_total_tokens"])
    spec_mode = str(variant_def["spec_mode"])
    alpha = (
        alpha_override
        if alpha_override is not None
        else Fraction(str(scenario["v_cap_alpha_exact"]))
    )
    spec_weights = list(scenario["spec_accept_weights"])

    spill = compute_spill_params(chunk, mt, spec_mode, alpha)
    f_spill: Fraction = spill["f_spill"]
    bpt: int = spill["bytes_per_token"]

    doc = copy.deepcopy(hb.BASE.document)
    doc["inputs"] = doc["inputs"][: len(prompt_tokens)]
    for idx, (item, pt) in enumerate(zip(doc["inputs"], prompt_tokens)):
        item["at_ns"] = 0
        item["payload"][0] = f"r{idx}"
        item["payload"][1] = pt
        item["payload"][2] = output_tokens
        item["payload"][3] = f"cold_k{idx}"
        item["payload"][4] = pt
        item["payload"][5] = 0

    if spec_mode == "dflash2":
        doc["components"]["sched"]["params"].update(
            max_num_batched_tokens=chunk,
            max_num_seqs=cap,
            allow_mixed_batch=False,
            policy="prefill_first",
            spec_accept_weights=spec_weights,
        )
    else:
        sched_params = doc["components"]["sched"]["params"]
        for key in ("spec_draft_tokens", "spec_draft_steps", "spec_accept_weights", "seed"):
            sched_params.pop(key, None)
        doc["components"]["sched"]["type"] = "cached_serving_batcher@1"
        sched_params.update(
            max_num_batched_tokens=chunk,
            max_num_seqs=cap,
            allow_mixed_batch=False,
            policy="prefill_first",
        )
        draft_comps = [c for c in list(doc["components"]) if c.startswith("draft/")]
        for cname in draft_comps:
            doc["components"].pop(cname)
            doc["costs"].pop(cname, None)
            doc["metadata"]["analysis"]["scopes"].pop(cname, None)
        doc["links"] = [
            lnk
            for lnk in doc["links"]
            if not lnk[0].startswith("draft/")
            and not lnk[1].startswith("draft/")
            and lnk[0] != "sched.draft_dispatch"
            and lnk[1] != "sched.draft_done"
        ]
        if "hierarchy" in doc["metadata"]:
            doc["metadata"]["hierarchy"].pop("draft", None)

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
        f"{STUDY_ID}:{scenario.get('spec_regime', 'custom')}:a{float(alpha):.4f}"
        f":{variant_def['variant_id']}"
    )
    doc["metadata"]["spec_mode"] = spec_mode
    doc["metadata"]["max_total_tokens"] = mt
    doc["metadata"]["admission_cap"] = cap
    doc["metadata"]["spill_model"] = {
        "name": "m2a_simgrid_wddm_vram_spill_draft_offset_v1",
        "vram_total_mib": _frac_str(VRAM_TOTAL_MIB),
        "v_cap_alpha": _frac_str(spill["v_cap_alpha"]),
        "v_cap_mib": _frac_str(spill["v_cap_mib"]),
        "draft_offset_mib": _frac_str(spill["draft_offset_mib"]),
        "peak_reserved_mib": _frac_str(spill["peak_reserved_mib"]),
        "working_set_delta_mib": _frac_str(spill["working_set_delta_mib"]),
        "f_spill": _frac_str(f_spill),
        "bytes_per_token": bpt,
        "b_moe_w2_out_per_tok_bytes": int(m2a.B_MOE_W2_OUT_PER_TOK),
        "pcie_bw_b_per_ns": _frac_str(m2a.PCIE_BW_B_PER_NS),
        "allocator_source": spill["source_mode"],
    }
    return Model(doc)


def make_variant_specs() -> list[VariantSpec]:
    """Return the 6 structurally distinct ``VariantSpec`` entries."""
    specs: list[VariantSpec] = []
    for vdef in VARIANT_DEFS:
        def _make_builder(vd: dict[str, Any]):
            return lambda sc: build_variant_model(vd, sc)

        specs.append(
            VariantSpec(
                variant_id=vdef["variant_id"],
                label=vdef["label"],
                build_model=_make_builder(vdef),
                evidence="workspace_des_pure_catalog_zero_fit",
                assumptions=vdef["assumptions"],
                metric_focus=vdef["metric_focus"],
                params={
                    "chunked_prefill_size": vdef["chunked_prefill_size"],
                    "admission_cap": vdef["admission_cap"],
                    "max_total_tokens": vdef["max_total_tokens"],
                    "spec_mode": vdef["spec_mode"],
                },
            )
        )
    return specs


def _compute_request_summary(
    raw_reqs: dict[str, Any],
    prompt_tokens: tuple[int, ...] = PROMPT_TOKENS,
) -> tuple[float, float, float, float, int, float, list[dict[str, Any]]]:
    makespan_ns = max(Fraction(r["completed_ns"]) for r in raw_reqs.values())
    passed_count = 0
    max_tpot_ms = 0.0
    tpots_ms: list[float] = []
    ttfts_ms: list[float] = []
    per_req: list[dict[str, Any]] = []
    for idx, pt in enumerate(prompt_tokens):
        rkey = f"r{idx}"
        r = raw_reqs[rkey]
        ttft_ns = Fraction(r["ttft_ns"])
        lat_ns = Fraction(r["latency_ns"])
        comp_ns = Fraction(r["completed_ns"])
        gen_tok = int(r["generated_tokens"])
        tpot_ns = (lat_ns - ttft_ns) / Fraction(max(1, gen_tok - 1))
        ttft_ms = float(ttft_ns / Fraction(1_000_000))
        tpot_ms = float(tpot_ns / Fraction(1_000_000))
        ttft_limit_ms = float(pt * TTFT_MS_PER_PROMPT_TOKEN)
        ttft_ok = ttft_ns <= Fraction(pt * 1_000_000) * TTFT_MS_PER_PROMPT_TOKEN
        tpot_ok = tpot_ns <= Fraction(1_000_000) * MAX_TPOT_MS
        slo_ok = bool(ttft_ok and tpot_ok)
        passed_count += int(slo_ok)
        tpots_ms.append(tpot_ms)
        ttfts_ms.append(ttft_ms)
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
    mean_tpot_ms = sum(tpots_ms) / float(len(tpots_ms))
    mean_ttft_ms = sum(ttfts_ms) / float(len(ttfts_ms))
    goodput_rps = float(Fraction(passed_count * 1_000_000_000, 1) / makespan_ns)
    return makespan_ms, mean_tpot_ms, mean_ttft_ms, goodput_rps, passed_count, max_tpot_ms, per_req


def extract_metrics(
    artifacts: dict[str, Any], params: dict[str, Any], scenario: dict[str, Any]
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract primary, secondary, reported objectives and hard constraint metrics."""
    del params, scenario
    raw_reqs = artifacts["report"]["actor_reports"]["client"]["requests"]
    mk_ms, mean_tpot_ms, _mean_ttft_ms, gp_rps, passed_cnt, max_tpot_ms, _ = (
        _compute_request_summary(raw_reqs)
    )
    objs = {
        "makespan_ms": round(mk_ms, 6),
        "mean_tpot_ms": round(mean_tpot_ms, 6),
        "goodput_rps": round(gp_rps, 6),
    }
    metrics = {
        "min_slo_pass_ratio": passed_cnt / float(len(PROMPT_TOKENS)),
        "max_req_tpot_ms": round(max_tpot_ms, 6),
    }
    return objs, metrics


def simulate_probe_predictions() -> dict[str, dict[str, dict[str, float]]]:
    """Compute exact hypothesis-first ``probe_predictions[h][p][m]`` via DES replay."""
    preds: dict[str, dict[str, dict[str, float]]] = {}
    for h in HYPOTHESES:
        sc = SCENARIOS[h.hypothesis_id]
        preds[h.hypothesis_id] = {}
        for probe in PROBES:
            p_params = probe.params
            vdef = _VARIANT_BY_ID[str(p_params["variant_id"])]
            pts = tuple(int(x) for x in p_params["prompt_tokens"])
            ot = int(p_params["output_tokens"])
            model = build_variant_model(vdef, sc, prompt_tokens=pts, output_tokens=ot)
            art = replay_with_artifacts(model, scheduler=HeapScheduler)
            raw_reqs = art["report"]["actor_reports"]["client"]["requests"]
            mk_ms, mean_tpot_ms, _mean_ttft, _gp, _passed, _max_tpot, _per_req = (
                _compute_request_summary(raw_reqs, prompt_tokens=pts)
            )
            preds[h.hypothesis_id][probe.probe_id] = {
                "makespan_ms": round(mk_ms, 4),
                "tpot_ms": round(mean_tpot_ms, 4),
            }
    return preds


def _verify_all_6_variant_simpy_parity() -> dict[str, Any]:
    """Check ``HeapScheduler == SimPyScheduler`` across all 6 distinct variant topologies."""
    import simpy as _simpy  # noqa: F401
    from infrarig.core.schedulers import SimPyScheduler

    sc = SCENARIOS["H_high_accept"]
    checked: list[dict[str, Any]] = []
    mismatches: list[dict[str, Any]] = []
    for vdef in VARIANT_DEFS:
        model = build_variant_model(vdef, sc)
        h_art = replay_with_artifacts(model, scheduler=HeapScheduler)
        s_art = replay_with_artifacts(model, scheduler=SimPyScheduler)
        h_end = h_art["report"].get("simulation_end_ns")
        s_end = s_art["report"].get("simulation_end_ns")
        h_obj, h_met = extract_metrics(h_art, {}, sc)
        s_obj, s_met = extract_metrics(s_art, {}, sc)
        ok = (h_end == s_end) and (h_obj == s_obj) and (h_met == s_met)
        checked.append(
            {
                "variant_id": vdef["variant_id"],
                "model_sha256": model.sha256,
                "match": ok,
            }
        )
        if not ok:
            mismatches.append(
                {
                    "variant_id": vdef["variant_id"],
                    "heap_end": str(h_end),
                    "simpy_end": str(s_end),
                    "heap_obj": h_obj,
                    "simpy_obj": s_obj,
                }
            )
    return {
        "status": "passed" if not mismatches else "failed",
        "scenario_id": "H_high_accept",
        "checked": len(checked),
        "variants": checked,
        "mismatches": mismatches,
    }


def _collect_detailed_table(research_report: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect per-(scenario, variant) full breakdown including spill and per-request SLO."""
    rows: list[dict[str, Any]] = []
    for sid, sc in SCENARIOS.items():
        pf_by_vid = {}
        pf_entry = research_report["pareto_by_scenario"][sid]
        for vdef in VARIANT_DEFS:
            vid = vdef["variant_id"]
            if vid in pf_entry["front_ids"]:
                pf_by_vid[vid] = "pareto"
            elif vid in pf_entry["infeasible_ids"]:
                pf_by_vid[vid] = "infeasible"
            else:
                pf_by_vid[vid] = "dominated"
        for vdef in VARIANT_DEFS:
            vid = vdef["variant_id"]
            spill = compute_spill_params(
                int(vdef["chunked_prefill_size"]),
                int(vdef["max_total_tokens"]),
                str(vdef["spec_mode"]),
                PRIMARY_V_CAP_ALPHA,
            )
            model = build_variant_model(vdef, sc)
            art = replay_with_artifacts(model, scheduler=HeapScheduler)
            raw_reqs = art["report"]["actor_reports"]["client"]["requests"]
            fwd = art["report"]["actor_reports"]["forward"]
            mk_ms, mean_tpot_ms, mean_ttft_ms, gp_rps, passed_cnt, max_tpot_ms, per_req = (
                _compute_request_summary(raw_reqs)
            )
            objs = {
                "makespan_ms": round(mk_ms, 6),
                "mean_tpot_ms": round(mean_tpot_ms, 6),
                "goodput_rps": round(gp_rps, 6),
            }
            c_map, status = evaluate_constraints(
                {
                    "min_slo_pass_ratio": passed_cnt / float(len(PROMPT_TOKENS)),
                    "max_req_tpot_ms": round(max_tpot_ms, 6),
                },
                CONSTRAINTS,
            )
            scope_busy_ms: dict[str, float] = {}
            for scope_name, stats in art["report"]["by_scope"].items():
                b = stats["busy_ns"]
                total_b = sum(b.values()) if isinstance(b, dict) else b
                scope_busy_ms[scope_name] = round(float(Fraction(total_b) / Fraction(1_000_000)), 4)

            rows.append(
                {
                    "scenario_id": sid,
                    "variant_id": vid,
                    "spec_mode": vdef["spec_mode"],
                    "chunked_prefill_size": vdef["chunked_prefill_size"],
                    "admission_cap": vdef["admission_cap"],
                    "max_total_tokens": vdef["max_total_tokens"],
                    "model_sha256": model.sha256,
                    "peak_reserved_mib": round(float(spill["peak_reserved_mib"]), 2),
                    "draft_offset_mib": round(float(spill["draft_offset_mib"]), 2),
                    "working_set_delta_mib": round(float(spill["working_set_delta_mib"]), 2),
                    "v_cap_mib": round(float(spill["v_cap_mib"]), 2),
                    "f_spill": round(float(spill["f_spill"]), 6),
                    "f_spill_exact": _frac_str(spill["f_spill"]),
                    "bytes_per_token": int(spill["bytes_per_token"]),
                    "prefill_steps": int(fwd["prefill_steps"]),
                    "decode_steps": int(fwd["decode_steps"]),
                    "exposed_host_ms": round(
                        float(Fraction(fwd["exposed_host_ns"]) / Fraction(1_000_000)), 4
                    ),
                    "makespan_ms": round(mk_ms, 4),
                    "mean_tpot_ms": round(mean_tpot_ms, 4),
                    "mean_ttft_ms": round(mean_ttft_ms, 4),
                    "goodput_rps": round(gp_rps, 6),
                    "passed_requests": passed_cnt,
                    "total_requests": len(PROMPT_TOKENS),
                    "max_req_tpot_ms": round(max_tpot_ms, 4),
                    "status": status,
                    "pareto_role": pf_by_vid[vid],
                    "constraints": c_map,
                    "objectives": objs,
                    "scope_busy_ms": scope_busy_ms,
                    "requests": per_req,
                }
            )
    return rows


def _collect_strict_alpha_sensitivity() -> list[dict[str, Any]]:
    """Read-only ``alpha = 0.89`` strict WDDM bracket sensitivity appendix (not scored)."""
    rows: list[dict[str, Any]] = []
    for sid, sc in SCENARIOS.items():
        for vdef in VARIANT_DEFS:
            spill = compute_spill_params(
                int(vdef["chunked_prefill_size"]),
                int(vdef["max_total_tokens"]),
                str(vdef["spec_mode"]),
                STRICT_V_CAP_ALPHA,
            )
            model = build_variant_model(vdef, sc, alpha_override=STRICT_V_CAP_ALPHA)
            art = replay_with_artifacts(model, scheduler=HeapScheduler)
            raw_reqs = art["report"]["actor_reports"]["client"]["requests"]
            mk_ms, mean_tpot_ms, mean_ttft_ms, gp_rps, passed_cnt, max_tpot_ms, _ = (
                _compute_request_summary(raw_reqs)
            )
            rows.append(
                {
                    "scenario_id": sid,
                    "variant_id": vdef["variant_id"],
                    "v_cap_alpha": float(STRICT_V_CAP_ALPHA),
                    "f_spill": round(float(spill["f_spill"]), 6),
                    "makespan_ms": round(mk_ms, 4),
                    "mean_tpot_ms": round(mean_tpot_ms, 4),
                    "mean_ttft_ms": round(mean_ttft_ms, 4),
                    "goodput_rps": round(gp_rps, 6),
                    "passed_requests": passed_cnt,
                    "max_req_tpot_ms": round(max_tpot_ms, 4),
                }
            )
    return rows


def _secondary_shortlist(
    detailed_rows: list[dict[str, Any]],
    primary_objective: str,
) -> dict[str, Any]:
    """Compute secondary ``K=2`` shortlist via Layer-1 ``select_shortlist``."""
    by_s: dict[str, list[EvaluationRecord]] = {}
    for row in detailed_rows:
        rec = EvaluationRecord(
            candidate_id=row["variant_id"],
            scenario_id=row["scenario_id"],
            params={
                "chunked_prefill_size": row["chunked_prefill_size"],
                "admission_cap": row["admission_cap"],
                "max_total_tokens": row["max_total_tokens"],
                "spec_mode": row["spec_mode"],
            },
            objectives=dict(row["objectives"]),
            constraints=dict(row["constraints"]),
            status=row["status"],
            model_sha256=row["model_sha256"],
            bottleneck={},
            eval_wall_s=0.0,
            fidelity="exact",
            evidence="workspace_des_pure_catalog_zero_fit",
        )
        by_s.setdefault(row["scenario_id"], []).append(rec)
    res = select_shortlist(
        by_s,
        OBJECTIVES,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective=primary_objective,
    )
    return {k: v for k, v in res.items() if k != "pareto_by_scenario"}


def _build_anchor_predictions(
    probe_preds: dict[str, dict[str, dict[str, float]]],
    top_probe_id: str,
) -> dict[str, dict[str, float]]:
    """Build hypothesis-first anchor predictions for the selected Top-1 probe."""
    out: dict[str, dict[str, float]] = {}
    for h in HYPOTHESES:
        hid = h.hypothesis_id
        pvals = probe_preds[hid][top_probe_id]
        out[hid] = {
            f"{top_probe_id}.makespan_ms": float(pvals["makespan_ms"]),
            f"{top_probe_id}.tpot_ms": float(pvals["tpot_ms"]),
        }
    return out


def _source_hashes() -> dict[str, str]:
    return {
        "experiments/qwen/v03b_multi_opt_study.py": _sha256_lf(ROOT / "v03b_multi_opt_study.py"),
        "experiments/qwen/V03B_MULTI_OPT_PROTOCOL.md": _sha256_lf(PROTOCOL_PATH),
        "experiments/qwen/host_backpressure.py": _sha256_lf(ROOT / "host_backpressure.py"),
        "experiments/qwen/prefill_8192_diagnosis.py": _sha256_lf(
            ROOT / "prefill_8192_diagnosis.py"
        ),
        "experiments/qwen/service_mixed_cold_study.py": _sha256_lf(
            ROOT / "service_mixed_cold_study.py"
        ),
        "experiments/qwen/data/v3_burst.json": _sha256_lf(ROOT / "data" / "v3_burst.json"),
        "experiments/qwen/data/p0_8192_clean_trace.json": _sha256_lf(
            ROOT / "data" / "p0_8192_clean_trace.json"
        ),
        "experiments/qwen/data/service_mixed_cold_observed.jsonl": _sha256_lf(
            ROOT / "data" / "service_mixed_cold_observed.jsonl"
        ),
        "infrarig/library/research.py": _sha256_lf(REPO_ROOT / "infrarig" / "library" / "research.py"),
        "infrarig/analysis/research.py": _sha256_lf(REPO_ROOT / "infrarig" / "analysis" / "research.py"),
    }


def _run_core_study(probe_preds: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    return run_research_study(
        make_variant_specs(),
        extract_metrics,
        baseline_id=BASELINE_ID,
        scenarios=SCENARIOS,
        objectives=OBJECTIVES,
        constraints=CONSTRAINTS,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        study_kind="optimization_comparison",
        diff_scenario_id="H_high_accept",
        hypotheses=HYPOTHESES,
        anchor_predictions={},
        observations=(),
        probes=PROBES,
        probe_predictions=probe_preds,
        verify_simpy_sample=6,
        scheduler=HeapScheduler,
    )


def build_frozen_data() -> dict[str, Any]:
    """Build the immutable prospective v0.3B freeze payload before any live GPU run."""
    probe_preds = simulate_probe_predictions()
    research_report = _run_core_study(probe_preds)

    if research_report["simpy_parity"]["status"] != "passed":
        raise RuntimeError(f"SimPy parity failed: {research_report['simpy_parity']}")
    if research_report["review_checklist"]["workload_parity"]["status"] != "passed":
        raise RuntimeError(
            f"workload_parity failed: {research_report['review_checklist']['workload_parity']}"
        )
    if research_report["review_checklist"]["resource_integrity"]["status"] != "passed":
        raise RuntimeError(
            f"resource_integrity failed: {research_report['review_checklist']['resource_integrity']}"
        )

    all6_parity = _verify_all_6_variant_simpy_parity()
    if all6_parity["status"] != "passed":
        raise RuntimeError(f"All-6-variant SimPy parity failed: {all6_parity}")

    top_probe_id = research_report["probe_plan"]["top_probe_id"]
    if top_probe_id is None:
        raise RuntimeError("plan_discriminating_probes returned no Top-1 probe")

    detailed_rows = _collect_detailed_table(research_report)
    strict_sensitivity = _collect_strict_alpha_sensitivity()
    tpot_shortlist = _secondary_shortlist(detailed_rows, "mean_tpot_ms")
    goodput_shortlist = _secondary_shortlist(detailed_rows, "goodput_rps")
    anchor_preds = _build_anchor_predictions(probe_preds, top_probe_id)

    payload = {
        "schema": 1,
        "milestone": MILESTONE,
        "study_id": STUDY_ID,
        "status": "frozen_awaiting_probe_and_reveal",
        "evidence": (
            "prospective pure-CPU v0.3B run_research_study freeze using unmodified "
            "v3_burst.json + host_backpressure.py + M2a WDDM spill + exact DFlash2 "
            "weight byte offset (zero live GPU measurements prior to freeze)"
        ),
        "workload": {
            "arrival": "simultaneous_t0",
            "prompt_tokens": list(PROMPT_TOKENS),
            "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
            "output_tokens_each": OUTPUT_TOKENS_EACH,
            "temperature": 0,
            "required_cached_tokens": 0,
            "prefix_isolation": {
                "seed_template": f"{STUDY_ID}:b{{block}}:r{{rep}}:v{{variant_id}}:q{{req_idx}}",
                "probe_seed_template": f"{STUDY_ID}-probe:p{{probe_id}}:r{{rep}}:q{{req_idx}}",
                "hash_fn": "sha256",
                "sample_b0_r0_ar_baseline_sha256": [
                    derive_cold_prefix_sha256(0, 0, BASELINE_ID, i)
                    for i in range(len(PROMPT_TOKENS))
                ],
            },
        },
        "serving_stack": {
            "device": "RTX 5090 D (32,607 MiB GDDR7, WSL2 Ubuntu-Qwen4 / Windows WDDM)",
            "model_path": "/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated",
            "draft_model_path": "/opt/qwen4/models/Qwen4-35B-A3B-Dflash2",
            "draft_model_safetensors_bytes": DFLASH2_SAFETENSORS_BYTES,
            "draft_model_safetensors_mib": round(float(DRAFT_WEIGHT_OFFSET_MIB), 2),
            "run_qwen4_sh_sha256": RUN_QWEN4_SH_SHA256,
            "run_qwen4_sh_modified": False,
            "sglang_dflash_flags": [
                "--speculative-algorithm DFLASH",
                "--speculative-draft-model-path /opt/qwen4/models/Qwen4-35B-A3B-Dflash2",
                "--speculative-dflash-block-size 8",
                "--speculative-draft-attention-backend fa4",
                "--speculative-use-block-verification",
            ],
            "sglang_ar_flags_omitted": [
                "--speculative-algorithm",
                "--speculative-draft-model-path",
                "--speculative-dflash-block-size",
                "--speculative-draft-attention-backend",
                "--speculative-use-block-verification",
                "env:SGLANG_ENABLE_DFLASH_DRAFT_KV_RING",
            ],
            "varying_flags": [
                "--chunked-prefill-size",
                "--max-running-requests",
                "--max-total-tokens",
                "speculative_flags (on for dflash_*, omitted for ar_*)",
            ],
        },
        "spec_regimes": {
            "H_high_accept": {
                "weights": list(HIGH_SPEC_WEIGHTS),
                "mean_accept_length": round(_mean_accept_length(HIGH_SPEC_WEIGHTS), 4),
                "source": "experiments/qwen/data/service_mixed_cold_observed.jsonl (Gate 3.3a, n=330)",
            },
            "H_mid_accept": {
                "weights": list(MID_SPEC_WEIGHTS),
                "mean_accept_length": round(_mean_accept_length(MID_SPEC_WEIGHTS), 4),
                "source": "pre-registered intermediate decay prior for 128-tok cold generation",
            },
            "H_low_accept": {
                "weights": list(LOW_SPEC_WEIGHTS),
                "mean_accept_length": round(_mean_accept_length(LOW_SPEC_WEIGHTS), 4),
                "source": "experiments/qwen/host_backpressure.py OBSERVED_SPEC12_WEIGHTS (p0_serving)",
            },
        },
        "exit_gates": {
            "gate1_max_shortlist_regret_pct": MAX_REGRET_PCT,
            "gate2_probe_rel_tol": PROBE_REL_TOL,
            "gate2_probe_noise_floor": PROBE_NOISE_FLOOR,
            "gate2_require_post_probe_mape_improvement": True,
            "gate3_max_rel_mad_pct": MAX_MAD_PCT,
            "gate3_require_simpy_parity": True,
            "gate3_require_zero_structural_high_defects": True,
            "budget_k": BUDGET_K,
            "tie_fraction": TIE_FRACTION,
            "ttft_limits_ms": {
                str(pt): float(pt * TTFT_MS_PER_PROMPT_TOKEN) for pt in PROMPT_TOKENS
            },
            "max_tpot_ms": float(MAX_TPOT_MS),
            "hard_constraints": {
                "min_slo_pass_ratio": MIN_SLO_PASS_RATIO_LIMIT,
                "max_req_tpot_ms": MAX_REQ_TPOT_MS_LIMIT,
            },
        },
        "top_probe_id": top_probe_id,
        "probe_predictions": probe_preds,
        "anchor_predictions": anchor_preds,
        "mean_tpot_secondary_shortlist": tpot_shortlist,
        "goodput_reported_shortlist": goodput_shortlist,
        "all_6_variant_simpy_parity": all6_parity,
        "detailed_evaluations": detailed_rows,
        "spill_sensitivity_alpha_089": strict_sensitivity,
        "research_report": research_report,
        "sources": _source_hashes(),
    }
    json.dumps(payload, sort_keys=True, allow_nan=False)
    return payload


def write_freeze(path: Path = FROZEN_PATH) -> dict[str, Any]:
    data = build_frozen_data()
    digest = _digest_payload(data)
    envelope = {"sha256": digest, "data": data}
    path.write_text(
        json.dumps(envelope, indent=2, sort_keys=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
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

    probe_preds = simulate_probe_predictions()
    if probe_preds != data["probe_predictions"]:
        raise ValueError("probe_predictions mismatch on replay")

    replayed = _run_core_study(probe_preds)
    frozen_rr = data["research_report"]
    if replayed["shortlist"]["shortlist_ids"] != frozen_rr["shortlist"]["shortlist_ids"]:
        raise ValueError("shortlist_ids mismatch on replay")
    if replayed["probe_plan"]["top_probe_id"] != frozen_rr["probe_plan"]["top_probe_id"]:
        raise ValueError("top_probe_id mismatch on replay")
    if replayed["artifacts_sha256"] != frozen_rr["artifacts_sha256"]:
        raise ValueError("artifacts_sha256 mismatch on replay")
    if replayed["simpy_parity"]["status"] != "passed":
        raise ValueError(f"SimPy parity failed on verify: {replayed['simpy_parity']}")

    all6_parity = _verify_all_6_variant_simpy_parity()
    if all6_parity["status"] != "passed":
        raise ValueError(f"All-6-variant SimPy parity failed: {all6_parity}")

    diff_high = {
        vid: diff["summary_counts"]["risk_flags_high"]
        for vid, diff in replayed["model_diffs"].items()
    }
    if any(count != 0 for count in diff_high.values()):
        raise ValueError(f"unexpected high-severity model_diff risk flags: {diff_high}")

    return {
        "verified": True,
        "sha256": recorded_sha,
        "study_digest": replayed["study_digest"],
        "sources_checked": len(data["sources"]),
        "simpy_parity_status": replayed["simpy_parity"]["status"],
        "simpy_models_checked": replayed["simpy_parity"]["checked"],
        "all_6_variant_simpy_parity": all6_parity["status"],
        "top_probe_id": replayed["probe_plan"]["top_probe_id"],
        "shortlist_ids": replayed["shortlist"]["shortlist_ids"],
        "mean_tpot_shortlist_ids": data["mean_tpot_secondary_shortlist"]["shortlist_ids"],
        "model_diff_high_flags": diff_high,
        "review_checklist_statuses": {
            k: v["status"] for k, v in replayed["review_checklist"].items()
        },
    }


def _relative_mad_pct(values: list[float]) -> float:
    if not values:
        return 0.0
    med = median(values)
    if med == 0:
        return 0.0
    return (median([abs(v - med) for v in values]) / abs(med)) * 100.0


def _score_probe_file(
    probe_obs_path: Path,
    data: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate hypotheses against live Top-1 probe observations."""
    rows = [
        json.loads(line)
        for line in probe_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    top_probe_id = str(data["top_probe_id"])
    matching = [
        r
        for r in rows
        if r.get("probe_id", top_probe_id) == top_probe_id
        and not r.get("excluded")
        and not r.get("error")
    ]
    if not matching:
        raise ValueError(f"no valid probe rows for {top_probe_id} in {probe_obs_path}")

    mk_vals: list[float] = []
    tpot_vals: list[float] = []
    accept_vals: list[float] = []
    for row in matching:
        reqs = row.get("requests", [])
        for req in reqs:
            if int(req.get("cached_tokens", -1)) != 0:
                raise ValueError(f"nonzero cached_tokens in probe: {req}")
        if "makespan_ms" in row:
            mk_vals.append(float(row["makespan_ms"]))
        elif "wall_s" in row:
            mk_vals.append(float(row["wall_s"]) * 1000.0)
        if reqs:
            req0 = reqs[0]
            if "tpot_ms" in req0:
                tpot_vals.append(float(req0["tpot_ms"]))
            elif "tpot_proxy_s" in req0:
                tpot_vals.append(float(req0["tpot_proxy_s"]) * 1000.0)
            if "spec_accept_length" in req0 and req0["spec_accept_length"] is not None:
                accept_vals.append(float(req0["spec_accept_length"]))

    obs_mk = float(median(mk_vals))
    obs_tpot = float(median(tpot_vals))
    anchors = [
        ObservationAnchor(
            anchor_id=f"{top_probe_id}.makespan_ms",
            metric="makespan_ms",
            observed_value=obs_mk,
            rel_tol=PROBE_REL_TOL,
            unit="ms",
        ),
        ObservationAnchor(
            anchor_id=f"{top_probe_id}.tpot_ms",
            metric="tpot_ms",
            observed_value=obs_tpot,
            rel_tol=PROBE_REL_TOL,
            unit="ms/tok",
        ),
    ]
    evaluation = evaluate_hypotheses(
        HYPOTHESES,
        data["anchor_predictions"],
        anchors,
    )
    post_probe_plan = plan_discriminating_probes(
        HYPOTHESES,
        data["probe_predictions"],
        PROBES,
        evaluation=evaluation,
    )
    # Check pairwise separation across surviving vs falsified predictions on makespan/tpot.
    probe_preds = data["probe_predictions"]
    live_ids = evaluation["live_hypothesis_ids"]
    falsified_ids = evaluation["falsified_hypothesis_ids"]
    min_sep_pct = None
    if live_ids and falsified_ids:
        seps: list[float] = []
        for lid in live_ids:
            for fid in falsified_ids:
                p_l = probe_preds[lid][top_probe_id]["makespan_ms"]
                p_f = probe_preds[fid][top_probe_id]["makespan_ms"]
                seps.append(abs(p_l - p_f) / max(min(p_l, p_f), 1e-9) * 100.0)
        min_sep_pct = round(min(seps), 3)

    return {
        "probe_observed_path": str(probe_obs_path),
        "probe_id": top_probe_id,
        "n_valid_rounds": len(matching),
        "observed_makespan_med_ms": round(obs_mk, 4),
        "makespan_rel_mad_pct": round(_relative_mad_pct(mk_vals), 3),
        "observed_tpot_med_ms": round(obs_tpot, 4),
        "tpot_rel_mad_pct": round(_relative_mad_pct(tpot_vals), 3),
        "observed_spec_accept_med": round(float(median(accept_vals)), 4) if accept_vals else None,
        "min_live_vs_falsified_pred_sep_pct": min_sep_pct,
        "hypothesis_evaluation": evaluation,
        "post_probe_plan": post_probe_plan,
    }


def score_observed(
    reveal_obs_path: Path = DEFAULT_REVEAL_OBS_PATH,
    probe_obs_path: Path | None = None,
    frozen_path: Path = FROZEN_PATH,
    *,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    """Score probe and full reveal JSONL files against the immutable frozen forecast."""
    verify_info = verify_freeze(frozen_path)
    data = json.loads(frozen_path.read_text(encoding="utf-8"))["data"]
    rr = data["research_report"]

    probe_summary: dict[str, Any] | None = None
    if probe_obs_path is not None and probe_obs_path.exists():
        probe_summary = _score_probe_file(probe_obs_path, data)
    elif DEFAULT_PROBE_OBS_PATH.exists() and probe_obs_path is None:
        probe_summary = _score_probe_file(DEFAULT_PROBE_OBS_PATH, data)

    rows = [
        json.loads(line)
        for line in reveal_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    all_vids = [v["variant_id"] for v in VARIANT_DEFS]
    valid_by_vid: dict[str, list[dict[str, Any]]] = {vid: [] for vid in all_vids}
    invalidated: list[dict[str, Any]] = []

    for row in rows:
        vid = str(row.get("variant_id", ""))
        if vid not in valid_by_vid:
            invalidated.append(
                {
                    "block": row.get("block"),
                    "rep": row.get("rep"),
                    "variant_id": vid,
                    "reasons": [f"unknown_variant:{vid}"],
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
                    "variant_id": vid,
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
        tpots: list[float] = []
        for req in reqs:
            pt = int(req["prompt_tokens"])
            ttft_ms = float(req["ttft_ms"]) if "ttft_ms" in req else float(req["ttft_s"]) * 1000.0
            tpot_ms = (
                float(req["tpot_ms"])
                if "tpot_ms" in req
                else float(req["tpot_proxy_s"]) * 1000.0
            )
            tpots.append(tpot_ms)
            if ttft_ms <= float(pt * TTFT_MS_PER_PROMPT_TOKEN) and tpot_ms <= float(MAX_TPOT_MS):
                passed += 1
        goodput_rps = float(row.get("goodput_rps", passed * 1000.0 / makespan_ms))
        valid_by_vid[vid].append(
            {
                "block": row.get("block"),
                "rep": row.get("rep"),
                "makespan_ms": makespan_ms,
                "mean_tpot_ms": sum(tpots) / float(len(tpots)),
                "max_req_tpot_ms": max(tpots),
                "goodput_rps": goodput_rps,
                "passed_requests": passed,
                "slo_pass_ratio": passed / float(len(PROMPT_TOKENS)),
            }
        )

    obs_summary: dict[str, Any] = {}
    unstable: list[str] = []
    for vid in all_vids:
        items = valid_by_vid[vid]
        if not items:
            obs_summary[vid] = {"n_valid": 0}
            continue
        ms_vals = [x["makespan_ms"] for x in items]
        tpot_vals = [x["mean_tpot_ms"] for x in items]
        gp_vals = [x["goodput_rps"] for x in items]
        sr_vals = [x["slo_pass_ratio"] for x in items]
        mt_vals = [x["max_req_tpot_ms"] for x in items]
        rel_mad = _relative_mad_pct(ms_vals)
        if rel_mad > MAX_MAD_PCT:
            unstable.append(vid)
        med_sr = float(median(sr_vals))
        med_mt = float(median(mt_vals))
        c_map, status = evaluate_constraints(
            {"min_slo_pass_ratio": med_sr, "max_req_tpot_ms": med_mt},
            CONSTRAINTS,
        )
        obs_summary[vid] = {
            "n_valid": len(items),
            "makespan_med_ms": round(float(median(ms_vals)), 3),
            "makespan_rel_mad_pct": round(rel_mad, 3),
            "mean_tpot_med_ms": round(float(median(tpot_vals)), 3),
            "max_req_tpot_med_ms": round(med_mt, 3),
            "goodput_med_rps": round(float(median(gp_vals)), 4),
            "passed_med": float(median([x["passed_requests"] for x in items])),
            "status": status,
            "constraints": c_map,
        }

    measured = [vid for vid in all_vids if obs_summary[vid]["n_valid"] > 0]
    feasible = [vid for vid in measured if obs_summary[vid]["status"] == "feasible"]
    pool = feasible if feasible else measured

    best_ms_vid = min(pool, key=lambda v: obs_summary[v]["makespan_med_ms"]) if pool else None
    best_ms = obs_summary[best_ms_vid]["makespan_med_ms"] if best_ms_vid else None
    best_tpot_vid = min(pool, key=lambda v: obs_summary[v]["mean_tpot_med_ms"]) if pool else None
    best_tpot = obs_summary[best_tpot_vid]["mean_tpot_med_ms"] if best_tpot_vid else None
    best_gp_vid = max(pool, key=lambda v: obs_summary[v]["goodput_med_rps"]) if pool else None
    best_gp = obs_summary[best_gp_vid]["goodput_med_rps"] if best_gp_vid else None

    def _subset_regret(vids: list[str], metric: str, best_val: float | None, higher: bool) -> float | None:
        present = [v for v in vids if v in pool]
        if not present or best_val is None or best_val == 0:
            return None
        if higher:
            chosen = max(obs_summary[v][metric] for v in present)
            return round((best_val - chosen) / abs(best_val) * 100.0, 3)
        chosen = min(obs_summary[v][metric] for v in present)
        return round((chosen - best_val) / abs(best_val) * 100.0, 3)

    ms_shortlist = list(rr["shortlist"]["shortlist_ids"])
    tpot_shortlist = list(data["mean_tpot_secondary_shortlist"]["shortlist_ids"])
    ms_regret = _subset_regret(ms_shortlist, "makespan_med_ms", best_ms, higher=False)
    tpot_regret = _subset_regret(tpot_shortlist, "mean_tpot_med_ms", best_tpot, higher=False)

    # Per-hypothesis makespan MAPE against observed medians.
    pred_lookup = {
        (r["scenario_id"], r["variant_id"]): r for r in data["detailed_evaluations"]
    }
    hyp_mape: dict[str, float] = {}
    for sid in SCENARIOS:
        errs = [
            abs(pred_lookup[(sid, vid)]["makespan_ms"] - obs_summary[vid]["makespan_med_ms"])
            / obs_summary[vid]["makespan_med_ms"]
            * 100.0
            for vid in measured
        ]
        hyp_mape[sid] = round(sum(errs) / len(errs), 3) if errs else 0.0

    pre_probe_mean_mape = round(sum(hyp_mape.values()) / len(hyp_mape), 3) if hyp_mape else None
    pre_probe_worst_mape = round(max(hyp_mape.values()), 3) if hyp_mape else None
    post_probe_mape = None
    gate2_pass: bool | None = None
    if probe_summary is not None:
        heval = probe_summary["hypothesis_evaluation"]
        live = heval["live_hypothesis_ids"]
        falsified = heval["falsified_hypothesis_ids"]
        if live:
            post_probe_mape = round(sum(hyp_mape[h] for h in live) / len(live), 3)
            sep_ok = bool(live and falsified)
            mape_ok = (
                pre_probe_mean_mape is not None
                and post_probe_mape <= pre_probe_mean_mape
            )
            gate2_pass = bool(sep_ok and mape_ok)
        else:
            gate2_pass = False

    diff_high_ok = all(
        d["summary_counts"]["risk_flags_high"] == 0 for d in rr["model_diffs"].values()
    )
    gate_checks = {
        "gate1_makespan_regret_le_5pct": (ms_regret is not None and ms_regret <= MAX_REGRET_PCT),
        "gate1_mean_tpot_regret_le_5pct": (tpot_regret is not None and tpot_regret <= MAX_REGRET_PCT),
        "gate2_probe_discriminates_and_improves_mape": gate2_pass,
        "gate3_structural_diffs_clean": diff_high_ok,
        "gate3_simpy_parity_passed": (verify_info["simpy_parity_status"] == "passed"),
        "gate3_all_rel_mad_le_10pct": len(unstable) == 0,
    }

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "v03b_multi_opt_report.md").write_text(
            export_research_markdown(rr),
            encoding="utf-8",
        )
        (export_dir / "v03b_multi_opt_tradeoff.svg").write_text(
            export_research_svg(rr, mode="tradeoff"),
            encoding="utf-8",
        )
        (export_dir / "v03b_multi_opt_pareto.svg").write_text(
            export_research_svg(
                rr, x_objective="makespan_ms", y_objective="mean_tpot_ms", mode="pareto"
            ),
            encoding="utf-8",
        )

    report = {
        "freeze_verified": verify_info["verified"],
        "frozen_sha256": verify_info["sha256"],
        "reveal_observed_path": str(reveal_obs_path),
        "n_valid_total": sum(obs_summary[v]["n_valid"] for v in all_vids),
        "n_invalidated": len(invalidated),
        "invalidated": invalidated,
        "unstable_variants": unstable,
        "true_best_feasible": {
            "makespan_variant_id": best_ms_vid,
            "makespan_ms": best_ms,
            "mean_tpot_variant_id": best_tpot_vid,
            "mean_tpot_ms": best_tpot,
            "goodput_variant_id": best_gp_vid,
            "goodput_rps": best_gp,
        },
        "shortlists": {
            "makespan_shortlist_ids": ms_shortlist,
            "makespan_regret_pct": ms_regret,
            "mean_tpot_shortlist_ids": tpot_shortlist,
            "mean_tpot_regret_pct": tpot_regret,
        },
        "hypothesis_makespan_mape_pct": hyp_mape,
        "pre_probe_mean_mape_pct": pre_probe_mean_mape,
        "pre_probe_worst_mape_pct": pre_probe_worst_mape,
        "post_probe_mean_mape_pct": post_probe_mape,
        "probe_summary": probe_summary,
        "gate_checks": gate_checks,
        "observed": obs_summary,
    }
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


def _print_freeze_summary(envelope: dict[str, Any]) -> None:
    data = envelope["data"]
    rr = data["research_report"]
    sl = rr["shortlist"]
    tpot_sl = data["mean_tpot_secondary_shortlist"]
    gp_sl = data["goodput_reported_shortlist"]
    pp = rr["probe_plan"]
    print(f"FROZEN: {FROZEN_PATH}")
    print(f"Envelope SHA-256:  {envelope['sha256']}")
    print(f"study_digest:      {rr['study_digest']}")
    print(
        f"simpy_parity:      {rr['simpy_parity']['status']} "
        f"(checked={rr['simpy_parity']['checked']}) | "
        f"all_6_variants={data['all_6_variant_simpy_parity']['status']} "
        f"(checked={data['all_6_variant_simpy_parity']['checked']})"
    )
    print(
        f"cost_accounting:   pairs={rr['cost_accounting']['total_pairs']} "
        f"unique={rr['cost_accounting']['unique_models']} "
        f"cache_hits={rr['cost_accounting']['cache_hits']} "
        f"exact_runs={rr['cost_accounting']['exact_runs']} "
        f"wall_s={rr['cost_accounting']['total_wall_s']:.3f}"
    )
    print(
        f"model_diff high:   "
        f"{ {k: v['summary_counts']['risk_flags_high'] for k, v in rr['model_diffs'].items()} }"
    )
    print(
        f"makespan K={sl['budget_k']}:      {sl['shortlist_ids']} | "
        f"worst_regret={sl['worst_case_regret']:.6f} | "
        f"reduction={sl['reduction_ratio']*100:.2f}%"
    )
    print(
        f"mean_tpot K={tpot_sl['budget_k']}:     {tpot_sl['shortlist_ids']} | "
        f"worst_regret={tpot_sl['worst_case_regret']:.6f}"
    )
    print(
        f"goodput K={gp_sl['budget_k']}:       {gp_sl['shortlist_ids']} | "
        f"worst_regret={gp_sl['worst_case_regret']:.6f}"
    )
    print(f"Top-1 VoI probe:   {pp['top_probe_id']} (R_span={pp['decision_regret_span']:.4f})")
    for p in pp["ranked_probes"]:
        print(
            f"  probe={p['probe_id']:26s} cost={p['cost']:.1f} score={p['score']:.4f} "
            f"sep={p['separation']:.4f} resolved={p['resolved_pairs']}/{p['total_pairs']} "
            f"flip={p['resolves_decision_flip']}"
        )
    print(f"review_checklist:  { {k: v['status'] for k, v in rr['review_checklist'].items()} }")
    print("\n=== 6-Variant Predicted Table (alpha=0.90) ===")
    for sid in SCENARIOS:
        print(f"\n  [{sid}]")
        sub = [r for r in data["detailed_evaluations"] if r["scenario_id"] == sid]
        sub.sort(key=lambda r: (r["makespan_ms"], r["variant_id"]))
        for r in sub:
            print(
                f"    {r['variant_id']:26s} | fs={r['f_spill']:.4f} res={r['peak_reserved_mib']:7.1f} | "
                f"mk={r['makespan_ms']:7.2f}ms tpot={r['mean_tpot_ms']:5.2f}ms "
                f"max_tpot={r['max_req_tpot_ms']:5.2f}ms gp={r['goodput_rps']:.4f} "
                f"pass={r['passed_requests']}/4 {r['pareto_role']:10s}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="v0.3B live RTX 5090 D multi-optimization & discriminating-probe study CLI"
    )
    parser.add_argument("--freeze", action="store_true", help="Build and write frozen JSON")
    parser.add_argument("--verify", action="store_true", help="Verify frozen JSON and SimPy parity")
    parser.add_argument(
        "--score",
        nargs="?",
        const=str(DEFAULT_REVEAL_OBS_PATH),
        default=None,
        help="Score reveal JSONL (and probe JSONL if present) against frozen JSON",
    )
    parser.add_argument(
        "--probe-obs",
        type=Path,
        default=None,
        help="Optional explicit path to probe observation JSONL",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional directory to write Markdown and SVG review artifacts",
    )
    args = parser.parse_args(argv)

    if args.freeze is False and args.verify is False and args.score is None:
        parser.print_help()
        return 1

    if args.freeze:
        env = write_freeze(FROZEN_PATH)
        _print_freeze_summary(env)
    if args.verify:
        info = verify_freeze(FROZEN_PATH)
        print(json.dumps(info, indent=2))
    if args.score is not None:
        report = score_observed(
            Path(args.score),
            probe_obs_path=args.probe_obs,
            frozen_path=FROZEN_PATH,
            export_dir=args.export_dir,
        )
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
