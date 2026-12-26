"""Freeze, verify, and score the v0.3B live RTX 5090 D cross-model migration study.

Mathematical Model:
    Validates InfraRig v0.3B Workflow 1 (cross-model migration pre-assessment) plus
    no-prior parametric uncertainty sensitivity and 1-probe VoI calibration on a real
    same-engine Windows ``llama.cpp`` (build 10780, CUDA cc 12.0, RTX 5090 D 32 GiB)
    migration from an existing production serving model (LLM A) to an unmeasured
    target model (LLM B):

    1. **Source Model A (``Qwen3.8-27B-NVFP4-MTP``, Measured Baseline Only):**
       Exact GGUF-derived hybrid architecture (``H=5120``, ``64`` main layers = ``16``
       full GQA layers with ``24 Q / 4 KV / d=256 / attn_q_gate=True`` + ``48`` linear
       Gated DeltaNet layers with ``16 K / 48 V / d_k=d_v=128``, dense FFN ``17408``,
       vocab ``248,320``, NVFP4 main weights + BF16 ``lm_head``) plus colocated 1-layer
       BF16 MTP draft (``DraftMemorySpec``: ``810.09 MiB`` weights + ``272 MiB`` ``q8_0``
       KV + ``725 MiB`` workspace, and ``recurrent_state_multiplier = 5`` for 4-step
       speculative rollback). Live Model A profiling establishes ``llama-server`` runtime
       overhead ``R_rt = 1,223 MiB`` (``720.28 MiB`` compute buffer + ``502.22 MiB``
       CUDA driver/cuBLAS context) and usable VRAM ``C_usable = 30,991 MiB`` out of
       ``32,579 MiB`` (``usable_memory_fraction_bps = 9512``).

    2. **Target Model B (``DeepSeek-R1-Distill-Qwen-32B-Q4_K_M``, Zero GPU Runs Pre-Freeze):**
       Exact GGUF-derived pure dense full-attention architecture (``H=5120``, ``64``
       full GQA layers, ``0`` linear layers, ``0`` MTP, ``40 Q / 8 KV / d=128``, dense
       FFN ``27648``, vocab ``152,064``). Mixed ``Q4_K_M`` tensor bitwidths are encoded
       as exact rationals from the GGUF header:
           dense_ffn : 155/32  bits  (Q4_K gate/up + 50/50 Q4_K/Q6_K down)
           full_proj : 587/128 bits  (Q4_K q/k/o + 50/50 Q4_K/Q6_K v)
           lm_head   : 105/16  bits  (Q6_K output.weight)
       Compute tier uses ``int8`` (``419,000 FLOP/ns`` on RTX 5090 D), matching static
       inspection of ``llama.cpp`` ``mmq.cu`` (``turing_mma_available`` INT8 MMA for
       ``GGML_TYPE_Q4_K`` on cc 12.0). Full-stack memory sizing across 8 candidate
       ``(ctx_size, kv_dtype, parallel)`` configs exposes the 4.0x per-token KV cache
       jump (``34 KiB/tok -> 136 KiB/tok`` at ``q8_0``):
           b_c131k_q8_p1 : 37,135 MiB (119.8%) -> overflow (direct Model A drop-in)
           b_c65k_f16_p1 : 36,111 MiB (116.5%) -> overflow
           b_c32k_f16_p1 : 27,919 MiB ( 90.1%) -> safe
           b_c32k_q8_p1  : 24,079 MiB ( 77.7%) -> safe
           b_c65k_q8_p1  : 28,431 MiB ( 91.8%) -> safe
           b_c131k_q4_p1 : 28,943 MiB ( 93.4%) -> high_watermark (hwm=92.0%)
           b_c32k_q8_p2  : 24,079 MiB ( 77.7%) -> safe (2 concurrent slots)
           b_c65k_q8_p2  : 28,431 MiB ( 91.8%) -> safe (2 concurrent slots)

    3. **No-Prior Physical-Domain Uncertainty Sensitivity & VoI Discriminating Probe:**
       Because ``audit_model_migration()`` classifies all ``Q4_K_M`` GEMM operators as
       ``quant_or_backend_changed``, pre-measurement sensitivity sweeps three bounded
       factors with zero assumed prior density via ``run_uncertainty_sensitivity()``:
           q4km_decode_mbu_bps  in [3000, 9000]  (5 grid points, nominal 6000)
           q4km_prefill_mfu_bps in [1500, 8500]  (5 grid points, nominal 5000)
           kv_attn_mbu_bps      in [3000, 8500]  (4 grid points, nominal 6000)
       Six competing regime hypotheses spanning ``(mfu, mbu)`` corners/center
       (``H_low_low``, ``H_low_high``, ``H_mid_mid``, ``H_high_low``, ``H_high_mid``,
       ``H_high_high``) are fed to ``plan_discriminating_probes()`` across 3 candidate
       probes (``probe_b_mixed_p1``: ``2048p+128g``, ``probe_b_prefill_only``: ``2048p+4g``,
       ``probe_b_decode_short_ctx``: ``64p+128g``) to select the minimal Top-1 VoI probe.

    4. **Pre-Registered Closed-Form 1-Probe Calibration Update (Zero Fit to Holdout):**
       Given the single Top-1 probe observation ``(obs_prompt_ms, obs_decode_ms)`` on
       ``b_c32k_q8_p1`` (``prompt=2048, out=128``), pure-roofline (100% MFU/MBU)
       simulation of that identical probe splits launch overhead ``L_p, L_d`` from
       compute/memory work ``R_p, R_d``, yielding closed-form efficiency factors:
           mfu_bps = clamp(round(10_000 * R_p / max(obs_prompt_ms - L_p, 0.1)), 1000, 9500)
           mbu_bps = clamp(round(10_000 * R_d / max(obs_decode_ms - L_d, 0.1)), 1000, 9500)
       This single scalar pair is then transferred unmodified to predict all 6 feasible
       Model B configurations on the unseen 4-request simultaneous cold-prefix workload
       ``[1024, 2048, 4096, 8192]`` (``output_tokens = 128`` each, ``cache_n == 0``).

Reference(s):
    - ``docs/zh/ARCHITECTURE_V03B.md`` & ``docs/en/ARCHITECTURE_V03B.md``.
    - ``experiments/qwen/V03B_MIGRATION_PROTOCOL.md``.
    - ``experiments/qwen/data/v03b_migration_modelA_baseline.json``.
    - ``infrarig/library/research.py`` (``ModelProfile``, ``audit_model_migration``,
      ``run_research_study``, ``run_uncertainty_sensitivity``).
    - ``infrarig/analysis/uncertainty.py`` (``continuous_factor``,
      ``summarize_uncertainty_sensitivity``, ``export_uncertainty_markdown``,
      ``export_uncertainty_svg``).
    - ``infrarig/library/arch.py`` (``ModelArch``, ``DraftMemorySpec``,
      ``estimate_memory_budget``).

Applicability:
    Pure-CPU prospective freeze, integrity verification (including ``SimPyScheduler``
    dual-backend parity), and post-reveal scoring of the live RTX 5090 D Windows
    ``llama.cpp`` cross-model migration study (``Qwen3.8-27B-NVFP4-MTP`` ->
    ``DeepSeek-R1-Distill-Qwen-32B-Q4_K_M``).

Simplifications & Omissions:
    - Uses uniform ``mfu_bps`` / ``mbu_bps`` across ``Q4_K_M`` GEMM families after
      the single probe rather than per-layer ``Q4_K`` vs ``Q6_K`` microbenchmarks.
    - Models ``llama-server --parallel P`` scheduling via ``serving_batcher@1`` with
      ``max_num_batched_tokens = 512`` (physical ``ubatch``) and ``allow_mixed_batch = True``,
      omitting host HTTP JSON serialization (~2-5 ms) and per-slot sampler latency.
    - Does not model WDDM host-RAM spillover slowdown analytically for overflow
      configurations; overflow configs are gated infeasible by hard VRAM capacity
      ``total_required_bytes <= usable_capacity_bytes``.
    - No-prior envelopes are deterministic physical-domain bounds, NOT statistical
      confidence intervals or Bayesian posteriors.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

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
from infrarig.analysis.uncertainty import (
    continuous_factor,
    export_uncertainty_markdown,
    export_uncertainty_svg,
)
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import (
    BF16,
    FP16,
    FP32,
    GPU,
    NVFP4,
    DispatchSpec,
    DraftMemorySpec,
    DType,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    Workspace,
    derive_layer_params,
    derive_operator_specs,
    device,
    estimate_memory_budget,
    subsystem,
)
from infrarig.library.blocks import (
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    launch_overhead_op,
    linear_attn_op,
    request_source,
    serving_batcher,
    step_finish,
)
from infrarig.library.calibration import CalibrationRecord, CalibrationStore, _single_layer_roofline_ns
from infrarig.library.research import (
    ModelProfile,
    VariantSpec,
    audit_model_migration,
    run_research_study,
    run_uncertainty_sensitivity,
)
from infrarig.library.runner import replay_with_artifacts

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
PROTOCOL_PATH = ROOT / "V03B_MIGRATION_PROTOCOL.md"
FROZEN_PATH = ROOT / "v03b_migration_frozen.json"
MODEL_A_BASELINE_PATH = ROOT / "data" / "v03b_migration_modelA_baseline.json"
DEFAULT_PROBE_OBS_PATH = ROOT / "data" / "v03b_migration_probe_observed.jsonl"
DEFAULT_REVEAL_OBS_PATH = ROOT / "data" / "v03b_migration_reveal_observed.jsonl"
DEFAULT_VRAM_OBS_PATH = ROOT / "data" / "v03b_migration_vram_observed.json"

STUDY_ID = "v03b-migration-llama"
MILESTONE = "v0.3B"
HARDWARE_ID = "rtx5090d_win_cuda120"
BACKEND = "llama_cpp_b10780"
BASELINE_ID = "b_c32k_f16_p1"

# Exact RTX 5090 D CUDA0 specs inspected read-only from llama.cpp + Model A baseline.
VRAM_TOTAL_MIB = 32_579
VRAM_USABLE_MIB = 30_991
USABLE_MEMORY_FRACTION_BPS = 9_512  # floor(32579 * 9512 / 10000) == 30989 MiB (~30991 MiB)
HIGH_WATERMARK_BPS = 9_200  # ~28,512 MiB warning line
LLAMA_RUNTIME_OVERHEAD_MIB = 1_223  # Model A nospec_lv4: 720.28 compute + 502.22 CUDA/driver
LLAMA_RUNTIME_OVERHEAD_BYTES = LLAMA_RUNTIME_OVERHEAD_MIB * 1024**2
UBATCH_TOKENS = 512
PAGE_SIZE = 16

# Unseen 4-request simultaneous cold-prefix serving workload.
PROMPT_TOKENS: tuple[int, ...] = (1024, 2048, 4096, 8192)
TOTAL_PROMPT_TOKENS = sum(PROMPT_TOKENS)  # 15,360
OUTPUT_TOKENS_EACH = 128

# Pre-registered tolerances and exit gates (immutable before Model B runs).
TIE_FRACTION = 0.03
BUDGET_K = 2
MAX_VRAM_MAPE_PCT = 5.0
MAX_REGRET_PCT = 5.0
MIN_PAIRWISE_ACC_PCT = 80.0
MAX_POST_PROBE_MAPE_PCT = 15.0
MAX_MAD_PCT = 10.0
PROBE_REL_TOL = 0.25
PROBE_NOISE_FLOOR = 0.03

# Exact vendor-neutral RTX 5090 D hardware spec (public peaks, CUDA graph launch).
GPU_5090D_LLAMA = GPU(
    compute=209_500,
    memory=1_792,
    compute_rates={
        "fp16": 209_500,
        "bf16": 209_500,
        "int8": 419_000,
        "fp8": 419_000,
        "fp4": 1_187_500,
    },
    memory_bytes=VRAM_TOTAL_MIB * 1024**2,
    dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=1_500),
)

# Exact rational GGUF DTypes derived directly from GGUF headers (zero inference on Model B).
Q8_0_KV = DType("q8_0", "17/2", "fp16")  # 34 bytes / 32 elems = 8.5 bits
Q4_0_KV = DType("q4_0", "9/2", "fp16")  # 18 bytes / 32 elems = 4.5 bits
Q4_K_M_FFN = DType("q4_k_m_ffn", "155/32", "int8")  # gate/up Q4_K + 50/50 Q4_K/Q6_K down
Q4_K_M_PROJ = DType("q4_k_m_proj", "587/128", "int8")  # q/k/o Q4_K + 50/50 Q4_K/Q6_K v
Q6_K_OUT = DType("q6_k", "105/16", "int8")  # 210 bytes / 256 elems = 6.5625 bits

KV_DTYPES: dict[str, DType] = {
    "f16": FP16,
    "q8_0": Q8_0_KV,
    "q4_0": Q4_0_KV,
}

# Exact Model A (Qwen3.8-27B-NVFP4-MTP) GGUF architecture & colocated MTP draft spec.
MODEL_A_ARCH = ModelArch(
    hidden_size=5120,
    num_layers=64,
    full_attn_layers=16,
    linear_attn_layers=48,
    num_q_heads=24,
    num_kv_heads=4,
    head_dim=256,
    vocab_size=248_320,
    intermediate_size=17_408,
    linear_num_k_heads=16,
    linear_num_v_heads=48,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    linear_conv_kernel=4,
    attn_q_gate=True,
)
MODEL_A_QUANT = QuantPolicy(
    weight=NVFP4,
    activation=BF16,
    kv_cache=Q8_0_KV,
    recurrent_state=FP32,
    overrides={
        "lm_head": QuantRule(weight=BF16, activation=BF16, compute_key="bf16"),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)
MODEL_A_MTP_ARCH = ModelArch(
    hidden_size=5120,
    num_layers=1,
    full_attn_layers=1,
    linear_attn_layers=0,
    num_q_heads=24,
    num_kv_heads=4,
    head_dim=256,
    vocab_size=248_320,
    intermediate_size=17_408,
    attn_q_gate=True,
)
MODEL_A_MTP_DRAFT = DraftMemorySpec(
    arch=MODEL_A_MTP_ARCH,
    quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=Q8_0_KV),
    weight_bytes=849_441_792,  # Exact blk.64 BF16 GGUF weights (810.09 MiB)
    kv_total_tokens=131_072,  # 272.00 MiB q8_0 draft KV
    workspace_and_graph_bytes=725 * 1024**2,  # Draft compute context buffer
)

# Exact Model B (DeepSeek-R1-Distill-Qwen-32B-Q4_K_M) GGUF architecture.
MODEL_B_ARCH = ModelArch(
    hidden_size=5120,
    num_layers=64,
    full_attn_layers=64,
    linear_attn_layers=0,
    num_q_heads=40,
    num_kv_heads=8,
    head_dim=128,
    vocab_size=152_064,
    intermediate_size=27_648,
    attn_q_gate=False,
)


def model_b_quant(kv_dtype_name: str) -> QuantPolicy:
    """Build exact rational Q4_K_M QuantPolicy for Model B with the requested KV dtype."""
    kv_dt = KV_DTYPES[kv_dtype_name]
    return QuantPolicy(
        weight=Q4_K_M_FFN,
        activation=FP16,
        kv_cache=kv_dt,
        overrides={
            "full_proj": QuantRule(weight=Q4_K_M_PROJ, activation=FP16, compute_key="int8"),
            "lm_head": QuantRule(weight=Q6_K_OUT, activation=FP16, compute_key="int8"),
            "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
        },
    )


# 8 candidate Model B deployment configurations (2 intentional overflow + 6 feasible).
CANDIDATE_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "variant_id": "b_c131k_q8_p1",
        "label": "B ctx=131k q8_0 p=1 (Model A drop-in)",
        "ctx_size": 131_072,
        "kv_dtype": "q8_0",
        "parallel": 1,
        "metric_focus": ("vram_util_bps", "ctx_per_slot"),
        "assumptions": ("Direct drop-in of Model A ctx=131072 q8_0 flags", "Expected VRAM overflow"),
    },
    {
        "variant_id": "b_c65k_f16_p1",
        "label": "B ctx=65k f16 p=1 (FP16 KV 64K)",
        "ctx_size": 65_536,
        "kv_dtype": "f16",
        "parallel": 1,
        "metric_focus": ("vram_util_bps", "ctx_per_slot"),
        "assumptions": ("Unquantized f16 KV at 65536 ctx", "Expected VRAM overflow"),
    },
    {
        "variant_id": "b_c32k_f16_p1",
        "label": "B ctx=32k f16 p=1 (feasible baseline)",
        "ctx_size": 32_768,
        "kv_dtype": "f16",
        "parallel": 1,
        "metric_focus": ("mean_tpot_ms", "vram_util_bps"),
        "assumptions": ("Unquantized f16 KV feasible at 32k", "Single-slot serial serving"),
    },
    {
        "variant_id": "b_c32k_q8_p1",
        "label": "B ctx=32k q8_0 p=1 (max headroom)",
        "ctx_size": 32_768,
        "kv_dtype": "q8_0",
        "parallel": 1,
        "metric_focus": ("mean_tpot_ms", "vram_util_bps"),
        "assumptions": ("q8_0 KV at 32k gives max VRAM headroom", "Single-slot serial serving"),
    },
    {
        "variant_id": "b_c65k_q8_p1",
        "label": "B ctx=65k q8_0 p=1 (64K single-slot)",
        "ctx_size": 65_536,
        "kv_dtype": "q8_0",
        "parallel": 1,
        "metric_focus": ("mean_tpot_ms", "ctx_per_slot"),
        "assumptions": ("q8_0 KV supports 64k single-slot context", "Single-slot serial serving"),
    },
    {
        "variant_id": "b_c131k_q4_p1",
        "label": "B ctx=131k q4_0 p=1 (128K preserved)",
        "ctx_size": 131_072,
        "kv_dtype": "q4_0",
        "parallel": 1,
        "metric_focus": ("ctx_per_slot", "mean_tpot_ms"),
        "assumptions": ("q4_0 KV preserves Model A 128k context near high watermark",),
    },
    {
        "variant_id": "b_c32k_q8_p2",
        "label": "B ctx=32k q8_0 p=2 (concurrent 2-slot)",
        "ctx_size": 32_768,
        "kv_dtype": "q8_0",
        "parallel": 2,
        "metric_focus": ("makespan_ms", "vram_util_bps"),
        "assumptions": ("2 concurrent slots (16k/slot) batch decode reads",),
    },
    {
        "variant_id": "b_c65k_q8_p2",
        "label": "B ctx=65k q8_0 p=2 (concurrent 64K)",
        "ctx_size": 65_536,
        "kv_dtype": "q8_0",
        "parallel": 2,
        "metric_focus": ("makespan_ms", "ctx_per_slot"),
        "assumptions": ("2 concurrent slots (32k/slot) batch decode reads",),
    },
)

CANDIDATE_MAP: dict[str, dict[str, Any]] = {c["variant_id"]: c for c in CANDIDATE_CONFIGS}

# Competing pre-probe regime hypotheses spanning wide physical Q4_K_M MFU x MBU space.
HYPOTHESIS_REGIMES: tuple[dict[str, Any], ...] = (
    {
        "hypothesis_id": "H_low_low",
        "label": "Low prefill MFU (25%) + Low decode MBU (40%)",
        "q4km_prefill_mfu_bps": 2500,
        "q4km_decode_mbu_bps": 4000,
        "kv_attn_mbu_bps": 5000,
    },
    {
        "hypothesis_id": "H_low_high",
        "label": "Low prefill MFU (25%) + High decode MBU (75%)",
        "q4km_prefill_mfu_bps": 2500,
        "q4km_decode_mbu_bps": 7500,
        "kv_attn_mbu_bps": 6500,
    },
    {
        "hypothesis_id": "H_mid_mid",
        "label": "Mid prefill MFU (50%) + Mid decode MBU (60%)",
        "q4km_prefill_mfu_bps": 5000,
        "q4km_decode_mbu_bps": 6000,
        "kv_attn_mbu_bps": 6000,
    },
    {
        "hypothesis_id": "H_mid_high",
        "label": "Mid prefill MFU (50%) + High decode MBU (80%)",
        "q4km_prefill_mfu_bps": 5000,
        "q4km_decode_mbu_bps": 8000,
        "kv_attn_mbu_bps": 7000,
    },
    {
        "hypothesis_id": "H_high_mid",
        "label": "High prefill MFU (75%) + Mid decode MBU (60%)",
        "q4km_prefill_mfu_bps": 7500,
        "q4km_decode_mbu_bps": 6000,
        "kv_attn_mbu_bps": 6000,
    },
    {
        "hypothesis_id": "H_high_high",
        "label": "High prefill MFU (75%) + High decode MBU (80%)",
        "q4km_prefill_mfu_bps": 7500,
        "q4km_decode_mbu_bps": 8000,
        "kv_attn_mbu_bps": 7500,
    },
)

PROBE_DEFINITIONS: tuple[dict[str, Any], ...] = (
    {
        "probe_id": "probe_b_mixed_p1",
        "label": "Single request 2048p+128g on b_c32k_q8_p1",
        "variant_id": "b_c32k_q8_p1",
        "prompt_tokens": 2048,
        "output_tokens": 128,
        "cost": 1.0,
    },
    {
        "probe_id": "probe_b_prefill_only",
        "label": "Prefill-only 2048p+4g on b_c32k_q8_p1",
        "variant_id": "b_c32k_q8_p1",
        "prompt_tokens": 2048,
        "output_tokens": 4,
        "cost": 1.0,
    },
    {
        "probe_id": "probe_b_decode_short_ctx",
        "label": "Short-ctx decode 64p+128g on b_c32k_q8_p1",
        "variant_id": "b_c32k_q8_p1",
        "prompt_tokens": 64,
        "output_tokens": 128,
        "cost": 1.0,
    },
)


def _sha256_file(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str]:
    """Hash ONLY experiment-owned static inputs (never evolving runtime library modules)."""
    files = (PROTOCOL_PATH, Path(__file__).resolve(), MODEL_A_BASELINE_PATH)
    return {
        str(p.relative_to(REPO_ROOT)).replace("\\", "/"): _sha256_file(p)
        for p in files
    }


def load_model_a_baseline() -> dict[str, Any]:
    return json.loads(MODEL_A_BASELINE_PATH.read_text(encoding="utf-8"))


def build_model_a_calibration_store() -> CalibrationStore:
    """Seed CalibrationStore with Model A NVFP4 empirical anchors from llama-bench."""
    baseline = load_model_a_baseline()
    bench = baseline["llama_bench"]
    # Extract clean Model A pp2048/pp4096 and tg128 (d=0) observed efficiencies.
    pp2048_ns = next(
        int(r["avg_ns"]) for r in bench if r["n_prompt"] == 2048 and r["n_gen"] == 0 and r["n_depth"] == 0
    )
    tg128_ns = next(
        int(r["avg_ns"]) for r in bench if r["n_prompt"] == 0 and r["n_gen"] == 128 and r["n_depth"] == 0
    )
    # Compute Model A roofline ratio to seed realistic per-operator Model A anchors.
    roof_eff = EfficiencySpec.roofline()
    src_specs = derive_operator_specs(
        MODEL_A_ARCH, GPU_5090D_LLAMA, MODEL_A_QUANT, ParallelSpec(1, 1), roof_eff
    )
    mem_bw = GPU_5090D_LLAMA.memory_tier().bandwidth
    roof_pp2048 = sum(
        (
            _single_layer_roofline_ns(
                ok,
                op,
                (1,) if ok == "gemm" and op.get("token_mode") == "active_seqs"
                else ("prefill", 2048, 2048) if ok == "gqa_attention"
                else ("prefill", 2048) if ok == "linear_attn"
                else (2048,),
                0 if ok == "elementwise" else GPU_5090D_LLAMA.compute_specs[u].base_rate,
                mem_bw,
            )
            * int(op.get("layers", 1))
            for ok, op, _s, u in src_specs.values()
        ),
        Fraction(0),
    )
    roof_tg1 = sum(
        (
            _single_layer_roofline_ns(
                ok,
                op,
                ("decode", 1, 64) if ok == "gqa_attention"
                else ("decode", 1) if ok == "linear_attn"
                else (1,),
                0 if ok == "elementwise" else GPU_5090D_LLAMA.compute_specs[u].base_rate,
                mem_bw,
            )
            * int(op.get("layers", 1))
            for ok, op, _s, u in src_specs.values()
        ),
        Fraction(0),
    )
    pref_mult = Fraction(pp2048_ns, max(1, int(roof_pp2048)))
    dec_mult = Fraction(tg128_ns // 128, max(1, int(roof_tg1)))

    store = CalibrationStore()
    for role in ("dense_ffn", "full_proj", "linear_proj", "lm_head"):
        op_kind, params, sig, unit = src_specs[role]
        ref_c = GPU_5090D_LLAMA.compute_specs[unit].base_rate
        for toks, mult in ((1, dec_mult), (8, dec_mult), (512, pref_mult), (2048, pref_mult)):
            r_ns = _single_layer_roofline_ns(op_kind, params, (toks,), ref_c, mem_bw)
            store.add(
                CalibrationRecord(
                    hardware_id=HARDWARE_ID,
                    backend=BACKEND,
                    op_kind=op_kind,
                    signature=sig,
                    point={"tokens": toks},
                    latency_ns=max(1, int(r_ns * mult)),
                    source="model_a_llama_bench_b10780",
                    notes=f"Model A Qwen3.8-27B NVFP4 anchor ({role})",
                )
            )
    return store


def build_source_profile(*, mtp: bool = True) -> ModelProfile:
    """Build ModelProfile for existing production Model A (Qwen3.8-27B-NVFP4-MTP)."""
    return ModelProfile(
        name="qwen38_27b_nvfp4_mtp" if mtp else "qwen38_27b_nvfp4_nospec",
        arch=MODEL_A_ARCH,
        device=GPU_5090D_LLAMA,
        quant=MODEL_A_QUANT,
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=131_072,
        recurrent_state_slots=1,
        recurrent_state_multiplier=5 if mtp else 1,
        graph_and_runtime_bytes=LLAMA_RUNTIME_OVERHEAD_BYTES,
        usable_memory_fraction_bps=USABLE_MEMORY_FRACTION_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
        draft_memory=MODEL_A_MTP_DRAFT if mtp else None,
    )


def build_target_profile(cfg: dict[str, Any]) -> ModelProfile:
    """Build ModelProfile for a Model B candidate deployment configuration."""
    return ModelProfile(
        name=cfg["variant_id"],
        arch=MODEL_B_ARCH,
        device=GPU_5090D_LLAMA,
        quant=model_b_quant(cfg["kv_dtype"]),
        parallel=ParallelSpec(tp=1, ep=1),
        kv_total_tokens=int(cfg["ctx_size"]),
        recurrent_state_slots=0,
        graph_and_runtime_bytes=LLAMA_RUNTIME_OVERHEAD_BYTES,
        usable_memory_fraction_bps=USABLE_MEMORY_FRACTION_BPS,
        high_watermark_bps=HIGH_WATERMARK_BPS,
    )


def compute_vram_predictions() -> dict[str, dict[str, Any]]:
    """Compute exact pre-measurement VRAM budgets for Model A and all 8 Model B configs."""
    out: dict[str, dict[str, Any]] = {}
    for label, prof in (
        ("model_a_nospec_c131k_q8", build_source_profile(mtp=False)),
        ("model_a_mtp_c131k_q8", build_source_profile(mtp=True)),
    ):
        lp = derive_layer_params(prof.arch, prof.device, prof.quant, prof.parallel)
        mb = estimate_memory_budget(
            lp["summary"],
            prof.device,
            kv_total_tokens=prof.kv_total_tokens,
            recurrent_state_slots=prof.recurrent_state_slots,
            recurrent_state_multiplier=prof.recurrent_state_multiplier,
            graph_and_runtime_bytes=prof.graph_and_runtime_bytes,
            usable_memory_fraction_bps=prof.usable_memory_fraction_bps,
            high_watermark_bps=prof.high_watermark_bps,
            draft_memory=prof.draft_memory,
        )
        regime = (
            "overflow" if mb.exceeds_capacity
            else "high_watermark" if (mb.utilization_bps or 0) >= HIGH_WATERMARK_BPS
            else "safe"
        )
        out[label] = {
            "total_required_mib": round(mb.total_required_bytes / 1024**2, 2),
            "model_weight_mib": round(mb.model_weight_bytes / 1024**2, 2),
            "kv_pool_mib": round(mb.kv_pool_bytes / 1024**2, 2),
            "recurrent_pool_mib": round(mb.recurrent_pool_bytes / 1024**2, 2),
            "draft_memory_mib": round(mb.draft_memory_bytes / 1024**2, 2),
            "runtime_mib": round(mb.graph_and_runtime_bytes / 1024**2, 2),
            "utilization_bps": int(mb.utilization_bps or 0),
            "exceeds_capacity": bool(mb.exceeds_capacity),
            "regime": regime,
        }

    for cfg in CANDIDATE_CONFIGS:
        prof = build_target_profile(cfg)
        lp = derive_layer_params(prof.arch, prof.device, prof.quant, prof.parallel)
        mb = estimate_memory_budget(
            lp["summary"],
            prof.device,
            kv_total_tokens=prof.kv_total_tokens,
            graph_and_runtime_bytes=prof.graph_and_runtime_bytes,
            usable_memory_fraction_bps=prof.usable_memory_fraction_bps,
            high_watermark_bps=prof.high_watermark_bps,
        )
        regime = (
            "overflow" if mb.exceeds_capacity
            else "high_watermark" if (mb.utilization_bps or 0) >= HIGH_WATERMARK_BPS
            else "safe"
        )
        out[cfg["variant_id"]] = {
            "ctx_size": int(cfg["ctx_size"]),
            "kv_dtype": cfg["kv_dtype"],
            "parallel": int(cfg["parallel"]),
            "ctx_per_slot": int(cfg["ctx_size"]) // int(cfg["parallel"]),
            "total_required_mib": round(mb.total_required_bytes / 1024**2, 2),
            "model_weight_mib": round(mb.model_weight_bytes / 1024**2, 2),
            "kv_pool_mib": round(mb.kv_pool_bytes / 1024**2, 2),
            "runtime_mib": round(mb.graph_and_runtime_bytes / 1024**2, 2),
            "utilization_bps": int(mb.utilization_bps or 0),
            "exceeds_capacity": bool(mb.exceeds_capacity),
            "regime": regime,
        }
    return out


@subsystem
def _dense_full_attn_forward(w, dev, params):
    """Per-operator pure-dense full-attention forward chain for Model B."""
    scope = f"{dev.arch_family}0"
    launch = w.add("launch", launch_overhead_op(**params["launch"]), scope=scope)
    elem = w.add("elementwise", elementwise_op(dev.memory(), **params["elementwise"]), scope=scope)
    f_proj = w.add(
        "full_proj",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["full_proj"]),
        scope=scope,
    )
    gqa = w.add(
        "gqa",
        gqa_attention_op(dev.compute("attention"), dev.memory(), **params["gqa_attention"]),
        scope=scope,
    )
    ffn = w.add(
        "dense_ffn",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["dense_ffn"]),
        scope=scope,
    )
    head = w.add(
        "lm_head",
        gemm_op(dev.compute("matmul"), dev.memory(), **params["lm_head"]),
        scope=scope,
    )
    fin = w.add("finish", step_finish(), scope=scope)

    pipeline = [launch, elem, f_proj, gqa, ffn, head]
    for up, dn in zip(pipeline, pipeline[1:]):
        w.connect(up["next"], dn["work"])
    w.connect(head["next"], fin["work"])
    return {"work": launch["work"], "done": fin["done"]}


def _efficiency_from_scenario(scenario: dict[str, Any]) -> EfficiencySpec:
    mfu = int(round(float(scenario["q4km_prefill_mfu_bps"])))
    mbu = int(round(float(scenario["q4km_decode_mbu_bps"])))
    attn_mbu = int(round(float(scenario.get("kv_attn_mbu_bps", mbu))))
    attn_mfu = min(9500, max(2000, mfu))
    elem_mbu = min(9000, max(3000, mbu))
    return EfficiencySpec(
        gemm_mfu_bps=mfu,
        gemm_mbu_bps=mbu,
        attn_mfu_bps=attn_mfu,
        attn_mbu_bps=attn_mbu,
        elem_mbu_bps=elem_mbu,
        lm_head_mfu_bps=mfu,
        lm_head_mbu_bps=mbu,
    )


def build_model_b_workspace(
    cfg: dict[str, Any],
    scenario: dict[str, Any],
    *,
    requests: tuple[tuple[str, int, int], ...] | None = None,
    efficiency_override: EfficiencySpec | None = None,
) -> Workspace:
    """Compile a pure-catalog Schema v1 Workspace for a Model B llama-server config."""
    eff = efficiency_override or _efficiency_from_scenario(scenario)
    quant = model_b_quant(cfg["kv_dtype"])
    params = derive_layer_params(
        MODEL_B_ARCH,
        GPU_5090D_LLAMA,
        quant,
        ParallelSpec(tp=1, ep=1),
        eff,
        graph_max_tokens=8,
        kernels_per_layer=6,
    )
    reqs = requests or tuple((f"r{i}", L, OUTPUT_TOKENS_EACH) for i, L in enumerate(PROMPT_TOKENS))
    kv_pages = max(1, int(cfg["ctx_size"]) // PAGE_SIZE)

    w = Workspace(
        metadata={
            "study": STUDY_ID,
            "variant": cfg["variant_id"],
            "scenario": str(scenario.get("name", "custom")),
            "ctx_size": int(cfg["ctx_size"]),
            "kv_dtype": cfg["kv_dtype"],
            "parallel": int(cfg["parallel"]),
        }
    )
    dev = w.add("gpu0", device(GPU_5090D_LLAMA))
    kv = w.pool("kv_pool", "page", kv_pages)
    sched = w.add(
        "sched",
        serving_batcher(
            kv,
            max_num_batched_tokens=UBATCH_TOKENS,
            max_num_seqs=int(cfg["parallel"]),
            page_size=PAGE_SIZE,
            chunked_prefill=True,
            policy="prefill_first",
            allow_mixed_batch=True,
        ),
        scope="host",
    )
    fwd = w.add("forward", _dense_full_attn_forward(dev, params))
    src = w.add("client", request_source(), scope="client")

    w.connect(src["send"], sched["arrive"])
    w.connect(sched["completed"], src["done"])
    w.connect(sched["dispatch"], fwd["work"])
    w.connect(fwd["done"], sched["step_done"])

    for idx, (rid, p_toks, out_toks) in enumerate(reqs):
        w.send(0, src["arrive"], (rid, int(p_toks), int(out_toks), f"cold_{idx}", 64, 0))
    return w


def _extract_metrics_factory(vram_table: dict[str, dict[str, Any]]):
    def _extract_metrics(
        artifacts: dict[str, Any],
        params: dict[str, Any],
        scenario: dict[str, Any],
    ) -> tuple[dict[str, Fraction], dict[str, Any]]:
        del scenario
        report = artifacts["report"]
        sched_rep = report["actor_reports"]["sched"]
        reqs = sched_rep["requests"]
        end_ns = Fraction(report["simulation_end_ns"])
        makespan_ms = end_ns / Fraction(1_000_000)

        ttfts: list[Fraction] = []
        tpots: list[Fraction] = []
        for idx, L in enumerate(PROMPT_TOKENS):
            r = reqs[f"r{idx}"]
            _ = L
            ttft_ms = Fraction(r["ttft_ns"]) / Fraction(1_000_000)
            ttfts.append(ttft_ms)
            dec_toks = max(1, OUTPUT_TOKENS_EACH - 1)
            tpot_ms = Fraction(r["completed_ns"] - r["ttft_ns"], dec_toks) / Fraction(1_000_000)
            tpots.append(tpot_ms)

        mean_ttft_ms = sum(ttfts, Fraction(0)) / Fraction(len(ttfts))
        mean_tpot_ms = sum(tpots, Fraction(0)) / Fraction(len(tpots))
        vid = str(params["variant_id"])
        vram_info = vram_table[vid]
        return (
            {
                "makespan_ms": makespan_ms,
                "mean_tpot_ms": mean_tpot_ms,
                "mean_ttft_ms": mean_ttft_ms,
            },
            {
                "vram_util_bps": Fraction(int(vram_info["utilization_bps"])),
                "total_required_mib": Fraction(str(vram_info["total_required_mib"])),
                "peak_kv_pages": int(sched_rep["peak_kv_pages_used"]),
            },
        )

    return _extract_metrics


def simulate_probe_metrics(
    probe_def: dict[str, Any],
    scenario: dict[str, Any],
    *,
    efficiency_override: EfficiencySpec | None = None,
) -> dict[str, float]:
    """Simulate a single-request probe and return prompt_ms, decode_ms, tpot_ms, total_ms."""
    cfg = CANDIDATE_MAP[probe_def["variant_id"]]
    reqs = (("p0", int(probe_def["prompt_tokens"]), int(probe_def["output_tokens"])),)
    model = build_model_b_workspace(
        cfg, scenario, requests=reqs, efficiency_override=efficiency_override
    ).compile()
    artifacts = replay_with_artifacts(model)
    r = artifacts["report"]["actor_reports"]["sched"]["requests"]["p0"]
    prompt_ms = float(r["ttft_ns"]) / 1e6
    total_ms = float(r["completed_ns"]) / 1e6
    decode_ms = max(0.0, total_ms - prompt_ms)
    dec_toks = max(1, int(probe_def["output_tokens"]) - 1)
    tpot_ms = decode_ms / dec_toks
    return {
        "prompt_ms": round(prompt_ms, 4),
        "decode_ms": round(decode_ms, 4),
        "tpot_ms": round(tpot_ms, 4),
        "total_ms": round(total_ms, 4),
    }


def compute_probe_roofline_decomp(probe_def: dict[str, Any]) -> dict[str, float]:
    """Compute exact 100%-roofline compute/memory work vs launch overhead for 1-probe calibration."""
    cfg = CANDIDATE_MAP[probe_def["variant_id"]]
    reqs = (("p0", int(probe_def["prompt_tokens"]), int(probe_def["output_tokens"])),)
    # 100% roofline run with launch overhead.
    roof_model = build_model_b_workspace(
        cfg, {"name": "roofline"}, requests=reqs, efficiency_override=EfficiencySpec.roofline()
    ).compile()
    art = replay_with_artifacts(roof_model)
    rep = art["report"]
    r = rep["actor_reports"]["sched"]["requests"]["p0"]
    roof_prompt_ms = float(r["ttft_ns"]) / 1e6
    roof_total_ms = float(r["completed_ns"]) / 1e6
    roof_decode_ms = max(0.0, roof_total_ms - roof_prompt_ms)

    # Exact launch overhead from launch_overhead_op@1 parameters.
    # Prefill steps = ceil(prompt_tokens / UBATCH_TOKENS), eager launch (tokens > graph_max_tokens).
    # Decode steps = output_tokens - 1, CUDA graph launch (tokens == 1 <= graph_max_tokens).
    kernels_per_step = MODEL_B_ARCH.num_layers * 6 + 2
    n_prefill_steps = math.ceil(int(probe_def["prompt_tokens"]) / UBATCH_TOKENS)
    n_decode_steps = max(1, int(probe_def["output_tokens"]) - 1)
    launch_prefill_ms = (n_prefill_steps * kernels_per_step * 5_000) / 1e6
    launch_decode_ms = (n_decode_steps * kernels_per_step * 1_500) / 1e6

    return {
        "roof_prompt_ms": round(roof_prompt_ms, 4),
        "roof_decode_ms": round(roof_decode_ms, 4),
        "launch_prefill_ms": round(launch_prefill_ms, 4),
        "launch_decode_ms": round(launch_decode_ms, 4),
        "roof_work_prompt_ms": round(max(0.1, roof_prompt_ms - launch_prefill_ms), 4),
        "roof_work_decode_ms": round(max(0.1, roof_decode_ms - launch_decode_ms), 4),
    }


def calibrate_from_single_probe(
    obs_prompt_ms: float,
    obs_decode_ms: float,
    roof_decomp: dict[str, float],
) -> dict[str, int]:
    """Pre-registered closed-form 1-probe calibration update (zero fit to held-out matrix)."""
    eff_pref_ms = max(0.1, float(obs_prompt_ms) - float(roof_decomp["launch_prefill_ms"]))
    eff_dec_ms = max(0.1, float(obs_decode_ms) - float(roof_decomp["launch_decode_ms"]))
    mfu_bps = max(1000, min(9500, int(round(10_000.0 * float(roof_decomp["roof_work_prompt_ms"]) / eff_pref_ms))))
    mbu_bps = max(1000, min(9500, int(round(10_000.0 * float(roof_decomp["roof_work_decode_ms"]) / eff_dec_ms))))
    return {
        "q4km_prefill_mfu_bps": mfu_bps,
        "q4km_decode_mbu_bps": mbu_bps,
        "kv_attn_mbu_bps": mbu_bps,
    }


def build_frozen_payload(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
    """Generate the complete pre-measurement frozen migration study payload (zero Model B GPU runs)."""
    store = build_model_a_calibration_store()
    source_mtp = build_source_profile(mtp=True)
    target_dropin = build_target_profile(CANDIDATE_MAP["b_c131k_q8_p1"])
    target_feasible_ref = build_target_profile(CANDIDATE_MAP["b_c32k_q8_p1"])

    migration_audit_dropin = audit_model_migration(
        source_mtp,
        target_dropin,
        calibration=store,
        hardware_id=HARDWARE_ID,
        backend=BACKEND,
        ref_prefill_tokens=2048,
        ref_decode_tokens=1,
        ref_kv_len=4096,
    )
    migration_audit_feasible = audit_model_migration(
        source_mtp,
        target_feasible_ref,
        calibration=store,
        hardware_id=HARDWARE_ID,
        backend=BACKEND,
        ref_prefill_tokens=2048,
        ref_decode_tokens=1,
        ref_kv_len=4096,
    )
    vram_predictions = compute_vram_predictions()

    # Build VariantSpecs for all 8 candidate Model B deployment configs.
    variants = [
        VariantSpec(
            variant_id=cfg["variant_id"],
            label=cfg["label"],
            build_model=lambda s, c=cfg: build_model_b_workspace(c, s),
            evidence="first_principles_prediction",
            assumptions=tuple(cfg["assumptions"]),
            metric_focus=tuple(cfg["metric_focus"]),
            params={
                "ctx_size": int(cfg["ctx_size"]),
                "kv_dtype": cfg["kv_dtype"],
                "parallel": int(cfg["parallel"]),
                "vram_util_bps": int(vram_predictions[cfg["variant_id"]]["utilization_bps"]),
            },
        )
        for cfg in CANDIDATE_CONFIGS
    ]

    objectives = [
        ObjectiveSpec("makespan_ms", "lower", "ms", "end_to_end", tie_fraction=TIE_FRACTION),
        ObjectiveSpec("mean_tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=TIE_FRACTION),
        ObjectiveSpec("mean_ttft_ms", "lower", "ms", "end_to_end", tie_fraction=TIE_FRACTION),
    ]
    constraints = [
        ConstraintSpec("vram_util_bps", "<=", 10_000, "bps", hard=True),
    ]
    extract_metrics = _extract_metrics_factory(vram_predictions)

    # 1. No-prior full-domain parametric uncertainty sensitivity sweep.
    factors = [
        continuous_factor(
            "q4km_decode_mbu_bps",
            3000.0,
            9000.0,
            n_points=5,
            unit="bps",
            description="Uncalibrated Q4_K_M decode HBM bandwidth utilization on RTX 5090 D.",
        ),
        continuous_factor(
            "q4km_prefill_mfu_bps",
            1500.0,
            8500.0,
            n_points=5,
            unit="bps",
            description="Uncalibrated Q4_K_M prefill INT8-MMA compute utilization on RTX 5090 D.",
        ),
        continuous_factor(
            "kv_attn_mbu_bps",
            3000.0,
            8500.0,
            n_points=4,
            unit="bps",
            description="Uncalibrated FlashAttention KV bandwidth utilization across f16/q8_0/q4_0.",
        ),
    ]
    uncertainty_result = run_uncertainty_sensitivity(
        variants,
        extract_metrics,
        factors=factors,
        baseline_id=BASELINE_ID,
        objectives=objectives,
        constraints=constraints,
        mode="axis_sweep",
        nominal={
            "q4km_decode_mbu_bps": 6000.0,
            "q4km_prefill_mfu_bps": 5000.0,
            "kv_attn_mbu_bps": 6000.0,
        },
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="makespan_ms",
        verify_simpy_sample=0,
    )

    # Also compute full corner-to-corner physical envelope on the candidate probes across all 3 factors
    # (8 extreme corners + nominal center -> exact min/max bounds on monotone efficiency factors).
    corner_pts = [
        (mfu, mbu, ambu)
        for mfu in (1500, 8500)
        for mbu in (3000, 9000)
        for ambu in (3000, 8500)
    ] + [(5000, 6000, 6000)]
    probe_envelopes: dict[str, dict[str, dict[str, float]]] = {}
    for pdef in PROBE_DEFINITIONS:
        samples: list[dict[str, float]] = []
        for mfu, mbu, ambu in corner_pts:
            samples.append(
                simulate_probe_metrics(
                    pdef,
                    {
                        "name": f"corner_{mfu}_{mbu}_{ambu}",
                        "q4km_prefill_mfu_bps": mfu,
                        "q4km_decode_mbu_bps": mbu,
                        "kv_attn_mbu_bps": ambu,
                    },
                )
            )
        env: dict[str, dict[str, float]] = {}
        for k in ("prompt_ms", "decode_ms", "tpot_ms", "total_ms"):
            vals = sorted(s[k] for s in samples)
            env[k] = {
                "min": vals[0],
                "median": round(float(median(vals)), 4),
                "max": vals[-1],
            }
        probe_envelopes[pdef["probe_id"]] = env

    # 2. Competing regime hypotheses & VoI probe planning.
    scenarios = {
        h["hypothesis_id"]: {
            "name": h["hypothesis_id"],
            "q4km_prefill_mfu_bps": h["q4km_prefill_mfu_bps"],
            "q4km_decode_mbu_bps": h["q4km_decode_mbu_bps"],
            "kv_attn_mbu_bps": h["kv_attn_mbu_bps"],
        }
        for h in HYPOTHESIS_REGIMES
    }
    hypotheses = [
        HypothesisSpec(
            hypothesis_id=h["hypothesis_id"],
            description=h["label"],
            assumptions=(
                f"q4km_prefill_mfu_bps={h['q4km_prefill_mfu_bps']}",
                f"q4km_decode_mbu_bps={h['q4km_decode_mbu_bps']}",
                f"kv_attn_mbu_bps={h['kv_attn_mbu_bps']}",
            ),
            predicted_decision="b_c32k_q8_p2",
        )
        for h in HYPOTHESIS_REGIMES
    ]
    probes = [
        ProbeCandidate(
            probe_id=p["probe_id"],
            description=p["label"],
            cost=float(p["cost"]),
            metrics=("prompt_ms", "decode_ms"),
            params={
                "variant_id": p["variant_id"],
                "prompt_tokens": int(p["prompt_tokens"]),
                "output_tokens": int(p["output_tokens"]),
            },
        )
        for p in PROBE_DEFINITIONS
    ]
    probe_predictions: dict[str, dict[str, dict[str, float]]] = {}
    for h in HYPOTHESIS_REGIMES:
        hid = h["hypothesis_id"]
        probe_predictions[hid] = {}
        for pdef in PROBE_DEFINITIONS:
            pm = simulate_probe_metrics(pdef, scenarios[hid])
            probe_predictions[hid][pdef["probe_id"]] = {
                "prompt_ms": pm["prompt_ms"],
                "decode_ms": pm["decode_ms"],
                "tpot_ms": pm["tpot_ms"],
                "total_ms": pm["total_ms"],
            }

    acknowledged_risks = {
        "memory_overflow:target": (
            "Acknowledged pre-measurement VRAM overflow for direct drop-in b_c131k_q8_p1 "
            "(37,135 MiB > 30,991 MiB usable) and b_c65k_f16_p1 (36,111 MiB); both are "
            "constrained infeasible while 6 feasible configs are compared."
        ),
        "quant_changed:dense_ffn": (
            "NVFP4 -> Q4_K_M transition covered by no-prior full-domain sensitivity and "
            "Top-1 VoI discriminating probe probe_b_mixed_p1 before reveal."
        ),
        "quant_changed:full_proj": (
            "NVFP4 -> Q4_K_M transition covered by no-prior sensitivity and probe_b_mixed_p1."
        ),
        "quant_changed:lm_head": (
            "BF16 -> Q6_K transition covered by no-prior sensitivity and probe_b_mixed_p1."
        ),
    }

    study_report = run_research_study(
        variants,
        extract_metrics,
        baseline_id=BASELINE_ID,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        study_kind="migration",
        diff_scenario_id="H_mid_mid",
        migration_audit=migration_audit_dropin,
        acknowledged_risks=acknowledged_risks,
        hypotheses=hypotheses,
        probes=probes,
        probe_predictions={
            hid: {
                pid: {"prompt_ms": m["prompt_ms"], "decode_ms": m["decode_ms"]}
                for pid, m in pmap.items()
            }
            for hid, pmap in probe_predictions.items()
        },
        decision_regret_span=1.0,
        verify_simpy_sample=verify_simpy_sample,
    )

    # Secondary objective (mean_tpot_ms) shortlist across feasible variants.
    secondary_shortlists: dict[str, dict[str, Any]] = {}
    tpot_obj = [ObjectiveSpec("mean_tpot_ms", "lower", "ms/tok", "end_to_end", tie_fraction=TIE_FRACTION)]
    recs_by_scen: dict[str, list[EvaluationRecord]] = {}
    for sid, pf in study_report["pareto_by_scenario"].items():
        rlist: list[EvaluationRecord] = []
        for bucket in ("front", "epsilon_band", "dominated", "unresolved", "infeasible"):
            for r in pf.get(bucket, ()) or ():
                rlist.append(
                    EvaluationRecord(
                        candidate_id=r["candidate_id"],
                        scenario_id=sid,
                        params=dict(r.get("params") or {}),
                        objectives={k: float(v) for k, v in (r.get("objectives") or {}).items()},
                        constraints=dict(r.get("constraints") or {}),
                        status=r["status"],
                        model_sha256=r["model_sha256"],
                        bottleneck=dict(r.get("bottleneck") or {}),
                        evidence=r["evidence"],
                    )
                )
        recs_by_scen[sid] = rlist
    secondary_shortlists["mean_tpot_ms"] = select_shortlist(
        recs_by_scen,
        tpot_obj,
        budget_k=BUDGET_K,
        tie_fraction=TIE_FRACTION,
        primary_objective="mean_tpot_ms",
    )

    top_probe_id = study_report["probe_plan"]["top_probe_id"]
    top_probe_def = next(p for p in PROBE_DEFINITIONS if p["probe_id"] == top_probe_id)
    top_probe_roof = compute_probe_roofline_decomp(top_probe_def)

    payload: dict[str, Any] = {
        "schema": 1,
        "study_id": STUDY_ID,
        "milestone": MILESTONE,
        "hardware_id": HARDWARE_ID,
        "backend": BACKEND,
        "baseline_id": BASELINE_ID,
        "workload": {
            "prompt_tokens": list(PROMPT_TOKENS),
            "total_prompt_tokens": TOTAL_PROMPT_TOKENS,
            "output_tokens_each": OUTPUT_TOKENS_EACH,
            "arrival": "simultaneous_t0",
            "cache_prompt": False,
        },
        "sources": _source_hashes(),
        "vram_predictions": vram_predictions,
        "migration_audit_dropin": migration_audit_dropin,
        "migration_audit_feasible": migration_audit_feasible,
        "uncertainty_sensitivity": {
            "study_digest": uncertainty_result["study_digest"],
            "sensitivity_report": uncertainty_result["sensitivity_report"],
            "probe_envelopes": probe_envelopes,
        },
        "probe_predictions_full": probe_predictions,
        "top_probe_id": top_probe_id,
        "top_probe_roofline_decomp": top_probe_roof,
        "secondary_shortlists": secondary_shortlists,
        "study_report": study_report,
    }
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")
    payload["frozen_envelope_sha256"] = sha256(canonical).hexdigest()
    return payload


def _canonical_without_envelope(payload: dict[str, Any]) -> str:
    stripped = {k: v for k, v in payload.items() if k != "frozen_envelope_sha256"}
    return json.dumps(stripped, sort_keys=True, allow_nan=False, separators=(",", ":"))


def freeze_study(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
    payload = build_frozen_payload(verify_simpy_sample=verify_simpy_sample)
    FROZEN_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


def verify_frozen(*, verify_simpy_sample: int = 6) -> dict[str, Any]:
    if not FROZEN_PATH.exists():
        raise FileNotFoundError(f"Frozen artifact not found: {FROZEN_PATH}")
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    expected_env_sha = frozen.get("frozen_envelope_sha256")
    actual_env_sha = sha256(_canonical_without_envelope(frozen).encode("utf-8")).hexdigest()
    if actual_env_sha != expected_env_sha:
        raise AssertionError(
            f"frozen_envelope_sha256 mismatch: expected {expected_env_sha}, got {actual_env_sha}"
        )
    # Verify all static experiment sources match frozen hashes.
    cur_sources = _source_hashes()
    for rel, exp_sha in frozen["sources"].items():
        if cur_sources.get(rel) != exp_sha:
            raise AssertionError(
                f"Frozen source {rel} changed: expected {exp_sha}, got {cur_sources.get(rel)}"
            )
    # Recompute and assert bit-identical study_digest, shortlist, top_probe_id, and SimPy parity.
    recomputed = build_frozen_payload(verify_simpy_sample=verify_simpy_sample)
    if recomputed["study_report"]["study_digest"] != frozen["study_report"]["study_digest"]:
        raise AssertionError("Recomputed study_digest differs from frozen artifact")
    if recomputed["top_probe_id"] != frozen["top_probe_id"]:
        raise AssertionError("Recomputed top_probe_id differs from frozen artifact")
    if recomputed["study_report"]["shortlist"]["shortlist_ids"] != frozen["study_report"]["shortlist"]["shortlist_ids"]:
        raise AssertionError("Recomputed shortlist differs from frozen artifact")
    simpy_status = recomputed["study_report"]["simpy_parity"]["status"]
    if verify_simpy_sample > 0 and simpy_status not in ("passed", "skipped_missing_simpy"):
        raise AssertionError(f"SimPy parity failed: {simpy_status}")
    return {
        "verified": True,
        "frozen_envelope_sha256": expected_env_sha,
        "study_digest": frozen["study_report"]["study_digest"],
        "top_probe_id": frozen["top_probe_id"],
        "makespan_shortlist": frozen["study_report"]["shortlist"]["shortlist_ids"],
        "tpot_shortlist": frozen["secondary_shortlists"]["mean_tpot_ms"]["shortlist_ids"],
        "simpy_parity": simpy_status,
    }


def _rel_mad_pct(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    med = float(median(vals))
    if med <= 1e-12:
        return 0.0
    mad = float(median([abs(v - med) for v in vals]))
    return 100.0 * mad / med


def _pairwise_accuracy(
    obs_map: dict[str, float],
    pred_map: dict[str, float],
    *,
    tie_fraction: float = TIE_FRACTION,
) -> dict[str, Any]:
    ids = sorted(obs_map)
    decidable = 0
    correct = 0
    details: list[dict[str, Any]] = []
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            oa, ob = obs_map[a], obs_map[b]
            denom = min(oa, ob)
            if denom <= 0 or abs(oa - ob) / denom <= tie_fraction:
                continue
            decidable += 1
            pa, pb = pred_map[a], pred_map[b]
            ok = (oa < ob and pa < pb) or (oa > ob and pa > pb)
            if ok:
                correct += 1
            details.append(
                {
                    "pair": [a, b],
                    "obs": [round(oa, 3), round(ob, 3)],
                    "pred": [round(pa, 3), round(pb, 3)],
                    "correct": ok,
                }
            )
    acc = 100.0 * correct / decidable if decidable else 100.0
    return {"decidable": decidable, "correct": correct, "accuracy_pct": round(acc, 2), "details": details}


def score_study(
    *,
    probe_obs_path: Path = DEFAULT_PROBE_OBS_PATH,
    reveal_obs_path: Path = DEFAULT_REVEAL_OBS_PATH,
    vram_obs_path: Path = DEFAULT_VRAM_OBS_PATH,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    """Score live RTX 5090 D probe, VRAM, and randomized-block reveal observations against frozen predictions."""
    frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
    vram_preds = frozen["vram_predictions"]
    vram_obs = json.loads(vram_obs_path.read_text(encoding="utf-8"))
    probe_rows = [
        json.loads(line)
        for line in probe_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reveal_rows = [
        json.loads(line)
        for line in reveal_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # --- Gate 1: VRAM classification & feasible VRAM MAPE ---
    vram_checks: dict[str, dict[str, Any]] = {}
    class_correct = 0
    feasible_apes: list[float] = []
    for cfg in CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        pred = vram_preds[vid]
        obs = vram_obs[vid]
        pred_overflow = bool(pred["exceeds_capacity"])
        obs_overflow = bool(obs["overflow_or_failed"])
        match = pred_overflow == obs_overflow
        if match:
            class_correct += 1
        ape_pct: float | None = None
        if not pred_overflow and not obs_overflow and obs.get("vram_loaded_mib"):
            ape_pct = 100.0 * abs(float(pred["total_required_mib"]) - float(obs["vram_loaded_mib"])) / float(obs["vram_loaded_mib"])
            feasible_apes.append(ape_pct)
        vram_checks[vid] = {
            "pred_mib": pred["total_required_mib"],
            "pred_regime": pred["regime"],
            "pred_overflow": pred_overflow,
            "obs_mib": obs.get("vram_loaded_mib"),
            "obs_overflow": obs_overflow,
            "obs_note": obs.get("note", ""),
            "class_match": match,
            "ape_pct": round(ape_pct, 2) if ape_pct is not None else None,
        }
    vram_mape_pct = round(sum(feasible_apes) / len(feasible_apes), 2) if feasible_apes else 999.0
    gate1_pass = (class_correct == len(CANDIDATE_CONFIGS)) and (vram_mape_pct <= MAX_VRAM_MAPE_PCT)

    # --- Gate 2: Migration Audit + No-Prior Envelope Coverage + Probe Hypothesis Discrimination ---
    top_probe_id = frozen["top_probe_id"]
    top_probe_env = frozen["uncertainty_sensitivity"]["probe_envelopes"][top_probe_id]
    probe_prompt_ms = float(median([float(r["prompt_ms"]) for r in probe_rows]))
    probe_decode_ms = float(median([float(r["predicted_ms"]) for r in probe_rows]))
    probe_tpot_ms = probe_decode_ms / max(1, OUTPUT_TOKENS_EACH - 1)
    probe_cache_leaks = sum(1 for r in probe_rows if int(r.get("cache_n") or 0) != 0)

    prompt_in_env = top_probe_env["prompt_ms"]["min"] <= probe_prompt_ms <= top_probe_env["prompt_ms"]["max"]
    decode_in_env = top_probe_env["decode_ms"]["min"] <= probe_decode_ms <= top_probe_env["decode_ms"]["max"]

    hyp_specs = [
        HypothesisSpec(
            hypothesis_id=h["hypothesis_id"],
            description=h["label"],
            assumptions=(
                f"q4km_prefill_mfu_bps={h['q4km_prefill_mfu_bps']}",
                f"q4km_decode_mbu_bps={h['q4km_decode_mbu_bps']}",
                f"kv_attn_mbu_bps={h['kv_attn_mbu_bps']}",
            ),
            predicted_decision="b_c32k_q8_p2",
        )
        for h in HYPOTHESIS_REGIMES
    ]
    anchor_preds = {
        hid: {
            "prompt_ms": float(pmap[top_probe_id]["prompt_ms"]),
            "decode_ms": float(pmap[top_probe_id]["decode_ms"]),
        }
        for hid, pmap in frozen["probe_predictions_full"].items()
    }
    obs_anchors = [
        ObservationAnchor("prompt_ms", "prompt_ms", probe_prompt_ms, rel_tol=PROBE_REL_TOL, unit="ms"),
        ObservationAnchor("decode_ms", "decode_ms", probe_decode_ms, rel_tol=PROBE_REL_TOL, unit="ms"),
    ]
    hyp_eval = evaluate_hypotheses(hyp_specs, anchor_preds, obs_anchors)

    mig_audit = frozen["migration_audit_dropin"]
    cov_by_role = {row["role"]: row["tier"] for row in mig_audit["operator_coverage"]}
    audit_ok = (
        mig_audit["memory_comparison"]["regime_transition"] == "safe -> overflow"
        and cov_by_role.get("dense_ffn") == "quant_or_backend_changed"
        and cov_by_role.get("full_proj") == "quant_or_backend_changed"
        and cov_by_role.get("lm_head") == "quant_or_backend_changed"
        and mig_audit["prioritized_bench_plan"][0]["role"] == "dense_ffn"
    )
    gate2_pass = audit_ok and prompt_in_env and decode_in_env and (not hyp_eval["all_falsified"])

    # --- Post-1-Probe Closed-Form Calibration (Zero Fit to Held-Out Matrix) ---
    cal_params = calibrate_from_single_probe(
        probe_prompt_ms, probe_decode_ms, frozen["top_probe_roofline_decomp"]
    )
    cal_scen = {"name": "post_1_probe", **cal_params}
    extract_metrics = _extract_metrics_factory(vram_preds)

    post_probe_preds: dict[str, dict[str, float]] = {}
    feasible_ids = [c["variant_id"] for c in CANDIDATE_CONFIGS if not vram_preds[c["variant_id"]]["exceeds_capacity"]]
    for vid in feasible_ids:
        cfg = CANDIDATE_MAP[vid]
        model = build_model_b_workspace(cfg, cal_scen).compile()
        art = replay_with_artifacts(model)
        objs, _ = extract_metrics(art, {"variant_id": vid}, cal_scen)
        post_probe_preds[vid] = {k: round(float(v), 4) for k, v in objs.items()}

    # --- Aggregate Held-Out Reveal Observations ---
    by_vid: dict[str, list[dict[str, Any]]] = {vid: [] for vid in feasible_ids}
    reveal_cache_leaks = 0
    for row in reveal_rows:
        vid = row["variant_id"]
        if vid in by_vid:
            by_vid[vid].append(row)
        for req in row.get("requests", []):
            if int(req.get("cache_n") or 0) != 0:
                reveal_cache_leaks += 1

    obs_summary: dict[str, dict[str, Any]] = {}
    for vid in feasible_ids:
        rows = by_vid[vid]
        makespans = [float(r["makespan_ms"]) for r in rows]
        tpots = [float(r["mean_tpot_ms"]) for r in rows]
        ttfts = [float(r["mean_ttft_ms"]) for r in rows]
        obs_summary[vid] = {
            "n_rounds": len(rows),
            "makespan_ms": round(float(median(makespans)), 3),
            "makespan_rel_mad_pct": round(_rel_mad_pct(makespans), 3),
            "mean_tpot_ms": round(float(median(tpots)), 3),
            "tpot_rel_mad_pct": round(_rel_mad_pct(tpots), 3),
            "mean_ttft_ms": round(float(median(ttfts)), 3),
        }

    # --- Gate 3: Shortlist Regret & Pairwise Ranking ---
    obs_makespan = {vid: obs_summary[vid]["makespan_ms"] for vid in feasible_ids}
    obs_tpot = {vid: obs_summary[vid]["mean_tpot_ms"] for vid in feasible_ids}
    pred_makespan = {vid: post_probe_preds[vid]["makespan_ms"] for vid in feasible_ids}
    pred_tpot = {vid: post_probe_preds[vid]["mean_tpot_ms"] for vid in feasible_ids}

    ms_shortlist = frozen["study_report"]["shortlist"]["shortlist_ids"]
    tpot_shortlist = frozen["secondary_shortlists"]["mean_tpot_ms"]["shortlist_ids"]

    best_obs_ms = min(obs_makespan.values())
    best_sl_ms = min(obs_makespan[vid] for vid in ms_shortlist if vid in obs_makespan)
    ms_regret_pct = round(100.0 * (best_sl_ms - best_obs_ms) / best_obs_ms, 3)

    best_obs_tpot = min(obs_tpot.values())
    best_sl_tpot = min(obs_tpot[vid] for vid in tpot_shortlist if vid in obs_tpot)
    tpot_regret_pct = round(100.0 * (best_sl_tpot - best_obs_tpot) / best_obs_tpot, 3)

    pairwise_ms = _pairwise_accuracy(obs_makespan, pred_makespan)
    pairwise_tpot = _pairwise_accuracy(obs_tpot, pred_tpot)
    gate3_pass = (
        ms_regret_pct <= MAX_REGRET_PCT
        and tpot_regret_pct <= MAX_REGRET_PCT
        and pairwise_ms["accuracy_pct"] >= MIN_PAIRWISE_ACC_PCT
    )

    # --- Gate 4: Post-1-Probe Quantitative MAPE & Structural/Execution Integrity ---
    ms_apes = {
        vid: round(100.0 * abs(pred_makespan[vid] - obs_makespan[vid]) / obs_makespan[vid], 2)
        for vid in feasible_ids
    }
    tpot_apes = {
        vid: round(100.0 * abs(pred_tpot[vid] - obs_tpot[vid]) / obs_tpot[vid], 2)
        for vid in feasible_ids
    }
    ms_mape_pct = round(sum(ms_apes.values()) / len(ms_apes), 2)
    tpot_mape_pct = round(sum(tpot_apes.values()) / len(tpot_apes), 2)
    max_mad_pct = round(
        max(
            max(obs_summary[v]["makespan_rel_mad_pct"], obs_summary[v]["tpot_rel_mad_pct"])
            for v in feasible_ids
        ),
        3,
    )
    high_diff_flags = [
        f
        for diff in frozen["study_report"]["model_diffs"].values()
        for f in diff.get("risk_flags", [])
        if f.get("severity") == "high"
        and f.get("code") in ("duplicated_shared_resource", "input_workload_changed", "dropped_control_edge")
    ]
    simpy_status = frozen["study_report"]["simpy_parity"]["status"]
    gate4_pass = (
        ms_mape_pct <= MAX_POST_PROBE_MAPE_PCT
        and tpot_mape_pct <= MAX_POST_PROBE_MAPE_PCT
        and len(high_diff_flags) == 0
        and simpy_status == "passed"
        and probe_cache_leaks == 0
        and reveal_cache_leaks == 0
        and max_mad_pct <= MAX_MAD_PCT
    )

    # Zero-shot envelope coverage on held-out feasible makespan & tpot (diagnostic context).
    sens_envs = frozen["uncertainty_sensitivity"]["sensitivity_report"]["envelopes"]
    zs_ms_covered = sum(
        1
        for vid in feasible_ids
        if sens_envs[vid]["makespan_ms"]["min"] <= obs_makespan[vid] <= sens_envs[vid]["makespan_ms"]["max"]
    )
    zs_tpot_covered = sum(
        1
        for vid in feasible_ids
        if sens_envs[vid]["mean_tpot_ms"]["min"] <= obs_tpot[vid] <= sens_envs[vid]["mean_tpot_ms"]["max"]
    )

    score = {
        "schema": 1,
        "study_id": STUDY_ID,
        "frozen_envelope_sha256": frozen["frozen_envelope_sha256"],
        "gates": {
            "gate1_vram_capacity": {
                "pass": gate1_pass,
                "class_correct": class_correct,
                "class_total": len(CANDIDATE_CONFIGS),
                "feasible_vram_mape_pct": vram_mape_pct,
                "checks": vram_checks,
            },
            "gate2_audit_and_probe": {
                "pass": gate2_pass,
                "audit_ok": audit_ok,
                "top_probe_id": top_probe_id,
                "probe_obs": {
                    "prompt_ms": round(probe_prompt_ms, 3),
                    "decode_ms": round(probe_decode_ms, 3),
                    "tpot_ms": round(probe_tpot_ms, 3),
                    "cache_leaks": probe_cache_leaks,
                },
                "probe_envelope": top_probe_env,
                "prompt_in_envelope": prompt_in_env,
                "decode_in_envelope": decode_in_env,
                "hypothesis_evaluation": hyp_eval,
            },
            "gate3_shortlist_and_ranking": {
                "pass": gate3_pass,
                "makespan_shortlist": ms_shortlist,
                "makespan_regret_pct": ms_regret_pct,
                "tpot_shortlist": tpot_shortlist,
                "tpot_regret_pct": tpot_regret_pct,
                "pairwise_makespan": pairwise_ms,
                "pairwise_tpot": pairwise_tpot,
            },
            "gate4_post_probe_accuracy_and_integrity": {
                "pass": gate4_pass,
                "calibrated_params": cal_params,
                "makespan_mape_pct": ms_mape_pct,
                "tpot_mape_pct": tpot_mape_pct,
                "makespan_ape_by_variant": ms_apes,
                "tpot_ape_by_variant": tpot_apes,
                "max_rel_mad_pct": max_mad_pct,
                "probe_cache_leaks": probe_cache_leaks,
                "reveal_cache_leaks": reveal_cache_leaks,
                "high_diff_flags": len(high_diff_flags),
                "simpy_parity": simpy_status,
            },
        },
        "zero_shot_envelope_coverage": {
            "makespan_covered": zs_ms_covered,
            "tpot_covered": zs_tpot_covered,
            "feasible_total": len(feasible_ids),
        },
        "observed_summary": obs_summary,
        "post_probe_predictions": post_probe_preds,
        "gates_passed": sum(1 for g in (gate1_pass, gate2_pass, gate3_pass, gate4_pass) if g),
        "gates_total": 4,
    }

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "v03b_migration_score.json").write_text(
            json.dumps(score, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_report.md").write_text(
            export_research_markdown(frozen["study_report"]),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_pareto.svg").write_text(
            export_research_svg(
                frozen["study_report"],
                x_objective="makespan_ms",
                y_objective="mean_tpot_ms",
                mode="pareto",
            ),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_sensitivity.md").write_text(
            export_uncertainty_markdown(frozen["uncertainty_sensitivity"]["sensitivity_report"]),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_sensitivity.svg").write_text(
            export_uncertainty_svg(
                frozen["uncertainty_sensitivity"]["sensitivity_report"],
                factor_name="q4km_decode_mbu_bps",
                objective="makespan_ms",
            ),
            encoding="utf-8",
        )
    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Freeze, verify, or score the v0.3B live RTX 5090 D cross-model migration study."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true", help="Generate and freeze pre-measurement predictions.")
    mode.add_argument("--verify", action="store_true", help="Verify frozen artifact SHA-256 and SimPy parity.")
    mode.add_argument("--score", action="store_true", help="Score live probe + reveal observations.")
    parser.add_argument("--verify-simpy-sample", type=int, default=6)
    parser.add_argument("--export-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.freeze:
        payload = freeze_study(verify_simpy_sample=args.verify_simpy_sample)
        print(
            json.dumps(
                {
                    "action": "freeze",
                    "frozen_path": str(FROZEN_PATH),
                    "frozen_envelope_sha256": payload["frozen_envelope_sha256"],
                    "study_digest": payload["study_report"]["study_digest"],
                    "top_probe_id": payload["top_probe_id"],
                    "makespan_shortlist": payload["study_report"]["shortlist"]["shortlist_ids"],
                    "tpot_shortlist": payload["secondary_shortlists"]["mean_tpot_ms"]["shortlist_ids"],
                    "simpy_parity": payload["study_report"]["simpy_parity"]["status"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0

    if args.verify:
        res = verify_frozen(verify_simpy_sample=args.verify_simpy_sample)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0

    score = score_study(export_dir=args.export_dir)
    print(json.dumps(score, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
