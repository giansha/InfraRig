"""Pure-CPU Stage 0/1/2 ablation validating all 5 long-context & concurrency invariants.

Reads the frozen RTX 5090 D live dataset (``experiments/qwen/data/longctx_advisor_live_results.json``)
and frozen pre-live predictions (``experiments/qwen/data/longctx_advisor_frozen.json``) with zero
SSH/GPU access and zero hardcoded hardware/model/engine constants inside ``infrarig/``.

Decoupled Validation Stages:
    - **Stage 0 (Frozen Baseline):** Loads the exact pre-live predictions from
      ``longctx_advisor_frozen.json`` matched by effective concurrency ``eff_cap``.
    - **Stage 1 (Architecture-Only Fixes, Zero Operator/Ingress Recalibration):**
      * Evaluates ``RecurrentStateMemorySpec``, ``RuntimeMemorySpec``, ``GraphCaptureMemorySpec``,
        and ``MemorySpillRegime`` across all 5 live configs (verifying silent ``eff_cap=2``
        detection at ``mamba=11``, exact ``intermediate_ssm_state_cache`` GiB vs SGLang logs,
        runtime-overhead idle VRAM error using ONLY the AR idle residual, and ``TRANSIENT_SPILL``
        cold vs steady separation at ``mt=524K``).
      * Runs ``audit_model_invariants()`` on baseline and trial docs (verifying
        ``state_pool_caps_concurrency``, ``spec_hybrid_state_slots_unverified``, and
        ``disjoint_pcie_links``).
      * Runs DES with ``mamba_gate.slots_per_req=5`` (DFlash2), ``max_prefill_tokens=16384``,
        ``chunk_align_pages=True``, shared physical ``pcie_bus`` contention +
        ``write_through_overhead_ns=5_000``, and fixed ``t_wave_start`` (``phase2_start_ns``),
        while intentionally keeping the OLD ``ingress`` (``80 ms + 12,000 ns/tok``) and OLD
        uncalibrated operators / ``H_mid`` acceptance weights to isolate pure structural effect.
    - **Stage 2 (Runtime Calibration in ``experiments/qwen/`` Only — Strict Holdout):**
      * **Stage 2a (Ingress + Single-Stream Runtime Calibration, Global Envelope):**
        Replaces raw-text ingress with pre-tokenized HTTP ingress (``fixed=0.5 ms``,
        ``120 ns/tok``) derived from ``client - server`` TTFT gap, and calibrates uniform
        ``forward/*`` ``mfu_bps`` / ``mbu_bps`` multipliers strictly from single-stream AR
        ``baseline_ar_mt262k_c2048_cap1::S0_cold_128k`` (1 request, ``cap=1``, zero wave data;
        zero fitting to ``cap=2``, ``cap=4``, or ``trap_mt524k``). Also evaluates
        ``routing_skew_bps=2500`` sensitivity and both ``H_mid`` (``E[acc]=2.50``) and
        ``H_high`` (``E[acc]=5.44``) global envelopes, plus ``MemorySpillRegime`` cold (``W0``)
        vs steady (``R0..R2``) points.
      * **Stage 2b (Heterogeneous ``spec_accept_by_prefix`` + Decode Stall Guard):**
        Constructs exact prefix-regime acceptance distributions strictly from single-stream
        ``dflash_c4096_cap1`` (``cap=1``) medians and evaluates out-of-sample on held-out
        ``cap=2``, ``cap=4``, and ``trap_mt524k`` without modifying ``request@1``.
        Verifies ``batcher_report["spec_by_request"]`` and ``max_consecutive_prefill_steps``
        decode stall guard behavior on ``cold_16k`` TPOT.

Verifies ``HeapScheduler == SimPyScheduler`` bit-exact parity on Stage 1 and Stage 2 winners.

Reference(s):
    - ``docs/superpowers/specs/2026-12-30-longctx-concurrency-invariants-design.md`` (§4.1-§4.6)
    - ``experiments/qwen/data/longctx_advisor_live_results.json``
    - ``experiments/qwen/data/longctx_advisor_frozen.json``

Applicability:
    Offline post-fix ablation and holdout validation for Qwen4-35B-A3B-NVFP4 (+ DFlash2) on
    RTX 5090 D WSL2 SGLang.

Simplifications & Omissions:
    - Reuses SGLang's live binary-GiB ``intermediate_ssm_state_cache`` formula via
      ``intermediate_state_factor=Fraction(k + 1, k)`` to reflect the ``k + 1 = 8`` verify-width
      intermediate buffer observed in live server logs.
    - Stage 2a applies one uniform compute scale (``mfu_bps``) and one uniform bandwidth scale
      (``mbu_bps``) across ``forward/*`` anchored strictly to single-stream AR ``S0_cold_128k``
      rather than fitting per-kernel SM120 NVFP4 microbenchmarks.
    - ``pcie_bus`` capacity uses ``m2a.PCIE_BW_B_PER_NS`` (``50 B/ns``) while HiCache
      ``write_through_overhead_ns`` is parameterized at ``5_000 ns``; per-request L2 write-through
      driver serialization is not separately queued.
"""

from __future__ import annotations

import json
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.analysis.whatif import audit_model_invariants
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components
from infrarig.library.arch import (
    DraftMemorySpec,
    GraphCaptureMemorySpec,
    ModelArch,
    RecurrentStateMemorySpec,
    RuntimeMemorySpec,
    derive_layer_params,
    estimate_graph_capture_bytes,
    estimate_memory_budget,
    evaluate_memory_spill_regime,
)
from infrarig.library.quant import BF16, QuantPolicy
from infrarig.library.runner import replay_with_artifacts

from . import longctx_advisor_live_study as st

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LIVE_JSON = DATA_DIR / "longctx_advisor_live_results.json"
FROZEN_JSON = DATA_DIR / "longctx_advisor_frozen.json"
OUT_JSON = DATA_DIR / "longctx_invariants_ablation.json"
OUT_MD = ROOT / "LONGCTX_INVARIANTS_ABLATION.md"

# Live config metadata: (config_id, spec_mode, chunk, req_cap, eff_cap, mt, mamba_slots, slots_per_req, draft_kv_tokens, frozen_match_id, logged_inter_ssm_gb)
LIVE_CONFIGS: tuple[dict[str, Any], ...] = (
    {
        "config_id": "baseline_ar_mt262k_c2048_cap1",
        "spec_mode": "ar",
        "chunked_prefill_size": 2048,
        "admission_cap": 1,
        "eff_cap": 1,
        "max_total_tokens": 262_144,
        "mamba_slots": 11,
        "slots_per_req": 1,
        "draft_kv_tokens": 0,
        "frozen_match_id": "baseline_ar_mt262k_c2048_cap1",
        "logged_inter_ssm_gb": 0.00,
    },
    {
        "config_id": "dflash_c8192_cap4",
        "spec_mode": "dflash2",
        "chunked_prefill_size": 8192,
        "admission_cap": 4,
        "eff_cap": 2,
        "max_total_tokens": 262_144,
        "mamba_slots": 11,
        "slots_per_req": 5,
        "draft_kv_tokens": 6_592,
        "frozen_match_id": "dflash_c8192_cap2",
        "logged_inter_ssm_gb": 0.70,
    },
    {
        "config_id": "dflash_c4096_cap1",
        "spec_mode": "dflash2",
        "chunked_prefill_size": 4096,
        "admission_cap": 1,
        "eff_cap": 1,
        "max_total_tokens": 262_144,
        "mamba_slots": 11,
        "slots_per_req": 5,
        "draft_kv_tokens": 4_416,
        "frozen_match_id": "dflash_c4096_cap1",
        "logged_inter_ssm_gb": 0.47,
    },
    {
        "config_id": "trap_dflash_mt524k_c8192_cap2",
        "spec_mode": "dflash2",
        "chunked_prefill_size": 8192,
        "admission_cap": 2,
        "eff_cap": 2,
        "max_total_tokens": 524_288,
        "mamba_slots": 11,
        "slots_per_req": 5,
        "draft_kv_tokens": 6_592,
        "frozen_match_id": "trap_dflash_mt524k_c8192_cap2",
        "logged_inter_ssm_gb": 0.70,
    },
    {
        "config_id": "dflash_c8192_cap4_mamba21",
        "spec_mode": "dflash2",
        "chunked_prefill_size": 8192,
        "admission_cap": 4,
        "eff_cap": 4,
        "max_total_tokens": 262_144,
        "mamba_slots": 21,
        "slots_per_req": 5,
        "draft_kv_tokens": 10_944,
        "frozen_match_id": "dflash_c8192_cap4",
        "logged_inter_ssm_gb": 1.17,
    },
)

MAX_PREFILL_TOKENS = 16_384
WRITE_THROUGH_OVERHEAD_NS = 5_000
SHARED_PCIE_BW_B_PER_NS = int(st.m2a.PCIE_BW_B_PER_NS)

# Stage 2 runtime calibration constants (strictly derived from single-stream anchors in experiments/qwen/)
PRETOK_INGRESS_FIXED_CYCLES = 500_000  # 0.5 ms HTTP/SSE fixed overhead
PRETOK_INGRESS_CYCLES_PER_TOK = 120  # ~120 ns/tok JSON input_ids parse slope


def _signed_err_pct(pred: float, live: float) -> float:
    return round((pred - live) / live * 100.0, 2)


def _mean_abs_err_pct(rows: list[dict[str, Any]], key: str) -> float:
    vals = [abs(r[key]) for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _kendall_tau(pred: list[float], live: list[float]) -> float:
    n = len(pred)
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            dp = pred[i] - pred[j]
            dl = live[i] - live[j]
            if dp * dl > 0:
                concordant += 1
            elif dp * dl < 0:
                discordant += 1
    total = n * (n - 1) // 2
    return round((concordant - discordant) / total, 4) if total else 1.0


def _weights_for_mean(target_mean: float, k: int = 7) -> list[int]:
    """Construct minimal-variance non-negative integer weights over 1..k+1 with exact target mean."""
    lo = max(1, min(k, int(target_mean)))
    hi = lo + 1
    frac = max(0.0, min(1.0, target_mean - lo))
    scale = 1000
    w = [0] * (k + 1)
    w[lo - 1] = round((1.0 - frac) * scale)
    w[hi - 1] = scale - w[lo - 1]
    return w


def _extract_live_summary(live_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for entry in live_data["step6_live_configs"]:
        cid = entry["config"]["config_id"]
        tr = entry["timed_rounds"]
        wr = entry["warmup_rounds"]
        req_med: dict[str, dict[str, Any]] = {}
        for rid in (
            "S0_cold_128k",
            "cold_64k",
            "warm_128k_a",
            "warm_128k_b",
            "cold_16k",
            "warm_128k_c",
        ):
            rs = [r["requests"][rid] for r in tr]
            accs = [x["spec_accept_length"] for x in rs if x.get("spec_accept_length") is not None]
            req_med[rid] = {
                "prompt_tokens": int(rs[0]["prompt_tokens"]),
                "cached_tokens": int(rs[0]["cached_tokens"]),
                "ttft_server_ms": round(statistics.median(x["ttft_server_ms"] for x in rs), 3),
                "ttft_client_ms": round(statistics.median(x["ttft_client_ms"] for x in rs), 3),
                "prefill_latency_ms": round(
                    statistics.median(x["prefill_latency_ms"] for x in rs), 3
                ),
                "queue_time_ms": round(statistics.median(x["queue_time_ms"] for x in rs), 3),
                "decode_client_ms": round(statistics.median(x["decode_client_ms"] for x in rs), 3),
                "tpot_server_ms": round(statistics.median(x["tpot_server_ms"] for x in rs), 4),
                "spec_accept_length": round(statistics.median(accs), 4) if accs else None,
            }
        summ = entry["summary"]
        out[cid] = {
            "idle_vram_mib": float(entry["idle_gpu_after_boot"]["vram_used_mib"]),
            "peak_vram_mib": float(summ["peak_vram_mib"]),
            "w0_full_ms": float(wr[0]["full_makespan_ms"]),
            "w1_full_ms": float(wr[1]["full_makespan_ms"]),
            "full_makespan_ms": float(summ["full_makespan_ms"]["median"]),
            "full_rel_mad_pct": float(summ["full_makespan_ms"]["rel_mad_pct"]),
            "wave_makespan_ms": float(summ["wave_makespan_ms"]["median"]),
            "phase1_s0_ms": float(summ["phase1_s0_ms"]["median"]),
            "mean_cold_ttft_ms": float(summ["mean_cold_ttft_server_ms"]["median"]),
            "mean_warm_ttft_ms": float(summ["mean_warm_ttft_server_ms"]["median"]),
            "mean_tpot_ms": float(summ["mean_tpot_server_ms"]["median"]),
            "requests": req_med,
        }
    return out


def _evaluate_memory_and_spill(live_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Stage 1a: Evaluate RecurrentStateMemorySpec, RuntimeMemorySpec, GraphCaptureMemorySpec, MemorySpillRegime."""
    arch = ModelArch.from_hf_config(st.QWEN4_HF_CONFIG)
    qp = st._qwen4_quant_nvfp4_fp4kv()
    summ = derive_layer_params(arch, st.RTX5090D_GPU, qp)["summary"]
    draft_arch = ModelArch(
        hidden_size=2048,
        num_layers=5,
        num_q_heads=16,
        num_kv_heads=2,
        head_dim=128,
        vocab_size=248_320,
        intermediate_size=6144,
    )

    # Anchor RuntimeMemorySpec strictly on AR idle VRAM residual (zero fit to DFlash2 / mt=524K / mamba=21).
    ar_cfg = LIVE_CONFIGS[0]
    ar_rspec = RecurrentStateMemorySpec(
        total_slots=ar_cfg["mamba_slots"],
        slots_per_request=ar_cfg["slots_per_req"],
        max_running_requests=ar_cfg["admission_cap"],
    )
    ar_core = estimate_memory_budget(
        summ,
        st.RTX5090D_GPU,
        kv_total_tokens=ar_cfg["max_total_tokens"],
        recurrent_state_spec=ar_rspec,
        usable_memory_fraction_bps=9200,
    )
    ar_runtime_bytes = (
        int(live_map[ar_cfg["config_id"]]["idle_vram_mib"] * 1_048_576)
        - ar_core.total_required_bytes
    )
    rt_spec = RuntimeMemorySpec(fixed_runtime_bytes=ar_runtime_bytes)

    # Optional GraphCaptureMemorySpec estimate for DFlash2 delta (shown separately for transparency).
    dflash_c1_core = estimate_memory_budget(
        summ,
        st.RTX5090D_GPU,
        kv_total_tokens=262_144,
        recurrent_state_spec=RecurrentStateMemorySpec(
            total_slots=11,
            slots_per_request=5,
            max_running_requests=1,
            spec_draft_tokens=7,
            intermediate_state_factor=Fraction(8, 7),
        ),
        draft_memory=DraftMemorySpec(
            arch=draft_arch,
            quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16),
            weight_bytes=st.v03b.DFLASH2_SAFETENSORS_BYTES,
            kv_total_tokens=4416,
        ),
        runtime_memory=rt_spec,
        usable_memory_fraction_bps=9200,
    )
    dflash_graph_delta_bytes = max(
        0,
        int(live_map["dflash_c4096_cap1"]["idle_vram_mib"] * 1_048_576)
        - dflash_c1_core.total_required_bytes,
    )

    rows: list[dict[str, Any]] = []
    for meta in LIVE_CONFIGS:
        cid = meta["config_id"]
        live_idle = live_map[cid]["idle_vram_mib"]
        k = 7 if meta["spec_mode"] == "dflash2" else 0
        dm = None
        gcap = None
        if k > 0:
            dm = DraftMemorySpec(
                arch=draft_arch,
                quant=QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16),
                weight_bytes=st.v03b.DFLASH2_SAFETENSORS_BYTES,
                kv_total_tokens=meta["draft_kv_tokens"],
            )
            base_gcap = GraphCaptureMemorySpec(num_buckets=1, max_capture_tokens=8)
            base_gbytes = estimate_graph_capture_bytes(base_gcap, summ)["total_bytes"]
            gcap = GraphCaptureMemorySpec(
                num_buckets=1,
                max_capture_tokens=8,
                per_bucket_fixed_bytes=max(0, dflash_graph_delta_bytes - base_gbytes),
            )
        rspec = RecurrentStateMemorySpec(
            total_slots=meta["mamba_slots"],
            slots_per_request=meta["slots_per_req"],
            max_running_requests=meta["admission_cap"],
            spec_draft_tokens=k,
            intermediate_state_factor=Fraction(k + 1, k) if k > 0 else 1,
        )
        # Old baseline budget (no runtime spec, no intermediate SSM)
        mb_old = estimate_memory_budget(
            summ,
            st.RTX5090D_GPU,
            kv_total_tokens=meta["max_total_tokens"],
            recurrent_state_slots=meta["mamba_slots"],
            usable_memory_fraction_bps=9200,
            draft_memory=dm,
        )
        # Stage 1 with AR-only RuntimeMemorySpec (pure holdout for all 4 DFlash2 configs)
        mb_rt = estimate_memory_budget(
            summ,
            st.RTX5090D_GPU,
            kv_total_tokens=meta["max_total_tokens"],
            recurrent_state_spec=rspec,
            runtime_memory=rt_spec,
            usable_memory_fraction_bps=9200,
            draft_memory=dm,
        )
        # Stage 1 with AR RuntimeMemorySpec + DFlash2 cap=1 GraphCaptureMemorySpec (holdout for cap=2, cap=4, mt=524K)
        mb_rt_graph = estimate_memory_budget(
            summ,
            st.RTX5090D_GPU,
            kv_total_tokens=meta["max_total_tokens"],
            recurrent_state_spec=rspec,
            runtime_memory=rt_spec,
            graph_capture=gcap,
            usable_memory_fraction_bps=9200,
            draft_memory=dm,
        )
        spill_info = st.compute_spill_params_ext(
            meta["chunked_prefill_size"],
            meta["max_total_tokens"],
            meta["spec_mode"],
            st.PRIMARY_V_CAP_ALPHA,
        )
        regime = evaluate_memory_spill_regime(
            peak_reserved_bytes=round(float(spill_info["peak_reserved_mib"]) * 1_048_576),
            working_set_bytes=round(float(spill_info["working_set_delta_mib"]) * 1_048_576),
            soft_cap_bytes=round(float(spill_info["v_cap_mib"]) * 1_048_576),
            hard_cap_bytes=int(st.m2a.VRAM_TOTAL_MIB) * 1_048_576,
            allow_host_paging=True,
            steady_retention_bps=0,
        )
        old_mib = mb_old.total_required_bytes / 1_048_576
        rt_mib = mb_rt.total_required_bytes / 1_048_576
        rtg_mib = mb_rt_graph.total_required_bytes / 1_048_576
        rows.append(
            {
                "config_id": cid,
                "role": (
                    "ar_anchor"
                    if cid == "baseline_ar_mt262k_c2048_cap1"
                    else ("dflash_graph_anchor" if cid == "dflash_c4096_cap1" else "holdout")
                ),
                "req_cap": meta["admission_cap"],
                "eff_cap": mb_rt.effective_max_running_requests,
                "capped_by_recurrent_state": mb_rt.capped_by_recurrent_state,
                "cap_warnings": list(mb_rt.warnings),
                "omission_advisories_old": list(mb_old.advisories),
                "inter_ssm_pred_gib": round(mb_rt.intermediate_recurrent_bytes / (1024**3), 3),
                "inter_ssm_logged_gb": meta["logged_inter_ssm_gb"],
                "live_idle_mib": live_idle,
                "old_pred_mib": round(old_mib, 1),
                "old_err_pct": _signed_err_pct(old_mib, live_idle),
                "rt_only_pred_mib": round(rt_mib, 1),
                "rt_only_err_pct": _signed_err_pct(rt_mib, live_idle),
                "rt_graph_pred_mib": round(rtg_mib, 1),
                "rt_graph_err_pct": _signed_err_pct(rtg_mib, live_idle),
                "spill_risk_tier": regime.risk_tier,
                "f_cold": round(float(regime.cold_spill_fraction), 4),
                "f_steady": round(float(regime.steady_spill_fraction), 4),
                "spill_warnings": list(regime.warnings),
            }
        )
    return {
        "ar_runtime_anchor_mib": round(ar_runtime_bytes / 1_048_576, 1),
        "dflash_cap1_graph_delta_mib": round(dflash_graph_delta_bytes / 1_048_576, 1),
        "rows": rows,
    }


def _build_invariant_doc(
    cfg: dict[str, Any],
    *,
    inputs: list[dict[str, Any]],
    stage: str,
    slots_per_req: int = 1,
    mamba_slots: int = st.MAMBA_CACHE_SLOTS,
    max_prefill_tokens: int = 0,
    chunk_align_pages: bool = False,
    max_consecutive_prefill_steps: int = 0,
    shared_pcie_bus: bool = False,
    write_through_overhead_ns: int = 0,
    write_through_async: bool = True,
    ingress_fixed_cycles: int | None = None,
    ingress_cycles_per_token: int | None = None,
    mfu_scale: Fraction | None = None,
    mbu_scale: Fraction | None = None,
    routing_skew_bps: int = 0,
    spec_accept_weights: list[int] | None = None,
    spec_accept_by_prefix: dict[str, list[int]] | None = None,
    f_spill_override: Fraction | None = None,
    tag: str = "inv",
) -> tuple[dict[str, Any], dict[str, Any]]:
    doc, spill_info = st._build_calibrated_doc(
        cfg,
        inputs=inputs,
        spec_accept_weights=spec_accept_weights,
        wddm_spill_enabled=True,
        tag=f"{stage}:{tag}",
    )
    # Apply explicit spill fraction override (e.g. steady-state f_steady=0 vs cold f_cold)
    if f_spill_override is not None:
        bpt = round(f_spill_override * Fraction(st.m2a.B_MOE_W2_OUT_PER_TOK))
        doc["components"]["forward/wddm_spill"]["params"]["bytes_per_token"] = bpt
        spill_info["f_spill"] = round(float(f_spill_override), 4)
        spill_info["bytes_per_token"] = bpt

    # Recurrent state gate & pool
    doc["resources"]["mamba_pool"]["capacity"] = int(mamba_slots)
    doc["components"]["mamba_gate"]["params"]["slots_per_req"] = int(slots_per_req)

    # Batcher structural knobs (Invariant 3 & 4)
    sp = doc["components"]["sched"]["params"]
    if max_prefill_tokens > 0:
        sp["max_prefill_tokens"] = int(max_prefill_tokens)
    if chunk_align_pages:
        sp["chunk_align_pages"] = True
    if max_consecutive_prefill_steps > 0:
        sp["max_consecutive_prefill_steps"] = int(max_consecutive_prefill_steps)
    if spec_accept_by_prefix and cfg["spec_mode"] == "dflash2":
        sp["spec_accept_by_prefix"] = {k: list(v) for k, v in spec_accept_by_prefix.items()}

    # Shared physical PCIe bus contention + write-through overhead (Invariant 5)
    hc_p = doc["components"]["hicache"]["params"]
    hc_p["write_through_async"] = bool(write_through_async)
    if write_through_overhead_ns > 0:
        hc_p["write_through_overhead_ns"] = int(write_through_overhead_ns)
    if shared_pcie_bus:
        doc["resources"]["pcie_bus"] = {
            "kind": "flow",
            "capacity": SHARED_PCIE_BW_B_PER_NS,
            "unit": "B/ns",
        }
        doc["resources"].pop("pcie_h2d", None)
        doc["resources"].pop("pcie_d2h", None)
        doc["resources"].pop("wddm_spill_pcie", None)
        doc["components"]["hicache"]["bind"]["restore_link"] = "pcie_bus"
        doc["components"]["hicache"]["bind"]["evict_link"] = "pcie_bus"
        doc["components"]["forward/wddm_spill"]["bind"]["link"] = "pcie_bus"
        if "forward/ple_h2d" in doc["components"]:
            doc["components"]["forward/ple_h2d"]["bind"]["link"] = "pcie_bus"

    # Runtime ingress calibration (Stage 2 only)
    if ingress_fixed_cycles is not None:
        doc["components"]["ingress"]["params"]["fixed_cycles"] = int(ingress_fixed_cycles)
    if ingress_cycles_per_token is not None:
        doc["components"]["ingress"]["params"]["cycles_per_token"] = int(ingress_cycles_per_token)

    # Uniform runtime operator scaling (Stage 2 only)
    if mfu_scale is not None or mbu_scale is not None or routing_skew_bps > 0:
        for cname, comp in doc["components"].items():
            if not cname.startswith("forward/"):
                continue
            p = comp["params"]
            if mfu_scale is not None and "mfu_bps" in p:
                p["mfu_bps"] = max(1, min(10_000, round(Fraction(p["mfu_bps"]) * mfu_scale)))
            if mbu_scale is not None and "mbu_bps" in p:
                p["mbu_bps"] = max(1, min(10_000, round(Fraction(p["mbu_bps"]) * mbu_scale)))
        if routing_skew_bps > 0 and "forward/moe" in doc["components"]:
            doc["components"]["forward/moe"]["params"]["routing_skew_bps"] = int(routing_skew_bps)

    return doc, spill_info


def _run_two_phase(
    cfg: dict[str, Any],
    *,
    stage: str,
    check_simpy: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    reg = components()
    # Phase 1: resolve exact S0 completion timestamp
    d1, _ = _build_invariant_doc(
        cfg, inputs=st._make_inputs(None), stage=stage, tag=f"{cfg['config_id']}:p1", **kwargs
    )
    r1 = Model(d1).build(reg, scheduler=HeapScheduler).run()
    if r1.reason != "Completed":
        raise RuntimeError(f"phase1 failed for {stage}/{cfg['config_id']}: {r1.reason}")
    st1 = d1["components"]["sched"]["type"]
    sr1 = reg[st1].finish(r1.states["sched"], d1["components"]["sched"]["params"])
    t_s0_done_ns = int(-(-sr1["requests"]["S0_cold_128k"]["completed_ns"] // 1))

    # Phase 2: full 6-request wave anchored strictly at phase2_start_ns = t_s0_done_ns
    d2, spill_info = _build_invariant_doc(
        cfg, inputs=st._make_inputs(t_s0_done_ns), stage=stage, tag=cfg["config_id"], **kwargs
    )
    d2["metadata"]["phase2_start_ns"] = t_s0_done_ns
    d2["metadata"]["spill_info"] = spill_info
    model = Model(d2)
    artifacts = replay_with_artifacts(model, scheduler=HeapScheduler)
    if artifacts["result"].reason != "Completed":
        raise RuntimeError(
            f"phase2 failed for {stage}/{cfg['config_id']}: {artifacts['result'].reason}"
        )
    metrics = st._extract_workload_metrics(artifacts, cfg, d2)
    sched_rep = artifacts["report"]["actor_reports"]["sched"]
    metrics["spec_by_request"] = sched_rep.get("spec_by_request", {})
    metrics["audit_warnings"] = audit_model_invariants(d2)
    metrics["spill_info"] = spill_info
    if check_simpy:
        art_simpy = replay_with_artifacts(model, scheduler=SimPyScheduler)
        m_simpy = st._extract_workload_metrics(art_simpy, cfg, d2)
        metrics["simpy_parity"] = (
            art_simpy["result"].reason == "Completed"
            and art_simpy["result"].now == artifacts["result"].now
            and m_simpy["requests"] == metrics["requests"]
        )
        assert metrics["simpy_parity"], f"Heap != SimPy mismatch for {stage}/{cfg['config_id']}"
    return metrics


def _calibrate_ar_s0_scales(live_ar_s0: dict[str, Any]) -> dict[str, Any]:
    """Derive single uniform (mfu_scale, mbu_scale) strictly from isolated AR S0_cold_128k (cap=1)."""
    ar_meta = LIVE_CONFIGS[0]
    cfg = {
        "spec_mode": "ar",
        "chunked_prefill_size": ar_meta["chunked_prefill_size"],
        "admission_cap": ar_meta["admission_cap"],
        "max_total_tokens": ar_meta["max_total_tokens"],
    }
    base_kwargs = {
        "stage": "calib_probe",
        "slots_per_req": 1,
        "mamba_slots": ar_meta["mamba_slots"],
        "max_prefill_tokens": MAX_PREFILL_TOKENS,
        "chunk_align_pages": True,
        "shared_pcie_bus": True,
        "write_through_overhead_ns": WRITE_THROUGH_OVERHEAD_NS,
        "ingress_fixed_cycles": PRETOK_INGRESS_FIXED_CYCLES,
        "ingress_cycles_per_token": PRETOK_INGRESS_CYCLES_PER_TOK,
    }
    reg = components()
    d0, _ = _build_invariant_doc(
        cfg, inputs=st._make_inputs(None), tag="ar_s0_uncal", **base_kwargs
    )
    r0 = Model(d0).build(reg, scheduler=HeapScheduler).run()
    sr0 = reg[d0["components"]["sched"]["type"]].finish(
        r0.states["sched"], d0["components"]["sched"]["params"]
    )
    req0 = sr0["requests"]["S0_cold_128k"]
    uncal_ttft_ms = float(Fraction(req0["first_token_ns"] - req0["arrival_ns"])) / 1e6
    uncal_dec_ms = float(Fraction(req0["completed_ns"] - req0["first_token_ns"])) / 1e6

    live_ttft_ms = live_ar_s0["ttft_server_ms"]
    live_dec_ms = live_ar_s0["decode_client_ms"]

    # Coarse analytical ratio then 2-step fixed-point refinement (purely on AR S0_cold_128k).
    # Lower mfu_bps slows compute-bound prefill; lower mbu_bps slows memory-bound decode.
    mfu_scale = Fraction(round(uncal_ttft_ms * 10), round(live_ttft_ms * 10))
    mbu_scale = Fraction(round(uncal_dec_ms * 10), round(live_dec_ms * 10))
    fit_ttft_ms = uncal_ttft_ms
    fit_dec_ms = uncal_dec_ms
    for _ in range(3):
        dk, _ = _build_invariant_doc(
            cfg,
            inputs=st._make_inputs(None),
            tag="ar_s0_fit",
            mfu_scale=mfu_scale,
            mbu_scale=mbu_scale,
            **base_kwargs,
        )
        rk = Model(dk).build(reg, scheduler=HeapScheduler).run()
        srk = reg[dk["components"]["sched"]["type"]].finish(
            rk.states["sched"], dk["components"]["sched"]["params"]
        )
        reqk = srk["requests"]["S0_cold_128k"]
        fit_ttft_ms = float(Fraction(reqk["first_token_ns"] - reqk["arrival_ns"])) / 1e6
        fit_dec_ms = float(Fraction(reqk["completed_ns"] - reqk["first_token_ns"])) / 1e6
        mfu_scale = mfu_scale * Fraction(round(fit_ttft_ms * 10), round(live_ttft_ms * 10))
        mbu_scale = mbu_scale * Fraction(round(fit_dec_ms * 10), round(live_dec_ms * 10))

    return {
        "anchor": "baseline_ar_mt262k_c2048_cap1::S0_cold_128k (single-stream, cap=1, 0 concurrency)",
        "uncal_ttft_ms": round(uncal_ttft_ms, 2),
        "live_ttft_ms": round(live_ttft_ms, 2),
        "uncal_dec_ms": round(uncal_dec_ms, 2),
        "live_dec_ms": round(live_dec_ms, 2),
        "fit_ttft_ms": round(fit_ttft_ms, 2),
        "fit_dec_ms": round(fit_dec_ms, 2),
        "mfu_scale": f"{mfu_scale.limit_denominator(1000)}",
        "mbu_scale": f"{mbu_scale.limit_denominator(1000)}",
        "mfu_scale_float": round(float(mfu_scale), 4),
        "mbu_scale_float": round(float(mbu_scale), 4),
        "mfu_scale_frac": mfu_scale.limit_denominator(1000),
        "mbu_scale_frac": mbu_scale.limit_denominator(1000),
    }


def _score_row(meta: dict[str, Any], pred: dict[str, Any], live: dict[str, Any]) -> dict[str, Any]:
    return {
        "config_id": meta["config_id"],
        "eff_cap": meta["eff_cap"],
        "pred_full_ms": pred["full_makespan_ms"],
        "live_full_ms": live["full_makespan_ms"],
        "full_err_pct": _signed_err_pct(pred["full_makespan_ms"], live["full_makespan_ms"]),
        "pred_wave_ms": pred["wave_makespan_ms"],
        "live_wave_ms": live["wave_makespan_ms"],
        "wave_err_pct": _signed_err_pct(pred["wave_makespan_ms"], live["wave_makespan_ms"]),
        "pred_tpot_ms": pred["mean_tpot_ms"],
        "live_tpot_ms": live["mean_tpot_ms"],
        "tpot_err_pct": _signed_err_pct(pred["mean_tpot_ms"], live["mean_tpot_ms"]),
        "pred_cold_ttft_ms": pred["mean_cold_ttft_ms"],
        "live_cold_ttft_ms": live["mean_cold_ttft_ms"],
        "cold_ttft_err_pct": _signed_err_pct(pred["mean_cold_ttft_ms"], live["mean_cold_ttft_ms"]),
        "pred_warm_ttft_ms": pred["mean_warm_ttft_ms"],
        "live_warm_ttft_ms": live["mean_warm_ttft_ms"],
        "warm_ttft_err_pct": _signed_err_pct(pred["mean_warm_ttft_ms"], live["mean_warm_ttft_ms"]),
        "cold_16k_pred_tpot_ms": pred["requests"]["cold_16k"]["tpot_ms"],
        "cold_16k_live_tpot_ms": live["requests"]["cold_16k"]["tpot_server_ms"],
        "warm_c_pred_tpot_ms": pred["requests"]["warm_128k_c"]["tpot_ms"],
        "warm_c_live_tpot_ms": live["requests"]["warm_128k_c"]["tpot_server_ms"],
        "f_spill": pred.get("spill_info", {}).get("f_spill", 0.0),
        "simpy_parity": pred.get("simpy_parity"),
        "audit_codes": [w["code"] for w in pred.get("audit_warnings", [])],
    }


def _summarize_stage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "full_mape_pct": _mean_abs_err_pct(rows, "full_err_pct"),
        "wave_mape_pct": _mean_abs_err_pct(rows, "wave_err_pct"),
        "tpot_mape_pct": _mean_abs_err_pct(rows, "tpot_err_pct"),
        "cold_ttft_mape_pct": _mean_abs_err_pct(rows, "cold_ttft_err_pct"),
        "warm_ttft_mape_pct": _mean_abs_err_pct(rows, "warm_ttft_err_pct"),
        "full_kendall_tau": _kendall_tau(
            [r["pred_full_ms"] for r in rows], [r["live_full_ms"] for r in rows]
        ),
        "max_abs_full_err_pct": round(max(abs(r["full_err_pct"]) for r in rows), 2),
        "rows": rows,
    }


def run_ablation() -> dict[str, Any]:
    live_data = json.loads(LIVE_JSON.read_text(encoding="utf-8"))
    frozen_data = json.loads(FROZEN_JSON.read_text(encoding="utf-8"))
    live_map = _extract_live_summary(live_data)

    # Index frozen predictions by trial_id
    frozen_by_id: dict[str, dict[str, Any]] = {}
    s45 = frozen_data["step45_calibrated_and_sandbox"]
    for t in s45["trials"]:
        frozen_by_id[t["trial_id"]] = {"metrics": t["metrics"], "requests": t["requests"]}

    # ── Stage 0: Frozen Baseline ──
    stage0_rows = []
    for meta in LIVE_CONFIGS:
        cid = meta["config_id"]
        entry = frozen_by_id[meta["frozen_match_id"]]
        fm = entry["metrics"]
        fr = entry["requests"]
        lm = live_map[cid]
        stage0_rows.append(
            {
                "config_id": cid,
                "eff_cap": meta["eff_cap"],
                "pred_full_ms": fm["full_makespan_ms"],
                "live_full_ms": lm["full_makespan_ms"],
                "full_err_pct": _signed_err_pct(fm["full_makespan_ms"], lm["full_makespan_ms"]),
                "pred_wave_ms": fm["wave_makespan_ms"],
                "live_wave_ms": lm["wave_makespan_ms"],
                "wave_err_pct": _signed_err_pct(fm["wave_makespan_ms"], lm["wave_makespan_ms"]),
                "pred_tpot_ms": fm["mean_tpot_ms"],
                "live_tpot_ms": lm["mean_tpot_ms"],
                "tpot_err_pct": _signed_err_pct(fm["mean_tpot_ms"], lm["mean_tpot_ms"]),
                "pred_cold_ttft_ms": fm["mean_cold_ttft_ms"],
                "live_cold_ttft_ms": lm["mean_cold_ttft_ms"],
                "cold_ttft_err_pct": _signed_err_pct(
                    fm["mean_cold_ttft_ms"], lm["mean_cold_ttft_ms"]
                ),
                "pred_warm_ttft_ms": fm["mean_warm_ttft_ms"],
                "live_warm_ttft_ms": lm["mean_warm_ttft_ms"],
                "warm_ttft_err_pct": _signed_err_pct(
                    fm["mean_warm_ttft_ms"], lm["mean_warm_ttft_ms"]
                ),
                "cold_16k_pred_tpot_ms": fr["cold_16k"]["tpot_ms"],
                "cold_16k_live_tpot_ms": lm["requests"]["cold_16k"]["tpot_server_ms"],
                "warm_c_pred_tpot_ms": fr["warm_128k_c"]["tpot_ms"],
                "warm_c_live_tpot_ms": lm["requests"]["warm_128k_c"]["tpot_server_ms"],
            }
        )
    stage0 = _summarize_stage(stage0_rows)

    # ── Stage 1: Architecture-Only Fixes (Zero Operator / Ingress Recalibration) ──
    mem_audit = _evaluate_memory_and_spill(live_map)

    # Static audit comparison: unfixed baseline vs silently capped vs properly sized + shared bus
    probe_cfg_cap4 = {
        "spec_mode": "dflash2",
        "chunked_prefill_size": 8192,
        "admission_cap": 4,
        "max_total_tokens": 262_144,
    }
    doc_unfixed, _ = _build_invariant_doc(
        probe_cfg_cap4,
        inputs=st._make_inputs(0),
        stage="audit_unfixed",
        slots_per_req=1,
        mamba_slots=11,
    )
    doc_capped, _ = _build_invariant_doc(
        probe_cfg_cap4,
        inputs=st._make_inputs(0),
        stage="audit_capped",
        slots_per_req=5,
        mamba_slots=11,
    )
    doc_clean, _ = _build_invariant_doc(
        probe_cfg_cap4,
        inputs=st._make_inputs(0),
        stage="audit_clean",
        slots_per_req=5,
        mamba_slots=21,
        shared_pcie_bus=True,
        write_through_overhead_ns=WRITE_THROUGH_OVERHEAD_NS,
    )
    static_audits = {
        "unfixed_dflash_cap4_mamba11_slots1": audit_model_invariants(doc_unfixed),
        "capped_dflash_cap4_mamba11_slots5": audit_model_invariants(doc_capped),
        "clean_dflash_cap4_mamba21_shared_bus": audit_model_invariants(doc_clean),
    }

    # Stage 1 DES (steady f_steady=0 for warmed comparison; cold f_cold separately for mt=524K W0!)
    stage1_rows = []
    stage1_cold_w0 = None
    for meta in LIVE_CONFIGS:
        cid = meta["config_id"]
        cfg = {
            "config_id": cid,
            "spec_mode": meta["spec_mode"],
            "chunked_prefill_size": meta["chunked_prefill_size"],
            "admission_cap": meta["admission_cap"],
            "max_total_tokens": meta["max_total_tokens"],
        }
        is_trap = cid == "trap_dflash_mt524k_c8192_cap2"
        pred = _run_two_phase(
            cfg,
            stage="stage1",
            check_simpy=(cid == "dflash_c8192_cap4_mamba21"),
            slots_per_req=meta["slots_per_req"],
            mamba_slots=meta["mamba_slots"],
            max_prefill_tokens=MAX_PREFILL_TOKENS,
            chunk_align_pages=True,
            shared_pcie_bus=True,
            write_through_overhead_ns=WRITE_THROUGH_OVERHEAD_NS,
            f_spill_override=(Fraction(0) if is_trap else None),
        )
        stage1_rows.append(_score_row(meta, pred, live_map[cid]))
        if is_trap:
            pred_cold = _run_two_phase(
                cfg,
                stage="stage1_cold_w0",
                slots_per_req=meta["slots_per_req"],
                mamba_slots=meta["mamba_slots"],
                max_prefill_tokens=MAX_PREFILL_TOKENS,
                chunk_align_pages=True,
                shared_pcie_bus=True,
                write_through_overhead_ns=WRITE_THROUGH_OVERHEAD_NS,
                # Default compute_spill_params_ext uses f_cold
            )
            stage1_cold_w0 = {
                "config_id": cid,
                "pred_cold_full_ms": pred_cold["full_makespan_ms"],
                "live_w0_full_ms": live_map[cid]["w0_full_ms"],
                "cold_err_pct": _signed_err_pct(
                    pred_cold["full_makespan_ms"], live_map[cid]["w0_full_ms"]
                ),
                "f_cold": pred_cold["spill_info"]["f_spill"],
            }
    stage1 = _summarize_stage(stage1_rows)
    stage1["memory_and_spill"] = mem_audit
    stage1["static_audits"] = static_audits
    stage1["trap_mt524k_cold_w0"] = stage1_cold_w0

    # ── Stage 2a: Ingress + Single-Stream AR S0 Calibration (Global H_mid & H_high Envelopes) ──
    ar_calib = _calibrate_ar_s0_scales(
        live_map["baseline_ar_mt262k_c2048_cap1"]["requests"]["S0_cold_128k"]
    )
    mfu_s = ar_calib.pop("mfu_scale_frac")
    mbu_s = ar_calib.pop("mbu_scale_frac")

    def _run_stage2_suite(
        stage_tag: str,
        *,
        spec_weights: list[int] | None = None,
        spec_by_prefix: dict[str, list[int]] | None = None,
        max_consecutive_prefill_steps: int = 0,
        routing_skew_bps: int = 0,
        check_winner_simpy: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        rows = []
        cold_w0 = None
        spec_rep_sample: dict[str, Any] = {}
        for meta in LIVE_CONFIGS:
            cid = meta["config_id"]
            cfg = {
                "config_id": cid,
                "spec_mode": meta["spec_mode"],
                "chunked_prefill_size": meta["chunked_prefill_size"],
                "admission_cap": meta["admission_cap"],
                "max_total_tokens": meta["max_total_tokens"],
            }
            is_trap = cid == "trap_dflash_mt524k_c8192_cap2"
            common = {
                "slots_per_req": meta["slots_per_req"],
                "mamba_slots": meta["mamba_slots"],
                "max_prefill_tokens": MAX_PREFILL_TOKENS,
                "chunk_align_pages": True,
                "max_consecutive_prefill_steps": max_consecutive_prefill_steps,
                "shared_pcie_bus": True,
                "write_through_overhead_ns": WRITE_THROUGH_OVERHEAD_NS,
                "ingress_fixed_cycles": PRETOK_INGRESS_FIXED_CYCLES,
                "ingress_cycles_per_token": PRETOK_INGRESS_CYCLES_PER_TOK,
                "mfu_scale": mfu_s,
                "mbu_scale": mbu_s,
                "routing_skew_bps": routing_skew_bps,
                "spec_accept_weights": spec_weights,
                "spec_accept_by_prefix": spec_by_prefix,
            }
            pred = _run_two_phase(
                cfg,
                stage=stage_tag,
                check_simpy=(check_winner_simpy and cid == "dflash_c8192_cap4_mamba21"),
                f_spill_override=(Fraction(0) if is_trap else None),
                **common,
            )
            rows.append(_score_row(meta, pred, live_map[cid]))
            if cid == "dflash_c8192_cap4_mamba21":
                spec_rep_sample = pred.get("spec_by_request", {})
            if is_trap:
                pc = _run_two_phase(cfg, stage=f"{stage_tag}_cold_w0", **common)
                cold_w0 = {
                    "config_id": cid,
                    "pred_cold_full_ms": pc["full_makespan_ms"],
                    "live_w0_full_ms": live_map[cid]["w0_full_ms"],
                    "cold_err_pct": _signed_err_pct(
                        pc["full_makespan_ms"], live_map[cid]["w0_full_ms"]
                    ),
                    "f_cold": pc["spill_info"]["f_spill"],
                }
        return _summarize_stage(rows), cold_w0, spec_rep_sample

    s2a_mid, s2a_mid_w0, _ = _run_stage2_suite("stage2a_mid", spec_weights=st.MID_SPEC_WEIGHTS)
    s2a_mid["trap_mt524k_cold_w0"] = s2a_mid_w0
    s2a_high, s2a_high_w0, _ = _run_stage2_suite("stage2a_high", spec_weights=st.HIGH_SPEC_WEIGHTS)
    s2a_high["trap_mt524k_cold_w0"] = s2a_high_w0

    # ── Stage 2b: Heterogeneous spec_accept_by_prefix anchored STRICTLY on dflash_c4096_cap1 (cap=1) ──
    c1_reqs = live_map["dflash_c4096_cap1"]["requests"]
    cold_mean = statistics.mean(
        [
            c1_reqs["S0_cold_128k"]["spec_accept_length"],
            c1_reqs["cold_64k"]["spec_accept_length"],
            c1_reqs["cold_16k"]["spec_accept_length"],
        ]
    )
    warm_ab_mean = statistics.mean(
        [c1_reqs["warm_128k_a"]["spec_accept_length"], c1_reqs["warm_128k_b"]["spec_accept_length"]]
    )
    warm_c_mean = float(c1_reqs["warm_128k_c"]["spec_accept_length"])
    prefix_accept_map = {
        "": _weights_for_mean(cold_mean),
        "cold64k#1024": _weights_for_mean(float(c1_reqs["cold_64k"]["spec_accept_length"])),
        "cold16k#256": _weights_for_mean(float(c1_reqs["cold_16k"]["spec_accept_length"])),
        "repo128k#2048": _weights_for_mean(warm_ab_mean),
        "repo128k#2048/c#64": _weights_for_mean(warm_c_mean),
    }

    s2b, s2b_w0, s2b_spec_rep = _run_stage2_suite(
        "stage2b_prefix",
        spec_weights=_weights_for_mean(cold_mean),
        spec_by_prefix=prefix_accept_map,
        check_winner_simpy=True,
    )
    s2b["trap_mt524k_cold_w0"] = s2b_w0
    s2b["spec_by_request_winner"] = s2b_spec_rep
    s2b["prefix_anchor_source"] = (
        "dflash_c4096_cap1 (cap=1 ONLY; cap=2, cap=4, trap_mt524k are strict holdouts)"
    )
    s2b["prefix_regime_means"] = {
        "cold_default": round(cold_mean, 3),
        "cold64k#1024": c1_reqs["cold_64k"]["spec_accept_length"],
        "cold16k#256": c1_reqs["cold_16k"]["spec_accept_length"],
        "repo128k#2048": round(warm_ab_mean, 3),
        "repo128k#2048/c#64": warm_c_mean,
    }

    # Ablation check: decode stall guard max_consecutive_prefill_steps=1 on top of Stage 2b
    s2b_stall_guard, _, _ = _run_stage2_suite(
        "stage2b_stall1",
        spec_weights=_weights_for_mean(cold_mean),
        spec_by_prefix=prefix_accept_map,
        max_consecutive_prefill_steps=1,
    )

    # Check holdout-only (cap=2, cap=4, trap_mt524k) TPOT/Full/Wave MAPE
    holdout_ids = {
        "dflash_c8192_cap4",
        "trap_dflash_mt524k_c8192_cap2",
        "dflash_c8192_cap4_mamba21",
    }

    def _holdout_mape(stage_dict: dict[str, Any]) -> dict[str, float]:
        sub = [r for r in stage_dict["rows"] if r["config_id"] in holdout_ids]
        return {
            "full_mape_pct": _mean_abs_err_pct(sub, "full_err_pct"),
            "wave_mape_pct": _mean_abs_err_pct(sub, "wave_err_pct"),
            "tpot_mape_pct": _mean_abs_err_pct(sub, "tpot_err_pct"),
        }

    result = {
        "study_id": "longctx-invariants-ablation",
        "calibration_anchors": {
            "ingress": {
                "fixed_cycles": PRETOK_INGRESS_FIXED_CYCLES,
                "cycles_per_token": PRETOK_INGRESS_CYCLES_PER_TOK,
                "source": "pre-tokenized HTTP client-server TTFT gap (16K=3.7ms, 64K=9.3ms, 128K=15.7ms)",
            },
            "operators": ar_calib,
            "runtime_memory": {
                "ar_runtime_anchor_mib": mem_audit["ar_runtime_anchor_mib"],
                "dflash_cap1_graph_delta_mib": mem_audit["dflash_cap1_graph_delta_mib"],
            },
            "prefix_acceptance": s2b["prefix_anchor_source"],
            "holdout_configs": sorted(holdout_ids),
        },
        "stage0_frozen_baseline": stage0,
        "stage1_arch_only": stage1,
        "stage2a_global_h_mid": s2a_mid,
        "stage2a_global_h_high": s2a_high,
        "stage2b_hetero_prefix": s2b,
        "stage2b_stall_guard_m1": s2b_stall_guard,
        "holdout_summary": {
            "stage0": _holdout_mape(stage0),
            "stage1": _holdout_mape(stage1),
            "stage2a_h_mid": _holdout_mape(s2a_mid),
            "stage2a_h_high": _holdout_mape(s2a_high),
            "stage2b_prefix": _holdout_mape(s2b),
            "stage2b_stall_m1": _holdout_mape(s2b_stall_guard),
        },
    }
    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    res = run_ablation()
    print("=== STAGE SUMMARY (ALL 5 CONFIGS) ===")
    for k in (
        "stage0_frozen_baseline",
        "stage1_arch_only",
        "stage2a_global_h_mid",
        "stage2a_global_h_high",
        "stage2b_hetero_prefix",
        "stage2b_stall_guard_m1",
    ):
        s = res[k]
        print(
            f"{k:26s} full_MAPE={s['full_mape_pct']:5.2f}%  wave_MAPE={s['wave_mape_pct']:5.2f}%  "
            f"tpot_MAPE={s['tpot_mape_pct']:5.2f}%  tau={s['full_kendall_tau']:.2f}  max|full|={s['max_abs_full_err_pct']:5.2f}%"
        )
    print("\n=== HOLDOUT SUMMARY (cap=2, cap=4, trap_mt524k ONLY) ===")
    for k, v in res["holdout_summary"].items():
        print(
            f"  {k:20s} full={v['full_mape_pct']:5.2f}% wave={v['wave_mape_pct']:5.2f}% tpot={v['tpot_mape_pct']:5.2f}%"
        )
    print("\n=== AR S0 CALIBRATION ===")
    print(json.dumps(res["calibration_anchors"]["operators"], indent=2))
    print("\n=== MEMORY & SPILL (STAGE 1a) ===")
    for r in res["stage1_arch_only"]["memory_and_spill"]["rows"]:
        print(
            f"  {r['config_id']:30s} eff={r['eff_cap']} cap={r['capped_by_recurrent_state']!s:5s} "
            f"ssm={r['inter_ssm_pred_gib']:.3f}/{r['inter_ssm_logged_gb']:.2f} "
            f"old={r['old_err_pct']:+6.2f}% rt={r['rt_only_err_pct']:+6.2f}% rtg={r['rt_graph_err_pct']:+6.2f}% "
            f"tier={r['spill_risk_tier']}"
        )
    print("\n=== STATIC AUDITS ===")
    for k, v in res["stage1_arch_only"]["static_audits"].items():
        print(f"  {k}: {[(w['code'], w['severity']) for w in v]}")
    print("\n=== TRAP MT524K COLD W0 ===")
    for k in (
        "stage1_arch_only",
        "stage2a_global_h_mid",
        "stage2a_global_h_high",
        "stage2b_hetero_prefix",
    ):
        print(f"  {k}: {res[k]['trap_mt524k_cold_w0']}")
    print("\n=== SIMPY PARITY ===")
    print(
        "  stage1 winner:",
        next(
            r["simpy_parity"]
            for r in res["stage1_arch_only"]["rows"]
            if r["config_id"] == "dflash_c8192_cap4_mamba21"
        ),
    )
    print(
        "  stage2b winner:",
        next(
            r["simpy_parity"]
            for r in res["stage2b_hetero_prefix"]["rows"]
            if r["config_id"] == "dflash_c8192_cap4_mamba21"
        ),
    )
    print("\n=== STAGE 2b ROWS ===")
    for r in res["stage2b_hetero_prefix"]["rows"]:
        print(
            f"  {r['config_id']:30s} full={r['pred_full_ms']:7.1f}/{r['live_full_ms']:7.1f} ({r['full_err_pct']:+6.2f}%) "
            f"wave={r['pred_wave_ms']:6.1f}/{r['live_wave_ms']:6.1f} ({r['wave_err_pct']:+6.2f}%) "
            f"tpot={r['pred_tpot_ms']:.3f}/{r['live_tpot_ms']:.3f} ({r['tpot_err_pct']:+6.2f}%) "
            f"c16k_tpot={r['cold_16k_pred_tpot_ms']:.2f}/{r['cold_16k_live_tpot_ms']:.2f}"
        )


if __name__ == "__main__":
    main()
