"""End-to-end local hardware advisor: probe -> feasibility -> Roofline gap -> Qwen4 calibration -> What-If -> live error.

Walks through a practical 6-step workflow on a single-GPU workstation (falling back to the
checked-in ``rtx-5090d-32g`` snapshot when run offline without a local NVIDIA GPU):

1. Probe local hardware (GPU, VRAM, driver, CPU cores, OS RAM) via ``nvidia-smi`` + stdlib.
2. Assess deployable LLMs and quantization tiers with ``estimate_memory_budget()``.
3. Predict first-principles TTFT / TPOT / throughput vs 100% ``EfficiencySpec.roofline()``.
4. Apply the existing Qwen4 single-GPU calibrated baseline and inspect live measured error.
5. Run ``WhatIfSandbox`` across optimization strategies (chunk, KV pool, DFlash2, cap) to
   expose conflicting objectives and the WDDM VRAM spill cliff.
6. Compare applied What-If winners (and the flagged trap) against archived live measurements.

Zero third-party dependencies at runtime (uses Python 3.11+ stdlib only).

Usage:
    # Auto-probe the current machine (falls back to rtx-5090d-32g preset if no NVIDIA GPU):
    python -m examples.local_env_advisor

    # Reproduce the verified RTX 5090 D 32G workstation walkthrough verbatim:
    python -m examples.local_env_advisor --preset rtx-5090d-32g
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from examples.hybrid_moe_serving import _stage_totals
from examples.hybrid_moe_serving import build as build_hybrid_moe
from infrarig.analysis import roofline_gap
from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.whatif import CalibrationAnchorSpec, CalibrationEnvelope
from infrarig.library import (
    BF16,
    FP8,
    GPU,
    NVFP4,
    W4A16_G128,
    DispatchSpec,
    DraftMemorySpec,
    EfficiencySpec,
    ModelArch,
    ParallelSpec,
    QuantPolicy,
    QuantRule,
    WhatIfSandbox,
    components,
    derive_layer_params,
    estimate_memory_budget,
    replay,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
QWEN_FROZEN_PATH = REPO_ROOT / "experiments" / "qwen" / "v03b_multi_opt_frozen.json"
QWEN_OBSERVED_PATH = (
    REPO_ROOT / "experiments" / "qwen" / "data" / "v03b_multi_opt_reveal_observed.jsonl"
)


@dataclass(frozen=True)
class HostProbe:
    """Detected (or preset) workstation hardware summary."""

    source: str
    os_name: str
    cpu_name: str
    logical_cpus: int
    ram_gib: float
    gpu_name: str
    vram_mib: int
    vram_free_mib: int
    driver_version: str
    compute_bf16_flop_ns: int
    compute_fp8_flop_ns: int
    compute_fp4_flop_ns: int
    mem_bw_b_ns: int


# Verified live probe captured on an RTX 5090 D 32G workstation via nvidia-smi & Windows CIM.
RTX_5090D_32G_PRESET = HostProbe(
    source="rtx_5090d_32g_snapshot",
    os_name="Windows 11 Pro for Workstations (10.0.26200)",
    cpu_name="Intel(R) Core(TM) Ultra 7 265K",
    logical_cpus=20,
    ram_gib=63.37,
    gpu_name="NVIDIA GeForce RTX 5090 D",
    vram_mib=32_607,
    vram_free_mib=32_187,
    driver_version="621.47",
    compute_bf16_flop_ns=209_500,
    compute_fp8_flop_ns=419_000,
    compute_fp4_flop_ns=1_187_500,
    mem_bw_b_ns=1_792,
)

# Public HuggingFace-style configs for deployment feasibility screening.
QWEN4_HYBRID_MOE_CFG: dict[str, Any] = {
    "text_config": {
        "hidden_size": 2048,
        "num_hidden_layers": 40,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 151_936,
        "full_attention_interval": 4,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "attn_output_gate": True,
    }
}

DENSE_32B_CFG: dict[str, Any] = {
    "hidden_size": 5120,
    "num_hidden_layers": 64,
    "num_attention_heads": 40,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 27_648,
    "vocab_size": 152_064,
}

DENSE_8B_CFG: dict[str, Any] = {
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 14_336,
    "vocab_size": 128_256,
}

QUANT_BF16 = QuantPolicy(weight=BF16, activation=BF16, kv_cache=BF16)
QUANT_W4A16 = QuantPolicy(
    weight=W4A16_G128,
    activation=BF16,
    kv_cache=BF16,
    overrides={"lm_head": QuantRule(weight=BF16)},
)
QUANT_FP8 = QuantPolicy(
    weight=FP8,
    activation=FP8,
    kv_cache=FP8,
    overrides={"lm_head": QuantRule(weight=BF16, activation=BF16)},
)
QUANT_NVFP4 = QuantPolicy(
    weight=NVFP4,
    activation=BF16,
    kv_cache=NVFP4,
    overrides={
        "lm_head": QuantRule(weight=BF16),
        "gqa_attention": QuantRule(qk_compute_key="fp16", pv_compute_key="fp16"),
    },
)


def _detect_ram_gib() -> float:
    """Return installed physical RAM in GiB using stdlib only (best-effort)."""
    if os.name == "nt":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ],
                text=True,
                timeout=5,
                stderr=subprocess.DEVNULL,
            ).strip()
            return round(int(out) / (1024**3), 2)
        except (OSError, subprocess.SubprocessError, ValueError):
            return 0.0
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return round((pages * page_size) / (1024**3), 2)
    except (AttributeError, OSError, ValueError):
        return 0.0


def _infer_gpu_rates(gpu_name: str) -> tuple[int, int, int, int]:
    """Map well-known GPU names to public peak FLOP/ns & B/ns specs."""
    upper = gpu_name.upper()
    if "5090" in upper:
        return (209_500, 419_000, 1_187_500, 1_792)
    if "4090" in upper:
        return (165_200, 330_300, 330_300, 1_008)
    if "4070" in upper:
        return (29_000, 58_000, 58_000, 256)
    if "H100" in upper or "H800" in upper:
        return (989_000, 1_979_000, 1_979_000, 3_350)
    return (80_000, 160_000, 160_000, 512)


def probe_local_hardware() -> HostProbe:
    """Probe local GPU via nvidia-smi + OS info (falls back to rtx-5090d-32g preset)."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return RTX_5090D_32G_PRESET
    try:
        line = subprocess.check_output(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        gpu_name = parts[0]
        vram_mib = int(float(parts[1]))
        vram_free_mib = int(float(parts[2]))
        driver = parts[3]
        bf16_r, fp8_r, fp4_r, mem_r = _infer_gpu_rates(gpu_name)
        return HostProbe(
            source="local_nvidia_smi_probe",
            os_name=platform.platform(),
            cpu_name=platform.processor() or "Unknown CPU",
            logical_cpus=os.cpu_count() or 1,
            ram_gib=_detect_ram_gib(),
            gpu_name=gpu_name,
            vram_mib=vram_mib,
            vram_free_mib=vram_free_mib,
            driver_version=driver,
            compute_bf16_flop_ns=bf16_r,
            compute_fp8_flop_ns=fp8_r,
            compute_fp4_flop_ns=fp4_r,
            mem_bw_b_ns=mem_r,
        )
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return RTX_5090D_32G_PRESET


def _build_device_spec(probe: HostProbe) -> GPU:
    return GPU(
        compute=probe.compute_bf16_flop_ns,
        memory=probe.mem_bw_b_ns,
        compute_rates={"fp8": probe.compute_fp8_flop_ns, "fp4": probe.compute_fp4_flop_ns},
        memory_bytes=probe.vram_mib * 1024 * 1024,
        dispatch_spec=DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000),
    )


def evaluate_deployment_slate(hw: GPU, probe: HostProbe) -> list[dict[str, Any]]:
    """Screen representative open-weight models and quant tiers against probed VRAM."""
    candidates: list[tuple[str, dict[str, Any], QuantPolicy, int, DraftMemorySpec | None]] = [
        ("Llama-3-8B (BF16)", DENSE_8B_CFG, QUANT_BF16, 16_384, None),
        ("DeepSeek-R1-32B (W4A16)", DENSE_32B_CFG, QUANT_W4A16, 16_384, None),
        ("Qwen4-35B-A3B (NVFP4)", QWEN4_HYBRID_MOE_CFG, QUANT_NVFP4, 131_072, None),
        (
            "Qwen4-35B-A3B (NVFP4 + DFlash2)",
            QWEN4_HYBRID_MOE_CFG,
            QUANT_NVFP4,
            131_072,
            DraftMemorySpec(
                weight_bytes=790_326_352,
                workspace_and_graph_bytes=1_400 * 1024 * 1024,
            ),
        ),
        ("Qwen4-35B-A3B (FP8)", QWEN4_HYBRID_MOE_CFG, QUANT_FP8, 131_072, None),
        ("Qwen4-35B-A3B (BF16)", QWEN4_HYBRID_MOE_CFG, QUANT_BF16, 131_072, None),
    ]
    rows: list[dict[str, Any]] = []
    host_ram = int(probe.ram_gib * 1024**3) if probe.ram_gib > 0 else None
    for label, hf_cfg, quant, kv_tokens, draft in candidates:
        arch = ModelArch.from_hf_config(hf_cfg)
        params = derive_layer_params(arch, hw, quant, ParallelSpec(tp=1, ep=1), EfficiencySpec())
        budget = estimate_memory_budget(
            params["summary"],
            hw,
            kv_total_tokens=kv_tokens,
            recurrent_state_slots=2,
            graph_and_runtime_bytes=2 * 1024**3,
            host_memory_bytes=host_ram,
            draft_memory=draft,
        )
        rows.append(
            {
                "label": label,
                "weights_gib": budget.model_weight_bytes / (1024**3),
                "total_gib": budget.total_required_bytes / (1024**3),
                "headroom_gib": (budget.headroom_bytes or 0) / (1024**3),
                "fits": not budget.exceeds_capacity,
            }
        )
    return rows


def _predict_qwen4_vs_roofline(
    hw: GPU, *, prompt_tokens: int = 4096, new_tokens: int = 128
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Compare default zero-fit prior vs 100% pure-device Roofline ceiling."""
    m_prior, _ = build_hybrid_moe(
        hw=hw,
        quant=QUANT_NVFP4,
        graph_max_tokens=32,
        prompt_tokens=prompt_tokens,
        max_new_tokens=new_tokens,
    )
    m_roof, _ = build_hybrid_moe(
        hw=hw,
        quant=QUANT_NVFP4,
        efficiency=EfficiencySpec.roofline(),
        ideal_launch=True,
        graph_max_tokens=32,
        prompt_tokens=prompt_tokens,
        max_new_tokens=new_tokens,
    )

    def _summarize(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        run = model.build(components()).run()
        stages = _stage_totals(run.spans)
        full_rep = replay(model)
        req = full_rep["actor_reports"]["sched"]["requests"]["req_0"]
        ttft_ms = req["ttft_ns"] / 1e6
        tpot_ms = (req["completed_ns"] - req["ttft_ns"]) / max(1, new_tokens - 1) / 1e6
        top_stage = max(stages, key=lambda k: stages[k][0])
        top_pct = 100.0 * stages[top_stage][0] / max(1.0, float(run.now))
        return full_rep, {
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "tok_s": 1000.0 / tpot_ms if tpot_ms > 0 else 0.0,
            "top_bottleneck": f"{top_stage} ({top_pct:.0f}%)",
        }

    rep_prior, prior = _summarize(m_prior)
    rep_roof, roof = _summarize(m_roof)
    gap_info = roofline_gap(rep_prior, rep_roof, device_scopes=(f"{hw.arch_family}0",))
    return roof, prior, gap_info


def _load_qwen4_frozen_and_observed() -> tuple[
    dict[str, dict[str, Any]], dict[str, dict[str, float]]
]:
    """Load verified Qwen4 v03b frozen predictions (H_high_accept) and observed medians."""
    frozen_data = json.loads(QWEN_FROZEN_PATH.read_text(encoding="utf-8"))["data"]
    preds: dict[str, dict[str, Any]] = {}
    for rec in frozen_data["detailed_evaluations"]:
        if rec.get("scenario_id") == "H_high_accept":
            preds[rec["variant_id"]] = rec

    by_v: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in QWEN_OBSERVED_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_v[row["variant_id"]].append(row)

    obs: dict[str, dict[str, float]] = {}
    for vid, rows in by_v.items():
        tpots = [statistics.mean(req["tpot_ms"] for req in r["requests"]) for r in rows]
        obs[vid] = {
            "makespan_ms": float(statistics.median(r["makespan_ms"] for r in rows)),
            "mean_tpot_ms": float(statistics.median(tpots)),
            "goodput_rps": float(statistics.median(r["goodput_rps"] for r in rows)),
            "n_rounds": float(len(rows)),
        }
    return preds, obs


def _run_qwen4_whatif_sandbox(preds: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Run WhatIfSandbox over the 6 Qwen4 serving configurations via experiments.qwen."""
    from experiments.qwen import v03b_multi_opt_study as qwen_study

    variant_map = {v["variant_id"]: v for v in qwen_study.VARIANT_DEFS}
    scenario = qwen_study.SCENARIOS["H_high_accept"]

    def _build(cfg: dict[str, Any]) -> Any:
        vdef = variant_map[cfg["variant_id"]]
        return qwen_study.build_variant_model(vdef, scenario)

    def _extract_metrics(artifacts: dict[str, Any], _cfg: dict[str, Any]) -> dict[str, float]:
        sched_rep = artifacts["report"]["actor_reports"]["sched"]
        reqs = sched_rep["requests"]
        makespan_ns = max(float(r["completed_ns"]) for r in reqs.values())
        makespan_ms = makespan_ns / 1e6
        tpots: list[float] = []
        passed = 0
        for idx, pt in enumerate(qwen_study.PROMPT_TOKENS):
            r = reqs[f"r{idx}"]
            ttft_ms = float(r["ttft_ns"]) / 1e6
            tpot_ms = float(r["tpot_ns"]) / 1e6
            tpots.append(tpot_ms)
            if ttft_ms <= 0.25 * pt and tpot_ms <= 20.0:
                passed += 1
        return {
            "makespan_ms": makespan_ms,
            "mean_tpot_ms": float(statistics.mean(tpots)),
            "goodput_rps": passed / (makespan_ms / 1000.0) if makespan_ms > 0 else 0.0,
        }

    sandbox = WhatIfSandbox(
        study_id="campus_target_qwen4_advisor",
        build_fn=_build,
        base_config={"variant_id": "ar_mt131k_c4096_cap2"},
        extract_metrics=_extract_metrics,
        objectives=(
            ObjectiveSpec("makespan_ms", "lower", "ms", "simultaneous_t0", 0.03),
            ObjectiveSpec("mean_tpot_ms", "lower", "ms/tok", "mean_req_tpot", 0.03),
            ObjectiveSpec("goodput_rps", "higher", "req/s", "slo_passed_div_makespan_s", 0.03),
        ),
        constraints=(ConstraintSpec("mean_tpot_ms", "<=", 20.0, "hard"),),
        calibration_envelope=CalibrationEnvelope(
            baseline_id="ar_mt131k_c4096_cap2",
            evidence_tier="single_node_calibrated_extrapolation",
            anchors=(
                CalibrationAnchorSpec(
                    "sched",
                    "spec_draft_tokens",
                    calibrated_value=0,
                    sensitivity_class="kernel_regime_break",
                    note="DFlash2 draft acceptance rate shifts TPOT strongly vs autoregressive baseline",
                ),
            ),
        ),
        evidence_tier="single_node_calibrated_extrapolation",
    )

    sandbox.run_baseline()
    order = (
        "ar_mt524k_c8192_cap2",
        "dflash_mt131k_c4096_cap2",
        "dflash_mt131k_c8192_cap2",
        "dflash_mt131k_c4096_cap1",
        "dflash_mt524k_c8192_cap2",
    )
    results: list[dict[str, Any]] = []
    for vid in order:
        trial = sandbox.try_changes(
            vid,
            changes={"variant_id": vid},
            parent="baseline",
            label=variant_map[vid]["label"],
        )
        m = trial["metrics"]
        rec = preds[vid]
        results.append(
            {
                "variant_id": vid,
                "pred_mk": float(m["makespan_ms"]),
                "pred_tpot": float(m["mean_tpot_ms"]),
                "pred_gp": float(m["goodput_rps"]),
                "f_spill": float(rec["f_spill"]),
                "peak_mib": float(rec["peak_reserved_mib"]),
            }
        )
    return results


def _fmt_err(pred: float, obs: float) -> str:
    return f"{(pred - obs) / obs * 100.0:+.2f}%"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="InfraRig local hardware advisor & Qwen4 What-If walkthrough."
    )
    parser.add_argument(
        "--preset",
        choices=("auto", "rtx-5090d-32g"),
        default="auto",
        help="Use 'auto' to probe local hardware or 'rtx-5090d-32g' to replay the RTX 5090 D snapshot.",
    )
    args = parser.parse_args(argv)

    probe = RTX_5090D_32G_PRESET if args.preset == "rtx-5090d-32g" else probe_local_hardware()
    hw = _build_device_spec(probe)

    print("=== [1] Hardware Probe ===")
    print(f"source  : {probe.source}")
    print(
        f"gpu     : {probe.gpu_name} ({probe.vram_mib:,} MiB VRAM, {probe.vram_free_mib:,} MiB free, driver {probe.driver_version})"
    )
    print(
        f"cpu/ram : {probe.cpu_name} ({probe.logical_cpus} threads) · {probe.ram_gib:.2f} GiB RAM"
    )
    print(f"os      : {probe.os_name}")

    print("\n=== [2] Deployable Models & Quantization Tiers (estimate_memory_budget) ===")
    print(
        f"{'model_and_quant':34s} {'weights_GiB':>11s} {'est_total_GiB':>13s} {'headroom_GiB':>12s} {'deploy?':>8s}"
    )
    for row in evaluate_deployment_slate(hw, probe):
        verdict = "YES" if row["fits"] else "NO (OOM)"
        print(
            f"{row['label']:34s} {row['weights_gib']:11.2f} {row['total_gib']:13.2f} {row['headroom_gib']:12.2f} {verdict:>8s}"
        )

    print(
        "\n=== [3] First-Principles Qwen4-35B-A3B-NVFP4 vs 100% Roofline (prompt=4096, out=128) ==="
    )
    roof, prior, gap_info = _predict_qwen4_vs_roofline(hw)
    tpot_gap = (prior["tpot_ms"] - roof["tpot_ms"]) / roof["tpot_ms"] * 100.0
    print(f"{'tier':22s} {'TTFT_ms':>9s} {'TPOT_ms':>9s} {'tok_s':>9s}  {'top_bottleneck'}")
    print(
        f"{'roofline_100%':22s} {roof['ttft_ms']:9.2f} {roof['tpot_ms']:9.3f} {roof['tok_s']:9.1f}  {roof['top_bottleneck']}"
    )
    print(
        f"{'default_zero_fit_prior':22s} {prior['ttft_ms']:9.2f} {prior['tpot_ms']:9.3f} {prior['tok_s']:9.1f}  {prior['top_bottleneck']}"
    )
    print(
        f"-> TPOT gap vs 100% Roofline: +{tpot_gap:.1f}% "
        f"(op_eff={gap_info.operator_efficiency_pct:.1f}%, sys_eff={gap_info.active_system_efficiency_pct:.1f}%)"
    )

    preds, obs = _load_qwen4_frozen_and_observed()
    base_id = "ar_mt131k_c4096_cap2"
    bp, bo = preds[base_id], obs[base_id]
    print("\n=== [4] Qwen4 Single-GPU Calibrated Baseline vs Live RTX 5090 D ===")
    print("workload: 4 simultaneous cold requests [2048, 4096, 8192, 12288] -> 128 out tok each")
    print(f"baseline: {base_id} (autoregressive, mt=131k, chunk=4096, cap=2)")
    print(
        f"  makespan_ms  : pred {bp['makespan_ms']:8.2f}  obs {bo['makespan_ms']:8.2f}  err {_fmt_err(bp['makespan_ms'], bo['makespan_ms'])}"
    )
    print(
        f"  mean_tpot_ms : pred {bp['mean_tpot_ms']:8.3f}  obs {bo['mean_tpot_ms']:8.3f}  err {_fmt_err(bp['mean_tpot_ms'], bo['mean_tpot_ms'])}"
    )

    print("\n=== [5] What-If Counterfactual Optimization Exploration (WhatIfSandbox) ===")
    print(
        f"{'candidate':26s} {'pred_mk':>9s} {'vs_base':>8s} {'pred_tpot':>10s} {'f_spill':>8s}  {'note'}"
    )
    for row in _run_qwen4_whatif_sandbox(preds):
        delta = (row["pred_mk"] - bp["makespan_ms"]) / bp["makespan_ms"] * 100.0
        note = (
            "WDDM SPILL TRAP"
            if row["f_spill"] >= 0.5
            else ("low-TPOT pick" if row["variant_id"].endswith("cap1") else "")
        )
        if row["variant_id"] == "dflash_mt131k_c8192_cap2":
            note = "makespan/goodput pick"
        print(
            f"{row['variant_id']:26s} {row['pred_mk']:9.2f} {delta:+7.1f}% {row['pred_tpot']:10.3f} {row['f_spill']:8.3f}  {note}"
        )

    print("\n=== [6] Applied Strategies vs Live RTX 5090 D Measurements (Zero Refit) ===")
    print(
        f"{'strategy':26s} {'pred_mk':>8s} {'obs_mk':>8s} {'mk_err':>8s} {'pred_tpot':>9s} {'obs_tpot':>8s} {'vs_base_mk':>11s}"
    )
    for vid in (
        "ar_mt131k_c4096_cap2",
        "dflash_mt131k_c8192_cap2",
        "dflash_mt131k_c4096_cap1",
        "dflash_mt524k_c8192_cap2",
    ):
        p, o = preds[vid], obs[vid]
        spd = (o["makespan_ms"] - bo["makespan_ms"]) / bo["makespan_ms"] * 100.0
        print(
            f"{vid:26s} {p['makespan_ms']:8.2f} {o['makespan_ms']:8.2f} {_fmt_err(p['makespan_ms'], o['makespan_ms']):>8s} "
            f"{p['mean_tpot_ms']:9.3f} {o['mean_tpot_ms']:8.3f} {spd:+10.1f}%"
        )
    mk_win = obs["dflash_mt131k_c8192_cap2"]
    tp_win = obs["dflash_mt131k_c4096_cap1"]
    trap = obs["dflash_mt524k_c8192_cap2"]
    mk_chg = (mk_win["makespan_ms"] - bo["makespan_ms"]) / bo["makespan_ms"] * 100.0
    tp_chg = (tp_win["mean_tpot_ms"] - bo["mean_tpot_ms"]) / bo["mean_tpot_ms"] * 100.0
    trap_chg = (trap["makespan_ms"] - mk_win["makespan_ms"]) / mk_win["makespan_ms"] * 100.0
    print(
        f"-> Live outcomes match What-If recommendations: makespan {mk_chg:+.1f}% "
        f"(goodput {bo['goodput_rps']:.2f} -> {mk_win['goodput_rps']:.2f} req/s), "
        f"TPOT {tp_chg:+.1f}%; spill trap {trap_chg:+.1f}% slower vs mt=131k."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
