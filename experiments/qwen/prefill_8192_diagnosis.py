"""Offline clean-clock diagnosis and zero-fit WDDM VRAM-spill ablation for Qwen4 8192 prefill.

Mathematical Model:
    Extends ``host_backpressure.py``'s work-conserving ``K``-segment pipelined Host-GPU step oracle
    (without modifying ``host_backpressure.py``) with a SimGrid-style ``NONLINEAR`` capacity-spill
    transfer penalty when the step's reserved VRAM footprint exceeds the effective dedicated VRAM
    ceiling under WDDM/WSL2:

    1. **Overflow Spill Fraction:**
       For a serving configuration with measured peak PyTorch reserved memory ``R_peak`` (MiB),
       chunked-prefill working-set delta ``W_chunk`` (MiB), and effective dedicated VRAM ceiling
       ``V_cap`` (MiB):
       ``f_spill = clip((R_peak - V_cap) / W_chunk, 0, 1)``.
       When ``R_peak <= V_cap``, ``f_spill = 0`` and step service time equals the unmodified
       ``host_backpressure`` oracle identically.

    2. **Zero-Fit MoE Output Spill Transfer Term:**
       Using architecture and PCIe constants already present in ``experiments/qwen/data/v3_burst.json``
       (``L_moe = 40``, ``top_k = 8``, ``H = 2048``, BF16 output width ``2 B``,
       ``B_pcie = 50 B/ns`` from ``resources.pcie_d2h.capacity``):
       ``B_moe_w2_out(p) = L_moe * top_k * H * 2 * p = 1,310,720 * p`` bytes.
       ``T_spill(p) = f_spill * B_moe_w2_out(p) / B_pcie`` (nanoseconds, exact ``Fraction``).
       The adjusted step GPU time is ``T_gpu'(batch) = T_gpu(batch) + T_spill(p)`` for ``p > 0``
       and ``T_gpu(batch)`` for decode steps (``p == 0``).

    3. **Primary Structural Ceiling vs Sensitivity Bracket:**
       Primary zero-fit ablation tests ``V_cap = 0.90 * V_total`` (``29,346.3 MiB`` for RTX 5090 D
       ``V_total = 32,607 MiB``), reserving 10% for WDDM/CUDA driver context and desktop overhead.
       A sensitivity bracket (``0.89``, ``0.90``, ``0.92 * V_total``) is reported alongside it
       using both ``peak_reserved_mib`` and ``nvidia-smi`` ``vram_used_max_mib``.

Reference(s):
    - ``experiments/qwen/data/p0_8192_clean_trace.json`` (clean-clock ``nsys 2026.1.3`` + CUDA 13.0
      2x2 factorial traces on RTX 5090 D, 0 cross-domain ordering violations on all 4 runs).
    - ``experiments/qwen/host_backpressure.py`` (unmodified base ring/host model).
    - SimGrid ``src/kernel/lmm/maxmin.cpp`` (``NONLINEAR`` dynamic capacity/contention slowdown).
    - gem5 ``src/dev/hsa/hsa_packet_processor.cc`` (``AQLRingBuffer`` and ``BLOCKED_BBIT``).
    - GPGPU-Sim ``src/gpgpu-sim/gpu-cache.cc`` / working-set eviction intuition.

Applicability:
    Offline diagnostic replay over the archived Qwen4 ``4 x 10K`` cold burst on RTX 5090 D under
    Windows WDDM / WSL2 (``max_running_requests = 2``, non-hybrid batching, DFLASH ``block_size = 8``).
    All constants come from ``v3_burst.json`` and RTX 5090 D hardware capacity; ``R_peak`` and
    ``W_chunk`` are read directly from archived allocator telemetry.

Simplifications & Omissions:
    - Models WDDM eviction as a sharp threshold ``V_cap`` rather than a soft fragmentation-aware
      per-allocation curve; consequently, the primary ``0.90 * V_total`` ceiling predicts zero
      spill on ``4096 @ 524288`` (``R_peak = 29,284 MiB``, 62 MiB below ``V_cap``), whereas the
      2x2 factorial trace measures a small partial spill (``+114.7 ms`` ``moe_odd``, ``+11.4 ms``
      ``qsa_q_prep``, ``+98.4 ms`` burst wall vs ``4096 @ 131072``).
    - Attributes the full spill penalty to ``B_moe_w2_out(p)`` over ``50 B/ns`` PCIe 5.0 x16 and
      does not separately decompose ``QSA_Q_PREP``'s constant per-call penalty (``+0.56 ms/call``
      at ``8192 @ 524288``) or ``GEMM_even``'s ``tok=8192``-only spill (``+33.4 ms/step``).
    - Does not predict allocator fragmentation or ``V_cap`` from first principles across arbitrary
      GPUs or native Linux (non-WDDM) drivers.
"""

from __future__ import annotations

from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from infrarig import Model
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import components

from . import host_backpressure as hb

DATA_PATH = Path(__file__).with_name("data") / "p0_8192_clean_trace.json"
VRAM_TOTAL_MIB = 32_607.0
# Read straight from v3_burst.json architecture & link specs (zero fitted constants).
_MOE_PARAMS = hb.BASE.document["components"]["forward/moe"]["params"]
B_MOE_W2_OUT_PER_TOK = (
    int(_MOE_PARAMS["layers"])
    * int(_MOE_PARAMS["top_k"])
    * int(_MOE_PARAMS["hidden_size"])
    * 2  # BF16 output width in bytes
)
PCIE_BW_B_PER_NS = Fraction(hb.BASE.document["resources"]["pcie_d2h"]["capacity"])

# Baseline p0_serving live medians and unmodified host_backpressure predictions.
LIVE_P0_4096_MS = 2383.88
LIVE_P0_8192_MS = 2898.79
BASE_HB_4096_MS = 2381.46
BASE_HB_8192_MS = 2366.00
RESIDUAL_8192_MS = LIVE_P0_8192_MS - BASE_HB_8192_MS


def load_archive(path: Path = DATA_PATH) -> dict[str, Any]:
    """Load the compact offline clean-clock trace archive."""
    return json.loads(path.read_text(encoding="utf-8"))


def spill_fraction(used_mib: float, cap_mib: float, ws_mib: float) -> float:
    """Compute clipped linear overflow fraction ``clip((used - cap) / ws, 0, 1)``."""
    if ws_mib <= 0 or used_mib <= cap_mib:
        return 0.0
    return min(1.0, (used_mib - cap_mib) / ws_mib)


def run_with_spill(
    budget: int,
    max_total_tokens: int,
    archive: dict[str, Any],
    *,
    cap_mib: float,
    metric_key: str,
) -> dict[str, Any]:
    """Run unmodified ``host_backpressure`` ring model wrapped with the WDDM spill term."""
    run_key = f"{budget}_mt{max_total_tokens}"
    entry = archive["runs"][run_key]
    if metric_key == "peak_reserved_mib":
        used_mib = float(entry["allocator"]["peak_reserved_mib"])
    elif metric_key == "vram_used_max_mib":
        used_mib = float(entry["nvidia_smi"]["vram_used_max_mib"])
    else:
        raise ValueError(f"unsupported metric_key: {metric_key!r}")
    ws_mib = float(entry["allocator"]["working_set_delta_mib"])
    f_spill = spill_fraction(used_mib, cap_mib, ws_mib)
    f_rat = Fraction(round(f_spill * 1_000_000), 1_000_000)

    doc = hb._prepare_doc(
        "burst",
        budget,
        2,
        allow_mixed_batch=False,
        policy="prefill_first",
        spec_accept_weights=hb.OBSERVED_SPEC12_WEIGHTS,
    )
    cfg = hb.HostBackpressureConfig(segments_per_prefill=10, queue_depth=4, sync_blocking=True)
    patched, base_oracle = hb._replace_forward_with_ring(doc, cfg)

    def spill_oracle(batch: tuple) -> Fraction:
        dur = base_oracle(batch)
        p = batch[1]
        if p > 0 and f_rat > 0:
            dur += f_rat * Fraction(p * B_MOE_W2_OUT_PER_TOK) / PCIE_BW_B_PER_NS
        return dur

    registry = components()
    registry["gpu_segment_oracle@1"] = hb._make_gpu_segment_type(spill_oracle)
    result = Model(patched).build(registry, scheduler=HeapScheduler).run()
    if result.reason != "Completed":
        raise RuntimeError(f"simulation failed: {result.reason}")

    reports = {}
    for actor, node in patched["components"].items():
        finish = registry[node["type"]].finish
        if finish:
            reports[actor] = finish(result.states[actor], node["params"])
    requests = reports["client"]["requests"]
    wall_ms = float(max(r["completed_ns"] for r in requests.values())) / 1e6
    return {
        "wall_ms": wall_ms,
        "gpu_ms": float(reports["forward"]["total_gpu_ns"]) / 1e6,
        "f_spill": f_spill,
        "used_mib": used_mib,
        "cap_mib": cap_mib,
        "ws_mib": ws_mib,
        "spill_total_ms": float(f_rat * Fraction(40_960 * B_MOE_W2_OUT_PER_TOK) / PCIE_BW_B_PER_NS)
        / 1e6,
    }


def diagnose(archive: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build complete offline diagnosis summary, factorial table, and zero-fit ablation."""
    data = archive if archive is not None else load_archive()
    runs = data["runs"]

    # 1. Clean-clock validation summary (measured)
    clock_validation = {
        key: {
            "total_kernels": entry["clock_check"]["total_kernels"],
            "matched": entry["clock_check"]["runtime"]["matched"],
            "violations_end_vs_launch_start": entry["clock_check"][
                "total_ordering_violations_end_vs_launch_start"
            ],
            "kernel_start_before_runtime_entry": entry["clock_check"][
                "kernel_start_before_runtime_entry"
            ],
            "min_k_start_minus_r_start_ns": entry["clock_check"]["runtime"][
                "min_k_start_minus_r_start_ns"
            ],
            "passed": entry["clock_check"]["passed"],
        }
        for key, entry in runs.items()
    }

    # 2. Kernel-class breakdown: 4096_mt524288 vs 8192_mt524288 (measured)
    c4 = runs["4096_mt524288"]["kernel_class_totals"]
    c8 = runs["8192_mt524288"]["kernel_class_totals"]
    all_classes = sorted(set(c4) | set(c8))
    kernel_class_table = []
    for cls in all_classes:
        m4 = c4.get(cls, {}).get("total_ms", 0.0)
        m8 = c8.get(cls, {}).get("total_ms", 0.0)
        kernel_class_table.append(
            {
                "class": cls,
                "ms_4096": m4,
                "ms_8192": m8,
                "delta_ms": round(m8 - m4, 3),
                "ratio_8192_to_4096": round(m8 / m4, 3) if m4 > 0 else None,
            }
        )

    # 3. Zero-fit structural ablation + sensitivity bracket (predicted)
    ablation_specs = [
        ("baseline_no_spill", "peak_reserved_mib", 1e9, "baseline"),
        ("zero_fit_res_0p90_vram_total", "peak_reserved_mib", 0.90 * VRAM_TOTAL_MIB, "primary"),
        ("sens_res_0p89_vram_total", "peak_reserved_mib", 0.89 * VRAM_TOTAL_MIB, "sensitivity"),
        ("sens_res_0p92_vram_total", "peak_reserved_mib", 0.92 * VRAM_TOTAL_MIB, "sensitivity"),
        ("sens_nv_0p92_vram_total", "vram_used_max_mib", 0.92 * VRAM_TOTAL_MIB, "sensitivity"),
        ("sens_nv_minus_2304mib", "vram_used_max_mib", VRAM_TOTAL_MIB - 2304.0, "sensitivity"),
    ]
    ablations = []
    for name, metric_key, cap_mib, role in ablation_specs:
        r4 = run_with_spill(4096, 524288, data, cap_mib=cap_mib, metric_key=metric_key)
        r8 = run_with_spill(8192, 524288, data, cap_mib=cap_mib, metric_key=metric_key)
        r4_ctrl = run_with_spill(4096, 131072, data, cap_mib=cap_mib, metric_key=metric_key)
        r8_ctrl = run_with_spill(8192, 131072, data, cap_mib=cap_mib, metric_key=metric_key)
        explained_pct = (r8["wall_ms"] - BASE_HB_8192_MS) / RESIDUAL_8192_MS * 100.0
        ablations.append(
            {
                "name": name,
                "role": role,
                "metric_key": metric_key,
                "cap_mib": round(cap_mib, 1),
                "mt524288_4096_ms": round(r4["wall_ms"], 2),
                "mt524288_8192_ms": round(r8["wall_ms"], 2),
                "mt524288_f_spill_4096": round(r4["f_spill"], 4),
                "mt524288_f_spill_8192": round(r8["f_spill"], 4),
                "mt524288_sort_4096_lt_8192": r4["wall_ms"] < r8["wall_ms"],
                "mt131072_4096_ms": round(r4_ctrl["wall_ms"], 2),
                "mt131072_8192_ms": round(r8_ctrl["wall_ms"], 2),
                "mt131072_sort_8192_lt_4096": r8_ctrl["wall_ms"] < r4_ctrl["wall_ms"],
                "residual_8192_explained_pct": round(explained_pct, 1),
                "delta_4096_vs_baseline_ms": round(r4["wall_ms"] - BASE_HB_4096_MS, 2),
            }
        )

    return {
        "evidence_labels": {
            "measured": "Clean-clock nsys 2026.1.3 traces + allocator + nvidia-smi/WDDM telemetry",
            "predicted": "Zero-fit structural ablation wrapping unmodified host_backpressure.py",
            "diagnostic_post_hoc": "Sensitivity bracket over effective WDDM VRAM ceiling",
        },
        "constants": {
            "vram_total_mib": VRAM_TOTAL_MIB,
            "b_moe_w2_out_per_tok_bytes": B_MOE_W2_OUT_PER_TOK,
            "pcie_bw_b_per_ns": float(PCIE_BW_B_PER_NS),
            "live_p0_4096_ms": LIVE_P0_4096_MS,
            "live_p0_8192_ms": LIVE_P0_8192_MS,
            "base_hb_4096_ms": BASE_HB_4096_MS,
            "base_hb_8192_ms": BASE_HB_8192_MS,
            "residual_8192_ms": round(RESIDUAL_8192_MS, 2),
        },
        "clock_validation": clock_validation,
        "kernel_class_table_mt524288": kernel_class_table,
        "moe_qsa_factorial": {
            key: {
                "burst_nsys_r0_ms": runs[key]["bursts_4x10k"]["nsys_r0"]["wall_ms"],
                "burst_unprof_r0_ms": runs[key]["bursts_4x10k"]["unprofiled_r0"]["wall_ms"],
                "burst_unprof_r1_ms": runs[key]["bursts_4x10k"]["unprofiled_r1"]["wall_ms"],
                "prefill_steps": runs[key]["prefill_step_count"],
                "peak_alloc_mib": runs[key]["allocator"]["peak_alloc_mib"],
                "peak_reserved_mib": runs[key]["allocator"]["peak_reserved_mib"],
                "ws_delta_mib": runs[key]["allocator"]["working_set_delta_mib"],
                "num_alloc_retries": runs[key]["allocator"]["num_alloc_retries"],
                "vram_used_max_mib": runs[key]["nvidia_smi"]["vram_used_max_mib"],
                "vram_free_min_mib": runs[key]["nvidia_smi"]["vram_free_min_mib"],
                "power_active_max_w": runs[key]["nvidia_smi"]["power_active_max_w"],
                "sm_clock_active_p50_mhz": runs[key]["nvidia_smi"]["sm_clock_active_p50_mhz"],
                **runs[key]["moe_and_qsa_totals_ms"],
            }
            for key in ("4096_mt131072", "8192_mt131072", "4096_mt524288", "8192_mt524288")
        },
        "ablations": ablations,
    }


def _print_report(report: dict[str, Any]) -> None:
    print("=== [MEASURED] Clean-Clock Validation (HARD GATE: 0 violations) ===")
    for k, v in report["clock_validation"].items():
        print(
            f"  {k:15s}: matched={v['matched']:6d} viol={v['violations_end_vs_launch_start']} "
            f"k_before_r={v['kernel_start_before_runtime_entry']} "
            f"min_dt={v['min_k_start_minus_r_start_ns']}ns passed={v['passed']}"
        )

    print("\n=== [MEASURED] Kernel-Class Totals (40,960 tokens, mt524288) ===")
    print(f"  {'Class':24s} {'4096_ms':>9s} {'8192_ms':>9s} {'delta_ms':>9s} {'8192/4096':>9s}")
    for row in report["kernel_class_table_mt524288"]:
        ratio = f"{row['ratio_8192_to_4096']:.3f}x" if row["ratio_8192_to_4096"] is not None else "n/a"
        print(
            f"  {row['class']:24s} {row['ms_4096']:9.2f} {row['ms_8192']:9.2f} "
            f"{row['delta_ms']:+9.2f} {ratio:>9s}"
        )

    print("\n=== [MEASURED] 2x2 Causal Factorial (chunked_prefill x max_total_tokens) ===")
    for k, v in report["moe_qsa_factorial"].items():
        print(
            f"  {k:15s}: nsys={v['burst_nsys_r0_ms']:6.1f}ms prefill={v['wall_ms']:6.1f}ms "
            f"moe_even={v['moe_even_ms']:5.1f} moe_odd={v['moe_odd_ms']:5.1f} "
            f"q_prep={v['qsa_q_prep_ms']:4.2f} bf16={v['bf16_gemm_ms']:5.1f} "
            f"res={v['peak_reserved_mib']:.0f}MiB pwr_max={v['power_active_max_w']:.1f}W "
            f"retries={v['num_alloc_retries']}"
        )

    print("\n=== [PREDICTED] Zero-Fit Structural Ablation (wrapping host_backpressure.py) ===")
    print(
        f"  Live p0_serving: 4096={LIVE_P0_4096_MS:.2f}ms, 8192={LIVE_P0_8192_MS:.2f}ms "
        f"(base residual={RESIDUAL_8192_MS:+.2f}ms)"
    )
    for row in report["ablations"]:
        print(
            f"  [{row['role']:11s}] {row['name']:28s} | "
            f"524K: 4K={row['mt524288_4096_ms']:6.1f} 8K={row['mt524288_8192_ms']:6.1f} "
            f"(expl={row['residual_8192_explained_pct']:5.1f}%, sort={row['mt524288_sort_4096_lt_8192']}) | "
            f"131K: 4K={row['mt131072_4096_ms']:6.1f} 8K={row['mt131072_8192_ms']:6.1f} "
            f"(8K<4K={row['mt131072_sort_8192_lt_4096']})"
        )


if __name__ == "__main__":
    _print_report(diagnose())
