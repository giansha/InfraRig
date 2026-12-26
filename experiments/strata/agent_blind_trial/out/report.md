# Pre-Measurement Migration Study: Qwen4-35B-A3B (SGLang) -> Nemotron-3.5-Super-120B-A12B (Strata)

> **Evidence Mode**: Pure-CPU offline pre-measurement prediction (`first_principles_prediction`) using public RTX 5090 D specs, static GGUF metadata, uncalibrated `EfficiencySpec()` defaults, and deterministic LRU prefill simulation. Zero GPU runs, zero SSH, zero prior hardware measurements.

## 1. Executive Summary

- **VRAM Feasibility**: 6 of 7 candidates fit inside the `30,991 MiB` usable VRAM budget; **`st_s256_c1024_nospec` overflows** (`38,240.0 MiB`, `123.4%` of usable VRAM).
- **Dominant Bottleneck**: **PCIe H2D expert weight streaming** (`~59.1 GiB` cold routed experts per full prefill pass; `~2.6–9.8 GiB` per decode step if 100% miss) overwhelms GPU compute/HBM (`~2–4 ms/tok`).
- **Chunk Thrashing**: Under LRU with `slots <= 176 < 512`, splitting `prompt=2048` into `chunk=1024` (2 chunks) or `chunk=256` (8 chunks) reloads nearly all 512 experts per chunk — **`1.94×`** (`c=1024`) and **`7.54×`** (`c=256`) PCIe traffic amplification versus `chunk=2048`.
- **Speculative MTP (`--spec 3`) Risk**: Verifying 4 tokens activates ~`82.49` unique experts/layer vs `22.0` at `d=1` (`3.75×` union) across **41** MoE layers with only `160` cache slots (vs `176`). Under independent coupon-collector routing, break-even acceptance exceeds `4.0` tok/step — meaning **`st_s160_c1024_spec3` risks regressing TPOT** unless intra-block routing is strongly correlated.
- **Shortlists (`K=2`)**: Makespan **`['st_s128_c1024_nospec', 'st_s176_c2048_nospec']`** (worst-case regret `0.0000`), TPOT **`['st_s128_c1024_nospec', 'st_s176_c1024_nospec']`** (worst-case regret `0.0000`).
- **Top Probe**: Run **`probe_s176_c1024_full`** first (single cold request on `st_s176_c1024_nospec`, pins both PCIe H2D BW and decode miss rate; VoI #1 under unit cost is `probe_spec3_decode`).
- **Dual-Backend Parity**: `SimPyScheduler == HeapScheduler` status **`passed`** (`checked=4` models).

## 2. VRAM Feasibility Breakdown

![VRAM Budget](vram_budget.svg)

| Variant | Slots | Chunk | Spec | MoE Layers | Non-Exp (MiB) | Expert Cache + Align (MiB) | KV+SSM (MiB) | Runtime+MTP (MiB) | Total (MiB) | % Usable | Regime | Feasible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `st_s256_c1024_nospec` | 256 | 1024 | 0 | 40 | 5,632 | 30,880.0 | 192 | 1,536 | **38,240.0** | 123.4% | `overflow` | `False` |
| `st_s64_c1024_nospec` | 64 | 1024 | 0 | 40 | 5,632 | 7,720.0 | 192 | 1,536 | **15,080.0** | 48.7% | `safe` | `True` |
| `st_s128_c1024_nospec` | 128 | 1024 | 0 | 40 | 5,632 | 15,440.0 | 192 | 1,536 | **22,800.0** | 73.6% | `safe` | `True` |
| `st_s176_c1024_nospec` | 176 | 1024 | 0 | 40 | 5,632 | 21,230.0 | 192 | 1,536 | **28,590.0** | 92.2% | `safe` | `True` |
| `st_s176_c256_nospec` | 176 | 256 | 0 | 40 | 5,632 | 21,230.0 | 192 | 1,229 | **28,282.8** | 91.3% | `safe` | `True` |
| `st_s176_c2048_nospec` | 176 | 2048 | 0 | 40 | 5,632 | 21,230.0 | 192 | 2,048 | **29,102.0** | 93.9% | `safe` | `True` |
| `st_s160_c1024_spec3` | 160 | 1024 | 3 | 41 | 5,632 | 19,782.5 | 192 | 1,892 | **27,498.5** | 88.7% | `safe` | `True` |

> **Note**: `st_s176_c2048_nospec` lands at `29,102.0 MiB` (`93.9%` of `30,991 MiB`), only `~339 MiB` below the 95% high watermark (`29,441.5 MiB`). Verify free WDDM headroom on hardware before running `chunk=2048` in production.

## 3. Cross-Model Migration Audit (Model A -> Model B)

- **Regime Transition**: `safe -> overflow` (`ModelArch` proxy reports `287.71 GiB` weights at TP=1 without offloading)
- **Exact Static GGUF Delta**: `27.3 GiB` resident (Model A) -> **`66.70 GiB`** total GGUF (Model B = `2.20x` usable VRAM; `59.06 GiB` routed experts in 40 main layers)
- **KV / State Shift**: KV cache bytes/token shifts from `10,240 B/tok` (FP8, 10 layers) to **`8,192 B/tok`** (BF16, 8 layers); Mamba-2 SSM state = **`160.0 MiB/seq`** (FP32, 40 layers).
- **Coverage Summary (proxy)**: `{'exact_calibrated': 0, 'same_family_extrapolated': 4, 'quant_or_backend_changed': 3, 'unseen_operator_family': 0}`
- **High-Severity Risks**: 4 (`total=4`)

**Key Migration Risks & Schema Note:**
- `[HIGH]` `memory_overflow:target`: Target 'Nemotron-3.5-Super-120B-A12B-NVFP4 (ModelArch proxy, no offload)' requires 311807705088 B exceeding usable capacity 32494473497 B by 279313231591 B; source no-paging assumptions are invalidated.
- `[HIGH]` `quant_changed:full_proj`: Target role 'full_proj' changed precision/compute key relative to source 'full_proj' (('9/2', '16', 'fp4') -> ('17/2', '16', 'fp16')); source efficiency coefficients are invalidated.
- `[HIGH]` `quant_changed:gqa_attention`: Target role 'gqa_attention' changed precision/compute key relative to source 'gqa_attention' (('8', '16', 'fp16', 'fp16') -> ('16', '16', 'fp16', 'fp16')); source efficiency coefficients are invalidated.
- `[HIGH]` `quant_changed:lm_head`: Target role 'lm_head' changed precision/compute key relative to source 'lm_head' (('16', '16', 'bf16') -> ('17/2', '16', 'fp16')); source efficiency coefficients are invalidated.

> **Modeling Note**: ModelArch assumes every layer contains both attention/SSM and MoE with hidden_size=4096 experts. Nemotron-3.5-Super uses decoupled 8 GQA + 40 SSM + 40 Latent-MoE blocks with moe_latent_size=1024; the ModelArch proxy therefore overstates un-offloaded MoE weights and cannot represent CPU/GPU LRU expert offloading. Exact block counts and latent projections are modeled directly in the Strata DES Workspace.

## 4. LRU Prefill Thrashing Amplification (`prompt=2048`)

| Slots | Chunk | Chunks | Avg Misses / Layer (Total) | Amplification vs 512 | Prefill H2D Traffic (40L, GiB) |
|---:|---:|---:|---:|---:|---:|
| 64 | 1024 | 2 | 1,020.1 | **1.99x** | 117.7 GiB |
| 128 | 1024 | 2 | 1,005.8 | **1.96x** | 116.0 GiB |
| 160 | 1024 | 2 | 994.6 | **1.94x** | 114.7 GiB |
| 176 | 256 | 8 | 3,846.6 | **7.51x** | 443.7 GiB |
| 176 | 1024 | 2 | 990.8 | **1.94x** | 114.3 GiB |
| 176 | 2048 | 1 | 512.0 | **1.00x** | 59.1 GiB |
| 256 | 1024 | 2 | 945.6 | **1.85x** | 109.1 GiB |

## 5. Nominal Predictions (`PCIe=32 GB/s, miss@176=0.45, MTP accept=2.5`)

| Rank | Variant | Feasible | Prompt (ms) | Decode (ms) | TPOT (ms/tok) | Total (ms) |
|---:|---|---|---:|---:|---:|---:|
| 1 | `st_s176_c2048_nospec` | `True` | 1,982.4 | 2,452.0 | 38.92 | **4,434.4** |
| 2 | `st_s256_c1024_nospec` | `False` | 3,661.4 | 1,110.8 | 17.63 | **4,772.2** |
| 3 | `st_s176_c1024_nospec` | `True` | 3,836.2 | 2,452.0 | 38.92 | **6,288.1** |
| 4 | `st_s128_c1024_nospec` | `True` | 3,894.2 | 3,256.7 | 51.69 | **7,150.9** |
| 5 | `st_s160_c1024_spec3` | `True` | 3,851.1 | 4,083.0 | 64.81 | **7,934.1** |
| 6 | `st_s64_c1024_nospec` | `True` | 3,949.8 | 4,329.6 | 68.72 | **8,279.5** |
| 7 | `st_s176_c256_nospec` | `True` | 14,894.1 | 2,452.0 | 38.92 | **17,346.0** |

## 6. Uncertainty Envelopes (No-Prior Full Physical Grid)

![Uncertainty Envelopes](uncertainty_envelopes.svg)

| Variant | Total min / med / max (ms) | TPOT min / med / max (ms/tok) | Prompt min / med / max (ms) | Total Spread |
|---|---|---|---|---:|
| `st_s176_c2048_nospec` | 1,753 / 4,169 / 14,765 | 8.46 / 34.92 / 150.47 | 1,220 / 1,982 / 5,285 | 312% |
| `st_s176_c1024_nospec` | 2,894 / 5,973 / 19,708 | 8.46 / 34.92 / 150.47 | 2,361 / 3,836 / 10,228 | 282% |
| `st_s128_c1024_nospec` | 3,695 / 6,858 / 21,189 | 20.61 / 48.67 / 171.53 | 2,397 / 3,894 / 10,383 | 255% |
| `st_s64_c1024_nospec` | 4,750 / 8,133 / 23,106 | 36.81 / 66.40 / 199.61 | 2,431 / 3,950 / 10,531 | 226% |
| `st_s160_c1024_spec3` | 3,108 / 8,335 / 48,077 | 11.71 / 64.61 / 600.15 | 2,370 / 3,851 / 10,268 | 540% |
| `st_s176_c256_nospec` | 9,700 / 16,944 / 49,189 | 8.46 / 34.92 / 150.47 | 9,167 / 14,894 / 39,710 | 233% |

### MTP `--spec 3` Break-Even Analysis
- Unique active experts/layer per step: `d=1` -> `22.0`, `d=4` -> **`82.49`** (`3.75x` union).
- Break-even acceptance length vs `st_s176_c1024_nospec`: `{'miss176_0.15': 5.79, 'miss176_0.30': 4.63, 'miss176_0.45': 4.25, 'miss176_0.66': 4.0}` (physical maximum is `4.0` tok/step).
- Under independent coupon-collector expert union (E(4)=82.49 vs E(1)=22.00) and lower slot count (160 vs 176), break-even MTP acceptance exceeds the physical maximum of 4.0 tok/step whenever miss rate dominates TPOT. Correlated token routing inside a 4-token draft block would lower E(4) and should be checked directly via probe_spec3_decode.

![MTP Sensitivity](uncertainty_mtp_tpot.svg)

## 7. Shortlists & Recommended Minimal Hardware Probe

- **Makespan Shortlist (`K=2`)**: `['st_s128_c1024_nospec', 'st_s176_c2048_nospec']` (worst-case regret `0.0000`, reduction `66.7%`, solver `exact_enum`)
- **TPOT Shortlist (`K=2`)**: `['st_s128_c1024_nospec', 'st_s176_c1024_nospec']` (worst-case regret `0.0000`, reduction `66.7%`, solver `exact_enum`)
> **Shortlist tie-break note**: Because `st_s176_c2048_nospec` achieves `0.0000` regret in every scenario on `total_ms` (and ties `st_s176_c1024_nospec` on `tpot_ms`), `select_shortlist(budget_k=2)` breaks equal-regret ties lexicographically and fills the second slot with `st_s128_c1024_nospec` (even though it is unanimously dominated). Practically, the non-dominated top-2 deployment pair is `['st_s176_c2048_nospec', 'st_s176_c1024_nospec']` (with `st_s160_c1024_spec3` as the speculative probe candidate).
- **Recommended First Probe**: **`probe_s176_c1024_full`** on `st_s176_c1024_nospec`
  - A single cold run on feasible baseline st_s176_c1024_nospec simultaneously pins both dominant unknown physical parameters: effective PCIe H2D bandwidth (from prefill TTFT, where ~115 GiB of experts stream over PCIe) and natural-text decode expert cache miss rate (from TPOT). Immediately follow with probe_c2048_prefill_only to confirm c=2048 VRAM headroom before committing, or probe_spec3_decode if testing whether MTP acceptance length reaches the >3.5 break-even threshold.

| Rank | Probe ID | Cost | VoI Score | Separation | Flip Pairs |
|---:|---|---:|---:|---:|---:|
| 1 | `probe_spec3_decode` | 1.2 | 7.081 | 3.399 | 3 |
| 2 | `probe_s176_c1024_full` | 1.0 | 6.883 | 2.753 | 2 |
| 3 | `probe_s128_vs_s176_miss` | 1.0 | 5.707 | 2.283 | 2 |
| 4 | `probe_c2048_prefill_only` | 0.8 | 5.234 | 1.675 | 2 |

## 8. Generated Artifacts

- `predictions.json` — structured predictions, VRAM breakdown, migration audit, envelopes, shortlists, and probe plan
- `research_report.json` / `research_report_infrarig.md` — InfraRig native `schema: 1` research report
- `vram_budget.svg` — VRAM feasibility bar chart with 95% watermark & 30,991 MiB limit
- `uncertainty_envelopes.svg` — full no-prior makespan envelopes across feasible candidates
- `pareto_total_vs_tpot.svg` / `tradeoff_vs_baseline.svg` — InfraRig L1 SVG exports
- `uncertainty_mtp_tpot.svg` / `uncertainty_mtp_summary.md` — InfraRig MTP acceptance sensitivity curve
- Study digest: `7be21ce45f612b5e073520eb13f91d91c9f80f124788bf87c309a028bd52304c`
