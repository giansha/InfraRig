# Blind-Trial Technical Report: `v04-r2-strata-unseen`

**Pure-CPU offline InfraRig prediction** evaluating the cross-engine migration from pure-GPU `Qwen4-35B-A3B-NVFP4` (`WSL2 SGLang`) to hybrid CPU/GPU expert-cache `Nemotron-3.5-Super-120B-A12B-NVFP4` (`Windows Strata`, `--prefetch 1`) on a single RTX 5090 D (`30,991 MiB` usable VRAM, `55.84 GiB` free host DRAM before launch, PCIe Gen5 x16 with unmeasured effective H2D bandwidth).

- **Evidence tier**: First-principles analytical + discrete-event simulation (uncalibrated default `EfficiencySpec()` roofline priors; no remote access, no live GPU runs, no assumed point priors).
- **Study script**: [study.py](study.py) (reproducible CLI + `--verify` mode)
- **Machine-readable output**: [out/predictions.json](out/predictions.json) (`SHA-256: 48745a879719e9a955a37479c6429a2346b8af27f57ce03a8a58ae59a6b74849`)
- **Dual-backend parity**: `HeapScheduler == SimPyScheduler` **PASSED** across all **6** feasible variants (`mismatches = []`).
- **Structural diff integrity**: `0` high-severity `model_diff` risk flags (`0` `duplicated_shared_resource`, `0` `input_workload_changed`) across all non-baseline variants.

---

## 1. Key Findings Summary

1. **VRAM feasibility (`6/7` feasible, `1/7` overflow)**: `r2_s224_c512_nospec` requires **`34,200.00 MiB`** (`110.35%` of `30,991 MiB` usable VRAM, exceeding even `32,579 MiB` total VRAM) and is excluded as **`overflow`**. All remaining 6 configs are `feasible` (`safe` regime under 95% high watermark `29,441.45 MiB`), though `s180` sits near the ceiling (`93.23%` / `92.65%`).
2. **Host-RAM page-locking risk (`host_pin_overflow:target`, HIGH)**: Raw routed experts alone occupy **`59.0625 GiB`** (`63,417,876,480 B`, plus `1,024 MiB` host-mapped `token_embd` and `66.70 GiB` split GGUF), exceeding free host DRAM before launch (**`55.84 GiB`** / `59,957,743,452 B`) by **`3.22 GiB`**. Windows page-locked allocation cannot pin the full expert arena, risking fallback to **unpinned / mmap staging** where effective H2D bandwidth can drop toward **`~1 GB/s`**.
3. **Unanimous exclusion**: `r2_s180_c128_nospec` is unanimously Pareto-dominated across all 48 scenarios (saves only `179 MiB` VRAM while splitting `512`-token prefill into 4 chunks causes ~**`3.98×` slower prefill** due to expert re-fetching; `r2_s180_c512_nospec` beats it **`48/48`** on `total_ms` with identical `tpot_ms`).
4. **Minimax-Regret `K=2` shortlist (`0.0%` worst-case regret on BOTH metrics)**:
   - `total_ms_k2`: **`["r2_s144_c512_spec3", "r2_s180_c512_nospec"]`** (`worst_case_regret = 0.0`)
   - `tpot_ms_k2`: **`["r2_s144_c512_spec3", "r2_s180_c512_nospec"]`** (`worst_case_regret = 0.0`)
   - Strict `K=1` consensus abstains (`null`) due to genuine physical regime disagreement: `r2_s180_c512_nospec` hedges low/moderate H2D bandwidth, low skew, and poor speculative acceptance (winning **27/48** strictly and tying **9/48** compute-bound scenarios), while `r2_s144_c512_spec3` wins **12/48** high-skew + high-acceptance scenarios (up to **`3.19×`** faster decode).
5. **Top-1 VoI hardware probe**: **`probe_s144_baseline_cold`** on **`r2_s144_c512_nospec`** (`score = 9.332`, `separation = 3.7328`, `4` decision-flip pairs, cost `1.0`). A single cold run isolates effective H2D bandwidth (unpinned `~1 GB/s` vs pinned PCIe Gen5) and locality without confounding MTP speculative acceptance, at lower wall-clock risk than speculative probes (`~300 s` vs `~1,018 s` worst-case at `1 GB/s`).

---

## 2. Modeling Choices & Catalog Blocks

Built strictly from InfraRig's documented APIs and **13 standard catalog blocks**:

`batch_fork@1`, `batch_join@1`, `elementwise_op@1`, `expert_cache_op@1`, `gemm_op@1`, `gqa_attention_op@1`, `grouped_moe_op@1`, `launch_overhead_op@1`, `linear_attn_op@1`, `request_source@1`, `serving_batcher@1`, `spec_batcher@1`, `step_finish@1`.

- **Architecture mapping (`ModelArch`)**: `num_layers=88`, decoupled `full_attn_layers=8`, `linear_attn_layers=40`, `moe_layers=40`, `dense_ffn_layers=0`, `hidden_size=4096`, `moe_latent_size=1024`, `num_experts=512`, `top_k=22`, `moe_intermediate_size=2688`, `shared_intermediate_size=5376`, `mlp_matrices=2`, `vocab_size=131072`. Mapping Mamba-2 SSM to `linear_num_k_heads=128, linear_num_v_heads=128, linear_key_head_dim=64, linear_value_head_dim=128` yields the exact specified FP32 SSM state of **`160.0 MiB`** and BF16 KV cache at `max_context=4096` of **`32.0 MiB`**.
- **Quantization (`QuantPolicy`)**: Routed MoE / shared FFN / SSM projections in `NVFP4` (`9/2` bits), GQA projections and `lm_head` in custom exact-rational `DType("q8_0", "17/2", "int8")` (`8.5` bits), latent projections in `BF16` (`16` bits).
- **`--prefetch 1` overlap**: Each forward step fans out via `batch_fork@1` into Branch A (`expert_cache_op@1` bound to shared `pcie_h2d` flow in `B/ns`) and Branch B (GPU resident compute/memory chain), rejoining via `batch_join@1(branches=2)` -> `step_finish@1`.
- **MTP speculative decoding (`--spec 2, 3`)**: Uses uncached `spec_batcher@1` (`use_cache=False`, `spec_draft_steps=K`) driving a 1-layer MTP draft subsystem (`blk.88`) that shares the **same physical** GPU `compute`, `memory`, and `pcie_h2d` flows (and charges the 41st MoE layer's cache slots and `356 MiB` auxiliary memory in the VRAM budget).
- **No-prior Cartesian sweep (`48` scenarios × `6` variants = `288` pairs → `160` exact DES runs, `128` `model.sha256` cache hits)**:
  - `pcie_h2d_bpns ∈ {1, 4, 16, 48}` B/ns (`1 GB/s` unpinned/mmap floor to `48 GB/s` pinned PCIe Gen5 x16 sustained)
  - `routing_skew_bps ∈ {0, 3000, 6000, 9000}` (uniform coupon-collector occupancy to high locality)
  - `spec_accept_level ∈ {(floor, 0.0), (mid_geom, 0.5), (ceiling, 1.0)}` mapped per-`K` via `spec_accept_distribution()` onto `[1.0, K+1]` tokens/verify step.

---

## 3. Migration Audit & VRAM Feasibility

### 3.1 Negative-Transfer Risks (`audit_model_migration`)

| Risk Code | Severity | Scope | Meaning |
|---|---|---|---|
| `host_pin_overflow` | `high` | `target` | Raw routed experts (`59.0625 GiB`) exceed free host DRAM (`55.84 GiB`) by `3.22 GiB`; pinned PCIe H2D priors invalidated, forcing sensitivity sweep down to `~1 GB/s`. |
| `memory_overflow` | `high` | `target` | Full-resident target weights (`~68.2 GiB`) exceed usable VRAM (`30,991 MiB`), confirming pure-GPU residency (`WSL2 SGLang`) is impossible; hybrid expert caching is mandatory. |
| `quant_or_backend_changed` | `high` | `full_proj`, `lm_head`, `gqa_attention`, `linear_attn` | Precision/compute-tier shifts relative to `Qwen4-35B-A3B-NVFP4` invalidate source operator efficiency priors. |

Operator migration coverage (`9` derived roles): `0 exact_calibrated`, `5 same_family_extrapolated`, `4 quant_or_backend_changed`, `0 unseen_operator_family`. Top missing-operator roofline priority roles: `moe_ffn` (`70.2%` prefill share), `linear_proj` (`51.8%` decode share), `shared_ffn` (`8.5%` decode), `moe_latent_proj` (`5.8%` decode), `lm_head` (`4.9%` decode).

### 3.2 Per-Variant VRAM Predictions (Usable VRAM = `30,991 MiB`)

| Variant | Cache Layers | Cache MiB | Runtime MiB | MTP MiB | `pred_vram_mib` | Util % | Headroom MiB | Regime | Feasible |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `r2_s224_c512_nospec` | 40 | 27,020.00 | 1,408 | 0 | **34,200.00** | 110.35% | -3,209.00 | `overflow` | **No** |
| `r2_s96_c512_nospec` | 40 | 11,580.00 | 1,408 | 0 | **18,760.00** | 60.53% | +12,231.00 | `safe` | Yes |
| `r2_s144_c512_nospec` (baseline) | 40 | 17,370.00 | 1,408 | 0 | **24,550.00** | 79.22% | +6,441.00 | `safe` | Yes |
| `r2_s180_c512_nospec` | 40 | 21,712.50 | 1,408 | 0 | **28,892.50** | 93.23% | +2,098.50 | `safe` | Yes |
| `r2_s180_c128_nospec` | 40 | 21,712.50 | 1,229 | 0 | **28,713.50** | 92.65% | +2,277.50 | `safe` | Yes |
| `r2_s156_c512_spec2` | 41 | 19,287.94 | 1,408 | 356 | **26,823.94** | 86.55% | +4,167.06 | `safe` | Yes |
| `r2_s144_c512_spec3` | 41 | 17,804.25 | 1,408 | 356 | **25,340.25** | 81.77% | +5,650.75 | `safe` | Yes |

*(Fixed resident components across all configs: non-expert GPU weights `5,580 MiB`, BF16 KV cache at `ctx=4096` `32 MiB`, FP32 SSM state `160 MiB`. Note that `s180` sits only `1.77%` below the 95% high-watermark threshold.)*

---

## 4. No-Prior Uncertainty Envelopes (`6` Feasible Variants)

Deterministic physical-domain `(min / median / max)` across all 48 Cartesian scenarios (**NOT** statistical confidence intervals):

| Variant | `total_ms` (min / med / max) | `tpot_ms` (min / med / max) | `prompt_ms` (min / med / max) | `decode_ms` (min / med / max) |
|---|---|---|---|---|
| `r2_s96_c512_nospec` | 1,166 / 17,978 / 339,753 | 8.84 / 120.11 / 2,260.91 | 44.17 / 1,627.81 / 52,618 | 1,122 / 15,254 / 287,136 |
| `r2_s144_c512_nospec` | 1,166 / 15,863 / 300,551 | 8.84 / 106.25 / 2,000.04 | 44.17 / 1,399.08 / 46,546 | 1,122 / 13,494 / 254,005 |
| `r2_s180_c512_nospec` | 1,166 / **14,283** / **271,149** | 8.84 / **95.86** / **1,804.38** | 44.17 / **1,234.53** / **41,993** | 1,122 / **12,174** / **229,156** |
| `r2_s180_c128_nospec` | 1,194 / 20,579 / 396,520 | 8.84 / **95.86** / **1,804.38** | 71.86 / 4,918.49 / 167,363 | 1,122 / **12,174** / **229,156** |
| `r2_s156_c512_spec2` | 486 / 16,163 / 763,262 | 3.48 / 117.84 / 5,655.38 | 44.17 / 1,343.56 / 45,028 | 442 / 14,966 / 718,234 |
| `r2_s144_c512_spec3` | **396** / 16,456 / 1,017,987 | **2.77** / 113.20 / 7,649.14 | 44.17 / 1,399.08 / 46,546 | **352** / 14,377 / 971,440 |

### Notable Physical Regimes (`regime_slices`)

- **Unpinned worst case (`bw1_skew0_floor`)**: Completely H2D-bound. `s180_c512_nospec` finishes in `271.1 s`, while speculative verify amplification explodes `E_active` under uniform routing (`T=4`), pushing `s144_spec3` to **`1,018.0 s`** (`3.75×` slower than `s180_nospec`).
- **Mid regime (`bw16_skew3000_mid_geom`)**: `s180_c512_nospec` leads (`11.62 s`, `tpot = 78.94 ms`), beating `s144_nospec` (`12.94 s`), `s156_spec2` (`14.94 s`), `s144_spec3` (`16.00 s`), and `s180_c128_nospec` (`16.38 s`, `3.98×` worse `prompt_ms`).
- **Pinned Gen5 + high skew + poor spec (`bw48_skew9000_floor`)**: All `nospec` variants hit the GPU compute floor (`1,166.3 ms`, `tpot = 8.84 ms`); `spec2`/`spec3` lose due to `blk.88` draft + extra verify compute (`1,350` / `1,440 ms`).
- **Pinned Gen5 + high skew + high spec (`bw48_skew9000_ceiling`)**: `s144_c512_spec3` dominates (`395.9 ms`, `tpot = 2.77 ms`), **`2.95×`** faster end-to-end (**`3.19×`** faster decode) than `nospec`.

---

## 5. Shortlist, Pairwise Trap & Probe Plan

### 5.1 Pairwise vs Portfolio Insight

In head-to-head `total_ms` wins out of 48 scenarios:
- `r2_s180_c512_nospec` beats `s180_c128` (`48/48`), `s144_nospec` (`45/48`, 3 compute-bound ties), `s96_nospec` (`45/48`), `s156_spec2` (`32/48`), `s144_spec3` (`32/48`).
- **`r2_s156_c512_spec2` beats `r2_s144_c512_spec3` `32/48`** pairwise because it suffers smaller H2D amplification when speculation fails. Yet **`select_shortlist(budget_k=2)` picks `spec3` alongside `s180_nospec` (`0.0%` worst-case regret)**: once `s180_nospec` hedges the low-acceptance/low-skew regimes, `spec3` strictly dominates `spec2` in the high-acceptance/high-skew upside regime.

### 5.2 VoI Probe Ranking (`plan_discriminating_probes`)

| Rank | `probe_id` | Variant | Cost | Separation | Decision Flips | Score / Cost |
|---:|---|---|---:|---:|---:|---:|
| 1 | **`probe_s144_baseline_cold`** | `r2_s144_c512_nospec` | 1.00 | 3.7328 | 4 | **9.3320** |
| 2 | `probe_s180_c512_cold` | `r2_s180_c512_nospec` | 1.10 | 3.7723 | 4 | 8.5735 |
| 3 | `probe_s156_spec2_cold` | `r2_s156_c512_spec2` | 1.15 | 3.8979 | 4 | 8.4736 |
| 4 | `probe_s180_c128_cold` | `r2_s180_c128_nospec` | 1.15 | 3.7775 | 4 | 8.2121 |
| 5 | `probe_s144_spec3_cold` | `r2_s144_c512_spec3` | 1.20 | 3.9285 | 4 | 8.1844 |

*Transparency note*: `probe_s144_spec3_cold` exhibits slightly higher raw separation (`3.9285` vs `3.7328`), but receives higher assigned probe cost (`1.20` vs `1.00`) reflecting up to `~3.4×` longer worst-case wall-clock risk under unpinned H2D fallback and confounding between H2D bandwidth and MTP acceptance. Running `r2_s144_c512_nospec` first cleanly resolves pinning fallback before testing MTP acceptance.

---

## 6. InfraRig UX & API Friction Log

### What Worked Smoothly
- **Decoupled hybrid `ModelArch`**: `num_layers=88, full_attn_layers=8, linear_attn_layers=40, moe_layers=40, moe_latent_size=1024, mlp_matrices=2` worked natively and automatically emitted split `moe_latent_proj` + `shared_ffn` operator specs.
- **Built-in host-RAM pinning audit**: `estimate_memory_budget()` and `audit_model_migration()` natively fired high-severity `host_pin_overflow:target` with exact overflow bytes and recommended lowering the H2D sensitivity floor to `~1 GB/s`, while `usable_capacity_bytes` preserved exact MiB precision without `bps` truncation.
- **Clean `--prefetch 1` composition**: `expert_cache_op@1` + `batch_fork@1` + `batch_join@1(branches=2)` expressed overlapped H2D + GPU execution sharing one physical `pcie_h2d` flow with zero duplicated resources.
- **Uncached `spec_batcher@1` (`use_cache=False`)**: Removed unnecessary `prefix_cache@1` boilerplate for cold single-sequence workloads.
- **Exact rational quantization**: Custom `DType("q8_0", "17/2", "int8")` worked seamlessly across `QuantPolicy` and `derive_layer_params()`.
- **Memoization & dual-backend parity**: `model.sha256` memoization cut DES runs by **`44.4%`** (`288 -> 160`), and `HeapScheduler == SimPyScheduler` passed bit-identically across all 6 topologies on the first run.
- **Portfolio-aware `select_shortlist()`**: Correctly exposed the `spec2` vs `spec3` pairwise-vs-regret trap (`0.0%` regret).

### Friction Points & Workarounds
1. **Cross-`K` `spec_accept_factor()` limitation**: `spec_accept_factor(draft_tokens=K)` bakes fixed-length `spec_accept_weights` (length `K+1`) into scenario dicts, which breaks when comparing `spec=2` and `spec=3` in one sweep. *Workaround*: swept normalized `spec_level ∈ [0, 1]` and called `spec_accept_distribution(draft_tokens=cfg.spec_tokens, ...)` inside each variant's `build_model()`.
2. **`audit_model_migration()` assumes full-model GPU residency**: Even when `offload_weight_bytes` is provided for a hybrid CPU/GPU engine, `audit_model_migration()` charges all `40 × 512` experts into GPU VRAM and raises `memory_overflow:target` against the full `68.2 GiB` model rather than per-slot cache allocations. *Workaround*: ran `estimate_memory_budget()` per variant with `expert_cache_bytes` in `summary["total_weight_bytes"]`.
3. **Opaque `unseen_operator_family` classification for latent MoE**: `moe_latent_proj` and `shared_ffn` both map to generic `("gemm", "default")`, so `audit_model_migration()` reported `unseen_operator_family = 0` despite introducing latent-compressed `mlp_matrices=2` MoE layers.
4. **No multi-factor partial-dependence output in `summarize_uncertainty_sensitivity()`**: `factor="cartesian"` requires careful `scenario_meta` dict keying (well-documented in `docs/en/ARCHITECTURE_V03B.md` §4.4, avoiding bugs), but skips 1D `factor_sweeps` / `ranking_reversals`.
5. **Multi-objective `unanimous_exclusions` surprise on single-metric calls**: `select_shortlist(..., primary_objective="tpot_ms")` marks `r2_s180_c128_nospec` as `"dominated"` even though it ties `c512` on `tpot_ms` (because `c128` is dominated on `prompt_ms`/`total_ms`). Mathematically correct, worth clarifying in docs/field names.
6. **GGUF / Mamba-2 convenience gaps**: `Q8_0` (`17/2`) is not a pre-defined constant in `infrarig/library/quant.py` alongside `NVFP4`/`MXFP4`/`W4A16_G128`, and `ModelArch.from_hf_config()` lacks direct key mapping for `nemotron_h_moe` fields (`ssm_heads`, `ssm_d_state`).
7. **Memoryless `expert_cache_op@1` & manual prefetch wiring**: Steady-state per-step LRU hit rate does not carry warm cache state across chunk boundaries, and `--prefetch 1` overlap must be manually wired with `batch_fork@1` / `batch_join@1`.
8. **Pure-Python DES wall-clock speed**: `160` exact runs (128 decode steps × 10-operator pipeline) + `6` `SimPy` parity runs took `~53 s` (`~1m51s` for generate + `--verify`). Acceptable offline, noticeable for interactive iteration.

---

## 7. Reproducibility & Verification

```powershell
# Regenerate out/predictions.json
uv run --offline --no-project --with simpy==4.1.2 python experiments/strata/agent_blind_trial_r2/study.py

# Determinism, schema, diff-integrity, and SimPy parity verification
uv run --offline --no-project --with simpy==4.1.2 python experiments/strata/agent_blind_trial_r2/study.py --verify
```

Verified output:
- `out/predictions.json` SHA-256: `48745a879719e9a955a37479c6429a2346b8af27f57ce03a8a58ae59a6b74849`
- `--verify`: `[verify OK]`, `simpy_parity=True (6 variants)`, `0` high-severity `model_diff` flags.
