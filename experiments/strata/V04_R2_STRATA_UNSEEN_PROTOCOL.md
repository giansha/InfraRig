# v0.4-R2 · Unseen Decode-Heavy Hybrid-MoE Strata Benchmark Protocol (`v04-r2-strata-unseen`)

**FROZEN — awaiting live RTX 5090 D Top-1 probe and randomized-block reveal on Windows Strata (`Nemotron-3.5-Super-120B-A12B-NVFP4`).**

This protocol pre-registers the prospective Round-2 RTX 5090 D validation for **InfraRig `v0.4` (`9924cb5`)** on a fresh, unseen **decode-heavy** Windows Strata workload (`512`-token prompt + `128`-token greedy decode, `max_context=4096`, `--prefetch 1`, `--temp 0`), exercising every `v0.4` library upgrade natively:

1. Exact `usable_capacity_bytes=30991 * 1024**2` and **Host-RAM pinning budget** (`host_memory_bytes=int(55.84 * 1024**3)`, `offload_weight_bytes=59.0625 GiB`) triggering `host_pin_overflow:target` with `recommended_h2d_floor_gbps=1.0`.
2. Native `ModelArch.from_hf_config()` derivation for interleaved Latent-MoE (`hybrid_override_pattern` with `8 *`, `40 M`, `40 E`, `moe_latent_size=1024`, `mlp_matrices=2`), verifying exact `59.0625 GiB` routed expert weights and `derive_layer_params()` compatibility (no `287.7 GiB` proxy inflation).
3. Pure-catalog `v0.4` DES blocks: `expert_cache_op@1` (analytical skewed LRU law driven by `routing_skew_bps`, binding shared `pcie_h2d` `Flow`), `batch_fork@1` + `batch_join@1` (parallel GPU compute vs H2D prefetch overlap), and `spec_batcher@1` (via `spec_serving_batcher(..., use_cache=False)` with zero dummy `prefix_cache` wiring).
4. Fixed `select_shortlist(budget_k=2)` tie-break eliminating dominated candidates from slot 2, plus **unclamped** closed-form 1-probe calibration (`bw_eff >= 0.25 GB/s`, never clamped at `8 GB/s`) over `(bw_eff, routing_skew_bps)`.

All VRAM budgets, migration audits, no-prior physical sensitivity envelopes, competing hypotheses, Top-1 probe selection, and closed-form 1-probe calibration rules are frozen in `v04_r2_strata_unseen_frozen.json` **before** any Round-2 GPU run executes on `strata-nemotron.exe`.

---

## 1. Strict Isolation & Zero-Leakage Rules

1. **Unseen decode-heavy workload:** `experiments/strata/data/v04_r2_unseen_prompt_ids.txt` (512 tokens, distinct from Round-1's 2048-token prose prompt), `--ctx 512 --gen 128 --temp 0 --max-context 4096 --kv-base 4096 --prefetch 1`.
2. **Round-1 immutability:** No Round-1 frozen file (`v04_strata_migration_*`, `agent_blind_trial/*`, `data/v04_strata_*`) is modified or overwritten.
3. **Zero hard-coded Round-1 hit rates:** Expert cache hit rates are governed exclusively by `expert_cache_op@1`'s analytical skewed LRU equation parameterized by `routing_skew_bps`.
4. **Side-by-side external evaluation:** Post-reveal `--score` evaluates both the immutable Formal `v0.4-R2` Reference and the isolated Round-2 Blind External Agent (`agent_blind_trial_r2/out/predictions.json`, when present) on the exact same live RTX 5090 D ground truth.

---

## 2. Seven Candidate Strata Deployment Configurations

All 7 configurations run `build\Release\strata-nemotron.exe` with `--max-context 4096 --kv-base 4096 --prefetch 1 --skip-w 0 --tail-skip 0 --prompt-skip-w 0 --bench <ids> --ctx 512 --gen 128 --temp 0`, varying only `(--expert-slots, --chunk, --spec)`:

| `variant_id` | `--expert-slots` (per layer) | `--chunk` | `--spec` | MoE Layers | Pred VRAM (MiB) | Pred Regime (`usable=30991`, `hwm=92%`) | Role |
|---|---:|---:|---:|---:|---:|---|---|
| `r2_s224_c512_nospec` | 224 | 512 | 0 | 40 | ~34,328 (`110.8%`) | **`overflow`** | Intentional VRAM overflow boundary check |
| `r2_s96_c512_nospec` | 96 | 512 | 0 | 40 | ~18,888 (`60.9%`) | `safe` | High VRAM headroom, higher H2D miss rate |
| `r2_s144_c512_nospec` *(baseline)* | 144 | 512 | 0 | 40 | ~24,678 (`79.6%`) | `safe` | Balanced 1-chunk prefill baseline |
| `r2_s180_c512_nospec` | 180 | 512 | 0 | 40 | ~29,021 (`93.6%`) | `high_watermark` | Max feasible slots, 1-chunk prefill |
| `r2_s180_c128_nospec` | 180 | 128 | 0 | 40 | ~28,713 (`92.7%`) | `high_watermark` | Max feasible slots, 4-chunk prefill |
| `r2_s156_c512_spec2` | 156 | 512 | 2 | 41 | ~26,952 (`87.0%`) | `safe` | MTP speculative `draft=2` (verify width 3) |
| `r2_s144_c512_spec3` | 144 | 512 | 3 | 41 | ~25,468 (`82.2%`) | `safe` | MTP speculative `draft=3` (verify width 4) |

---

## 3. Physics Model, Host-Pin Sensitivity & Unclamped 1-Probe Calibration

1. **Migration audit (`audit_model_migration`):** Compares source SGLang `Qwen4-35B-A3B-NVFP4` against target `Nemotron-3.5-Super-120B-A12B-NVFP4` with `host_memory_bytes=int(55.84 * 1024**3)` and `offload_weight_bytes=59.0625 GiB`, triggering both `memory_overflow:target` (un-offloaded) and `host_pin_overflow:target` (`recommended_h2d_floor_gbps=1.0`).
2. **Pure-catalog `v0.4` DES topology:**
   - Entry `batch_fork@1` fans out each `batch@1` into parallel Branch 1 (GPU resident `8 GQA + 40 Mamba-2 SSM + 40/41 Latent-MoE + shared FFN + lm_head`) and Branch 2 (`expert_cache_op@1` bound to shared `pcie_h2d` `Flow`), synchronized by `batch_join@1(branches=2)` -> `step_finish@1`.
   - Speculative variants (`spec=2`, `spec=3`) use `spec_serving_batcher(..., use_cache=False)` (`spec_batcher@1`) with zero `prefix_cache@1` wiring and an explicit 1-layer MTP draft chain on `draft_dispatch` / `draft_done`.
3. **Host-pin-aware no-prior sensitivity (`run_uncertainty_sensitivity`):**
   - `pcie_h2d_bw_gbs`: `[1.0, 2.0, 5.0, 15.0, 52.0]` (full physical domain down to the `1.0 GB/s` unpinned staging floor).
   - `routing_skew_bps`: `[0, 3000, 6000, 8500]` (analytical skewed LRU hit law in `expert_cache_op@1`).
   - `spec_accept_frac`: `[0.0, 0.5, 1.0]` mapping to full domain `[1, draft+1]` via `spec_accept_distribution()` for both `spec=2` (`[1, 3]`) and `spec=3` (`[1, 4]`).
4. **Top-1 VoI probe & unclamped closed-form 1-probe calibration:**
   - Selects Top-1 probe via `plan_discriminating_probes()`.
   - From the single probe's `(obs_prompt_ms, obs_decode_ms)` alone, minimizes the exact log-ratio residual against `expert_cache_op@1`'s analytical `(bytes_p(s), bytes_d(s))` over `routing_skew_bps in [0, 9500]` with closed-form `bw_eff` (lower bound `0.25 GB/s`, upper bound `60.0 GB/s`, **never** clamped at `8.0 GB/s`), then extrapolates zero-fit to all 6 feasible configs through the identical `expert_cache_op@1` DES model.
   - A secondary two-phase skew diagnostic (`prefill_hit_bps`, `decode_hit_bps`) is also logged post-reveal without altering the pre-registered primary Gate 4 score.
5. **Minimax-Regret `K=2` shortlists:** Computed strictly via `select_shortlist(budget_k=2)` for both `total_ms` and `tpot_ms`, verifying zero unanimously dominated candidates in slot 2.

---

## 4. Pre-Registered Exit Gates (Immutable)

1. **Gate 1 (VRAM Capacity & Overflow Boundary):** `7/7 (100%)` binary feasibility accuracy (`overflow` = CUDA allocation error or `nvidia-smi` spillover above `30,991 MiB`), AND feasible `6/6` predicted VRAM MAPE **`<= 10.0%`**.
2. **Gate 2 (No-Prior Physical Envelope Coverage):** Pre-frozen no-prior physical envelopes cover the Top-1 probe (`prompt_ms` and `decode_ms`) AND **`>= 5/6`** held-out feasible configs on `total_ms` and `tpot_ms`.
3. **Gate 3 (Config Shortlist & Ranking):** `K=2` shortlist observed Regret **`<= 5.0%`** on `total_ms` AND **`<= 5.0%`** on `tpot_ms`, AND decidable (`> 3%`) `total_ms` pairwise ranking accuracy **`>= 80.0%`**.
4. **Gate 4 (Post-1-Probe Quantitative Accuracy & Integrity):** Post-1-probe held-out 6-config `total_ms` MAPE **`<= 20.0%`**, `SimPyScheduler` parity **`passed`** on all 6 feasible configs, cross-block relative MAD **`<= 10.0%`**.

---

## 5. Offline Verification & Live Reveal Commands

```powershell
# Freeze study (pure CPU)
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.strata.v04_r2_strata_unseen_study --freeze

# Verify frozen SHA-256 + SimPyScheduler parity on all 6 feasible configs
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.strata.v04_r2_strata_unseen_study --verify

# Post-reveal side-by-side scoring (Formal v0.4-R2 Reference vs Round-2 Blind Agent)
uv run --offline --no-project python -m experiments.strata.v04_r2_strata_unseen_study --score
```
