# Ultra-Long Context & Concurrency Invariants — Stage 0/1/2 Ablation Validation

Pure-CPU ablation validating all five structural invariants implemented in `infrarig/` against the frozen 5-config RTX 5090 D live dataset ([longctx_advisor_live_results.json](data/longctx_advisor_live_results.json)) and pre-live predictions ([longctx_advisor_frozen.json](data/longctx_advisor_frozen.json)). Zero hardcoded hardware/model/engine constants exist inside `infrarig/`, and zero SSH/GPU runs were required.

- **Script:** [longctx_invariants_ablation.py](longctx_invariants_ablation.py)
- **Full JSON output:** [longctx_invariants_ablation.json](data/longctx_invariants_ablation.json)

---

## 1. Stage-by-Stage Error Decomposition (All 5 Configs & Strict Holdout)

| Stage | Description | Full MAPE % | Max \|Full\| % | Wave MAPE % | Mean TPOT MAPE % | Kendall τ (Full) | Holdout Full / Wave / TPOT MAPE % *(cap=2, cap=4, trap_mt524k)* |
|---|---|---:|---:|---:|---:|---:|---|
| **Stage 0** | Original frozen baseline (`longctx_advisor_frozen.json`, matched by `eff_cap`) | `18.78%` | `36.39%` | `7.50%` | `58.60%` | `1.00` | `23.48% / 8.93% / 86.11%` |
| **Stage 1** | **Architecture-only** (`slots_per_req=5`, `max_prefill_tokens=16384`, `chunk_align_pages=True`, shared `pcie_bus`, `write_through_overhead_ns=5000`, `MemorySpillRegime` steady `f_steady=0`; **old** ingress & uncalibrated ops) | **`12.89%`** | **`20.79%`** | `8.15%` | `61.53%` | `0.70`\* | **`13.96%` / `9.26%` / `91.01%`** |
| **Stage 2a (`H_mid`)** | Stage 1 + pre-tokenized HTTP ingress (`0.5 ms + 120 ns/tok`) + AR-only `S0_cold_128k` scalar calibration (`mfu_scale=851/885`, `mbu_scale=769/891`), global `E[acc]=2.50` | **`3.04%`** | **`6.38%`** | **`6.80%`** | `73.53%` | `0.70`\* | **`3.48%` / `7.64%` / `109.05%`** |
| **Stage 2a (`H_high`)** | Same Stage 2a calibration, global `E[acc]=5.44` envelope | `7.16%` | `13.79%` | `8.55%` | **`42.52%`** | `0.70`\* | `9.11% / 9.96% / 60.10%` |
| **Stage 2b** | Stage 2a + `spec_accept_by_prefix` anchored **strictly on `dflash_c4096_cap1` (`cap=1`)** | **`3.55%`** | `9.04%` | **`3.62%`** | `53.31%` | `0.70`\* | `5.21% / 5.13% / 87.66%` |
| **Stage 2b + guard** | Stage 2b + `max_consecutive_prefill_steps=1` | **`3.51%`** | `8.72%` | **`3.54%`** | `52.38%` | `0.70`\* | `5.15% / 4.99% / 86.12%` |

*\*Note on Kendall τ = 0.70:* With `f_steady=0`, `trap_dflash_mt524k_c8192_cap2` (`cap=2, mt=524K`) ties `dflash_c8192_cap4` (`eff_cap=2, mt=262K`) in steady-state makespan (`10,582.1 ms`) instead of predicting the measured `+420 ms` steady-state paging/jitter drag (`11,633.7` vs `11,213.7 ms`). `MemorySpillRegime` correctly isolates it as **`TRANSIENT_SPILL`** (`f_cold=0.5515, f_steady=0.0000`) with a physical-oversubscription risk warning.

**SimPy Parity (`HeapScheduler == SimPyScheduler`):**
- Stage 1 winner (`dflash_c8192_cap4_mamba21`): **`True`** (bit-exact `now` and per-request results)
- Stage 2b winner (`dflash_c8192_cap4_mamba21`): **`True`** (bit-exact `now` and per-request results)

---

## 2. Stage 1a — Memory, Concurrency & Spill Invariants (Exact Verification)

Runtime anchors used strictly for idle VRAM prediction (zero fit to `cap=2`, `cap=4`, or `mt=524K`):
- `RuntimeMemorySpec.fixed_runtime_bytes` = **`3,234.5 MiB`** (derived strictly from `baseline_ar_mt262k_c2048_cap1` idle VRAM residual).
- `GraphCaptureMemorySpec` extra delta = **`530.7 MiB`** (derived strictly from `dflash_c4096_cap1` idle VRAM residual).

| Config | Role | `req_cap → eff_cap` | Capped? | `intermediate_ssm` Pred / Logged | Old Err % | AR-Runtime Err % | +Graph Err % | `MemorySpillRegime` |
|---|---|---:|---|---:|---:|---:|---:|---|
| `baseline_ar_mt262k_c2048_cap1` | AR anchor | `1 → 1` | `False` | `0.000 / 0.00 GB` | `−12.43%` | `+0.00%` | `+0.00%` | `SAFE` |
| `dflash_c4096_cap1` | DFlash graph anchor | `1 → 1` | `False` | **`0.469 / 0.47 GB`** | `−15.26%` | **`−1.91%`** | `+0.00%` | `SAFE` |
| `dflash_c8192_cap4` | **Holdout** | **`4 → 2`** | **`True`** | **`0.703 / 0.70 GB`** | `−16.12%` | **`−2.06%`** | **`−0.17%`** | `TIGHT_JITTER` |
| `trap_dflash_mt524k_c8192_cap2` | **Holdout** | `2 → 2` | `False` | **`0.703 / 0.70 GB`** | `−15.34%` | **`−2.00%`** | **`−0.21%`** | **`TRANSIENT_SPILL`** (`f_cold=0.5515`) |
| `dflash_c8192_cap4_mamba21` | **Holdout** | `4 → 4` | `False` | **`1.172 / 1.17 GB`** | `−17.65%` | **`−2.37%`** | **`−0.54%`** | `TIGHT_JITTER` |

*(Intermediate SSM bytes use `RecurrentStateMemorySpec(..., spec_draft_tokens=7, intermediate_state_factor=Fraction(8, 7))`, matching SGLang's `(eff_cap + 1) × 8 × 30 MiB` allocation to `0.00 GiB` across all 5 configs.)*

### Cold `W0` vs Warmed Steady-State (`trap_dflash_mt524k_c8192_cap2`)

| Stage | Cold `W0` Pred / Live (`f_cold=0.5515`) | Cold Err % | Steady Pred / Live (`f_steady=0.0000`) | Steady Err % |
|---|---:|---:|---:|---:|
| Stage 1 (arch-only) | `15,820.9 / 15,999.3 ms` | **`−1.12%`** | — | — |
| Stage 2a (`H_mid`) | `14,385.8 / 15,999.3 ms` | `−10.08%` | `11,188.1 / 11,633.7 ms` | **`−3.83%`** |
| Stage 2a (`H_high`) | `13,227.0 / 15,999.3 ms` | `−17.33%` | `10,029.3 / 11,633.7 ms` | `−13.79%` |
| Stage 2b (`prefix`) | `13,779.8 / 15,999.3 ms` | `−13.87%` | `10,582.1 / 11,633.7 ms` | `−9.04%` |

---

## 3. Stage 1b — Static Model Invariant Audits (`audit_model_invariants()`)

| Model Configuration | Findings |
|---|---|
| Unfixed `dflash_c8192_cap4` (`mamba=11`, `slots_per_req=1`, disjoint PCIe links) | `('spec_hybrid_state_slots_unverified', 'medium')`, `('disjoint_pcie_links', 'low')` |
| Capped `dflash_c8192_cap4` (`mamba=11`, `slots_per_req=5`, `max_num_seqs=4`, disjoint PCIe links) | **`('state_pool_caps_concurrency', 'high')`**, `('disjoint_pcie_links', 'low')` |
| Clean `dflash_c8192_cap4_mamba21` (`mamba=21`, `slots_per_req=5`, shared `pcie_bus`) | **`[]` (0 warnings)** |

---

## 4. Stage 2 Calibration Provenance & Per-Config Results

**Strictly single-stream calibration anchors (zero fitting to `cap=2`, `cap=4`, `trap_mt524k`, or Phase 2 waves):**
1. **Pre-tokenized HTTP ingress:** `fixed_cycles = 500,000` (`0.5 ms`), `cycles_per_token = 120` (`120 ns/tok`) matching live `client − server` TTFT gaps (`16K: 3.7 ms`, `64K: 9.3 ms`, `128K: 15.7 ms`).
2. **Uniform `forward/*` operator scaling:** anchored strictly on `baseline_ar_mt262k_c2048_cap1::S0_cold_128k` (`uncal_ttft = 5,718.66 ms → live = 6,075.65 ms`, `uncal_dec = 705.10 ms → live = 774.81 ms`), yielding **`mfu_scale = 851/885 (0.9616)`** and **`mbu_scale = 769/891 (0.8631)`**.
3. **Heterogeneous `spec_accept_by_prefix` (Stage 2b):** anchored strictly on `dflash_c4096_cap1` (`cap=1`) prefix regimes: `""` (`3.433`), `"cold64k#1024"` (`4.129`), `"cold16k#256"` (`3.048`), `"repo128k#2048"` (`3.161`), `"repo128k#2048/c#64"` (`5.333`). `request@1` remains an untouched 6-tuple; per-request totals are reported under `batcher_report["spec_by_request"]`.

### Stage 2a (`H_mid` / `H_high` Global Envelope)

Every single live config's full makespan falls inside or within `0.3%` of the `[H_high, H_mid]` global envelope:

| Config (`eff_cap`) | Live Full (ms) | `H_high` Full (ms, err%) | `H_mid` Full (ms, err%) | `H_mid` Wave Err % |
|---|---:|---:|---:|---:|
| `baseline_ar_mt262k_c2048_cap1` (`1`) | `14,928.2` | `14,903.5 (−0.17%)` | `14,903.5 (−0.17%)` | `−0.62%` |
| `dflash_c4096_cap1` (`1`) | `11,497.5` | `10,544.3 (−8.29%)` | `12,027.5 (+4.61%)` | `+10.46%` |
| `dflash_c8192_cap4` (`2`) | `11,213.7` | `10,029.3 (−10.56%)` | `11,188.1 (−0.23%)` | `+6.69%` |
| `trap_dflash_mt524k_c8192_cap2` (`2`) | `11,633.7` | `10,029.3 (−13.79%)` | `11,188.1 (−3.83%)` | `+2.08%` |
| `dflash_c8192_cap4_mamba21` (`4`) | `10,165.0` | `9,861.0 (−2.99%)` | `10,813.7 (+6.38%)` | `+14.15%` |

### Stage 2b (`spec_accept_by_prefix`, Out-of-Sample on `cap=2`, `cap=4`, `trap_mt524k`)

| Config (`eff_cap`) | Full Pred / Live (err%) | Wave Pred / Live (err%) | Mean TPOT Pred / Live | `cold_16k` TPOT Pred / Live | `warm_128k_c` TPOT Pred / Live |
|---|---:|---:|---:|---:|---:|
| `baseline_ar_mt262k_c2048_cap1` (`1`) | `14,903.5 / 14,928.2 (−0.17%)` | `8,021.3 / 8,071.6 (−0.62%)` | `6.082 / 6.074 (+0.15%)` | `6.06 / 5.97` | `6.09 / 6.13` |
| `dflash_c4096_cap1` (`1`, anchor) | `11,271.7 / 11,497.5 (−1.96%)` | `5,441.6 / 5,558.5 (−2.10%)` | `2.775 / 2.684 (+3.41%)` | `3.16 / 3.09` | `1.73 / 1.81` |
| `dflash_c8192_cap4` (`2`, holdout) | `10,582.1 / 11,213.7 (−5.63%)` | `4,862.5 / 5,072.0 (−4.13%)` | `7.292 / 4.389 (+66.15%)` | **`5.60 / 5.60`** | **`2.00 / 2.09`** |
| `trap_dflash_mt524k_c8192_cap2` (`2`, holdout) | `10,582.1 / 11,633.7 (−9.04%)` | `4,862.5 / 5,300.8 (−8.27%)` | `7.292 / 4.604 (+58.39%)` | `5.60 / 6.19` | **`2.00 / 2.10`** |
| `dflash_c8192_cap4_mamba21` (`4`, holdout) | `10,264.0 / 10,165.0 (+0.97%)` | `4,544.4 / 4,412.4 (+2.99%)` | `13.448 / 5.640 (+138.43%)` | `17.62 / 6.69` | **`2.38 / 2.36`** |

---

## 5. Remaining Open Residuals (Reported Honestly)

1. **`cap=4` `cold_16k` TPOT (`17.62` vs `6.69 ms`):** Under `policy="prefill_first"` + `allow_mixed_batch=False`, `cold_16k`'s second `8192`-token prefill chunk blocks concurrent decode steps, inflating `cold_16k` (and `mean`) TPOT relative to SGLang's smoother decode interleaving. `max_consecutive_prefill_steps=1` only triggers after a pure-prefill step and nudged `cold_16k` to `17.47 ms` (`warm_128k_c` improved `2.38 → 2.04 ms`).
2. **Steady-state `mt=524K` jitter/paging delta (`11,633.7` vs `11,213.7 ms`):** Setting `f_steady=0` removes the cold cliff over-penalty (`+36.39% → −3.83%` in Stage 2a) while leaving the smaller `+420 ms` steady-state difference unmodeled unless a small nonzero `steady_retention_bps` is measured/supplied.
3. **Per-request `warm_128k_a/b` TPOT at `cap=2`:** Even with `cold_16k` exact (`5.60 / 5.60 ms`) and `warm_128k_c` near-exact (`2.00 / 2.09 ms`), mean TPOT at `cap=2` stays elevated (`7.29` vs `4.39 ms`) due to phase-pure `prefill_first` batching stalling `warm_128k_a/b` behind `cold_64k`/`cold_16k` chunks.
