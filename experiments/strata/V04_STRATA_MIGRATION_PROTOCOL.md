# v0.4 · Prospective Cross-Engine Hybrid-MoE Migration Protocol (`v04-strata-migration`)

**FROZEN — awaiting live RTX 5090 D Top-1 probe and randomized-block reveal on Windows Strata (`Nemotron-3.5-Super-120B-A12B-NVFP4`).**

This protocol pre-registers the prospective RTX 5090 D live validation for **v0.4 cross-engine, cross-architecture migration** (`WSL2 SGLang Qwen4-35B-A3B-NVFP4` pure-GPU → `Windows Strata Nemotron-3.5-Super-120B-A12B-NVFP4` CPU/GPU hybrid LRU expert-cache offloading) **AND** a side-by-side blind evaluation of an **external Coding Agent** (`experiments/strata/agent_blind_trial/`, built strictly from InfraRig documentation, examples, and library source with zero hints and zero inspection of `experiments/strata/` or `experiments/qwen/`).

All VRAM budgets, migration audits, no-prior physical sensitivity envelopes, competing hypotheses, Top-1 probe selection, closed-form 1-probe calibration formulas, and BOTH the **Expert Reference** (`v04_strata_migration_frozen.json`) and **Blind External Agent** (`agent_blind_trial/out/predictions.json`) predictions are frozen and committed to Git **before** any command is executed on `strata-nemotron.exe`.

---

## 1. Zero-Leakage Isolation & Distinction from Archived `strata-prior`

1. **Strict isolation from `strata-prior`:**
   - Earlier archived `strata-prior` (`experiments/strata/FIRST_TRIAL_PROTOCOL.md`) tested only an 8-token fixed teacher-forcing 32-step decode micro-trial varying `--prefetch 0/1/2` at a single fixed `--expert-slots` (`184`) and single `--chunk`.
   - This study evaluates a completely unseen **2048-token natural-prose prefill + 64-token greedy decode** workload (`data/v04_strata_unseen_prompt_ids.txt`, tokenized pure-CPU from `models/tokenizer`, `--temp 0`) across a **3D deployment matrix** (`--expert-slots ∈ {64, 128, 160, 176, 256}` × `--chunk ∈ {256, 1024, 2048}` × `--spec ∈ {0, 3}`) with `--prefetch 1` held constant.
2. **Zero Strata GPU runs prior to freeze:**
   - Only static binary GGUF header metadata (`Nemotron-3.5-Super-120B-A12B-NVFP4-0000{1,2}-of-00002.gguf`, `66.70 GiB`), static CLI/allocation source (`nemo_main.cpp`, `nemo_model.cpp` confirming per-layer `--expert-slots` semantics), and pure-CPU BPE tokenization were performed before freeze.
3. **Blind External Agent isolation:**
   - A fresh `Gemini Helium (High)` subagent (`agent_blind_trial/`) received only the static hardware/model brief and built its entire simulation (`study.py` + `out/predictions.json`) solely from `README.md`, `docs/`, `examples/`, and `infrarig/` source, with zero access to `experiments/strata/`, `experiments/qwen/`, SSH, or GPU hardware.

---

## 2. Seven Candidate Strata Deployment Configurations

All 7 configurations run `build\Release\strata-nemotron.exe` (commit `2064d007`) with `--gguf Nemotron-3.5-Super-120B-A12B-NVFP4-00001-of-00002.gguf --max-context 4096 --kv-base 4096 --prefetch 1 --skip-w 0 --tail-skip 0 --prompt-skip-w 0 --bench <ids> --ctx 2048 --gen 64 --temp 0`, varying only `(--expert-slots, --chunk, --spec)`:

| `variant_id` | `--expert-slots` (per layer) | `--chunk` | `--spec` | Pred VRAM (MiB) | Pred Regime (`usable=30991`, `hwm=92%`) | Role |
|---|---:|---:|---:|---:|---|---|
| `st_s256_c1024_nospec` | 256 | 1024 | 0 | ~38,188 (`123.2%`) | **`overflow`** | Intentional 50%-cache overflow boundary check |
| `st_s64_c1024_nospec` | 64 | 1024 | 0 | ~15,028 (`48.5%`) | `safe` | Max VRAM headroom, highest PCIe miss rate |
| `st_s128_c1024_nospec` | 128 | 1024 | 0 | ~22,748 (`73.4%`) | `safe` | Balanced GPU cache vs VRAM headroom |
| `st_s176_c1024_nospec` *(baseline)* | 176 | 1024 | 0 | ~28,538 (`92.1%`) | `high_watermark` | High GPU cache (`34.4%`), 2-chunk prefill |
| `st_s176_c256_nospec` | 176 | 256 | 0 | ~28,231 (`91.1%`) | `safe` | 8-chunk prefill (heavy PCIe expert re-streaming) |
| `st_s176_c2048_nospec` | 176 | 2048 | 0 | ~29,050 (`93.7%`) | `high_watermark` | Single-chunk prefill (minimum prefill PCIe traffic) |
| `st_s160_c1024_spec3` | 160 | 1024 | 3 | ~27,447 (`88.6%`) | `safe` | MTP `--spec 3` (41 MoE layers, unknown accept vs 4-tok expert union) |

---

## 3. Physics Model, No-Prior Sensitivity, Top-1 Probe & Closed-Form Calibration

1. **Migration audit (`audit_model_migration`):** Compares source SGLang `Qwen4-35B-A3B-NVFP4` against pure-GPU `Nemotron-3.5-Super-120B-A12B-NVFP4` on 32 GiB RTX 5090 D, flagging `safe -> overflow` (`> 2×` VRAM capacity) and `quant_or_backend_changed` (`Q8_0` attention/lm_head + cross-engine SGLang → Strata).
2. **Strata Hybrid Expert-Cache DES Model (pure-catalog `Workspace`):**
   - Decoupled `8 GQA + 40 Mamba-2 SSM + 40 (or 41) Latent-MoE` GPU operators in parallel (`batch_join(branches=2)`) with a shared `pcie_h2d` `Flow` driven by `batch_transfer_op@1` carrying prefill chunk-eviction traffic (`1.00× / 1.94× / 7.51×` of `59.06 GiB` across `chunk = 2048 / 1024 / 256` from deterministic LRU simulation) and decode miss traffic (`64 × L_moe × E_unique(step) × miss(slots) × 2.953 MiB`).
3. **No-prior full-domain sensitivity (`run_uncertainty_sensitivity`):**
   - `pcie_h2d_bw_gbs in [12, 52]` (5 points), `decode_miss_176 in [0.15, 0.70]` (5 points), `mtp_accept_mean in [1.0, 4.0]` (5 points).
4. **Top-1 VoI probe & closed-form 1-probe calibration (zero fit to held-out configs):**
   - Top-1 probe: `probe_s176_c1024_full` (`st_s176_c1024_nospec`, `2048p+64g`).
   - From `(obs_prompt_ms, obs_decode_ms)` alone, infer effective PCIe H2D bandwidth `bw_eff` (from prefill H2D bytes over `obs_prompt_ms - T_gpu_prefill_ms`) and decode miss rate `miss_176` (from `obs_decode_ms - T_gpu_decode_ms` at `bw_eff`), then scale to other slot counts via linear non-resident fraction `miss(S) = clip(miss_176 * (512 - S) / (512 - 176), 0.02, 0.95)` (zero fit to `S=64/128/160`, `chunk=256/2048`, or `--spec 3`!).

---

## 4. Pre-Registered Exit Gates (Immutable)

1. **Gate 1 (VRAM Capacity & Overflow Boundary):** `7/7 (100%)` binary feasibility accuracy (`overflow` = CUDA allocation error or `nvidia-smi` spillover above `30,991 MiB`), AND feasible `6/6` predicted VRAM MAPE **`<= 10.0%`**.
2. **Gate 2 (No-Prior Physical Envelope Coverage):** Pre-frozen no-prior physical envelopes cover the Top-1 probe (`prompt_ms` and `decode_ms`) AND **`>= 5/6`** held-out feasible configs on `total_ms` and `tpot_ms`.
3. **Gate 3 (Config Shortlist & Ranking):** `K=2` shortlist observed Regret **`<= 5.0%`** on `total_ms` (makespan) AND **`<= 5.0%`** on `tpot_ms`, AND decidable (`> 3%`) `total_ms` pairwise ranking accuracy **`>= 80.0%`**.
4. **Gate 4 (Post-1-Probe Quantitative Accuracy & Integrity):** Post-1-probe held-out 6-config `total_ms` MAPE **`<= 20.0%`** (cross-engine CPU/GPU offloading tier), `SimPyScheduler` parity **`passed`**, cross-block relative MAD **`<= 10.0%`**, plus full side-by-side scoring of the **Blind External Agent** (`agent_blind_trial/out/predictions.json`) on the exact same ground truth.

---

## 5. Two-Stage Live Execution Plan

1. **Stage A:** Test overflow config `st_s256_c1024_nospec` + run Top-1 probe `probe_s176_c1024_full` (`2` reps on `st_s176_c1024_nospec`) → `data/v04_strata_probe_observed.jsonl`.
2. **Stage B:** Run `2` randomized interleaved blocks across all `6` feasible configs (`12` fresh runs) on `v04_unseen_prompt_ids.txt` (`--ctx 2048 --gen 64 --temp 0`), capturing `nvidia-smi` peak VRAM + Strata's exact `prompt_ms`, `decode_ms`, `expert hit %`, `misses`, `step p50`, and `spec` accepted tokens/window → `data/v04_strata_reveal_observed.jsonl` and `data/v04_strata_vram_observed.json`. Confirm GPU returns to `0 MiB, 0 %`.
