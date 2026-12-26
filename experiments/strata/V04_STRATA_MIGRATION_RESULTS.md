# v0.4 · Prospective Cross-Engine Hybrid-MoE Migration & Blind Agent Reveal Results (`v04-strata-migration`)

**Status: 1/4 immutable exit gates PASS (Gate 1 VRAM `7/7` & `3.89%` MAPE PASS; Gates 2–4 honest FAIL due to unmodeled Windows 64 GiB Host-RAM unpinned `mmap`/NVMe fallback at `~1.3 GB/s` and `chunk=256` cache-warming decode speedup). Zero post-freeze edits, zero refits, zero dropped runs.**

This report documents the live RTX 5090 D Windows Strata (`build\Release\strata-nemotron.exe`, commit `2064d007`) reveal for [V04_STRATA_MIGRATION_PROTOCOL.md](V04_STRATA_MIGRATION_PROTOCOL.md), scoring **both** the immutable formal `v0.4` Reference model ([v04_strata_migration_frozen.json](v04_strata_migration_frozen.json), `SHA-256: 20020db9413306d748e6466229f6356e44168af88505c7310ae37c28aa9d28c3`, frozen at commit `d05e19f`) **and** the isolated **Blind External Agent** ([agent_blind_trial/out/predictions.json](agent_blind_trial/out/predictions.json), built by a fresh `Gemini Helium (High)` subagent reading only InfraRig's README, docs, examples, and `infrarig/` source) side by side on the exact same live hardware ground truth.

---

## 1. Side-by-Side Scorecard: Blind External Agent vs Formal `v0.4` Reference

| Metric / Gate | Threshold | Blind External Agent *(Docs+Source Only, Zero-Shot)* | Formal `v0.4` Reference *(1-Probe Clamped @ `>=8 GB/s`)* | Verdict |
|---|---|---|---|---|
| **Gate 1 · VRAM feasibility (`7` configs)** | `7/7 (100%)` | **`7/7 (100%)`** | **`7/7 (100%)`** | **PASS** |
| **Gate 1 · Feasible VRAM MAPE (`6` configs)** | `<= 10.0%` | **`3.68%`** | **`3.89%`** | **PASS** |
| **Gate 2 · No-prior envelope coverage** | Probe + `>= 5/6` | `0/6` total, `1/6` TPOT | Probe miss, `0/6` total, `1/6` TPOT | **FAIL** *(unpinned `mmap` `~1.3 GB/s` < `12 GB/s` floor)* |
| **Gate 3 · Primary `total_ms` `K=2` Regret** | `<= 5.0%` | **`0.000%`** *(hits #1 `st_s176_c2048_nospec`)* | **`0.000%`** *(hits #1 `st_s176_c2048_nospec`)* | **HIT** |
| **Gate 3 · Secondary `tpot_ms` `K=2` Regret** | `<= 5.0%` | `107.26%` *(missed `c256` decode win)* | `98.86%` *(missed `c256` decode win)* | **FAIL** |
| **Gate 3 · `total_ms` pairwise (`13` pairs)** | `>= 80.0%` | **`9/13 (69.23%)`** *(**`9/9 = 100%`** excl. `c256`)* | `8/13 (61.54%)` | **FAIL** |
| **Gate 4 · Latency MAPE (`6` configs)** | `<= 20.0%` | `93.11%` zero-shot (no probe) | `64.89%` total / `31.57%` TPOT *(clamped at `8 GB/s`)* | **FAIL** |
| **Execution integrity & stability** | `SimPy` pass, MAD `<= 10%` | `SimPy` **`passed (4/4)`** | `SimPy` **`passed (4/4)`**, max rel MAD **`2.389%`** | **PASS** |

- **Cryptographic immutability:** `v04_strata_migration_frozen.json`, `v04_strata_migration_study.py`, `V04_STRATA_MIGRATION_PROTOCOL.md`, `data/v04_strata_unseen_prompt_ids.txt`, and `agent_blind_trial/out/predictions.json` remain byte-for-byte untouched since pre-reveal freeze commit `d05e19f`.

---

## 2. Live RTX 5090 D Observations (`2` Counterbalanced Blocks × `6` Feasible + `1` Overflow Check)

Workload: unseen 2048-token natural-prose BPE IDs (`data/v04_strata_unseen_prompt_ids.txt`), `--ctx 2048 --gen 64 --temp 0 --max-context 4096 --kv-base 4096 --prefetch 1`. GPU returned to `0 MiB, 0 %`.

| Variant | `slots` | `chunk` | `spec` | Obs Peak VRAM (MiB) | Blind VRAM Pred | Ref VRAM Pred | Obs `prompt` (ms) | Obs `decode` (ms) | Obs `total` (ms) | Rel MAD (%) | Obs `tpot` (ms/tok) | Obs Expert Hit (%) | Spec tok/win |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `st_s256_c1024_nospec` | 256 | 1024 | 0 | **32,170** *(overflow/timeout 127s)* | 38,240 *(ovf)* | 38,188 *(ovf)* | — | — | — | — | — | — | — |
| **`st_s176_c2048_nospec`** ★ | 176 | 2048 | 0 | 29,642 | 29,102 | 29,050 | **64,930** | 33,445 | **98,375** | 0.981 | 530.87 | 86.2 | — |
| **`st_s176_c256_nospec`** ☆ | 176 | 256 | 0 | 29,098 | 28,283 | 28,231 | 103,715 | **16,819** | 120,534 | 0.030 | **266.96** | **88.9** | — |
| `st_s176_c1024_nospec` | 176 | 1024 | 0 | 29,330 | 28,590 | 28,538 | 90,620 | 34,859 | 125,479 | 0.156 | 553.31 | 84.9 | — |
| `st_s160_c1024_spec3` | 160 | 1024 | 3 | 29,440 | 27,499 | 27,447 | 93,284 | 33,868 | 127,152 | 0.626 | 537.59 | **60.7** | **3.35** |
| `st_s128_c1024_nospec` | 128 | 1024 | 0 | 23,570 | 22,800 | 22,748 | 95,056 | 35,729 | 130,785 | 0.413 | 567.13 | 81.4 | — |
| `st_s64_c1024_nospec` | 64 | 1024 | 0 | 15,890 | 15,080 | 15,028 | 110,613 | 33,729 | 144,342 | 2.018 | 535.38 | 74.0 | — |

*(★ = true #1 fastest `total_ms`, predicted #1 by both Blind Agent and Reference; ☆ = true #1 fastest `tpot_ms`, unexpected.)*

---

## 3. Root-Cause Diagnosis of Both Hits and Honest Misses

1. **Confirmed Physical Hit 1 — GPU VRAM Overflow & Hybrid Sizing (`7/7`, `3.7%` MAPE):** Both models accurately separated `st_s256_c1024_nospec` (overflow) from the 6 feasible Strata configs and predicted live peak VRAM within `1.8%–6.8%` across `15.9–29.6 GiB`.
2. **Confirmed Physical Hit 2 — MTP `--spec 3` Coupon-Collector Miss Collapse:** Both models warned pre-reveal that verifying 4 tokens per step expands active experts/layer from `22` toward `~82` across 41 layers, risking negative speedup under offloading. Live hardware confirmed: even with strong acceptance (`3.35 tokens/window`), `expert hit` plunged from **`84.9%` down to `60.7%` (`2.6×` more misses)**, yielding only `~2.8%` net decode gain (`33.9 s` vs `34.9 s`) while losing total latency to `c2048` by `+29.3%`.
3. **Unmodeled Mechanism 1 — Host-RAM Pinning Cliff (`~1.3 GB/s` Unpinned `mmap` vs `12–52 GB/s` Pinned PCIe):** Strata printed `no page-locked arena for the experts (59.1 GiB): copies go through the driver's staging (slower)` because `59.1 GiB` of experts exceeded the `~57 GiB` free Windows Host RAM (`64 GiB` installed), forcing unpinned driver staging + NVMe page faults at `~1.3 GB/s` (`10×–25×` slower than pinned PCIe). Both models checked GPU VRAM capacity but omitted **Host-RAM pinning capacity**, and the reference 1-probe calibrator clamped `eff_bw >= 8.0 GB/s`. **Takeaway for `v0.4`:** cross-engine offloading audits MUST check `offload_weight_bytes <= usable_host_pin_bytes`, and lower the no-prior H2D floor to `~1.0 GB/s` whenever host pinning fails.
4. **Unmodeled Mechanism 2 — `chunk=256` Skewed Prefill Reuse & `2.07×` Faster Decode (`267 ms/tok` vs `553 ms/tok`):** Live `chunk=256` prefill was only `1.60×` slower than `chunk=2048` (not `7.51×` uniform-LRU) due to Zipf routing skew, and its decode was `2.07×` faster (`hit = 88.9%` vs `84.9%`) because smaller chunk scratchpad/host staging buffers left more Windows standby RAM for caching hot unpinned experts and left the final-chunk LRU cache warmer.

---

## 4. Blind External Agent Usability & Friction Audit (Docs + Source Only)

Overall verdict: **Highly capable self-onboarding** — the fresh external Agent discovered all core InfraRig APIs (`Workspace`, `@subsystem`, `DType`, `DraftMemorySpec`, `audit_model_migration`, `run_research_study`, `run_uncertainty_sensitivity`, `plan_discriminating_probes`, `SimPy` parity) without hints and **outperformed the Expert Reference on VRAM MAPE (`3.68%` vs `3.89%`) and total pairwise ranking (`9/13 = 69.2%`, `9/9 = 100%` excluding `c256`)**.

Five concrete InfraRig ergonomics gaps surfaced by its friction log (prioritized for `v0.4` core follow-ups):
1. **`ModelArch` decoupled layer / Latent-MoE support:** Add optional `moe_layers` (decoupled from `full_attn_layers + linear_attn_layers`) and `moe_latent_size` so architectures like `nemotron_h_moe` derive exact weights natively instead of inflating `4.3×`.
2. **`select_shortlist(budget_k >= 2)` tie-break bug:** When 1 candidate already achieves `0.0000` worst-case regret, lexicographic tie-breaking fills slot 2 with a unanimously dominated candidate (`st_s128`) rather than preferring non-dominated / lowest-mean-regret runner-ups.
3. **`spec_serving_batcher@1` mandatory cache wiring:** Document clearly in `blocks/device.py` or allow `use_cache=False` when simulating cold requests without prefix caching.
4. **Return-schema alignment:** Document or align `run_research_study()` (`pareto_by_scenario`) vs `run_workspace_dse()` (`evaluations`) and `summarize_uncertainty_sensitivity()` (`scenario_meta: dict`).
5. **CPU/GPU hybrid offloading primitives:** Add host-RAM pinning budget check in `estimate_memory_budget()`/`audit_model_migration()`, a lightweight `expert_cache_op@1` block, and a `batch_fork` alias alongside `batch_join`.

## 5. Offline Re-Run Entry Points

```powershell
# Verify immutable v0.4 frozen predictions & SimPy parity
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.strata.v04_strata_migration_study --verify

# Recompute side-by-side Reference vs Blind Agent scorecard
uv run --offline --no-project python -m experiments.strata.v04_strata_migration_study --score
```
