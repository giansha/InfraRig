# v0.4-R2 · Unseen Decode-Heavy Hybrid-MoE Reveal Results (`v04-r2-strata-unseen`)

**Status: 1/4 immutable exit gates PASS on both Formal `v0.4-R2` Reference and Round-2 Blind External Agent (Gate 1 VRAM `7/7` & `4.01%` / `4.43%` MAPE PASS; Gate 2 held-out envelope coverage jumped from Round-1 `0/6` to `6/6` on both `total_ms` and `tpot_ms`, failing formally only because cold prefill ran at `0.72 GB/s`, below the `1.0 GB/s` floor; Gates 3–4 honest FAIL due to `skew=0` 1-probe phase-asymmetry identifiability collapse and the replicated `chunk=128` decode cache win). Zero post-freeze edits, zero refits, zero dropped runs.**

This report documents the live RTX 5090 D Windows Strata (`build\Release\strata-nemotron.exe`) reveal for [V04_R2_STRATA_UNSEEN_PROTOCOL.md](V04_R2_STRATA_UNSEEN_PROTOCOL.md), evaluating **both** the immutable Formal `v0.4-R2` Reference ([v04_r2_strata_unseen_frozen.json](v04_r2_strata_unseen_frozen.json), `SHA-256: 62ee10e60316386f20a61dcecbc0bfe9109438f3d0fcb666dc0bb436728ae6a0`, `study_digest: 9882e422a282edeb32e56214c271e91c42ff203d23fb1828f914dc10609f0c4e`) **and** the isolated Round-2 **Blind External Agent** ([agent_blind_trial_r2/out/predictions.json](agent_blind_trial_r2/out/predictions.json), `SHA-256: 48745a879719e9a955a37479c6429a2346b8af27f57ce03a8a58ae59a6b74849`) side by side on the exact same live hardware ground truth.

> **Read-only scoring note:** `v04_r2_strata_unseen_study.py --score` raises `KeyError: 'predicted_vram_mib'` on `agent_blind_trial_r2/out/predictions.json` because the Blind Agent emitted `pred_vram_mib`, `envelopes`, `shortlists.{total_ms_k2,tpot_ms_k2}`, `regime_slices`, and `simpy_parity.passed` instead of the reference adapter's expected field names. Per strict immutability rules, neither frozen file was edited; Formal Reference metrics come verbatim from unmodified `score_study(blind_pred_path=...)`, and Blind R2 metrics were computed read-only from the exact same gate equations and live JSON/JSONL files.

---

## 1. Side-by-Side Scorecard: Round-2 Blind External Agent vs Formal `v0.4-R2` Reference

| Metric / Gate | Threshold | Blind External Agent *(Docs+Source Only, Zero-Shot)* | Formal `v0.4-R2` Reference *(1-Probe Unclamped)* | Verdict |
|---|---|---|---|---|
| **Gate 1 · VRAM feasibility (`7` configs)** | `7/7 (100%)` | **`7/7 (100%)`** | **`7/7 (100%)`** | **PASS** |
| **Gate 1 · Feasible VRAM MAPE (`6` configs)** | `<= 10.0%` | **`4.43%`** | **`4.01%`** | **PASS** |
| **Gate 2 · Held-out `total_ms` / `tpot_ms` coverage** | `>= 5/6` each | **`6/6` total, `6/6` TPOT** | **`6/6` total, `6/6` TPOT** | **HIT** *(up from R1 `0/6`, `1/6`)* |
| **Gate 2 · Top-1 probe `prompt_ms` & `decode_ms`** | Inside env | **FAIL** *(probe `prompt=62,911 ms` > `46,546 ms` max; `decode=43,054 ms` in env)* | **FAIL** *(probe `prompt=62,911 ms` > `45,582 ms` max; `decode=43,054 ms` in env)* | **FAIL** *(`0.72 GB/s` cold prefill < `1.0 GB/s` floor)* |
| **Gate 3 · Primary `total_ms` `K=2` Regret** | `<= 5.0%` | **`0.008%`** *(`["r2_s144_c512_spec3", "r2_s180_c512_nospec"]`)* | **`0.008%`** *(`["r2_s144_c512_spec3", "r2_s180_c512_nospec"]`)* | **HIT** *(`s180_c512` `105,622.5` vs #1 `s156_spec2` `105,614.0 ms`)* |
| **Gate 3 · Secondary `tpot_ms` `K=2` Regret** | `<= 5.0%` | `22.845%` *(missed `c128` decode win)* | `22.845%` *(missed `c128` decode win)* | **FAIL** |
| **Gate 3 · `total_ms` pairwise (`7` decidable pairs)** | `>= 80.0%` | `3/7 (42.86%)` mid slice / `5/7 (71.43%)` env median / **`7/7 (100.0%)` at `bw1_skew6000_mid_geom`** | `3/7 (42.86%)` *(post-1-probe fit collapsed to `skew=0`)* | **FAIL** |
| **Gate 3 · `tpot_ms` pairwise (`13` decidable pairs)** | `>= 80.0%` | `9/13 (69.23%)` mid / `11/13 (84.62%)` env med / **`12/13 (92.31%)` at `bw1_skew6000_mid_geom`** | `9/13 (69.23%)` | *(diagnostic)* |
| **Gate 4 · Latency MAPE (`6` configs)** | `<= 20.0%` | `86.69%` mid (`bw16_skew3000`) / **`7.36%` at `bw1_skew6000_mid_geom`** (zero-shot) | `61.63%` total / `239.93%` TPOT *(calibrated `bw=2.046 GB/s`, `skew=0`)* | **FAIL** |
| **Execution integrity & stability** | `SimPy` pass, MAD `<= 10%` | `SimPy` **`passed (6/6)`** | `SimPy` **`passed (6/6)`**, max rel MAD **`9.91%`** (`spec3` TPOT) | **PASS** |

- **Cryptographic immutability:** `v04_r2_strata_unseen_study.py --verify` passed pre-reveal (`frozen_envelope_sha256: 62ee10e6...`, `study_digest: 9882e422...`, `SimPy` `passed` `6/6`, `0` mismatches). Prompt IDs SHA-256 matched locally and remotely: `4c347808a4f32ffc74efedad696dfd5efaa9aef9c32da79be29e57df55e36c38` (`512` tokens).
- **Hardware & host state:** Live runs executed on `campus-target` RTX 5090 D (`32,607 MiB` total reported by `nvidia-smi`), starting and ending idle at **`0 MiB, 0 %`** (Stage A free host RAM: `55.74 GiB`; Stage B free host RAM: `57.09 GiB`; visible: `63.37 GiB`). All `15/15` runs exited with `exit_code = 0` and logged `host_pin_warning = true`.

---

## 2. Round-2 vs Round-1 Progression (Impact of `v0.4` `9924cb5` Upgrades)

| Dimension | Round-1 (`v04-strata-migration`, `2048p+64g`) | Round-2 (`v04-r2-strata-unseen`, `512p+128g`) | Delta / Takeaway |
|---|---|---|---|
| **Native `ModelArch` Latent-MoE derivation** | Manual override (`4.3×` proxy inflation) | Native `from_hf_config()` (`59.0625 GiB` exact) | Fixed |
| **Host-RAM pinning audit (`host_pin_overflow:target`)** | Absent (`12 GB/s` floor missed `~1.3 GB/s`) | Fired pre-reveal (`1.0 GB/s` floor); live **`15/15`** runs unpinned | Predicted exact failure mode |
| **Pure-catalog DES (`expert_cache_op@1`, `batch_fork`/`join`, `spec_batcher(use_cache=False)`)** | Custom approximations + dummy cache | 100% standard catalog blocks (`13` used by Blind R2) | Eliminated boilerplate |
| **`SimPyScheduler` parity** | `4/4` subset | **`6/6` all feasible configs (both Ref & Blind R2)** | Expanded full coverage |
| **Gate 1 · VRAM (`class` / `MAPE`)** | `7/7`, `3.89%` Ref / `3.68%` Blind | `7/7`, `4.01%` Ref / `4.43%` Blind | Consistent accuracy |
| **Gate 2 · Held-out coverage (`total` / `tpot`)** | `0/6` / `1/6` (both Ref & Blind) | **`6/6` / `6/6` (both Ref & Blind)** *(probe prefill `0.72 < 1.0 GB/s`)* | Major breakthrough |
| **Gate 3 · `total_ms` `K=2` Regret** | `0.000%` (both) | **`0.008%` (both)** | Stable decision accuracy |
| **Gate 3 · `tpot_ms` `K=2` Regret** | `98.86%` Ref / `107.26%` Blind | **`22.845%` (both)** | **`4.3×` improvement** |
| **Gate 3 · `total_ms` pairwise (Ref / Blind)** | `8/13 (61.5%)` / `9/13 (69.2%)` | `3/7 (42.9%)` Ref / `3/7` mid (`5/7` med, `7/7` at `bw1_skew6000`) Blind | Exposed 1-probe `skew=0` collapse |
| **Gate 4 · Ref post-probe `total_ms` MAPE** | `64.89%` (clamped `>= 8 GB/s`) | `61.63%` (unclamped, but collapsed to `bw=2.05, skew=0`) | Needs two-phase calibration |
| **Blind Agent `select_shortlist` slot-2 bug** | Filled slot 2 with dominated `st_s128` | Clean non-dominated `["r2_s144_c512_spec3", "r2_s180_c512_nospec"]` | Fixed |
| **Blind Agent friction points** | 5 blocking gaps (arch, shortlist, cache, schemas, offload) | Mostly minor ergonomics (`spec_accept_factor` cross-`K`, `audit_model_migration` full-residency, `Q8_0` constant) | Substantial UX gain |

---

## 3. Live RTX 5090 D Observations (`1` Overflow Check + `2` Probes + `2 × 6` Counterbalanced Blocks)

Workload: unseen 512-token BPE IDs ([data/v04_r2_unseen_prompt_ids.txt](data/v04_r2_unseen_prompt_ids.txt)), `--ctx 512 --gen 128 --temp 0 --max-context 4096 --kv-base 4096 --prefetch 1 --skip-w 0 --tail-skip 0 --prompt-skip-w 0`.

Raw artifacts:
- [data/v04_r2_probe_observed.jsonl](data/v04_r2_probe_observed.jsonl)
- [data/v04_r2_reveal_observed.jsonl](data/v04_r2_reveal_observed.jsonl)
- [data/v04_r2_vram_observed.json](data/v04_r2_vram_observed.json)

Block orders (counterbalanced):
- Block 0: `s180_c512`, `s96_c512`, `s156_spec2`, `s180_c128`, `s144_spec3`, `s144_c512`
- Block 1: reversed exact mirror

| Variant | `slots` | `chunk` | `spec` | Obs Peak VRAM (MiB) | Ref VRAM Pred (APE) | Blind VRAM Pred (APE) | Obs `prompt` (ms) | Obs `decode` (ms) | Obs `total` (ms) | `total` Rel MAD (%) | Obs `tpot` (ms/tok) | `tpot` Rel MAD (%) | Obs Hit (%) | Spec tok/win | Host-Pin Warn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `r2_s224_c512_nospec` | 224 | 512 | 0 | **32,170** *(ovf, `rc=0`, 130s)* | 34,328 (`6.71%`, ovf) | 34,200 (`6.31%`, ovf) | *(66,680)* | *(46,063)* | *(112,743)* | — | *(362.70)* | — | *(92.3)* | — | Yes |
| **`r2_s156_c512_spec2`** ★ | 156 | 512 | 2 | 28,756 | 26,952 (`6.27%`) | 26,824 (`6.72%`) | 63,314.0 | 42,300.0 | **105,614.0** | 5.838 | 333.07 | 6.950 | **75.0** | **2.33** | Yes (`2/2`) |
| **`r2_s180_c512_nospec`** ★ | 180 | 512 | 0 | 29,656 | 29,021 (`2.14%`) | 28,893 (`2.57%`) | 65,252.5 | 40,370.0 | **105,622.5** | 1.048 | 317.87 | 3.470 | 89.9 | — | Yes (`2/2`) |
| `r2_s144_c512_spec3` | 144 | 512 | 3 | 27,316 | 25,468 (`6.76%`) | 25,340 (`7.23%`) | 63,650.5 | 43,300.0 | 106,950.5 | 7.496 | 340.95 | **9.910** | **71.3** | **2.78** | Yes (`2/2`) |
| **`r2_s180_c128_nospec`** ☆ | 180 | 128 | 0 | 29,538 | 28,713 (`2.79%`) | 28,714 (`2.79%`) | 74,721.0 | **32,862.5** | 107,583.5 | 0.177 | **258.76** | 3.577 | **90.1** | — | Yes (`2/2`) |
| `r2_s144_c512_nospec` *(base)* | 144 | 512 | 0 | 25,336 | 24,678 (`2.60%`) | 24,550 (`3.10%`) | 65,491.0 | 44,401.5 | 109,892.5 | 1.984 | 349.62 | 3.120 | 87.7 | — | Yes (`2/2`) |
| `r2_s96_c512_nospec` | 96 | 512 | 0 | 19,576 | 18,888 (`3.51%`) | 18,760 (`4.17%`) | 65,400.5 | 49,800.5 | 115,201.0 | 1.359 | 392.13 | 1.381 | 83.9 | — | Yes (`2/2`) |

- ★ = `total_ms` statistical tie for #1 (`105,614.0 ms` vs `105,622.5 ms`, `0.008%` gap); ☆ = true #1 fastest `tpot_ms` (`258.76 ms/tok`).
- **Stage A Top-1 probes (`r2_s144_c512_nospec`, `vram=25,336 MiB`, `hit=87.7%`, `host_pin_warning=true`, `rc=0`):**
  - `stageA_probe_r0`: `prompt=66,616 ms`, `decode=46,081 ms`, `total=112,697 ms`, `tpot=362.84 ms`
  - `stageA_probe_r1`: `prompt=59,205 ms`, `decode=40,027 ms`, `total=99,232 ms`, `tpot=315.17 ms`
  - Probe medians used by calibration & Gate 2: `prompt=62,910.50 ms`, `decode=43,054.00 ms`.
- **Exact Strata runtime line observed on all 15 runs:** `strata-nemotron: no page-locked arena for the experts (59.1 GiB): copies go through the driver's staging (slower)`.
- **Overflow note:** Unlike Round-1 `s256` (timed out at 127s), `r2_s224_c512_nospec` finished in `130.31 s` (`exit_code = 0`) while still pegging the exact same WDDM spillover cap of **`32,170 MiB`** (`+1,179 MiB` over `30,991 MiB` usable capacity → `overflow_or_failed = true`).

### Formal `v0.4-R2` Post-1-Probe Predictions (`bw = 2.046 GB/s`, `routing_skew_bps = 0`)

| Variant | Obs `total` (ms) | Ref Post-Probe `total` (ms) | `total` APE (%) | Obs `tpot` (ms) | Ref Post-Probe `tpot` (ms) | `tpot` APE (%) |
|---|---:|---:|---:|---:|---:|---:|
| `r2_s96_c512_nospec` | 115,201.0 | 162,615.6 | 41.16% | 392.13 | 1,082.14 | 175.96% |
| `r2_s144_c512_nospec` | 109,892.5 | 143,852.3 | 30.90% | 349.62 | 957.28 | 173.81% |
| `r2_s180_c512_nospec` | 105,622.5 | 129,779.8 | 22.87% | 317.87 | 863.63 | 171.69% |
| `r2_s180_c128_nospec` | 107,583.5 | 189,785.8 | 76.41% | 258.76 | 863.63 | 233.76% |
| `r2_s156_c512_spec2` | 105,614.0 | 202,083.3 | 91.34% | 333.07 | 1,417.27 | 325.51% |
| `r2_s144_c512_spec3` | 106,950.5 | 221,512.5 | 107.12% | 340.95 | 1,564.39 | 358.84% |

---

## 4. Root-Cause Diagnosis of Hits and Honest Misses

1. **Confirmed Hit 1 — Host-RAM Pinning Audit (`15/15` runs):** `audit_model_migration()` natively predicted `host_pin_overflow:target` (`59.0625 GiB > 55.84 GiB` free host RAM) and recommended lowering the H2D floor to `1.0 GB/s`. Live Strata printed the exact warning on all `15/15` runs, lifting held-out Gate 2 coverage from Round-1 **`0/6` → `6/6`** for both Ref and Blind R2.
2. **Confirmed Hit 2 — VRAM Feasibility & Sizing (`7/7`, `4.01%` / `4.43%` MAPE):** Both models cleanly separated `r2_s224_c512_nospec` (`32,170 MiB` WDDM spillover) from the 6 feasible configs (`19.6–29.7 GiB`). Notice the slight systematic under-prediction on `spec2`/`spec3` (`6.3%–7.2%` APE vs `2.1%–4.2%` on no-spec): Strata's live `dense 6.63 GiB` (vs `4.98 GiB` no-spec) includes **`+1.65 GiB`** for the MTP draft layer and buffers vs the `~0.36 GiB` modeled auxiliary reserve.
3. **Confirmed Hit 3 — MTP Coupon-Collector Expert-Hit Collapse (`spec2` & `spec3`):** Live `expert hit` dropped from `87.7%` (`s144 nospec`) to **`75.0%`** (`spec2`, `2.33 tok/win`, `66%` draft accept) and **`71.3%`** (`spec3`, `2.78 tok/win`, `59%` draft accept). Under unpinned staging, that miss surge erased almost all speculative gain (`s156_spec2` `105,614 ms` vs `s180_c512` `105,622.5 ms`; `s144_spec3` `106,950.5 ms` actually slower than `s180_c512` and higher variance: `9.91%` TPOT MAD!).
4. **Honest Miss 1 — Cold Prefill Ran at `0.72 GB/s` (Below the `1.0 GB/s` Floor):** Every `nospec` `chunk=512` config took `~65.3–65.5 s` regardless of slots (`96`, `144`, `180`, and even `224` at `66.7 s`), implying `~0.72 GB/s` effective cold-staging throughput on the first unpinned pass — slower than the pre-registered `1.0 GB/s` lower bound (`45.6–46.5 s` envelope max), causing Gate 2's strict `probe_in_env` check to fail.
5. **Honest Miss 2 — Single-Parameter Calibration Identifiability Collapse (`skew = 0`):** Because prefill (`0.72 GB/s` cold) and decode (`~88–90%` warm hit rate) operate in **asymmetric** regimes, fitting a single shared `routing_skew_bps` to `(prompt_ms, decode_ms)` forced `routing_skew_bps = 0` and `bw_eff = 2.046 GB/s` to match the high `prompt / decode` ratio (`1.46×`). Under `skew = 0`, `expert_cache_op@1` severely over-predicted `spec2`/`spec3` miss blowup (`91%–107%` total APE, `326%–359%` TPOT APE) and `c128` 4-chunk penalty (`76%` APE). By contrast, the pre-registered secondary **`two_phase_skew_diagnostic`** immediately nailed the physics from the exact same 1 probe: **`cold_prefill_bw_gbs = 0.7245 GB/s`, `implied_decode_hit_pct = 90.99%`** (vs observed `87.7%`!), and the Blind R2 agent's nearest unpinned physical slice **`bw1_skew6000_mid_geom`** achieved **`7.36%` total MAPE, `7/7 (100.0%)` `total_ms` pairwise, and `12/13 (92.31%)` `tpot_ms` pairwise** zero-shot!
6. **Honest Miss 3 — Replicated `chunk=128` Decode Win (`258.76 ms/tok`):** Mirroring Round-1's `chunk=256` surprise on a completely unseen 512-token prompt, `r2_s180_c128_nospec` delivered **`1.23×` faster decode** (`258.76` vs `317.87 ms/tok`, `hit = 90.1%` vs `89.9%`) while paying only **`1.15×` prefill overhead** (`74.7 s` vs `65.3 s`, not `3.98×` memoryless LRU!). **Concrete takeaway for `v0.5`:** (a) add stateful cross-chunk cache warming + chunk-scratchpad OS standby-RAM feedback to `expert_cache_op`, (b) default hybrid calibration to **two-phase** `(bw_cold, decode_skew_bps)` rather than one shared `skew`, and (c) lower the `host_pin_overflow` cold-prefill floor from `1.0` to `~0.5 GB/s`.

---

## 5. Offline Re-Run Entry Points

```powershell
# Verify immutable v0.4-R2 frozen predictions & SimPy parity across all 6 feasible configs
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.strata.v04_r2_strata_unseen_study --verify

# Recompute Formal Reference scorecard (note: unmodified --score hits KeyError on Blind R2's pred_vram_mib key)
uv run --offline --no-project python -m experiments.strata.v04_r2_strata_unseen_study --score
```
