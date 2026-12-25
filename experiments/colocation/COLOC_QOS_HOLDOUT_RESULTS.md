# Gate 3.3b · Colocation Closed-Loop QoS Blind Holdout Results (`coloc-qos-unseen`)

> **Status: Revealed & Scored on RTX 5090 D (`campus-target`, WSL2 `Ubuntu-Qwen4`).**
> Frozen pre-measurement digest: `109caa24286c0198116b742681644476dc2f2da918465a11a94e557eeb38052c`
> (`python -m experiments.colocation.coloc_qos_holdout --verify` **PASS**).
> GPU cleanup verified after run: `0 MiB, 0 %`.

This report compares the immutable Schema v1 DES freeze ([coloc_qos_frozen.json](coloc_qos_frozen.json)) against live RTX 5090 D measurements ([data/coloc_qos_holdout_observed.json](data/coloc_qos_holdout_observed.json)) on the unseen **24 s tidal/bimodal asymmetric burst schedule** (`6 s heavy @ 100% + 4 s idle + 10 s medium @ 60% + 4 s idle`, `97` ticks at `250 ms`) across all `8` arms × `3` randomized interleaved blocks (`24` episodes, `0` errors, `max_cached_tokens = 0`, `be_solo_quantum_ms = 0.7327 ms`).

Evidence tags used throughout: **[Measured]** live RTX 5090 D hardware, **[Predicted]** immutable pre-measurement freeze, **[Post-hoc]** diagnostic analysis after reveal, **[Unverified]** outside single-GPU WSL2 scope.

---

## 1. Executive Summary & Official Scorer Output

Running `python -m experiments.colocation.coloc_qos_holdout --score experiments/colocation/data/coloc_qos_holdout_observed.json`:

| Metric | Value | Acceptance / Context |
| :--- | :---: | :--- |
| Frozen SHA-256 verification | **PASS** | `109caa24286c0198116b742681644476dc2f2da918465a11a94e557eeb38052c` |
| Cross-block stability (`rel MAD <= 10.0%`) | **PASS** (`true`) | Max `rel MAD = 6.05%` across all 8 arms (range `0.00%–6.05%`) |
| Primary Joint SLO feasibility accuracy (`central`) | **`100.0%` (`6/6`)** | `severe <= 25%` **AND** `p95 <= 13.0 ms` |
| Secondary `severe_only` feasibility accuracy (`central`) | **`66.67%` (`4/6`)** | Missed `h11.0_s3500` (`25.99%` vs `25.0%` cutoff) & `h11.0_s6500` (`33.73%`) |
| `severe_breach_rate` MAE (`central`) | **`6.10 pp`** | Driven mainly by `h11.0_s6500` deadband-vs-limit-cycle residual (`+24.45 pp`) |
| `p95_itl_ms` MAE (`central`) | **`0.752 ms`** | `pessimistic`: **`0.184 ms`** |
| BE throughput MAPE (`central`) | **`20.57%`** | `pessimistic`: **`8.96%`** |
| Primary Joint SLO consensus choice / regret | **Abstained (`null`)** | `optimistic` disagreed (`h11.0_s3500`); `central` & `pessimistic` both picked `h9.5_s6500` (`0.0%` regret) |
| Secondary `severe_only` consensus choice / regret | **Abstained (`null`)** | `central`/`pessimistic` picked `h11.0_s3500` (actually infeasible at `25.99%`!) |

> **Key Outcome:** Per pre-registered protocol rules, 3-scenario consensus **abstained** (`consensus_choice = null`), so consensus regret is **not** scored as zero. Under the primary **Joint SLO**, both `central` and `pessimistic` achieved **`100.0%` (`6/6`)** feasibility accuracy and uniquely identified the true live winner **`h9.5_s6500`** (`1,104 u`, `p95 = 11.532 ms`, `severe = 4.03%`).

---

## 2. All 8 Arms · Measured vs Predicted (`central` & `pessimistic`)

All values are 3-block medians **[Measured]** alongside immutable **[Predicted]** values from [coloc_qos_frozen.json](coloc_qos_frozen.json).

| Arm | BE Units [Meas] | Rel MAD | BE Units [Pred C / P] | p95 ITL ms [Meas] | p95 ITL [Pred C / P] | Severe `>13 ms` % [Meas] | Severe % [Pred C / P] | `sup / res / finC` [Meas] | `sup / res / finC` [Pred C] | Joint SLO [Meas / Pred C] | Sev-Only [Meas / Pred C] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `solo_ls` | `0` | `0.00%` | `0 / 0` | `9.432` | `8.550 / 9.064` | `0.34%` | `0.00% / 0.00%` | `0 / 0 / 0` | `0 / 0 / 100` | `PASS / PASS` | `PASS / PASS` |
| `coloc_uncontrolled` | `18,269` | `5.18%` | `19,843 / 19,446` | `16.460` | `15.293 / 16.211` | `98.58%` | `100.0% / 100.0%` | `0 / 0 / 100` | `0 / 0 / 100` | `FAIL / FAIL` | `FAIL / FAIL` |
| `h9.5_s3500` | `463` | `6.05%` | `768 / 451` | `10.177` | `9.244 / 9.799` | `3.02%` | `1.82% / 2.80%` | `5 / 0 / 0` | `4 / 0 / 1` | `PASS / PASS` | `PASS / PASS` |
| **`h9.5_s6500`** | **`1,104`** | `5.80%` | `1,366 / 765` | **`11.532`** | `12.089 / 11.405` | **`4.03%`** | `3.99% / 3.78%` | `9 / 0 / 1` | `8 / 0 / 2` | **`PASS / PASS`** | **`PASS / PASS`** |
| `h11.0_s3500` | `12,588` | `3.30%` | `13,315 / 12,673` | `14.210` | `13.464 / 14.100` | `25.99%` | `19.05% / 18.45%` | `38 / 30 / 100` | `33 / 30 / 100` | `FAIL / FAIL` | `FAIL / PASS` |
| `h11.0_s6500` | `13,476` | `0.18%` | `12,237 / 11,184` | `14.559` | `13.800 / 14.629` | `33.73%` | `9.28% / 8.84%` | `38 / 21 / 100` | `10 / 8 / 100` | `FAIL / FAIL` | `FAIL / PASS` |
| `h12.5_s3500` | `13,650` | `1.95%` | `15,285 / 13,857` | `14.310` | `13.464 / 14.272` | `33.42%` | `35.66% / 34.51%` | `34 / 36 / 100` | `28 / 30 / 100` | `FAIL / FAIL` | `FAIL / FAIL` |
| `h12.5_s6500` | `14,651` | `1.38%` | `15,642 / 14,818` | `15.102` | `14.432 / 14.721` | `51.58%` | `49.84% / 49.36%` | `42 / 26 / 100` | `35 / 26 / 100` | `FAIL / FAIL` | `FAIL / FAIL` |

*Note on `solo_ls` `finC`: `qos_controller@1` was disabled in `solo_ls` (`cur_cap = 0` throughout live run); the offline Schema v1 reference wrapper used an unreachable high watermark (`999,999`) while keeping `eff_cap = 0`, so its dummy controller state stayed `100` while BE remained disabled.*

### Scenario-by-Scenario Forecast Accuracy (6-Point Grid)

| Scenario | Joint SLO Acc | Severe-Only Acc | Severe MAE (pp) | p95 ITL MAE (ms) | BE MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `optimistic` (`0.96× ITL, 1.02× BE`) | `83.33%` (`5/6`) | `33.33%` (`2/6`) | `14.56` | `1.019` | `33.35%` |
| `central` (`1.00× ITL, 1.00× BE`) | **`100.0%` (`6/6`)** | `66.67%` (`4/6`) | `6.10` | `0.752` | `20.57%` |
| `pessimistic` (`1.06× ITL, 0.98× BE`) | **`100.0%` (`6/6`)** | `66.67%` (`4/6`) | **`6.03`** | **`0.184`** | **`8.96%`** |

**[Post-hoc]** The live session baseline drifted slightly slower than the disclosed C1b anchor: live `solo_ls` step ITL median was `8.889 ms` (**`+3.96%`** vs C1b's `8.5505 ms`), and live BE `solo_q_ms` was `0.7327 ms` (**`+2.50%`** slower than C1b's `0.7148 ms`). That naturally places real hardware between `central` and `pessimistic`, explaining why `pessimistic` achieved `0.184 ms` p95 MAE and `8.96%` BE MAPE.

---

## 3. Baseline Comparisons & Secondary SLO Evaluation

| Arm (Role) | BE Units [Meas] | p95 ITL (ms) | Severe `>13 ms` | Joint SLO Feasible? | Joint SLO Regret | Severe-Only Feasible? | Severe-Only Regret |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `coloc_uncontrolled` (no QoS) | `18,269` | `16.460` | `98.58%` | `False` | infeasible | `False` | infeasible |
| `h9.5_s6500` (protocol naive strictest watermark) | **`1,104`** | **`11.532`** | **`4.03%`** | **`True`** | **`0.00%`** | **`True`** | **`0.00%`** |
| `h12.5_s3500` (protocol naive loosest watermark) | `13,650` | `14.310` | `33.42%` | `False` | infeasible | `False` | infeasible |
| `h9.5_s3500` (fastest-cut corner) | `463` | `10.177` | `3.02%` | `True` | `58.06%` | `True` | `58.06%` |
| `h12.5_s6500` (slowest-cut corner) | `14,651` | `15.102` | `51.58%` | `False` | infeasible | `False` | infeasible |

> **Baseline nuance:** Under this strict `p95 <= 13.0 ms` Joint SLO, the protocol-designated naive strictest watermark (`h9.5_s6500`) coincided with the optimal feasible arm (`0.00%` regret), while `h9.5_s3500` (the fastest-throttling corner under retention semantics) left `58.06%` BE throughput on the table relative to `h9.5_s6500`. Under `severe_only <= 25.0%`, both `central` and `pessimistic` picked `h11.0_s3500`, which narrowly missed feasibility at `25.99%` (`+0.99 pp` over cutoff) — underscoring the risk of optimizing right against a sharp hysteresis boundary without tail margin.

---

## 4. Key Physical Findings **[Post-hoc Diagnostics]**

### 4.1 The `h9.5` vs `h11.0` Latch-Down Cliff Matched Hardware (`3/3` Blocks)

- **Mechanism:** With `low_watermark = high_watermark - 1.0 ms`, `h9.5` places `low_watermark` at `8.50 ms` — strictly below both the idle sentinel (`8.55 ms`) and live solo median (`8.889 ms`). Once suppressed, BE cannot trigger additive recovery during idle gaps and stays latched near zero for the rest of the 24 s schedule. By contrast, `h11.0` (`low_watermark = 10.0 ms > 8.55 ms`) recovers to `C = 100` during `idle_1` and `idle_2`.
- **Per-block verification (`3/3` unanimous):**
  - `h9.5_s3500`: `finC = [0, 0, 0]`, `sup = [8, 5, 5]`, `res = [1, 0, 0]`, `BE = [795, 463, 435]` (block 0 dipped to `8.48 ms` at tick 23 for one restore to `26` before immediately re-latching to `0`).
  - `h9.5_s6500`: `finC = [0, 1, 1]`, `sup = [10, 9, 9]`, `res = [0, 0, 0]`, `BE = [873, 1168, 1104]`.
  - `h11.0_s3500`: `finC = [100, 100, 100]`, `sup = [37, 38, 39]`, `res = [30, 30, 32]`, `BE = [12588, 13003, 12081]`.
  - `h11.0_s6500`: `finC = [100, 100, 100]`, `sup = [39, 38, 33]`, `res = [21, 21, 18]`, `BE = [13452, 13476, 13717]`.
- **Cliff magnitude:** The predicted `h11.0_s3500 / h9.5_s6500` BE jump was **`9.74×`** (`13,314.9 / 1,366.5`); live RTX 5090 D measured **`11.40×`** (`12,588 / 1,104`).

### 4.2 Why `h11.0_s6500` Diverged on Severe Breaches (`33.73%` vs `9.28%` Frozen)

- In the deterministic freeze, `h11.0_s6500` stayed inside its `[10.0, 11.0] ms` deadband (`sup = 10, res = 8`), yielding `9.28%` severe breaches.
- On live hardware (`+3.96%` slower solo ITL plus DFLASH jitter), `C = 11–17%` drifted above `11.0 ms` while `C = 7–9%` dipped below `10.0 ms` (`9.55–9.72 ms`). Because `restore_bps = 2500` steps `+25%` in a single tick (`7 -> 32 -> 57`, `9 -> 34 -> 59`), the controller entered a **continuous sawtooth limit cycle** across both `heavy` (`31.1%` severe) and `medium` (`32.2%` severe) phases (`sup = 38, res = 21`).
- Only `1` tick in `heavy` and `1` tick in `medium` hit the `855` idle sentinel (prefill/request gap), ruling out silence artifacts as the primary driver.

### 4.3 Per-Phase Hardware Behavior (`heavy` vs `medium`)

| Arm | `heavy` (`[0,6) s`, 100% BE) p95 / `>13 ms` | `medium` (`[10,20) s`, 60% BE) p95 / `>13 ms` | Live `coloc_uncontrolled` BE Rate |
| :--- | :---: | :---: | :--- |
| `solo_ls` | `9.64 ms / 0.0%` | `9.31 ms / 0.4%` | — |
| `coloc_uncontrolled` | `16.78 ms / 99.7%` | `15.07 ms / 97.9%` | `heavy`: `595–603 u/s`, `idle_1`: `1155–1371 u/s`, `medium`: `491–510 u/s`, `idle_2`: `974–1369 u/s` |
| `h9.5_s3500` | `14.46 ms / 7.6%` | `9.41 ms / 0.4%` | Latched off after initial heavy burst |
| `h9.5_s6500` | `15.26 ms / 10.7%` | `9.74 ms / 0.7%` | Latched off (`finC = 0/1`) after heavy burst |
| `h11.0_s3500` | `14.43 ms / 26.9%` | `14.16 ms / 25.5%` | Continuous oscillation across both phases |
| `h11.0_s6500` | `15.26 ms / 31.1%` | `14.41 ms / 32.2%` | Continuous limit cycle (`7->32->57->...`) |
| `h12.5_s3500` | `14.77 ms / 34.7%` | `14.30 ms / 32.9%` | Continuous oscillation across both phases |
| `h12.5_s6500` | `15.55 ms / 52.9%` | `14.62 ms / 51.8%` | Slow backoff limit cycle |

### 4.4 Harness Note (Telemetry Streaming Fidelity)

An initial pilot run inadvertently buffered per-request ITL timestamps until request completion instead of pushing each SSE chunk immediately under lock (diverging from `bench_c3a_qos_coloc.py`), which injected ~350–700 ms artificial silence blackouts defaulting to `855`. That run was discarded and NOT archived. After fixing `_send_stream_req` in [coloc_qos_reveal.py](coloc_qos_reveal.py) to push ITLs per SSE chunk immediately (matching `bench_c3a_qos_coloc.py`), the full 3-block experiment was re-executed cleanly (`0` errors, `max_cached_tokens = 0`, `rel MAD <= 6.05%`) and archived in [data/coloc_qos_holdout_observed.json](data/coloc_qos_holdout_observed.json).

---

## 5. Hardware Telemetry & Reproduction Commands

- **Host:** `campus-target`, NVIDIA GeForce RTX 5090 D (`32607 MiB`), WSL2 `Ubuntu-Qwen4`, unmodified `/opt/qwen4/run_qwen4.sh` (`Qwen4-35B-A3B-NVFP4-Abliterated` + DFLASH + HiCache, port `10061`).
- **GPU Telemetry:**
  - Pre-boot: `0 MiB, 0 %, 41.8°C, 180/405 MHz, 25.93 W`
  - Post-boot (SGLang ready in `65.3 s`): `29645 MiB, 0 %, 45.1°C, 2452/13801 MHz, 79.96 W`
  - Block 0: `47.0°C -> 51.8°C` (`30366 MiB`, SM `2865 MHz`)
  - Block 1: `51.8°C -> 47.4°C` (`30366 MiB`, SM `982 -> 180 MHz`)
  - Block 2: `47.4°C -> 52.5°C` (`30366 MiB`, SM `180 -> 2857 MHz`)
  - Post-cleanup (double-checked): **`0 MiB, 0 %`** (`46.3°C, 180/405 MHz`)
- **Unverified / Out-of-Scope:** Multi-GPU / datacenter MPS / MIG isolation, real production multi-stream LS arrivals, non-synthetic GPU BE kernels, and stochastic DFLASH accept-length feedback modeling inside `qos_controller@1`.

### Re-run Commands

```powershell
# Verify immutable freeze digest
python -m experiments.colocation.coloc_qos_holdout --verify

# Official post-freeze scoring
python -m experiments.colocation.coloc_qos_holdout --score experiments\colocation\data\coloc_qos_holdout_observed.json

# Extended scenario, baseline, and latch-down cliff diagnostics
python -m experiments.colocation.coloc_qos_reveal --analyze experiments\colocation\data\coloc_qos_holdout_observed.json
```
