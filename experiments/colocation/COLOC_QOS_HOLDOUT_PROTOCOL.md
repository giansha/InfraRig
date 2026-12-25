# Gate 3.3b · Colocation Closed-Loop QoS Blind Holdout Protocol (`coloc-qos-unseen`)

**Status: Frozen awaiting independent live RTX 5090 D measurement (Freeze-before-reveal).**

This protocol governs the blind out-of-sample evaluation of InfraRig's closed-loop colocation QoS model (`ResourcePolicy(sharing="nonlinear")` + `qos_controller@1`) on an **unseen tidal/bimodal asymmetric burst schedule** and an **unseen 6-point controller parameter grid**, prior to any hardware measurement on the held-out schedule. Immutable predictions, per-candidate Schema v1 `model_sha256` digests, sensitivity scenarios, and source hashes are frozen in [coloc_qos_frozen.json](coloc_qos_frozen.json).

## 1. Disclosed Baseline Inputs (Zero Post-Hoc Fitting)

Only previously disclosed RTX 5090 D baseline measurements are permitted; zero measurements from the unseen 24 s tidal schedule or the 6 unseen controller configurations may enter the frozen predictions:

| Parameter | Value | Disclosed Source |
| :--- | :--- | :--- |
| Solo LS step ITL median (`be_cap = 0%`) | `8.5505 ms` (`855` x100 ms) | [c1b_sglang_colocation.json](data/c1b_sglang_colocation.json) `summary_by_be_cap_pct["0"]` |
| Solo BE throughput (`be_cap = 25/50/75/100%`) | `341.31 / 668.63 / 989.95 / 1373.25 units/s` | [c1b_sglang_colocation.json](data/c1b_sglang_colocation.json) `be_solo` |
| Colocated LS step ITL median (`be_cap = 0/25/50/75/100%`) | `8.55 / 11.99 / 13.66 / 15.18 / 15.13 ms` | [c1b_sglang_colocation.json](data/c1b_sglang_colocation.json) `summary_by_be_cap_pct` |
| Colocated BE throughput vs solo 100% (`0/25/50/75/100%`) | `0.0000 / 0.2504 / 0.3417 / 0.4385 / 0.4409` | [c1b_sglang_colocation.json](data/c1b_sglang_colocation.json) `summary_by_be_cap_pct` |
| Partial-duty `NONLINEAR` GPU efficiency factor (`0 < cap <= 50%`) | `eta_partial = 965/1000` | [direction_c_live.py](direction_c_live.py) C1b cross-context loss |
| Control tick interval | `interval_ns = 250_000_000` (`250 ms`) | [c3a_qos_colocation.json](data/c3a_qos_colocation.json) `controller_params` |
| Capacity bounds & additive recovery | `nominal = 100`, `min = 0`, `restore_bps = 2500` | [c3a_qos_colocation.json](data/c3a_qos_colocation.json) `controller_params` |
| Telemetry delivery lag (fast channel) | `poll_lag_ms = 50` (`50_000_000 ns`) | [c3a_qos_colocation.json](data/c3a_qos_colocation.json) `coloc_qos_fast` |

The disclosed C3a schedule (`16 s` uniform bursts `[0.5, 5.5]` s and `[9.0, 13.5]` s at `100%` BE demand, `high_watermark = 10.5 ms`, `low_watermark = 9.5 ms`, `suppress_bps = 5000`) is **excluded from scoring** and not used to fit any parameter of this freeze.

## 2. Unseen Tidal/Bimodal Asymmetric Burst Schedule

Target horizon is `24.0 s` (`horizon_ns = 24_000_000_000`, `97` controller ticks `0..96` at `250 ms`), clearly distinct from the disclosed `16.0 s` uniform burst/idle cycle:

| Window (s) | Phase | LS State | BE Demand Cap (%) | Duration (s) |
| :--- | :--- | :--- | :--- | :--- |
| `[0.0, 6.0)` | `heavy` | Active (1-stream Qwen4 LS) | `100%` | `6.0` |
| `[6.0, 10.0)` | `idle_1` | Idle (reported ITL `8.55 ms`) | `100%` | `4.0` |
| `[10.0, 20.0)` | `medium` | Active (1-stream Qwen4 LS) | `60%` | `10.0` |
| `[20.0, 24.0)` | `idle_2` | Idle (reported ITL `8.55 ms`) | `100%` | `4.0` |

During active LS intervals, the effective BE cap applied to the GPU contention model is `eff_cap = min(C_cur, be_demand_pct)` where `C_cur in [0, 100]` is the controller's live capacity state.

## 3. Candidate Grid & Reference Arms

All 6 unseen controller configurations use `qos_controller@1` (`low_watermark_ms = high_watermark_ms - 1.0`, `restore_bps = 2500`, `poll_lag_ms = 50`, `interval_ns = 250 ms`, `nominal_capacity = 100`, `min_capacity = 0`):

- `high_watermark_ms in {9.5, 11.0, 12.5}` (encoded as integer `high_watermark in {950, 1100, 1250}` in `x100 ms`)
- `suppress_bps in {3500, 6500}`

> **Parameter Semantics Note (`qos_controller@1`):** Multiplicative suppression computes `C_next = max(min_capacity, (C_cur * suppress_bps) // 10_000)`. Therefore `suppress_bps` is a *retention* factor: `3500` retains `35%` per breach (aggressive cut), whereas `6500` retains `65%` per breach (gentle cut).

Reference arms executed alongside the 6-point grid in every block (`8` arms total):
- `solo_ls`: BE disabled (`cap = 0`), measures live solo LS ITL baseline drift.
- `coloc_uncontrolled`: BE uncapped (`cap = 100` throughout), zero QoS throttling.

Naive comparison baselines (scored identically under the protocol objective):
- `coloc_uncontrolled` (no QoS control)
- `h9.5_s6500` (protocol-designated naive always-strictest watermark baseline)
- `h12.5_s3500` (protocol-designated naive always-loosest watermark baseline)

For completeness, the frozen report also records the two mathematical throttle-speed corners (`h9.5_s3500` fastest cut, `h12.5_s6500` slowest cut) as diagnostic annotations.

## 4. Exact DES Modeling & Sensitivity Scenarios

For each `(scenario, candidate)` pair, [coloc_qos_holdout.py](coloc_qos_holdout.py):
1. Computes exact rational (`Fraction`) per-tick GPU sharing via InfraRig `Simulation` + `ResourcePolicy(sharing="nonlinear", concurrency_curve=((1, 1), (2, eta_k)))` with `eta_k = 965/1000` for partial duty (`0 < eff_cap <= 50%`) and `eta_k = 1` otherwise, paired with C1b's disclosed piecewise-linear BE share cap.
2. Compiles a pure zero-code Schema v1 `Workspace` containing `be_gpu` (`sharing="nonlinear"`), standard `qos_controller@1`, and delayed telemetry `Snapshot` entries (`sampled_at = t`, `delivered_at = t + 50 ms`).
3. Replays the compiled Schema v1 model through `replay_with_artifacts` (Heap scheduler; cross-checked against SimPy when installed), verifying `100%` exact tick-by-tick capacity, `suppress_events`, and `restore_events` parity and recording `model_sha256`.

Three explicit sensitivity scenarios (deterministic parameter shifts, **not** probability intervals), grounded in the disclosed C1b per-block p95-to-median spread (`2.6%–9.0%`):

| Scenario | `itl_scale` | `be_rate_scale` | `poll_lag_ms` | Interpretation |
| :--- | :--- | :--- | :--- | :--- |
| `optimistic` | `96/100` (`-4%`) | `102/100` (`+2%`) | `50` | Lower DFLASH jitter / lighter contention |
| `central` | `1` (`0%`) | `1` (`0%`) | `50` | Disclosed C1b median curve |
| `pessimistic` | `106/100` (`+6%`) | `98/100` (`-2%`) | `50` | Elevated p95 tail / heavier contention |

## 5. Objectives, SLO Constraints & Decision Criteria

- **Primary Objective (Joint SLO):** Maximize total BE throughput (`be_total_units` over `24 s`) subject to:
  - `severe_breach_rate (>13.0 ms) <= 25.0%` **AND**
  - `p95_itl_ms <= 13.0 ms`.
  *(Mathematical note: `p95_itl_ms <= 13.0 ms` implies at most `5.0%` of active LS steps exceed `13.0 ms`, so the `p95` bound is strictly binding under the joint SLO. The script also reports a secondary diagnostic view under `severe_breach_rate <= 25.0%` alone to expose any watermark-boundary scenario sensitivity.)*
- **Tie Band:** `3.0%` on BE throughput relative to the best feasible candidate.
- **Consensus / Abstention Rule:** Issue a unique recommended arm only when all three sensitivity scenarios (`optimistic`, `central`, `pessimistic`) agree on the same unique feasible winner (beyond the `3.0%` tie band). Otherwise abstain (`consensus_choice = null`) and report scenario coverage explicitly; abstention is never scored as zero regret.
- **Measurement Plan:** `3` randomized interleaved blocks × `8` arms × `24 s` (`576 s` active + ~`48 s` cooldown ≈ `10.4 min` total live runtime on RTX 5090 D WSL2 `Ubuntu-Qwen4`, matching `c3a` serving flags on port `10061`). Record per-block, per-arm `be_total_units`, `ls_step_itl_p95_ms`, `ls_severe_gt13ms_pct`, `suppress_events`, `restore_events`, tick timeline, and GPU telemetry.
- **Stability Gate:** If any arm's cross-block relative MAD on `be_total_units` exceeds `10.0%`, flag the run unstable and withhold winner-regret pass claims while retaining raw observations.
- **Acceptance Targets (Pre-Registered, Immutable After Freeze):**
  - Feasible-best BE throughput regret `<= 5.0%` (and compare against `coloc_uncontrolled`, `h9.5_s6500`, `h12.5_s3500`);
  - SLO feasibility classification accuracy reported across all 6 grid points (`joint` and secondary `severe_only`);
  - `severe_breach_rate` MAE (pp), `p95_itl_ms` MAE (ms), and BE throughput MAPE (%).

## 6. Verification & Scoring Commands

```powershell
# Verify checked-in freeze matches deterministic Schema v1 DES rebuild
python -m experiments.colocation.coloc_qos_holdout --verify

# Score post-freeze live RTX 5090 D observations
python -m experiments.colocation.coloc_qos_holdout --score path\to\observed.json
```
