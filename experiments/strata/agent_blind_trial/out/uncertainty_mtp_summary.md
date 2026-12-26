# InfraRig No-Prior Uncertainty Sensitivity Report

- **Schema:** `1`  **Prior Mode:** `no_prior_physical_envelope`  **Primary Objective:** `tpot_ms`
- **Baseline:** `st_s176_c1024_nospec`
- **Note:** Deterministic physical-domain envelope across feasible parameter values; NOT a statistical confidence interval or posterior probability.

## 1. DSE Shortlist & Consensus

- **Consensus (K=1):** `null` (abstention: `tie_in_scenario`)
- **Shortlist (K=2, solver=`exact_enum`):** `st_s160_c1024_spec3, st_s176_c1024_nospec`
- **Worst-case Regret:** `0`
- **Unanimous Exclusions:** st_s160_c1024_spec3 (dominated), st_s176_c1024_nospec (dominated)

## 2. Variant Physical-Domain Envelopes

| Variant | Objective | Min | Median | Max | Spread % | Feasible |
| --- | --- | --- | --- | --- | --- | --- |
| `st_s160_c1024_spec3` | `total_ms` | `3108` | `3524` | `5276` | `61.5277` | 7/7 |
| `st_s160_c1024_spec3` | `tpot_ms` | `11.7147` | `18.3042` | `46.1265` | `188` | 7/7 |
| `st_s160_c1024_spec3` | `prompt_ms` | `2370` | `2370` | `2370` | `0` | 7/7 |
| `st_s176_c1024_nospec` | `total_ms` | `2894` | `2894` | `2894` | `0` | 7/7 |
| `st_s176_c1024_nospec` | `tpot_ms` | `8.4605` | `8.4605` | `8.4605` | `0` | 7/7 |
| `st_s176_c1024_nospec` | `prompt_ms` | `2361` | `2361` | `2361` | `0` | 7/7 |
| `st_s176_c2048_nospec` | `total_ms` | `1753` | `1753` | `1753` | `0` | 7/7 |
| `st_s176_c2048_nospec` | `tpot_ms` | `8.4605` | `8.4605` | `8.4605` | `0` | 7/7 |
| `st_s176_c2048_nospec` | `prompt_ms` | `1220` | `1220` | `1220` | `0` | 7/7 |

## 3. Factor Sweeps, Reversals & Feasibility Cliffs

### Factor `mtp_accept_length` (`[1, 4]`, 7 points)

- No ranking reversals detected along this axis.

## 4. Matched-Mean Shape Sensitivity

_No matched-mean shape comparison pairs._

## 5. Regime Hypotheses

_None_
