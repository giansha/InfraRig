# v0.3B · Prospective Multi-Optimization & Discriminating-Probe Study Protocol (`v03b-multi-opt`)

**FROZEN — awaiting live Top-1 discriminating probe and randomized-block reveal measurement (`v03b-multi-opt`).**

This protocol pre-registers the prospective RTX 5090 D live validation for [ARCHITECTURE_V03B.md](../../docs/zh/ARCHITECTURE_V03B.md) (§6): a 6-variant structurally heterogeneous optimization comparison (autoregressive `no_spec` vs DFlash2 speculative decoding, chunked prefill sizing, admission capping, and WDDM spill-zone KV pool sizing) paired with competing hypotheses and a VoI-selected minimal discriminating probe. All predictions, structural `model_diff` audits, competing hypotheses, Top-1 VoI probe, and `K=2` shortlists are frozen in [v03b_multi_opt_frozen.json](v03b_multi_opt_frozen.json) **before** any live GPU inference is executed.

---

## 1. Zero-Leakage & Read-Only Preflight Audit

1. **Repository scan (pure read-only prior to freeze):**
   - `experiments/qwen/data/*` and `experiments/validation/holdout_manifest.json`: **0 hits** for `v03b_multi_opt`, `v03b-multi-opt`, `2048, 4096, 8192, 12288`, or `"output_tokens": 128` / `"completion_tokens": 128`.
   - `git log --all`: **0 commits** mentioning `v03b-multi-opt` or the 4-request `[2048, 4096, 8192, 12288]` workload.
   - Earlier datasets (`p0_serving`, `service_mixed_cold`, `d3_multi_dim_dse`) used `output_tokens = 32` and DFlash2 only — zero autoregressive (`no_spec`) or `output_tokens = 128` timings exist in the repository.
2. **Read-only `campus-target` inspection (zero GPU inference executed):**
   - `/opt/qwen4/run_qwen4.sh` SHA-256 confirmed unmodified: `63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2`.
   - GPU confirmed idle: `NVIDIA GeForce RTX 5090 D, 0 MiB, 32607 MiB, 0 %`.
   - `/opt/qwen4/models/Qwen4-35B-A3B-Dflash2/model.safetensors` exact file size inspected read-only: **`790,326,352` bytes (`753.71 MiB`)** (`num_hidden_layers=5`, `hidden_size=2048`, `intermediate_size=6144`, `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=128`, `sliding_window=2048`, `block_size=8`, `torch_dtype="bfloat16"`).

---

## 2. Unseen Mixed Cold Workload & Prefix Isolation

- **Full reveal workload (`t = 0`, simultaneous arrival, `temperature = 0`):**
  - `4` cold-prefix requests: `prompt_tokens = [2048, 4096, 8192, 12288]` (`total = 27,648` input tokens)
  - `output_tokens = 128` per request (4× longer than prior `32`-token studies so speculative vs autoregressive decode genuinely drives TTFT / TPOT / Makespan / Goodput trade-offs)
- **Deterministic cold-prefix seeds:**
  - Reveal rounds: `v03b-multi-opt:b{block}:r{rep}:v{variant_id}:q{req_idx}`
  - Probe rounds: `v03b-multi-opt-probe:p{probe_id}:r{rep}:q{req_idx}`
  - Hard assertion during scoring: `cached_tokens == 0` and `completion_tokens == expected` for every request.

---

## 3. Six Structurally Distinct Variants & SGLang Launch Mapping

All 6 variants share **byte-identical `inputs`** and the **exact same physical resources** (`gpu0/compute`, `gpu0/memory`, `cmd_ring`, `wddm_spill_pcie`, `kv_pool`, `host_kv`, `mamba_pool`, `host_cpu`, `pcie_h2d`, `pcie_d2h`). Structural `model_diff` relative to baseline `ar_mt131k_c4096_cap2` cleanly reports the added `draft/*` subgraph on `dflash_*` variants with **0 `input_workload_changed`**, **0 `duplicated_shared_resource`**, **0 `dropped_control_edge`**, **0 `changed_resource_policy`**, and **0 `boundary_port_mismatch`** flags.

| `variant_id` | Spec Mode | `chunk` | `cap` | `max_total_tokens` | Schema v1 Structural Difference | Metric Focus |
|---|---|---:|---:|---:|---|---|
| `ar_mt131k_c4096_cap2` *(baseline)* | `no_spec` | 4096 | 2 | 131072 | `cached_serving_batcher@1`, no `draft/*` subsystem, `-753.71 MiB` draft offset | VRAM headroom, low-accept robustness |
| `dflash_mt131k_c4096_cap2` | `dflash2` | 4096 | 2 | 131072 | `spec_serving_batcher@1` + shared `draft/*` subsystem | Makespan, TPOT |
| `dflash_mt131k_c8192_cap2` | `dflash2` | 8192 | 2 | 131072 | `spec_serving_batcher@1` + `draft/*` + large prefill chunk | Makespan, Goodput |
| `dflash_mt131k_c4096_cap1` | `dflash2` | 4096 | 1 | 131072 | `spec_serving_batcher@1` + `draft/*` + `admission_cap=1` | Per-request TPOT isolation |
| `ar_mt524k_c8192_cap2` | `no_spec` | 8192 | 2 | 524288 | `cached_serving_batcher@1`, no `draft/*`, WDDM spill zone without draft weights | Spill-zone VRAM headroom |
| `dflash_mt524k_c8192_cap2` | `dflash2` | 8192 | 2 | 524288 | `spec_serving_batcher@1` + `draft/*`, WDDM spill zone with draft weights | Large KV pool (`run_qwen4.sh` default) |

### Pinned SGLang Launch Configuration (Zero Edits to `/opt/qwen4/run_qwen4.sh`)

Temporary isolated servers launched inside the remote workspace mirror `/opt/qwen4/run_qwen4.sh` verbatim, varying **only** `--chunked-prefill-size`, `--max-running-requests`, `--max-total-tokens`, and speculative flags:
- **`dflash_*`:** include `--speculative-algorithm DFLASH`, `--speculative-draft-model-path /opt/qwen4/models/Qwen4-35B-A3B-Dflash2`, `--speculative-dflash-block-size 8`, `--speculative-draft-attention-backend fa4`, `--speculative-use-block-verification`, and `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`.
- **`ar_*`:** omit all five `--speculative-*` flags and `SGLANG_ENABLE_DFLASH_DRAFT_KV_RING`.

---

## 4. Physics Model, Competing Hypotheses & Minimal VoI Probe

### Zero-Fit Physics Model (`alpha = 0.90` primary WDDM ceiling)
- Unmodified `experiments/qwen/data/v3_burst.json` 10-operator `forward/*` chain + `draft/*` (when `spec_mode="dflash2"`), wrapped in standard `command_ring_buffer@1` (`D=4`, `sync_blocking=True`, Vidur host constants verbatim from `host_backpressure.py`).
- M2a SimGrid-style WDDM spill modeled as standard `batch_transfer_op@1` (`forward/wddm_spill`, `wddm_spill_pcie = 50 B/ns`), subtracting `2334 MiB` for `mt=131072` and `753.71 MiB` (`model.safetensors` conservative lower bound, omitting the smaller draft KV ring buffer) for `ar_*` variants.
- Read-only `alpha = 0.89` sensitivity table is stored in `v03b_multi_opt_frozen.json` (`spill_sensitivity_alpha_089`) for context only.

### Competing Hypotheses
| `hypothesis_id` | DFlash2 Weights | `E[accept]` | Source | Predicted Optimal Variant (`makespan_ms`) |
|---|---|---:|---|---|
| `H_high_accept` | `[102, 13, 6, 4, 1, 0, 3, 201]` | 5.4424 | Gate 3.3a `service_mixed_cold_observed.jsonl` (`n=330`) | `dflash_mt131k_c8192_cap2` |
| `H_mid_accept` | `[25, 25, 25, 25, 0, 0, 0, 0]` | 2.5000 | Pre-registered intermediate decay prior (`output=128`) | `dflash_mt131k_c8192_cap2` |
| `H_low_accept` | `[80, 20, 0, 0, 0, 0, 0, 0]` | 1.2000 | `p0_serving` `OBSERVED_SPEC12_WEIGHTS` | **`ar_mt131k_c4096_cap2`** *(reversal!)* |

### Candidate Probes (Ranked by `plan_discriminating_probes`, `noise_floor = 0.03`)
1. `probe_single_long_decode` (`cost = 1.0`): 1 req `prompt = 2048, out = 128` on `dflash_mt131k_c4096_cap2` — **expected Top-1 VoI probe** (directly resolves all 3/3 hypothesis pairs and the AR vs DFlash2 decision flip).
2. `probe_short_prefill_only` (`cost = 1.0`): 1 req `prompt = 4096, out = 4` on `dflash_mt131k_c4096_cap2` — prefill-dominated control (`0.00` separation across acceptance hypotheses).
3. `probe_spill_mt524k` (`cost = 1.5`): 1 req `prompt = 8192, out = 32` on `dflash_mt524k_c8192_cap2` — higher-cost spill-zone + shorter-decode probe.

---

## 5. Objectives, Hard Constraints & Exit Gates

- **Primary objective:** `makespan_ms` (`lower`, `tie_fraction = 0.03`).
- **Secondary objective:** `mean_tpot_ms` (`lower`, `tie_fraction = 0.03`).
- **Reported objective:** `goodput_rps` (`higher`, `tie_fraction = 0.03`; per-request SLO: `ttft_ms <= 0.25 * prompt_tokens` -> `512 / 1024 / 2048 / 3072 ms`, `tpot_ms <= 20.0 ms`).
- **Hard constraints:** `min_slo_pass_ratio >= 0.50` AND `max_req_tpot_ms <= 20.0 ms`.
- **Shortlist budget:** `budget_k = 2` (`4/6 = 66.67%` candidate retest reduction).

### Pre-Registered Exit Gates (Immutable)
1. **Gate 1 (Shortlist Regret):** Primary (`makespan_ms`) AND Secondary (`mean_tpot_ms`) `K=2` shortlist observed Regret **`<= 5.0%`**.
2. **Gate 2 (Minimal Probe Discrimination):** Top-1 VoI probe separates surviving vs falsified hypotheses with `rel_tol = 0.15` (`15%` box tolerance on `makespan_ms` and `tpot_ms`, leaving `0` overlap across all 3 hypothesis bands), AND the post-probe surviving hypothesis mean `makespan_ms` MAPE is **`<=`** the pre-probe unrefined 3-hypothesis mean MAPE.
3. **Gate 3 (Structural & Execution Integrity):** `review_checklist` has zero high-severity `duplicated_shared_resource` or `input_workload_changed` flags, `simpy_parity == "passed"` (all 6 variant topologies checked), and per-variant cross-block relative MAD **`<= 10.0%`**.

---

## 6. Two-Stage Live Execution Plan & CLI Entry Points

1. **Stage A — Minimal Probe First:** Launch `dflash_mt131k_c4096_cap2`, warm up, run `probe_single_long_decode` (`prompt=2048, out=128`, cold prefix, `cached_tokens == 0`), write `experiments/qwen/data/v03b_multi_opt_probe_observed.jsonl`.
2. **Stage B — Randomized-Block Full Reveal:** Run 2 randomized interleaved blocks across all 6 variants (`3` consecutive cold-prefix reps per warmed isolated server, `36` rounds total / `144` requests), write `experiments/qwen/data/v03b_multi_opt_reveal_observed.jsonl` and `experiments/qwen/data/v03b_multi_opt_telemetry.json`. Shut down temporary server and confirm `nvidia-smi` returns to `0 MiB, 0 %`.

```powershell
# Freeze & verify BEFORE any live GPU run
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_multi_opt_study --freeze
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_multi_opt_study --verify

# Score probe + full reveal AFTER live GPU run (optional L1 report export)
uv run --offline --no-project --with simpy==4.1.2 python -m experiments.qwen.v03b_multi_opt_study --score --export-dir <out_dir>
```

The immutable envelope SHA-256, `study_digest`, shortlisted variants, Top-1 VoI probe, per-variant `model_diff` summaries, and `SimPyScheduler` parity proof are recorded verbatim inside [v03b_multi_opt_frozen.json](v03b_multi_opt_frozen.json).
