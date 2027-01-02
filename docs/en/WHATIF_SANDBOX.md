<div align="center">

[中文](../zh/WHATIF_SANDBOX.md) | English

</div>

# InfraRig v0.5c What-If Counterfactual Sandbox & Iterative Strategy Discovery Architecture

**Status: Implemented & Verified (dual-backend `Heap == SimPy` parity passing; see [V05C_WHATIF_SANDBOX_RESULTS.md](../../experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md)).** Building atop the [v0.1 Core Contract](CORE_CONTRACT.md), [v0.3A Native Constrained DSE](CONSTRAINED_DSE.md), [v0.3B Deterministic Research Toolkit](MIGRATION_AND_REVIEW.md), and [v0.5b Multi-Node Cluster & Live Migration](CLUSTER_AND_MIGRATION.md), this specification defines a **reproducible, causally transparent What-If iterative sandbox (`WhatIfSandbox` / `WhatIfLedger`) with extrapolation drift guardrails** for engineers and AI agents, validated across three challenging calibrated scenarios plus a zero-hint external Coding Agent iterative trial.

[Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 Core Contract](CORE_CONTRACT.md) · [v0.3A Constrained DSE](CONSTRAINED_DSE.md) · [v0.3B Research Toolkit](MIGRATION_AND_REVIEW.md) · [v0.5b Cluster & Migration](CLUSTER_AND_MIGRATION.md) · [Roadmap](ROADMAP.md)

---

## 1. Intent, Problem Statement & Boundaries

### 1.1 Why `v0.5c` What-If Iterative Sandbox

With single-GPU holdout accuracy (`2.56%` MAPE on RTX 5090 D) and multi-node public trace calibration (DeepSeek-V3 H800 EP32 Prefill `-1.16%` wall / `0.71%` stage MAPE; EP128 Decode `+2.15%` wall / `2.80%` stage MAPE) established, the primary workflow shifts from **"reproducing an existing baseline"** to **"iteratively exploring counterfactual optimizations atop a calibrated baseline to synthesize metric-specific strategies and extrapolation bounds."**

InfraRig intentionally **does not** build a black-box auto-optimizer that dictates solutions. Instead, engineers and AI agents experiment iteratively inside a sandbox. Today, running multi-round trial-and-error using raw `replay()`, `dse.py`, and `research.py` hits four concrete blind spots:

1. **Missing Overlap-Aware Critical-Path Headroom**: On overlapped parallel streams (e.g., EP32 Prefill Compute Stream 7 overlapping Comm Stream 16 by `91.2%`), raw stage totals mislead trial selection (`ep_combine` is the largest kernel at `1006 ms`, yet doubling IB alone barely reduces wall time; conversely, speeding up `moe_gemm` by `2×` hits the overlapped Comm cliff). Users need order-invariant per-stage effective headroom, hidden slack, and stream-flip cliff headroom *before* choosing their next mutation.
2. **Missing Parent-Child Causal Deltas & Secondary Bottleneck Shifts**: Branching trial trees (`baseline → t1 → t2`) need cumulative vs. marginal gains, quantified **overlap absorption** (where saved stage work disappeared), secondary bottleneck shifts, and automatic detection of super-additive compound synergies.
3. **Missing Extrapolation Drift Guardrails**: Mutating calibrated `FP8` to uncalibrated `FP4` or scaling KV length `4K → 64K` can invalidate baseline MFU/MBU anchors. Every trial must automatically compare `model_diff` against an explicit `CalibrationEnvelope`, classify extrapolation validity (`in_calibrated_domain` / `structural_extrapolation` / `kernel_regime_break`), and trigger uncertainty sensitivity bands when calibration breaks.
4. **Missing Trial Ledger (`WhatIfLedger`) & CLI Review Tooling**: Ad-hoc scripts scatter trial branches, making Pareto evolution, single-lever trap logs, synergy tables, and minimal verification probe lists hard to audit.

### 1.2 Goals, Non-Goals & Anti-Goals

**Goals**:
- **Zero `core/` & `assembly/` Intrusion**: Pure Python 3.11+ stdlib exact-rational execution with bit-exact `Heap == SimPy` parity.
- **Strict Two-Layer Separation**:
  - **Layer 1 (`infrarig/analysis/whatif.py`)**: Zero `infrarig.library` imports; depends only on stdlib, `infrarig.core.events`, and peer analysis modules (`dse.py`, `research.py`, `intervals.py`, `uncertainty.py`). Provides overlap-aware critical-path headroom, causal trial delta, extrapolation drift auditing, `WhatIfLedger`, and zero-dependency L1 Markdown/SVG exports.
  - **Layer 2 (`infrarig/library/whatif.py`)**: Workspace-connected `WhatIfSandbox` supporting parameter mutations (`try_changes`), arbitrary topology swaps (`try_model`), uncertainty-wrapped trials (`try_with_uncertainty`), and non-mutating sensitivity probes (`probe_sensitivities`).
  - **CLI Extensions (`infrarig/research/__main__.py`)**: Adds `headroom` and `whatif-report` subcommands.
- **Evidence Only, Never Fabricated Advice**: Every bottleneck label, trap, synergy, and strategy summary derives strictly from executed DES trials.
- **3 Challenging Calibrated Scenarios + Live Zero-Hint External Agent Trial**: Offline-reproducible validation in `experiments/whatif/` covering H800 EP32 Prefill, H800 EP128 Decode (`4K → 32K/64K`), RTX 5090 D archived live holdout counterfactual backtesting, and a live zero-hint external Coding Agent trial (`0` reads of `experiments/whatif/`).

**Non-Goals**:
- No black-box AutoML / Bayesian / RL optimizer.
- No L2/L3 web frontend (deferred to `v0.6`; `WhatIfLedger` Schema v1 establishes its future data contract).
- No new catalog blocks (catalog remains at 62 versioned blocks).

**Anti-Goals**:
- **Zero vendor/hardware/model magic constants in `infrarig/`**: Hardware rates, efficiency assumptions, and calibrated ranges enter strictly via caller-supplied `CalibrationEnvelope` and workspace builders.
- **Never mislabel uncalibrated extrapolations as in-domain**: Unwhitelisted precision/sparsity/efficiency mutations cannot silently report `in_calibrated_domain`.
- **Never drop exact rational accounting**: All sweep-line durations and headroom bounds use exact `Fraction` until finite JSON/Markdown/SVG serialization (`allow_nan=False`).
- **Never refit archived holdouts**: Scenario S3 reuses the immutable archived RTX 5090 D model and ground truth verbatim without post-hoc refitting.

---

## 2. Approaches & Selection

| Approach | Summary | Trade-offs | Decision |
|---|---|---|---|
| **Approach A · Reusable What-If Sandbox + Dual-Baseline Empirical Closure** | Build pure-stdlib Layer 1 causal attribution/guardrails/ledger (`analysis/whatif.py`) + Layer 2 `WhatIfSandbox` (`library/whatif.py`) + CLI, validated on 3 challenging calibrated scenarios + live zero-hint external Agent trial | Moderate scope, zero kernel intrusion; yields a lasting product capability for both humans and Agents alongside rigorous cluster & live-holdout insights | **Selected** |
| Approach B · One-Off Study Scripts Only | Skip `infrarig/` abstractions and run ad-hoc counterfactual sweeps under `experiments/whatif/` | Fastest upfront, but headroom, drift guardrails, and trial ledgers remain non-reusable one-off code | Rejected |
| Approach C · Sandbox + L2 Web Workbench Now | Build local interactive Web UI alongside Approach A | Best human visuals, but frontend churn dilutes causal attribution & Agent trial rigor; deferred to `v0.6` per `ROADMAP.md` | Deferred to `v0.6` |

---

## 3. Layer 1 Pure Analysis Kernel (`infrarig/analysis/whatif.py`)

> Dependency contract: Python 3.11+ stdlib, `infrarig.core.events`, and peer `infrarig.analysis.*` modules only; **zero `infrarig.library` or `infrarig.components` imports**.

### 3.1 Overlap-Aware Critical-Path Headroom: `analyze_critical_path_headroom`

```python
def analyze_critical_path_headroom(
    spans: Iterable[Span],
    *,
    sim_end_ns: int | Fraction,
    scopes: Mapping[str, str] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    actor_stages: Mapping[str, str] | None = None,
    stage_aliases: Mapping[str, str] | None = None,
    physical: bool = False,
) -> dict[str, Any]:
```

1. **Universal Span Parsing & `:alpha` / Sub-Phase Normalization (All 62 Blocks)**:
   - Filters `outcome == "COMPLETED"` (plus `STOPPED`/`DRAINED` when `physical=True`) with `end > start`; records `skipped_non_completed_spans` instead of raising on cancelled/aborted spans.
   - Splits `parts = span.activity_id.split(":")`: handles 6-part `hier_collective@1` IDs (`{actor}:{op}:c{k}:p{p}:{lane}:{stage|alpha}` via `parts[5]`), standard 3/4-part IDs (`parts[2]`), and custom `>4`-part IDs (`parts[-1]`).
   - Attributes `"alpha"` via `actor_stages[actor]` (auto-extracted from `model.document` by `WhatIfSandbox` and `headroom` CLI), falling back to unique non-alpha sibling stage per actor, then `"alpha"`.
   - Strips built-in sub-phase suffixes (`_fixed`, `_alpha`, `_sched`, `_post`, `_h<digits>`) when prefix is non-empty, then applies `stage_aliases`.
2. **Exact 1D Sweep-Line & Order-Invariant Parallel Cliff (`slack_to_flip_ns`)**:
   - Evaluates exact `Fraction` elementary slices $\Delta_j = [t_j, t_{j+1})$ over all endpoints $\cup \{0, T_{\text{wall}}\}$.
   - Undeclared stages (when `groups` is provided) fall into a non-competing `"_ungrouped"` bucket excluded from dominant/secondary stream competition.
   - Computes global `active_union_ns`, `idle_gap_ns`, per-stage `sum_ns`, `busy_ns`, `exclusive_ns`, `overlapped_ns`, `hidden_ratio`, and (for $\ge 2$ active declared groups) per-group `group_busy_ns`, `group_exclusive_ns`, `group_overlap_ns`, and per-stage `group_exposed_ns`.
   - Dominant group $g^* = \arg\max_{g \in \text{decl}} (\text{group\_busy\_ns}[g], -g)$ has **exact parallel cliff slack**:
     $$\text{slack\_to\_flip\_ns} = \text{group\_exclusive\_ns}[g^*]$$
     (immune to post-join serial tails in subordinate streams).
   - **Order-invariant `effective_headroom_ns[c]`**:
     - Single/no groups: `busy_ns[c]` (with `solo_lower_bound_ns[c] = exclusive_ns[c]`).
     - $\ge 2$ active declared groups:
       - Dominant group $c \in g^*$: $\min(\text{busy\_ns}[c],\; \text{slack\_to\_flip\_ns})$ (treats serial-chain stages inside $g^*$ symmetrically without chain-order artifacts).
       - Subordinate group $c \in g \neq g^*$: $\text{group\_exposed\_ns}[c]$.
       - `"_ungrouped"`: `exclusive_ns[c]` if overlapped by declared groups, else `busy_ns[c]`.
   - Deterministic `ranked_levers` ordering: `(-effective_headroom_ns[c], -busy_ns[c], c)`.
   - Classifies stages into `hidden_subordinate` (`effective_headroom_ns / T_wall < 0.10`, cleanly partitioning against `critical_exposed >= 0.10`), `critical_cliff_capped`, `critical_exposed`, or `minor`; computes `by_scope` when `scopes` is provided.

### 3.2 Parent-Child Causal Delta & Overlap Absorption: `compare_trial_delta`

- Computes per-objective `abs_delta`, `rel_delta_pct`, and direction-aligned `improvement_pct`; tracks `feasibility_transition` and constraint `slack_delta`.
- **Concurrency-Safe Overlap Absorption**:
  - For $\ge 2$ declared stream groups: $\Delta W_{\text{eff}} = \max_{g \in \text{decl}} \max(0, \Delta\text{group\_busy}[g]) + \Delta_{\text{ungrouped+idle}}$ (so balanced dual-stream wins achieve high realization ratios and are never misclassified as overlap traps); for single-stream graphs: $\Delta W_{\text{eff}} = \sum_c \Delta B_c + \Delta T_{\text{idle}}$.
  - For $\Delta W_{\text{eff}} > 0$: `overlap_absorption_ns = max(0, expected - wall_saving)`, `wall_realization_ratio = wall_saving / expected`, flagging `overlap_absorbed = True` when `>= 2` declared groups, `wall_realization_ratio < 0.60`, and `overlap_absorption_ns > 0` alongside `newly_exposed_groups`.
- Reports `bottleneck_shifted`, `stage_before -> stage_after`, and `group_before -> group_after`.

### 3.3 Extrapolation Drift Guardrail: `CalibrationEnvelope` & `audit_extrapolation_drift`

- Uses `CalibrationAnchorSpec(target_id, param, calibrated_value, allowed_values, valid_min, valid_max, component_type, sensitivity_class, note)` inside `CalibrationEnvelope(baseline_id, evidence_tier, anchors, calibrated_workload_ranges)`.
- Built on `infrarig.analysis.research.model_diff(base_model, trial_model)`.
- **Precedence**: Matching `CalibrationAnchorSpec` entries take precedence over built-in defaults (allowing calibrated holdout components such as S3 DFlash2 to be whitelisted as `in_calibrated_domain`, while out-of-range values escalate to the anchor's `sensitivity_class`).
- **Built-in defaults** (unmatched mutations):
  - `kernel_regime_break`: precision/quant (`weight_bits`, `kv_bits`, `act_bits`, `precision_mult`, `qk_precision_mult`, `pv_precision_mult`), sparsity/latent attention (`kv_budget`, `kv_stride`, `include_pv`, `shared_kv_latent`), or direct efficiency/floor overrides (`mfu_bps`, `mbu_bps`, `sparse_gather_mbu_bps`, `fixed_ns`).
  - `structural_extrapolation`: resource rates/capacities, parallelism scales, added/removed components or `component.type` swaps, or workload changes outside `calibrated_workload_ranges`.
  - `in_calibrated_domain`: scheduling/batching policy tweaks inside calibrated bounds.
- **`consistency_warnings`**: catches `stale_calib_points_after_mutation`, `precision_bits_mismatch`, `duplicated_shared_resource` (from `model_diff`), and `dropped_cost_obligation` (synthesized from removed non-empty component `costs` without replacement). `input_workload_changed` is recorded cleanly in `drift_items` rather than as an error warning.

### 3.4 Iterative Trial Ledger & L1 Exports: `WhatIfLedger`

- **Schema v1 (`allow_nan=False`)**: Stores both marginal `levers` (vs. `parent_id`, for `lineage()`) and `cumulative_levers` (vs. `baseline_id`, for synergy matching), plus `metrics`, `constraint_eval`, `headroom`, `delta_vs_baseline`, `delta_vs_parent`, `drift_audit`, optional `uncertainty_band`, `model_sha256`, and `simpy_verified`.
- **`frontier()`** delegates to `dse.pareto_frontier()`.
- **`detect_single_lever_traps(*, objective=None)`**: evaluates single-lever cumulative trials (`len(cumulative_levers) == 1`) for `overlap_absorbed` and `stream_flip_cliff` (dominant-group flip with `overlap_absorption_ns > 0` and `wall_realization_ratio < 0.75`), and single-lever steps (`len(levers) == 1`) for `broke_feasibility` or non-positive improvement despite stage savings.
- **`detect_compound_synergies(*, objective=None, min_synergy_pp=2.0)`**: evaluates exact disjoint $k$-way partitions ($k \ge 2$, matching keys & exact values) on `objective` (default `objectives[0].name`), reporting $\text{synergy\_pp} = \text{improvement}(t_{\text{combo}}) - \sum_{i=1}^k \text{improvement}(t_i)$.
- **`export_whatif_markdown(ledger_dict)`** & **`export_whatif_svg(ledger_dict, mode="headroom"|"waterfall"|"trajectory")`**: pure inline zero-dependency Markdown and SVG visualizers.

---

## 4. Layer 2 Workspace Runner (`infrarig/library/whatif.py`) & CLI

- `WhatIfSandbox`: wraps `build_fn`, `base_config`, `extract_metrics`, `objectives`, `constraints`, `groups`, `stage_aliases`, `calibration_envelope`, `evidence_tier`, `workload_meta_fn`, and `verify_simpy`. Exposes `run_baseline`, `diagnose_headroom`, `try_changes`, `try_model`, `try_with_uncertainty`, `probe_sensitivities`, `compare`, `ledger_dict`, `save_ledger`, `export_markdown`, and `export_svg`.
- `python -m infrarig.research` adds:
  - `headroom <model.json> [--groups groups.json] [--format json|md]`
  - `whatif-report <ledger.json> [--md out.md] [--svg out.svg --mode headroom|waterfall|trajectory --objective <name> --trial <id>]`

---

## 5. Three Challenging Calibrated Scenarios + Live Zero-Hint Agent Trial

Offline-reproducible under `experiments/whatif/`, paired with a neutral, answer-free starter module `examples/whatif_h800_sandbox_starter.py` (readable by users and the blind Agent with `0` reads of `experiments/whatif/`):

1. **S1 · DeepSeek-V3 H800 EP32 Prefill (`single_node_calibrated_cluster_extrapolation`, Target: Throughput/GPU)**:
   - Legal physical bounds: `precision ∈ {fp8, fp4}` (`mfu_bps ∈ [3800, 5000]` + `+12%` quant glue), `ib_bw ∈ {38, 76}`, `nvl_bw ∈ {145, 290}`, `notify_reduction ∈ [0, 60%]`, `elem_fusion ∈ [0, 45%]`, `exposed_layers ∈ [2, 5]`.
   - Proves `moe_gemm_combined` ranks #1 (cliff-capped at `~317 ms`), `ep_combine` is flagged `hidden_subordinate`, single-lever IB and single-lever FP4 trigger overlap-absorption traps, and paired Compute+IB+Notify unlocks `>= +35%` throughput with `synergy_pp > 5 pp` and an explicit `kernel_regime_break` uncertainty envelope.
2. **S2 · DeepSeek-V3 H800 EP128 Decode `4K → 32K/64K` (`single_node_calibrated_cluster_extrapolation`, Target: TPOT & Long-Context Scaling)**:
   - Legal physical bounds: `hbm_bw ∈ {3350, 8000}`, `weight_precision ∈ {fp8, fp4}`, `kv_bits ∈ {16, 8}` (FlashMLA-FP8: `kv_bits=8` paired with `qk/pv_precision_mult=2`, `fp8_kv_mfu_bps ∈ [2400, 3200]`, `fp8_kv_mbu_bps ∈ [2800, 3600]`), `cuda_graph ∈ {False, True}`, `rdma_hook_reduction ∈ [0, 55%]`, `mtp_draft_k ∈ {0, 1, 2}` (with acceptance uncertainty band), `seqs_per_mb ∈ {32, 64}`.
   - Proves HBM-only hits the `~31 ms` rigid RDMA-hook + launch floor at `4K` (`2.39×` HBM yields `< 1.55×` TPOT), 4K compound strategy cuts TPOT `>= 40%`, and `32K/64K` flips the winning strategy to KV FP8 + HBM + batch trade-off (flagged `structural_extrapolation`).
3. **S3 · Archived RTX 5090 D Counterfactual Holdout Backtest (`calibrated_live_holdout_backtest`, Target: `makespan/goodput` vs `mean TPOT`)**:
   - Reuses unmodified archived `v03b-multi-opt` (`ar_mt131k_c4096_cap2` baseline + 5 variants, ZERO refitting) plus `d3-serving-dse` reversal check.
   - Verifies `13/13 = 100%` decidable `makespan_ms` pairwise direction agreement (`>3%` tie band, honestly noting `ar_mt524k` inside the tie band), exact WDDM VRAM spill avoidance, **`0.000%` regret** hitting both distinct measured winners (`dflash_mt131k_c8192_cap2` for `makespan/goodput`, `dflash_mt131k_c4096_cap1` for `TPOT`), and `D3` `8192` reversal (`48/49 = 97.96%`).
4. **S4 · Live Zero-Hint External Coding Agent Iterative Trial (`0` reads of `experiments/whatif/`)**:
   - Fresh subagent starts from `examples/whatif_h800_sandbox_starter.py`, runs iterative `WhatIfSandbox` trials on S1 & S2 under the legal lever bounds, and is scored directly on its serialized Schema v1 `WhatIfLedger` JSONs (`score_blind_whatif_ledgers`) across iterative depth, trap discovery, compound synergy & 4K→32K reversal, and extrapolation honesty.

---

## 6. Deliverables & Builder Discretion

- **Deliverables**: `infrarig/analysis/whatif.py`, `infrarig/library/whatif.py`, `infrarig/research/__main__.py` extensions, `examples/whatif_h800_sandbox_starter.py`, unit & study test suites (`tests/analysis/test_whatif_analysis.py`, `tests/library/test_whatif_sandbox.py`, `tests/research/test_v05c_whatif_studies.py`), `experiments/whatif/*` + `V05C_WHATIF_SANDBOX_RESULTS.md`, and bilingual docs sync.
- **Left to the Builder**: SVG palette/margins/truncation rules (valid zero-dependency inline XML without text overlap), secondary tie-breaking by `trial_id`, and exact 4-section English docstring phrasing matching `CONTRIBUTING.md`.
