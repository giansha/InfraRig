<div align="center">

[中文](../zh/MIGRATION_AND_REVIEW.md) | English

</div>

# InfraRig v0.3B Deterministic Research Toolkit & Human-Review Architecture (Agent Autonomous Modeling Base)

**Status: Implemented & Validated via Offline Controlled Benchmarks and Live RTX 5090 D Prospective Reveal (`5/6` exit gates PASS; Gate 2 honestly records `all_falsified` boundary).** Built on [v0.3A Native Constrained DSE](CONSTRAINED_DSE.md) and `v0.2B` hybrid trace replay ([hybrid_replay.py](../../infrarig/analysis/hybrid_replay.py)), this specification defines a pure-stdlib, reproducible research toolkit for external Coding Agents and systems engineers—covering structural model diffs, cross-model migration audits, competing-hypothesis discriminating probe planning, and multi-variant human-review decision reports.

[Principles](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 Core Contract](CORE_CONTRACT.md) · [v0.3A DSE Contract](CONSTRAINED_DSE.md) · [Roadmap](ROADMAP.md) · [Development](DEVELOPMENT.md)

---

## 1. Intent, Flagship Workflows, and Scope Boundaries

### 1.1 Why `v0.3B` Takes This Shape

`v0.3A` solves scalar parameter-grid DSE, constrained Pareto selection, and continuous reversal-boundary scanning over a **single parameterized topology**. In real inference-system engineering, external Coding Agents and engineers routinely face two workflows beyond scalar grids:

1. **Cross-Model Migration Pre-Assessment (`LLM A → LLM B`)**: A serving system currently runs `LLM A` on known hardware (with hardware specs, serving targets, historical models, `CalibrationStore` anchors, or trace slices), and the team plans to switch to a structurally, quantization-, or scale-different `LLM B`. Before switching, engineers need to evaluate whether `LLM B` satisfies TTFT / TPOT / Goodput / VRAM constraints, explicitly separate safely transferable operator knowledge from extrapolation or **negative-transfer risks**, and identify the smallest high-value microbenchmark/probe plan.
2. **Multi-Optimization Structural Comparison Report**: For an existing LLM, multiple **structurally distinct** optimization proposals exist (e.g., autoregressive baseline vs speculative decoding vs chunked-prefill/prefix-caching tuning vs admission/colocation QoS protection), differing not just in scalar parameters but in subgraph topologies, operator paths, or resource bindings—and each favoring different serving metrics (TTFT, TPOT, P95 tail latency, Goodput, VRAM headroom). Engineers need a self-contained, auditable, reproducible simulation decision report exposing structural diffs, multi-metric trade-offs, competing-hypothesis disagreements, reversal boundaries, and unverified premises.

### 1.2 Goals, Non-Goals, and Anti-Goals

**Goals**:
- Deliver a **framework-agnostic, pure Python stdlib, zero-LLM-runtime-dependency** two-layer deterministic research toolkit (`infrarig/analysis/research.py` + `infrarig/library/research.py`) plus a machine-readable CLI (`python -m infrarig.research`) driven by external Coding Agents (reading repository source code and developer docs directly) and engineers.
- Provide first-class support for Schema v1 `Model` structural diffs (with 6 automated defect/integrity checks including duplicated shared physical resources), `LLM A → LLM B` migration coverage and negative-transfer audits, Value-of-Information (VoI) competing-hypothesis and discriminating-probe ranking, and unified `schema: 1` heterogeneous-variant decision reports with L1 Markdown/SVG exports.
- Close the `v0.3A` carryover polish item: upgrade `extract_bottleneck()` to aggregate multi-stage dict `by_scope[*]["busy_ns"]` / `sum_ns` emitted by `summarize_by_scope()` (such as `v3_burst.json`).
- Verify via unit/counterexample tests, two flagship standalone examples, offline archived controlled benchmarks, and a live RTX 5090 D prospective closed-loop study.

**Non-Goals**:
- **No built-in LLM API loop or agent orchestrator**: InfraRig adds zero model SDKs or prompt state machines; reading target engine source code/launch flags and assembling InfraRig `Workspace` graphs remains with external Coding Agents.
- **No framework-specific importers**: No SGLang / vLLM / TensorRT-LLM launch-flag or log parsers; core APIs ingest only vendor-neutral standard inputs (HF `config.json`, `DeviceSpec`, `CalibrationStore` CSV, `v0.2B` trace JSON, Schema v1 `Model`).
- **No separate static `AGENT_WORKFLOW.md` or `--guide` prose**: Source code, typed dataclasses, 4-section English mathematical docstrings, developer docs, and CLI `--help` are the single authoritative source—preventing doc drift and preserving Agent modeling freedom.
- **No L2/L3 Web frontend**; continue zero-frontend L1 JSON / Markdown / SVG exports.
- **No edits to frozen core artifacts**: zero modifications to `infrarig/core/`, the 52 standard blocks, `infrarig/analysis/first_trial.py` (SHA-256 `9c2a4f4e...`), `experiments/qwen/host_backpressure.py` (SHA-256 `bd93b891...`), or any frozen protocol/result JSONs.

**Anti-Goals (failure even if code runs)**:
- Silent negative transfer: applying `LLM A` calibration or host-overhead priors to an incompatible `LLM B` operator/dtype without raising a high-severity risk flag.
- Uncaught A/B structural invalidation: comparing variants under mismatched arrival `inputs` or accidentally duplicated shared physical resources without failing audit checks.
- Misrepresenting evidence tiers: presenting analytical extrapolation, offline replay, or single-base optimization comparisons as live cross-model hardware measurements.

---

## 2. Approaches Considered & Architecture Invariants

| Approach | Summary | Trade-Offs | Decision |
|---|---|---|---|
| **Approach 1 · Two-Layer Symmetric Toolkit + Unified Study & CLI** | Mirror `v0.3A`: `analysis/research.py` (pure diff/hypothesis/probe/report kernel) + `library/research.py` (migration audit + heterogeneous study runner) + `python -m infrarig.research` CLI | Keeps flexible topology authoring in Python `Workspace` for external Agents while codifying diff checks, negative-transfer audits, VoI probe ranking, and `sha256`-traced reports; adds a lightweight study/report schema | **Adopted** |
| Approach 2 · Minimal Stateless Primitives | Add 3–4 loose functions with no study runner, report schema, or CLI | Smallest code footprint, but report rigor, evidence separation, and defect checks depend on ad-hoc Agent glue scripts | Rejected |
| Approach 3 · Declarative JSON-DSL / JSON-Patch Runner | Express topology edits via JSON Patch instead of Python `Workspace` | Standardized config input, but breaks down on real new mechanisms (fused ops, custom caches/schedulers), undermining InfraRig's Python `Workspace` model | Rejected |

### 2.1 Hard Architecture Invariants

- **Package dependency direction** (enforced by [test_boundaries.py](../../tests/test_boundaries.py)): `infrarig/analysis/research.py` MUST NOT import `infrarig.library`; `infrarig/research/__main__.py` (CLI layer) coordinates both `analysis` and `library`.
- **Stdlib-only & deterministic**: Zero third-party runtime dependencies (`SimPy` imported lazily only when requested); all reports serialize via `json.dumps(..., sort_keys=True, allow_nan=False)`, preserving exact `int` / `Fraction` comparisons internally.
- **Evidence honesty**: Retains `v0.3A` three-valued constraints (`None` never treated as feasible) and honest `K=1` abstention; migration coverage strictly separates `exact_calibrated`, `same_family_extrapolated`, `quant_or_backend_changed`, and `unseen_operator_family`.
- **Mathematical docstring contract**: Every new modeling/analysis function or class documents `Mathematical Model`, `Reference(s)`, `Applicability`, and `Simplifications & Omissions` in English.

---

## 3. Layer 1 Contract · Pure Structural Diff, Hypothesis/Probe Kernel & Reporting (`infrarig/analysis/research.py`)

```mermaid
flowchart TD
    M1["Schema v1 Model (Baseline & Variants)"] --> D["model_diff(): Structural Diff + 6 Risk Checks"]
    H["HypothesisSpec + Anchors / v0.2B Divergence"] --> E["evaluate_hypotheses(): Falsification & Residuals"]
    E --> P["plan_discriminating_probes(): VoI Probe Ranking"]
    V["v0.3A DSE Metrics & Pareto/Shortlist"] --> R["build_research_report(): schema=1 Review Report"]
    D --> R
    P --> R
    A["Layer 2 Migration Audit (Optional)"] --> R
    R --> MD["export_research_markdown()"]
    R --> SVG["export_research_svg(mode=pareto|tradeoff)"]
```

### 3.1 `model_diff(base, target, *, base_label="baseline", target_label="candidate") -> dict[str, Any]`

Accepts two Schema v1 documents (`Model` instances or parsed `Mapping` dicts; zero `infrarig.library` imports):

- **Canonical diff domains**:
  1. `resources`: added, removed, and modified attributes (`kind`, `unit`, `capacity`, `sharing`, `concurrency_curve`);
  2. `components`: added, removed, and field changes (`type`, `scope`, `params`, `bind`, `controls`, `sources`);
  3. `links`: multiset difference over canonical tuples `(src, src_port, dst, dst_port, delay)`;
  4. `inputs`: canonical arrival sequence equality check;
  5. `costs` and `snapshots`: included in top-level diffs; `identical` is strictly `base_sha256 == target_sha256`;
  6. `metadata.hierarchy` and `metadata.analysis`: per-`@subsystem` change rollups (`subsystem_summary`).
- **6 Deterministic Structural Integrity Checks (`risk_flags`)**:

| `code` | `severity` | Exact Trigger Rule | Engineering Meaning |
|---|---|---|---|
| `duplicated_shared_resource` | `high` | Resource $r$ in `base` is shared by components $C_r$ ($|C_r| \ge 2$); in `target`, at least two surviving components in $C_r$ bind to distinct resources $r_1 \neq r_2$, where newly added resource(s) share `r`'s `(kind, unit, capacity)` | Classic shared-resource duplication bug that masks contention and inflates throughput |
| `input_workload_changed` | `high` | Canonicalized `inputs` differ between `base` and `target` | Variants are not evaluated under identical arrival sequences (invalidates direct A/B comparison unless explicitly waived in migration studies) |
| `dropped_control_edge` | `medium` | A surviving component's `controls` set strictly shrinks in `target` | Backpressure / throttling / QoS control loop may have been dropped |
| `changed_resource_policy` | `medium` | Same-named resource changed `capacity`, `sharing`, or `concurrency_curve` | Physical resource assumption changed; requires reviewer sign-off |
| `boundary_port_mismatch` | `medium` | A `@subsystem` present in both `metadata.hierarchy` trees changed internal components AND its logical external contract (`metadata.hierarchy[sub]["exposed"]` keys or external cross-boundary peer links `(external_peer, peer_port, direction)`) changed (ignoring internal actor renames) | Local refinement may have altered the subsystem's external interface contract |
| `unlinked_component` | `low` | Added component has zero incoming/outgoing links and is not targeted by `inputs` | Dangling component likely missing wiring |

Returns `schema: 1`, `base_label`, `target_label`, `base_sha256`, `target_sha256`, `identical`, `resources`, `components`, `links`, `inputs_changed`, `costs`, `snapshots`, `subsystem_summary`, `risk_flags`, and `summary_counts`.

### 3.2 Competing Hypotheses & Discriminating Probe Planning

```python
@dataclass(frozen=True)
class HypothesisSpec:
    hypothesis_id: str
    description: str
    prior_weight: float = 1.0
    assumptions: tuple[str, ...] = ()
    predicted_decision: str | None = None

@dataclass(frozen=True)
class ObservationAnchor:
    anchor_id: str
    metric: str
    observed_value: float
    rel_tol: float = 0.10
    abs_tol: float = 0.0
    unit: str = ""

@dataclass(frozen=True)
class ProbeCandidate:
    probe_id: str
    description: str
    cost: float = 1.0
    metrics: tuple[str, ...] = ("primary",)
    params: dict[str, Any] = field(default_factory=dict)
```

#### (1) `evaluate_hypotheses(hypotheses, anchor_predictions, observations, *, divergence_reports=None) -> dict[str, Any]`

For each hypothesis $h \in \mathcal{H}$ and anchor $a \in \mathcal{O}$ (`anchor_predictions[h][a]`):
- Tolerance band $\epsilon_a = \max(\text{abs\_tol}_a,\ \text{rel\_tol}_a \cdot |y_{\text{obs}}(a)|)$;
- Residual $r(h, a) = |\hat{y}(h, a) - y_{\text{obs}}(a)|$;
- Status is `falsified` if any anchor violates $r(h, a) > \epsilon_a$, `consistent` if $\ge 1$ anchors exist and all pass, else `untested`;
- Optional `v0.2B` `locate_earliest_divergence()` dicts are attached per hypothesis;
- Normalizes weights over surviving hypotheses $\mathcal{H}_{\text{live}}$; if all are falsified, explicitly sets `all_falsified: true`.

#### (2) `plan_discriminating_probes(hypotheses, probe_predictions, probes, *, evaluation=None, decision_regret_span=None, decision_weight=1.0, noise_floor=0.03) -> dict[str, Any]`

Key nesting strictly matches `evaluate_hypotheses`: **`probe_predictions[hypothesis_id][probe_id][metric]`** (hypothesis-first). Over surviving hypotheses $\mathcal{H}_{\text{live}}$ and candidate probes $p \in \mathcal{P}$:

1. **Normalized separation**: With metric scale $S_m(p) = \max(\frac{1}{|\mathcal{H}_{\text{live}}|}\sum_h |\hat{y}_m(h, p)|, \varepsilon)$,
   $$\Delta_m(h_1, h_2, p) = \frac{|\hat{y}_m(h_1, p) - \hat{y}_m(h_2, p)|}{S_m(p)}, \qquad \Delta(p) = \max_{m}\ \max_{h_1, h_2 \in \mathcal{H}_{\text{live}}} \Delta_m(h_1, h_2, p).$$
2. **Decision-flip indicator**: $\mathbb{I}_{\text{flip}}(p) = 1$ iff $p$ separates ($\Delta > \text{noise\_floor}$) at least one pair $(h_1, h_2) \subseteq \mathcal{H}_{\text{live}}$ with distinct non-`None` `predicted_decision` values.
3. **VoI priority score per unit cost**:
   $$\text{Score}(p) = \frac{\Delta(p) \cdot \left(1 + \alpha \cdot \mathbb{I}_{\text{flip}}(p) \cdot (1 + R_{\text{span}})\right)}{\max(C(p), \varepsilon)}, \quad \alpha = \text{decision\_weight}.$$
4. **Honest diagnostics**: Deterministically ranks probes by `(-score, -decision_flip_pairs, -separation, cost, probe_id)`, lists `indistinguishable_pairs` (pairs with $\max_p \Delta \le \text{noise\_floor}$), and sets `decision_already_invariant: true` when all surviving hypotheses agree on the decision.

### 3.3 `build_research_report(...)` & L1 Review Exports

`build_research_report(...)` produces a `schema: 1` JSON report combining variant evaluations, `model_diff`, optional migration audit, hypotheses/probes, `v0.3A` DSE summaries, and automated `review_checklist` gates:

| `review_checklist` Gate | Pass Condition |
|---|---|
| `workload_parity` | Zero `input_workload_changed` flags vs baseline (`waived_by_study_kind` if migration intentionally changes workload) |
| `resource_integrity` | Zero `duplicated_shared_resource` flags across all variants |
| `feasibility_resolved` | No frontier-threatening `unknown` candidates in `pareto_by_scenario` |
| `migration_negative_transfer` | Every `high` negative-transfer risk (`risk_id`) has either a target bench task or an explicit non-empty entry in `acknowledged_risks: Mapping[str, str]` |
| `hypothesis_convergence` | No unresolved decision-flipping competing hypotheses (otherwise points to `probe_plan.ranked_probes[0]`) |
| `simpy_parity` | `"passed"` when enabled (honestly `"not_run"` / `"skipped_missing_simpy"` otherwise) |

L1 exports:
- `export_research_markdown(report) -> str`: 7-section self-contained human-review report.
- `export_research_svg(report, *, x_objective=None, y_objective=None, mode="pareto") -> str`: delegates `pareto`/`boundary1d`/`phase2d` to `infrarig/analysis/dse.py`, and adds `mode="tradeoff"` (pure-SVG multi-variant, multi-metric relative-to-baseline comparison bar chart).

---

## 4. Layer 2 Contract · Migration Audit, Heterogeneous Study Runner & `extract_bottleneck` Fix

### 4.1 Fixing `infrarig/library/dse.py:extract_bottleneck()` for Multi-Stage Dicts

`summarize_by_scope()` returns `by_scope[scope]["busy_ns"]` and `sum_ns` as stage-keyed mappings (`{stage: ns}`). `extract_bottleneck()` is updated (preserving 100% backward compatibility for scalar values):
- Mapping `sum_ns`: $\text{scope\_sum} = \sum_s \text{sum\_ns}[s]$;
- Mapping `busy_ns`: with $M = \max_s \text{busy\_ns}[s]$, $S = \sum_s \text{busy\_ns}[s]$, $O = \text{overlap\_ns}$,
  $$\text{scope\_busy} = \max(M,\ S - O), \qquad \text{dominant\_stage} = \arg\max_s \text{busy\_ns}[s].$$
- Applies the same aggregation to `report["global"]` and exposes `dominant_stage: str | None` and `stage_busy_ns: dict[str, float]`.

### 4.2 Cross-Model Migration Audit (`infrarig/library/research.py`)

`ModelProfile` bundles `name`, `arch: ModelArch`, `device: DeviceSpec`, `quant: QuantPolicy`, `parallel: ParallelSpec`, `efficiency: EfficiencySpec`, and memory-budget parameters. `ModelProfile.from_hf_config(..., quant=None)` automatically invokes `QuantPolicy.from_hf_config(config)` when `quant is None`.

`audit_model_migration(source, target, *, calibration=None, hardware_id=None, backend=None, ref_prefill_tokens=2048, ref_decode_tokens=8, ref_kv_len=4096, token_grid=None, decode_token_grid=None, kv_len_grid=None, source_model=None, target_model=None) -> dict[str, Any]`

- **Hardware ID rule**: Passing `calibration` with `hardware_id is None` raises `ValueError` (matching `derive_layer_params()`); when `calibration is None` and `hardware_id is None`, synthesizes path-safe `f"{target.device.arch_family}_target"` (default `backend="default"`).
- **Five deterministic checks**:
  1. **Architecture & Memory Budget Delta**: side-by-side `derive_layer_params()` + `estimate_memory_budget()` diff and capacity transition (`safe -> safe` / `high_watermark` / `overflow`).
  2. **4-Tier Operator Coverage Matrix**: defines structural `family_key` splitting `gqa_attention` by `include_pv` into `("gqa_attention", "indexer")` (`False`) and `("gqa_attention", "full")` (`True`), and `(op_kind, "default")` for all other kinds. Classifies every target operator role into:
     - `exact_calibrated` (exact canonical signature hit in `CalibrationStore` + `evaluate_calibration_diagnostics()` + `ref_points_in_envelope: bool`);
     - `same_family_extrapolated` (same `family_key` and matching precision/compute keys in `source`, geometry changed);
     - `quant_or_backend_changed` (same `family_key` in `source`, precision bits or `compute_key` changed);
     - `unseen_operator_family` (`family_key` absent in `source`, e.g., `grouped_moe`, `linear_attn`, `attn_indexer`).
  3. **Negative-Transfer Risk Register**: deterministic `risk_id` + severity (`high`/`medium`/`info`) for quant/backend shifts, unseen families, memory high-watermark/overflow crossings, device/TP/EP changes, and `faster_than_roofline` / out-of-envelope calibration anomalies.
  4. **Roofline-Prioritized Minimal Bench Plan**: runs `build_bench_plan()` and ranks missing operator roles by analytical single-layer roofline share × `layers` at prefill/decode reference points (evaluating `token_mode == "active_seqs"` `lm_head` at `tokens=1` for prefill so it is not inflated by `ref_prefill_tokens`).
  5. **Optional `model_diff`**: attached when both `source_model` and `target_model` are provided.

### 4.3 Heterogeneous Multi-Variant Study Runner (`run_research_study`)

- `VariantSpec(variant_id, label, build_model, evidence, assumptions, metric_focus, params)` supports arbitrary heterogeneous `Workspace` / `Model` graphs per variant.
- `extract_metrics(artifacts, params, scenario) -> tuple[dict[str, int | float | Fraction], dict[str, Any]]` matches `v0.3A` (`run_workspace_dse`) verbatim, passing `params = {"variant_id": variant.variant_id, **variant.params}` and preserving exact rational comparisons into Layer 1.
- Deduplicates replays by `model.sha256`, supports `v0.2B` `replay_fn`, computes `model_diff` vs `baseline_id`, delegates Pareto/shortlist/bottleneck-shifts to `dse`, auto-derives $R_{\text{span}}$ across surviving hypotheses' `predicted_decision` variants when `decision_regret_span is None`, forwards `acknowledged_risks` to `review_checklist`, and runs optional `SimPyScheduler` parity checks.

### 4.4 High-Level Orchestrator Return-Schema Reference

External Coding Agents and scripts commonly mix the three high-level orchestrators; their top-level return keys are summarized side by side:

| Entry Point | Primary Use Case | Key Return Fields | Gotchas |
|---|---|---|---|
| `run_workspace_dse()` (`infrarig.library.dse`) | Parameterized single-topology grid / LHS sweep | `evaluations` (per-`scenario_id` evaluation dict), `pareto_by_scenario`, `shortlist`, `bottleneck_shifts`, `cost_accounting` | Best for scalar sweeps over one topology; `shortlist` follows `select_shortlist()` |
| `run_research_study()` (`infrarig.library.research`) | Heterogeneous multi-topology comparison + Diff + VoI probes + review report | `schema`, `study_digest`, `pareto_by_scenario` (partitioned `front`/`epsilon_band`/`dominated`/`unresolved`/`infeasible` records per scenario), `shortlist`, `model_diffs`, `probe_plan`, `review_checklist`, `simpy_parity` | No top-level `evaluations` key; read per-variant records from `pareto_by_scenario[sid]` buckets |
| `run_uncertainty_sensitivity()` (`infrarig.library.research`) | No-prior full physical-domain uncertainty sensitivity sweep | `sensitivity_report` (`variant_envelopes[vid]["objectives"][obj]`, `dse_summary`, `factor_sweeps`, `regime_hypotheses`), `study_report`, `scenarios`, `scenario_meta`, `study_digest` | When calling Layer 1 `summarize_uncertainty_sensitivity(records_by_scenario, scenario_meta, objectives)` directly, `scenario_meta` **must be a dict keyed by `scenario_id`** (as returned by `build_no_prior_scenarios()`), never a `list` |

> **Host-RAM pinning audit & cross-`K` speculative sweep note**: `ModelProfile` and `estimate_memory_budget()` accept optional `usable_capacity_bytes` (exact usable VRAM override without `bps` truncation) plus `host_memory_bytes`, `host_pin_fraction_bps`, `offload_weight_bytes`, and `resident_cache_bytes` (distinguishing hybrid GPU-resident cache sizing from full-model weights); when offloaded weights exceed the page-locked host arena, `audit_model_migration()` emits high-severity `host_pin_overflow:target` advising an unpinned/mmap H2D sensitivity lower bound (`~0.5 GB/s`). When sweeping heterogeneous speculative draft lengths `K` (e.g., `--spec 2` vs `--spec 3`) in a single study, use `spec_accept_level_factor()` and `resolve_spec_accept_weights(draft_tokens, level, shape=...)` from [uncertainty.py](../../infrarig/analysis/uncertainty.py).

---

## 5. Machine-Readable CLI (`python -m infrarig.research`)

Stdlib `argparse` entry point (`infrarig/research/__main__.py`), keeping `infrarig/library/hardware/` strictly vendor-neutral (devices passed via vendor-neutral JSON):

| Subcommand | Purpose | Output |
|---|---|---|
| `diff <base.json> <target.json> [--format json\|md]` | Structural `model_diff` + 6 risk checks | Canonical JSON or Markdown |
| `migrate-audit --source-hf <a.json> --target-hf <b.json> (--device <dev.json> \| --source-device <s.json> --target-device <t.json>) [--source-quant auto\|bf16\|...\|<json>] [--target-quant ...] [--source-tp N] [--target-tp N] [--source-ep M] [--target-ep M] [--kv-tokens K] [--calibration <path>] [--hardware-id ...] [--backend ...] [--format json\|md]` | Cross-model / cross-hardware migration coverage, negative-transfer risk, and minimal bench plan | Canonical JSON or Markdown |
| `probe-plan <spec.json> [--format json\|md]` | `evaluate_hypotheses` + `plan_discriminating_probes` | Canonical JSON or Markdown |
| `render-report <study_report.json> [--md <out.md>] [--svg <out.svg> --mode pareto\|tradeoff --x <obj> --y <obj>]` | Render `schema: 1` study JSON to review Markdown & pure SVG | Markdown / SVG |

---

## 6. Verification Matrix & Exit Gates (Tier 2: Offline Closed-Loop + Live RTX 5090 D)

| Tier | Deliverable | Acceptance Criteria |
|---|---|---|
| **Layer 1 unit & counterexamples** | `tests/analysis/test_research.py` | All 6 `model_diff` risk flags, `costs`/`snapshots` in `identical`, `evaluate_hypotheses` falsification & `all_falsified`, `plan_discriminating_probes` VoI ranking & indistinguishable pairs, Markdown/SVG (`pareto` & `tradeoff`), `allow_nan=False`, `test_boundaries.py` clean |
| **Layer 2 integration & fix** | `tests/library/test_research.py` | `extract_bottleneck` on `v3_burst.json` multi-stage dicts + legacy scalars; `audit_model_migration` 4-tier coverage, `lm_head` prefill `tokens=1`, negative-transfer risks, bench ordering; `run_research_study` heterogeneous topologies, `model_sha256` cache, `v0.2B` hook, `Heap == SimPy`; all 4 CLI subcommands; frozen file hashes unchanged |
| **Two flagship standalone examples** | `examples/llm_migration_study.py` + `examples/multi_opt_comparison.py` | Pure-CPU runnable end-to-end migration study (`LLM A → LLM B`) and multi-optimization structural comparison study producing full JSON/Markdown/SVG review reports |
| **Offline controlled benchmark** | `experiments/validation/research_v03b_benchmarks.py` | Consumes archived datasets (Qwen4 / Grouped GEMM / Colocation / Strata): probe-count reduction & decision regret vs random/fixed probes; negative-transfer detection across `Qwen4-35B-A3B ↔` cross-arch targets (`config_source="public_spec_fixture"` explicitly tagged) and `Exact-V ↔ FP4-PV`; `model_diff` defect catch rate |
| **Live RTX 5090 D prospective verification** | `experiments/qwen/v03b_multi_opt_study.py` + protocol & results | Uses existing `campus-target` checkpoints (`Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2`, zero new downloads) to compare 4–6 structurally distinct serving configurations (autoregressive baseline vs DFlash2 speculative decoding vs chunk/admission tuning vs VRAM headroom protection) on an unseen mixed long-prefill + multi-decode workload. Strictly freezes models, `model_diff`, competing hypotheses, Top-1 discriminating probe, and shortlist predictions before live GPU execution, then executes **minimal probe → randomized-block full reveal**: (1) `K=2` shortlist Regret **≤ 5%** on primary/secondary objectives; (2) Top-1 probe separates surviving vs falsified hypothesis above measurement noise and lowers post-probe prediction error; (3) zero unacknowledged high-risk audit flags, `Heap == SimPy`, cross-block rel MAD **≤ 10%** |

> **Evidence boundary note**: This live RTX 5090 D prospective verification targets **Workflow 2 (multi-optimization structural comparison + competing-hypothesis discriminating probe loop on WSL2 SGLang `Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2`)**, while `LLM A → LLM B` cross-model migration is validated via offline benchmarks and standalone examples. Windows-side storage on `campus-target` also holds Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`, `Qwen3.8-27B-NVFP4-MTP`, and `DeepSeek-R1-Distill-Qwen-32B-Q4_K_M` GGUF checkpoints, enabling live cross-model migration verification in the next stage without misrepresenting offline/single-base results.

---

## 7. Left to the Builder

- Internal helper decomposition and validation error phrasing in Layer 1 / Layer 2;
- SVG canvas sizing, palette, and text-truncation layout for `mode="tradeoff"`;
- Default values for optional fields in the CLI device JSON loader (inheriting `GPU`/`NPU`/`TPU` defaults);
- Exact randomized-block counts, warmup counts, and unseen prompt/output mixes for the live RTX 5090 D study (locked in its frozen protocol prior to GPU execution).

---

## 8. Offline Controlled Benchmarks & Standalone Flagship Examples

[research_v03b_benchmarks.py](../../experiments/validation/research_v03b_benchmarks.py) consumes archived datasets strictly read-only (CPU runtime **`0.046 s`**, `allow_nan=False`):

| Benchmark | Headline Result | Baseline / Notes |
|---|---|---|
| **Discriminating probe efficiency (`probe_benchmark`)** | VoI resolves in **`1.000`** mean probe with **`0.0000`** 1-shot decision regret | Exact random permutation avg `1.500` (**`-33.3%`** probes, regret `0.0021`); naive fixed order `2.250` (**`-55.6%`**, regret `0.0056`) |
| **Negative-transfer detection (`migration_benchmark`)** | **`6/6 (100.0%)`** high-risk recall across 3 cases | `Qwen4 → Dense-32B-BF16` & `Qwen4 → Full-Attn-MoE-120B` (explicitly tagged `config_source="public_spec_fixture"`) catch `safe -> overflow` & `attn_indexer` `unseen_operator_family`; `Exact-V → FP4-PV` (`experiments/qwen/data/pv.json`) catches `quant_or_backend_changed` |
| **Structural diff defect catch matrix (`model_diff_benchmark`)** | **`6/6 (100.0%)`** defect recall, **`0/2 (0.0%)`** false positives on legitimate `@subsystem` `refine()` | Tested over real `v3_burst.json` and `@subsystem` workspace pairs |

Both flagship standalone examples ([examples/llm_migration_study.py](../../examples/llm_migration_study.py) and [examples/multi_opt_comparison.py](../../examples/multi_opt_comparison.py)) run pure-CPU with `checklist_passed=True` and pass `SimPyScheduler` dual-backend parity.

---

## 9. Live RTX 5090 D Prospective Multi-Optimization & Probe Reveal (`5/6` PASS, `1/6` Honest FAIL)

Using existing `campus-target` checkpoints (`Qwen4-35B-A3B-NVFP4-Abliterated` + `Qwen4-35B-A3B-Dflash2`, zero new downloads), 6 structurally distinct serving configurations (autoregressive baseline vs DFlash2 chunk/admission/VRAM combinations) were evaluated on an unseen 4-concurrent cold-prefix long-decode workload `[2048, 4096, 8192, 12288]` (`output_tokens = 128`). Predictions were frozen prior to live GPU execution ([v03b_multi_opt_frozen.json](../../experiments/qwen/v03b_multi_opt_frozen.json), `SHA-256: 79612eed...`, 6/6 `SimPy` parity), followed by Stage 1 minimal probe (3 rounds) and Stage 2 randomized-block full reveal (36 rounds / 144 requests, `0/147` cache leaks; [V03B_MULTI_OPT_RESULTS.md](../../experiments/qwen/V03B_MULTI_OPT_RESULTS.md)):

| Exit Gate | Threshold | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1a · Primary `makespan_ms` `K=2` Regret** | `<= 5.0%` | **`0.000%`** (hits true best `dflash_mt131k_c8192_cap2 = 1416.84 ms`, `66.67%` reduction) | **PASS** |
| **Gate 1b · Secondary `mean_tpot_ms` `K=2` Regret** | `<= 5.0%` | **`0.000%`** (hits true best `dflash_mt131k_c4096_cap1 = 1.295 ms/tok`, `66.67%` reduction) | **PASS** |
| **Gate 2 · Top-1 probe separates live vs falsified & cuts MAPE** | Both live & falsified non-empty | Top-1 probe `probe_single_long_decode` measured `243.06 ms / 1.1775 ms/tok` (accept length `7.53`, faster than `H_high = 411.53 ms / 5.44`), triggering **`all_falsified = true`** (`live = []`) | **FAIL** |
| **Gate 3a · `model_diff` high-severity flags** | `0` | `0` across all 5 non-baseline variants | **PASS** |
| **Gate 3b · `SimPy` dual-backend parity** | `passed` | Passed across all 6 variant topologies | **PASS** |
| **Gate 3c · Cross-block stability (rel MAD)** | `<= 10.0%` | All 6 variants **`0.669%–4.493%`** | **PASS** |

- **Ranking & baselines**: Frozen `H_high_accept` achieves **`MAPE = 7.599%`** and **`13/13 (100%)`** decidable pairwise accuracy on the 6-variant reveal; frozen `K=2` shortlists hit `0.000%` regret on makespan, mean TPOT, and goodput—outperforming `always_baseline` (`93.76%` makespan / `438.46%` TPOT regret), `always_run_qwen4_default` (`38.63%`), and exact `random_K2` expectation (`16.98%` makespan / `45.70%` TPOT).
- **Honest bounds & post-reveal fixes (frozen artifacts untouched)**:
  1. **Gate 2 honest failure & general no-prior parametric uncertainty sensitivity**: Zero refits or tolerance widening were applied to `v03b_multi_opt_frozen.json`; measured acceptance (`7.53` near `block_size=8` vs frozen `5.44`) exposed the risk of narrow hand-picked priors. Added pure-stdlib [infrarig/analysis/uncertainty.py](../../infrarig/analysis/uncertainty.py) and Layer 2 `run_uncertainty_sensitivity()` ([examples/uncertainty_sensitivity.py](../../examples/uncertainty_sensitivity.py)) supporting adjustable truncated-geometric and Beta-binomial (concentrated vs bimodal ceiling-hugging) distributions plus full-domain no-prior sensitivity reports across speculative acceptance `[1.0, K+1]`, sparse attention retention/`tile_union_factor`, MoE routing skew, and cache hit rates—automatically outputting metric envelopes, reversal brackets, shape sensitivity checks, and `regime_hypotheses` bridged into `plan_discriminating_probes`.
  2. **First-principles draft VRAM accounting (fixed)**: Live idle delta `dflash - ar` was `~2,140 MiB` vs the weight-only lower bound `753.71 MiB` (`+1,385 MiB` from draft KV ring and CUDA workspace). Added `DraftMemorySpec` and `estimate_draft_memory_bytes()` in [infrarig/library/arch.py](../../infrarig/library/arch.py) (wired into `estimate_memory_budget` and `ModelProfile`) with explicit warnings when draft KV/workspace are omitted; missing Windows WDDM counter CSV for the historical run remains honestly noted.
  3. **`study_digest` wall-clock determinism (fixed)**: Stripped wall-clock timing keys (`eval_wall_s`, `exact_wall_s`, `total_wall_s`, etc.) from the `study_digest` hash payload in [infrarig/analysis/research.py](../../infrarig/analysis/research.py) for bit-identical rerun digests, while keeping `v03b_multi_opt_frozen.json` immutable via [test_v03b_multi_opt.py](../../tests/integration/test_v03b_multi_opt.py).

---

## 10. Live RTX 5090 D Prospective Cross-Model Migration Reveal (`4/4` Exit Gates PASS)

A live same-engine cross-architecture, cross-quantization migration was validated on Windows `llama.cpp` (build 10780, CUDA cc 12.0, RTX 5090 D): migrating from **Model A** (`Qwen3.8-27B-NVFP4-MTP`, 16 full GQA + 48 linear DeltaNet + 1 BF16 MTP, `ctx=131072, q8_0`) to an unmeasured **Model B** (`DeepSeek-R1-Distill-Qwen-32B-Q4_K_M`, 64 pure dense full GQA, 0 linear, 0 MTP, mixed `Q4_K/Q6_K`, `4.0×` KV bytes/token). Using only Model A's baseline, Model B's static GGUF headers, and static `mmq.cu` dispatch inspection, `audit_model_migration`, `run_uncertainty_sensitivity` (no-prior full physical domain), and `plan_discriminating_probes` were frozen at commit `0dd5ac6` prior to ever loading Model B ([v03b_migration_frozen.json](../../experiments/qwen/v03b_migration_frozen.json), `SHA-256: d23b30b6...`, 6/6 `SimPy` parity), followed by Stage A (2 overflow checks + Top-1 probe `probe_b_mixed_p1`) and Stage B (6 feasible configs × 2 randomized blocks = 24 rounds / 96 cold requests; [V03B_MIGRATION_RESULTS.md](../../experiments/qwen/V03B_MIGRATION_RESULTS.md)):

| Exit Gate | Threshold | Measured Result | Verdict |
|---|---|---|---|
| **Gate 1 · VRAM capacity & prediction accuracy** | `8/8 (100%)` & feasible MAPE `<= 5.0%` | **`8/8 (100%)`** (correctly flagged `131K+q8_0` & `65K+f16` exceeding `30,991 MiB` into WDDM spill); 6 feasible configs VRAM MAPE **`1.47%`** (`0.12%`–`2.15%`) | **PASS** |
| **Gate 2 · Migration audit + no-prior envelope + probe discrimination** | Audit flags OK, probe in envelope, `all_falsified == False` | Caught `safe -> overflow`, 3/3 `Q4_K_M` `quant_or_backend_changed`, `dense_ffn` #1 (`82.4%`); probe `596.36 / 1962.05 ms` inside no-prior envelope (held-out `6/6` makespan/TPOT 100% covered); `H_mid_high / H_mid_mid` survive (`4` falsified) | **PASS** |
| **Gate 3 · Shortlist regret & ranking** | Regret `<= 5.0%` & pairwise `>= 80.0%` | `K=2` makespan regret **`0.263%`**, TPOT regret **`0.000%`**, decidable makespan pairwise **`8/8 (100.0%)`** (TPOT `8/10 = 80.0%`) | **PASS** |
| **Gate 4 · Post-1-probe accuracy & integrity** | MAPE `<= 15.0%`, `0` high flags, `SimPy` passed, `0` leaks, MAD `<= 10%` | Closed-form 1-probe calibration (`mfu=5557, mbu=7012`) achieves held-out 6-config makespan MAPE **`4.61%`**, TPOT MAPE **`3.47%`**, `0` high diff flags, `6/6` `SimPy` parity, `0/99` cache leaks, max rel MAD **`1.242%`** | **PASS** |

- **Regression & honest bounds**: Locked offline via [test_v03b_migration.py](../../tests/integration/test_v03b_migration.py) with byte-immutable frozen sources; ~3% `f16` vs `q8_0/q4_0` KV FlashAttention dequantization overhead and ~10% `parallel=2` batch-2 scheduling overhead are documented honestly as future modeling refinements. Cross-engine hybrid CPU/GPU MoE migration (e.g., SGLang `Qwen4-35B-A3B` → Strata `Nemotron-3.5-Super-120B-A12B-NVFP4`) remains an optional future validation.
