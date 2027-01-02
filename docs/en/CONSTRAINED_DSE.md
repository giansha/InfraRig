<div align="center">

[中文](../zh/CONSTRAINED_DSE.md) | English

</div>

# InfraRig v0.3A Native Constrained Design Space Exploration (DSE) Architecture

**Status: Implemented and validated across offline cross-structure benchmarks and a prospective 3D serving blind holdout on RTX 5090 D.** This specification implements the simulator-native DSE goal defined in [INFERENCE_SIMULATION_PRINCIPLES.md](INFERENCE_SIMULATION_PRINCIPLES.md), providing an agent-free, two-layer constrained DSE architecture driven directly by `Workspace` and Schema v1 `Model` instances.

[Principles](INFERENCE_SIMULATION_PRINCIPLES.md) · [v0.1 Contract](CORE_CONTRACT.md) · [v0.2A Analytical Architecture](ANALYTICAL_MODEL.md) · [Phase 3 Gate Results](../research/en/SUFFICIENCY.md#phase3-gates) · [Roadmap](ROADMAP.md) · [Development](DEVELOPMENT.md)

---

## 1. Scope, Motivation & Boundary vs Historical `first_trial.py`

### 1.1 How Phase 3 Blind Tests Shape `v0.3A`

The three Phase 3 prospective blind tests ([SUFFICIENCY.md#phase3-gates](../research/en/SUFFICIENCY.md#phase3-gates)) surfaced two requirements beyond single-point comparison:

1. **Strict `K=1` unanimous abstention hides actionable pruning:** Across `V2-new-shapes` (`4/4` directional hits, `0.00%` regret inside the 3% screening set), `service-mixed-cold` (unanimously excluding `8192`, saving `+33.31%` makespan / `+6.83%` goodput regret), and `coloc-qos-unseen` (`100% (6/6)` joint SLO classification under `central`/`pessimistic`, `0.0%` regret picking `h9.5_s6500`), strict `K=1` unanimity returned `consensus: null`. Engineers need explicit unanimous-exclusion lists, `K`-shot shortlists, and worst-case regret bounds.
2. **Nonlinear cliffs decide optimal choices:** The WDDM `V_cap` soft spill cliff (`-920.4 ms` on `8192` at `mt131072`), QoS `h9.5` vs `h11.0` latch-down cliff (`11.40×` BE jump), DFLASH cold acceptance shift (`1.2 → 5.49–6.40`), and RTX 4070 DVFS boost (`1980 → 2475 MHz`) show that three coarse scenario points cannot pinpoint exact regime transitions. Engineers need continuous **reversal-boundary bisection** and **bottleneck-shift attribution**.

### 1.2 Explicit Distinction from Historical `first_trial.py`

`infrarig/analysis/first_trial.py` (125 lines) is an external-callback helper introduced for the **Strata prefetch first-trial study** and optional **EvoEngine single-trial planning** exploration. It is **not** InfraRig's simulator-native DSE foundation. Because `experiments/strata/first_trial_frozen.json` locks its SHA-256 (`9c2a4f4e...`), it stays untouched while `v0.3A` implements a dedicated two-layer native stack:

| Dimension | `first_trial.py` (Historical, Frozen) | `v0.3A` (This Spec · Simulator-Native DSE) |
|---|---|---|
| **Input** | `2–4` opaque external callbacks `predict(settings) -> float` | First-class **InfraRig `Workspace` / Schema v1 `Model`**, parameter axes, scenario matrix, resource/SLO constraints |
| **Simulator coupling** | None (never invokes `Simulation` / `Workspace` / `Model`) | Drives deterministic DES replay (`HeapScheduler` / `SimPyScheduler` parity + optional `v0.2B` hybrid replay) |
| **Objectives & budget** | Single scalar metric, `measurement_budget == 1` | Multi-objective constrained Pareto frontier, arbitrary budget `K >= 1`, two-stage coarse-to-fine screening |
| **Bottlenecks & cliffs** | No bottleneck attribution; discrete key diffs only | Automated `by_scope` / `actor_reports` bottleneck-shift tracking plus 1D/2D continuous reversal & cliff bisection |
| **Output** | Single `first_trial` / `null` dict | Replayable `schema: 1` JSON + unanimous exclusions + minimax-regret shortlist + L1 Markdown / SVG |

### 1.3 Hard Architectural Invariants

- **Kernel & historical freeze untouched:** Zero edits to `infrarig/core/`, `infrarig/analysis/first_trial.py`, or the 52 catalog blocks.
- **Strict dependency direction** (enforced by [test_boundaries.py](../../tests/test_boundaries.py)): `infrarig/analysis/dse.py` never imports `infrarig.library`; native replay orchestration lives in `infrarig/library/dse.py`.
- **Zero heavy dependencies & agent-free replay:** Stdlib-only default (`SimPy` loaded on demand for parity checks); independent of Agents (`v0.3B` builds atop `v0.3A`), NumPy/SciPy, and L2/L3 web frontends.
- **Evidence honesty:** `None` (unknown) constraints are never treated as feasible; `K=1` abstention is never counted as zero regret; scenario spread is not a statistical interval; every record preserves `model_sha256`, `fidelity`, and `evidence`.

---

## 2. Two-Layer Architecture & Dataflow

```mermaid
flowchart TD
    S["DesignSpace: Axes + Workspace/Model Factory + Scenarios"] --> P0["Stage 0 · Static Pruning where(params)"]
    P0 --> P1["Stage 1 · Optional Coarse Proxy Screen (coarse_builder + coarse_margin)"]
    P1 --> P2["Stage 2 · Exact DES Replay (model_sha256 Memoization)"]
    H["Optional v0.2B Hybrid Replay"] -.-> P2
    P2 --> E["Metric & Bottleneck Extractor (by_scope / global / actor_reports)"]
    E --> K["infrarig/analysis/dse.py · Pure Decision & Boundary Kernel"]
    K --> O1["Constrained Pareto / epsilon-Pareto Frontier"]
    K --> O2["Unanimous Exclusions + Minimax-Regret Top-K Shortlist"]
    K --> O3["1D/2D Reversal-Boundary & Feasibility-Cliff Bisection"]
    K --> O4["Bottleneck-Shift Atlas (bottleneck_shifts)"]
    O1 --> R["schema: 1 Replayable JSON + L1 Markdown / SVG"]
    O2 --> R
    O3 --> R
    O4 --> R
```

- **Layer 1 (`infrarig/analysis/dse.py`):** Side-effect-free pure decision, Pareto, minimax-regret shortlist, continuous boundary bisection, and L1 export kernel. Also runs directly on archived Phase 3 evaluation slices.
- **Layer 2 (`infrarig/library/dse.py`):** User-facing `Workspace`/`Model`-native orchestrator handling parameterized model compilation, static pruning, coarse-to-fine screening, `model_sha256` memoization, deterministic replay, bottleneck attribution, and optional SimPy parity checks before handing `EvaluationRecord`s to Layer 1.

---

## 3. Layer 1 Contract · Pure Decision & Boundary Kernel (`infrarig/analysis/dse.py`)

### 3.1 Immutable Data Structures

```python
@dataclass(frozen=True)
class ObjectiveSpec:
    name: str
    direction: Literal["lower", "higher"]
    unit: str
    boundary: str
    tie_fraction: float = 0.03

@dataclass(frozen=True)
class ConstraintSpec:
    name: str
    op: Literal["<=", "<", ">=", ">", "=="]
    limit: float
    unit: str
    hard: bool = True

@dataclass(frozen=True)
class EvaluationRecord:
    candidate_id: str
    scenario_id: str
    params: dict[str, Any]
    objectives: dict[str, float]
    constraints: dict[str, bool | None]
    status: Literal["feasible", "unknown", "infeasible"]
    model_sha256: str | None
    bottleneck: dict[str, Any] | None
    eval_wall_s: float
    fidelity: Literal["coarse", "exact", "hybrid"]
    evidence: str
```

Three-valued feasibility: any `False` hard constraint yields `infeasible`; otherwise any `None` yields `unknown`; all `True` yields `feasible`. Exact `int`/`Fraction` comparisons are supported internally, converting to canonical strings or finite `float` only at JSON export.

### 3.2 `pareto_frontier(records, objectives, *, tie_fraction=0.03)`

For each objective $m$, let signed value $z_m(c) = \sigma_m \cdot y_m(c)$ with $\sigma_m = +1$ (`lower`) or $-1$ (`higher`). Feasible candidate $a$ dominates $b$ ($a \prec b$) iff:

$$
\forall m:\ z_m(a) \le z_m(b) \quad \land \quad \exists m:\ z_m(a) < z_m(b).
$$

Outputs four explicit partitions:
- `front`: feasible candidates not strictly dominated by any other feasible candidate;
- `epsilon_band`: feasible candidates within `tie_fraction` of at least one `front` member across every objective ($z_m(b) \le z_m(a) + \text{tie\_fraction} \cdot |z_m(a)|$);
- `dominated`: strictly dominated feasible candidates outside the band (with `dominated_by`);
- `unresolved`: `unknown`-feasibility candidates not strictly dominated by the current `front` (never silently dropped).

### 3.3 `select_shortlist(records_by_scenario, objectives, *, budget_k=1, tie_fraction=0.03)`

On a primary (or scalarized) objective, define feasible relative regret per scenario $s \in \mathcal{S}$:

$$
\text{Regret}(c, s) =
\begin{cases}
\dfrac{z(c, s) - z^*(s)}{\max(|z^*(s)|, \varepsilon)}, & c \text{ feasible in } s, \\[6pt]
+\infty, & c \text{ infeasible in } s,
\end{cases}
$$

where $z^*(s) = \min_{c' \in \mathcal{F}(s)} z(c', s)$. The function separates three outputs:

1. **`unanimous_exclusions`:** Candidates infeasible or dominated beyond `tie_fraction` across **every** scenario (labeled `"infeasible"` / `"dominated"`), delivering search-space reduction even when `K=1` abstains.
2. **`consensus_choice`:** Preserves strict honest `K=1` abstention—returns a candidate only if every scenario yields the same unique feasible winner with no tie or `unresolved` threat; otherwise returns `None` with explicit reason (`"scenario_disagreement"` / `"tie_in_scenario"` / `"unknown_feasibility"` / `"no_feasible_candidate"`). Abstention is never scored as zero regret.
3. **`shortlist`:** For budget `1 <= K <= |C|`, selects $T \subseteq \mathcal{C},\ |T| \le K$ minimizing worst-case regret:

$$
T^* = \arg\min_{|T| \le K} \max_{s \in \mathcal{S}} \min_{c \in T} \text{Regret}(c, s).
$$

- Exact deterministic enumeration for `|C| <= 24` within a capped combination budget (`solver="exact_enum"`);
- Deterministic greedy set-cover plus single-swap local search for larger spaces (`solver="greedy_exchange"`), explicitly labeled as an upper bound;
- Reports `shortlist_ids`, `worst_case_regret`, `per_scenario_regret`, `reduction_ratio`, `unresolved_candidates`, and `discriminating_params`.

### 3.4 `scan_reversal_boundaries(...)` & `scan_2d_phase_diagram(...)`

For a continuous parameter $\theta \in [\theta_{\min}, \theta_{\max}]$ (e.g., WDDM `V_cap`, DFLASH `accept_length`, baseline `solo_ls_itl_ms`, SM `clock_ghz`):

- **1D sweep + bisection:** Evaluates `n_grid` anchors, detects adjacent changes in either **`ranking_reversal`** ($c_a \leftrightarrow c_b$) or **`feasibility_cliff`** (`feasible ↔ infeasible`), and runs deterministic bisection until $|\theta_{\text{hi}} - \theta_{\text{lo}}| \le \text{tol}$ or `max_iters`. Reports bracket `[lo, hi]`, midpoint `threshold`, flanking winners/statuses, and safety margin (`margin_abs` / `margin_rel`). Preserves all detected crossings on non-monotonic curves.
- **2D phase diagram:** Evaluates a $(\theta_1, \theta_2)$ grid returning winner ID, feasibility class, and dominant bottleneck ID per cell for direct L1 SVG rendering.

---

## 4. Layer 2 Contract · Workspace-Native Orchestrator (`infrarig/library/dse.py`)

### 4.1 Declarative Design Space (`DesignAxis` / `DesignSpace`)

- `DesignAxis(name, values, *, continuous_bounds=None, unit="")`: discrete or continuous axis;
- `DesignSpace(axes, *, where=None, sampler="grid", max_samples=None, seed=0, reference_id=None)`:
  - Supports full Cartesian grids (`sampler="grid"`) and deterministic stdlib-only low-discrepancy/seeded sampling (`sampler="lhs"` / `"seeded"`);
  - `where(params) -> bool` performs zero-simulation static pruning before model build, accounting pruned count in `cost_accounting.static_pruned`.

### 4.2 Native Runner (`run_workspace_dse`)

```python
def run_workspace_dse(
    space: DesignSpace,
    build_model: Callable[[dict[str, Any], dict[str, Any]], Model | Workspace],
    extract_metrics: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], tuple[dict[str, float], dict[str, float | bool | None]]],
    *,
    scenarios: dict[str, dict[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    coarse_builder: Callable[[dict[str, Any], dict[str, Any]], dict[str, float]] | None = None,
    coarse_margin: float = 0.10,
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    evidence: str = "workspace_des",
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> dict[str, Any]:
```

Orchestration semantics:

1. **`model_sha256` memoization:** Compiles each `Workspace` to Schema v1 `Model` and caches `replay_with_artifacts` outputs by `model.sha256`, recording cache hits.
2. **Hybrid replay hook:** Defaults to `infrarig.library.runner.replay_with_artifacts`; accepts `replay_fn` to plug in `v0.2B` `run_hybrid_replay` directly for measured-anchor + analytical-swap DSE.
3. **Optional two-stage coarse-to-fine screening:** When `coarse_builder` is supplied, prunes only candidates provably outside `coarse_margin` and clear of feasibility cliffs, accounting `coarse_pruned`, `coarse_wall_s`, and `exact_wall_s` separately.
4. **Automated bottleneck & shift attribution:** Extracts dominant bottleneck from `report["by_scope"]`, `report["global"]`, and `actor_reports` (`busy_ns`, `sum_ns`, `sync_wait_ns`, `ring_backpressure_ns`, `peak_residents`) and records `bottleneck_shifts` across candidates and reversal boundaries.
5. **Dual-backend parity sampling:** When `verify_simpy_sample > 0`, cross-checks up to N shortlisted/boundary models on `SimPyScheduler` vs `HeapScheduler` (explicitly reporting `"skipped_missing_simpy"` when SimPy is absent).

---

## 5. Replayable JSON Report (`schema: 1`) & L1 Exports

`run_workspace_dse` emits pure JSON (`json.dumps(..., sort_keys=True, allow_nan=False)`) replayable without Agents or build scripts:

| Field | Meaning |
|---|---|
| `schema` | Fixed `1` |
| `space_digest` | Canonical SHA-256 over axes, scenarios, objectives, constraints, and `model_sha256` set |
| `evidence_mode` | Provenance label (e.g., `workspace_des`, `hybrid_replay`, `zero_shot_target`) |
| `objectives` / `constraints` | Objective directions, units, boundaries, and hard/soft constraint specs |
| `candidates` / `scenarios` | Materialized parameter and scenario records |
| `evaluations` | Per `(candidate, scenario)` records (`model_sha256`, `status`, `bottleneck`, `eval_wall_s`, `fidelity`) |
| `pareto_by_scenario` | Per-scenario `front` / `epsilon_band` / `dominated` / `unresolved` |
| `unanimous_exclusions` | Candidates excluded in all scenarios with reasons |
| `consensus_choice` | Strict `K=1` winner or `null` plus abstention reason |
| `shortlist` | Minimax-regret Top-K set, worst-case regret, reduction ratio, and solver tag |
| `reversal_boundaries` | 1D/2D reversal brackets, feasibility cliffs, and safety margins |
| `bottleneck_shifts` | Dominant bottleneck transitions across candidates and boundaries |
| `cost_accounting` | Static/coarse pruned counts, cache hits, exact DES runs, wall-clock costs, and parity check status |

L1 static exports (zero frontend dependency; L2/L3 web UI remains deferred):
- `export_dse_markdown(report) -> str`: tables for Pareto front, exclusions, shortlist, reversal boundaries, and cost accounting.
- `export_dse_svg(report, *, x_objective, y_objective) -> str`: standalone SVG scatter plot for constrained Pareto fronts or 1D/2D phase boundaries.

---

## 6. Verification Matrix & Phase 4 Acceptance Criteria

| Layer | Target | Acceptance Bar |
|---|---|---|
| **Layer 1 unit & counterexamples** | `tests/analysis/test_dse.py` | Strict/`ε`-Pareto, three-valued `unknown` safety, unanimous exclusions, honest `K=1` abstention, exact vs greedy minimax-regret, non-monotonic multi-root bisection, Markdown/SVG validity |
| **Layer 2 native integration** | `tests/library/test_workspace_dse.py` | Direct `Workspace`/`Model` execution, `model_sha256` memoization, conservative coarse pruning (zero optimal false-drops), bottleneck shifts, `Heap == SimPy` parity, `test_boundaries.py` green, unchanged `first_trial.py` SHA-256 |
| **Offline cross-structure benchmarks** | 3 archived Phase 3 datasets | Evaluate on `experiments/grouped/` (`impl × M`), `experiments/qwen/` (`chunk × V_cap × spec_accept`), and `experiments/colocation/` (`high_watermark × suppress_bps` + `p95` cliff) vs random-K and fixed heuristics on regret, reduction %, and CPU cost |
| **Prospective exit gate** (before `v0.3B`) | Fresh multi-dimensional RTX 5090 D blind DSE | Freeze before reveal (e.g., `chunk × admission_cap × max_total_tokens` or 2D `QoS watermark × suppress × poll_lag`): `K`-shot shortlist covers optimal feasible design with **Regret ≤ 5%**, retest reduction **≥ 50%**, and correct reversal directions |

---

## 7. Module Map & Verification Entries

| Layer / Artifact | Implementation & Docs | Verification Entry |
|---|---|---|
| **Layer 1 · Pure decision & boundary kernel** | [infrarig/analysis/dse.py](../../infrarig/analysis/dse.py) + [tests/analysis/test_dse.py](../../tests/analysis/test_dse.py) | `pytest tests/analysis/test_dse.py tests/test_boundaries.py` |
| **Layer 2 · Native orchestrator** | [infrarig/library/dse.py](../../infrarig/library/dse.py) (`DesignSpace`, `run_workspace_dse`, `model_sha256` memoization, coarse screening, bottleneck shifts, SimPy parity) + [tests/library/test_workspace_dse.py](../../tests/library/test_workspace_dse.py) | `pytest tests/library/test_workspace_dse.py` (with Heap/SimPy parity) |
| **Offline benchmarks & standalone example** | [dse_v03a_benchmarks.py](../../experiments/validation/dse_v03a_benchmarks.py) + [constrained_dse.py](../../examples/constrained_dse.py) | `python -m experiments.validation.dse_v03a_benchmarks`, `python -m examples.constrained_dse` |
| **Prospective 3D serving blind holdout (RTX 5090 D)** | 12-candidate space (`chunk × admission_cap × max_total_tokens`) freeze & live reveal ([Protocol](../../experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md) · [Results](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)) | `python -m experiments.qwen.d3_multi_dim_dse_study --verify` + `--score` |

---

## 8. Offline Cross-Structure Benchmark Results (Separated from `[Post-hoc]` Scans)

> Generated read-only from archived datasets by [dse_v03a_benchmarks.py](../../experiments/validation/dse_v03a_benchmarks.py) (total CPU wall **`0.932 s`**, strict `allow_nan=False` JSON `175,290 B`). Archived blind/retrospective measurements are strictly separated from **`[Post-hoc]` 1D analytical/closed-loop boundary scans**; **prospective 3D RTX 5090 D blind results appear in Section 9**.

| Dataset (Evidence · Wall) | Exclusions & Consensus | DSE Shortlist Reduction & Observed Regret | Random-K / Fixed Baselines | `[Post-hoc]` 1D Reversal & Cliff Scans |
|---|---|---|---|---|
| **Grouped GEMM · T6 36-pt** (retro · `mem_lat={128,256,512}` · in `0.032 s`) | Excluded `6/9` (4070), `8/9` (5090 D) | `K=2` (**`77.8%` reduction**, `2/9`): mean **`1.39%`**, max **`3.94%`** (`4070/even=0.75%`, `4070/skew=0.86%`, `5090d/even=3.94%`, `5090d/skew=0.00%`) | Random `K=1/2/3` mean `24.47% / 8.47% / 4.51%`; `original:4` `98.22%`; `prefetch:8` `1.39%` | — |
| **Grouped GEMM · V2 6-pt** (blind · `v2_graded` / `v2_extreme` · in `0.032 s`) | `K=1` abstains (`tie_in_scenario`) | `K=2` shortlist `['16', '8']`: **`0.00%`** obs regret on both | Random `K=1/2` mean `3.18% / 1.52%` | — |
| **Qwen4 `service-mixed-cold`** (Gate 3.3a blind · `mt524288_spill_bracket` · `0.704 s`) | Unanimous exclusion `['8192']` (avoids `33.31pp` makespan regret); `K=1` abstains (`scenario_disagreement`) | `K=2` shortlist `['2048', '4096']` (**`33.3%` reduction**): **`0.00%`** obs makespan & goodput regret | `always_max_8192` makespan `33.314%` / goodput `6.83%`; makespan random `K=1/2` `20.61% / 9.51%` | `V_cap ∈ [0.87, 0.96]`: `8192→2048 @ 0.87129` (`-3.19%`), `2048→4096 @ 0.89395` (`-0.67%`), `4096→8192 @ 0.92824` (`+3.14%`), DES parity `max_abs_threshold_diff=0.000025`; `spec_accept_length ∈ [1.0, 6.5]` TPOT `≤20 ms` cliffs: `4096 @ L=1.092`, `8192 @ L=1.436`, `2048 @ L=1.696` |
| **Colocation `coloc-qos-unseen`** (Gate 3.3b blind · 6-pt grid · `0.195 s`) | Pareto `(be_units ↑, p95_itl_ms ↓)`: `central/pessimistic=['h9.5_s6500', 'h9.5_s3500']`, `optimistic=['h11.0_s3500', 'h9.5_s6500', 'h9.5_s3500']`; exclusions `['h11.0_s6500', 'h12.5_s3500', 'h12.5_s6500']`; `K=1` abstains (`scenario_disagreement`) | `K=2` shortlist `['h11.0_s3500', 'h9.5_s6500']` (**`66.7%` reduction**): **`0.00%`** obs regret | `coloc_uncontrolled` (infeasible, BE `18,269`, p95 `16.460 ms`, sev `98.58%`); `h12.5_s3500` (infeasible, BE `13,650`, p95 `14.310 ms`, sev `33.42%`); `h9.5_s3500` (feasible, regret `58.06%`); random `K=1` `33.3%` feas prob (cond regret `29.03%`), `K=2` `60.0%` (`25.81%`) | `itl_scale` closed-loop scan (`FlowNetwork` parity max diff `0.0`): `p95=13.0 ms` cliffs `h12.5_s3500` window `[0.92316, 0.94191]`, `h11.0_s6500 @ 0.93613`, `h11.0_s3500 @ 0.96559`; reversals `h11.0_s6500→h12.5_s3500 @ 0.92316`, `h12.5_s3500→h11.0_s3500 @ 0.94191`, `h11.0_s3500→h9.5_s6500 @ 0.96559` |

The standalone copyable example [examples/constrained_dse.py](../../examples/constrained_dse.py) (`python -m examples.constrained_dse`) exercises a `chunk_size × cmd_ring_depth` 2D serving space with `static_pruned=1`, conservative Stage-1 `coarse_pruned=6` (`18` DES runs skipped), `model_sha256` memoization (`cache_hits=61`), scenario winner reversals across `no_spill`/`moderate_spill`/`heavy_spill`, continuous `vram_headroom_tokens` bisection (`2048→4096 @ 3921`, `4096→8192 @ 7971`), bottleneck-shift attribution, `SimPyScheduler` parity, and L1 Markdown/SVG exports.

---

## 9. Prospective Multi-Dimensional Blind DSE Results (RTX 5090 D, `5/5` Exit Gates Passed)

Driving native `run_workspace_dse(..., budget_k=2, verify_simpy_sample=4)` prospectively on the unseen 4-request heterogeneous cold workload `[4096, 8192, 12288, 16384]` (`output=32`) across 12 3D candidates (`chunk ∈ {2048,4096,8192} × cap ∈ {1,2} × max_total_tokens ∈ {131072,524288}`), frozen with SHA-256 `b57b0f31...` (`simpy_parity=passed`) and revealed across 72 valid rounds (`288/288` cold requests, `0` invalidated) on RTX 5090 D ([D3_MULTI_DIM_DSE_RESULTS.md](../../experiments/qwen/D3_MULTI_DIM_DSE_RESULTS.md)):

| Exit Gate / Metric | Result | Verdict |
|---|---|---|
| **Primary `K=2` makespan regret** (`<= 5.0%`) | **`0.000%`** (hits true optimal `8192/cap2/131k = 1743.5 ms`) | **PASS** |
| **Candidate retest reduction** (`>= 50.0%`) | **`83.33%`** (`12 → 2` candidates; `8/12` unanimously excluded) | **PASS** |
| **No-spill reversal (`mt=131072, cap=2`)** | `8192` vs `4096` = **`-2.511%`** (`1743.5` vs `1788.4 ms`, `0` Triton warnings) | **PASS** |
| **Spill reversal (`mt=524288, cap=2`)** | `2048` vs `8192` = **`-24.533%`** (`1949.0` vs `2582.6 ms`, peak power `520.3→405.5 W`, `16` warmup Triton warnings) | **PASS** |
| **Cross-block stability** (rel MAD `<= 10.0%`) | All 12 configs **`0.200%–6.364%`** | **PASS** |
| **12-candidate forecast & secondary objective** | `s_high_spec_central` **`MAPE = 2.563%`**, pairwise accuracy **`97.96% (48/49)`**; secondary `goodput_rps` `K=2` shortlist regret **`2.042%`** | — |
| **Baseline makespan regrets** | `always_524k_8192_cap2`: **`48.126%`**; `always_524k_2048_cap2`: `11.786%`; `always_131k_4096_cap1`: `7.595%`; exact `random_K=2` (66 pairs) mean `7.419%` (max `37.071%`) | Strong win |

> **Honest boundary notes:** Secondary `goodput_rps` observed argmax was `4096/cap2/524k` (`2.0773 rps`, inside `unanimous_exclusions`) due to non-deterministic FCFS `q0` TTFT queueing order; additionally, `extract_bottleneck` aggregation for multi-stage dict `by_scope[*]["busy_ns"]` (used by `v3_burst.json`) is logged as a clean follow-up polish item.
