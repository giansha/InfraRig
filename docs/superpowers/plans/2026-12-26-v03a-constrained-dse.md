# InfraRig v0.3A Native Constrained DSE (D0–D2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement InfraRig's agent-free, simulator-native two-layer constrained Design Space Exploration (DSE) stack (`infrarig/analysis/dse.py` + `infrarig/library/dse.py`), validate it offline across all three archived Phase 3 blind-test structures, and ship a standalone copyable `Workspace` DSE example.

**Architecture:** Layer 1 (`infrarig/analysis/dse.py`) is a pure, stdlib-only decision and boundary-scanning kernel (strict/epsilon Pareto, three-valued constraint logic, unanimous exclusions, honest `K=1` abstention, exact/greedy Minimax-Regret Top-K shortlist, 1D/2D reversal & cliff bisection, L1 Markdown/SVG export) with zero `infrarig.library` imports. Layer 2 (`infrarig/library/dse.py`) orchestrates parameterized `Workspace`/`Model` compilation with `model_sha256` memoization, static pruning, conservative two-stage coarse-to-fine screening, automatic bottleneck-shift attribution, `v0.2B` hybrid-replay hook support, and optional `SimPyScheduler` parity checks.

**Tech Stack:** Python 3.10+ stdlib only (default), optional `simpy==4.1.2` for dual-backend parity verification, `pytest` for TDD and regression suites.

**Spec:** [docs/zh/ARCHITECTURE_V03A.md](../../zh/ARCHITECTURE_V03A.md) and [docs/en/ARCHITECTURE_V03A.md](../../en/ARCHITECTURE_V03A.md)

## Global Constraints

- Zero edits to `infrarig/core/`, `infrarig/analysis/first_trial.py` (must preserve SHA-256 `9c2a4f4e0f155fc1ec635017e6da72ae6a0847302b26626e436422d4a16bfb22`), or any of the 52 catalog blocks.
- Strict package direction enforced by `tests/test_boundaries.py`: `infrarig/analysis/dse.py` must NEVER import `infrarig.library`.
- Zero external runtime dependencies (no NumPy, SciPy, or web frontend); `simpy` is imported only lazily when `verify_simpy_sample > 0`.
- Every modeling/algorithmic module must include a four-section English mathematical docstring (`Mathematical Model:`, `Reference(s):`, `Applicability:`, `Simplifications & Omissions:`) per `docs/zh/CONTRIBUTING.md`.
- All DSE outputs must be pure JSON-serializable (`json.dumps(..., sort_keys=True, allow_nan=False)`) and replayable without an Agent.
- Never modify any archived Phase 3 frozen files or `experiments/*/v2_shapes_frozen.json`, `coloc_qos_frozen.json`, `service_mixed_cold_frozen.json`, or `experiments/strata/first_trial_frozen.json`.
- Shell environment is Windows PowerShell 5.1 (use `;`, not `&&`).

## Review Focus

1. **Three-valued `unknown` (`None`) constraint safety:** A candidate with `constraints={"slo": None}` and a strictly better objective than all `feasible` candidates must appear in `unresolved`, must block `consensus_choice` (`abstention_reason="unknown_feasibility"`), and must NEVER be silently promoted to `front` or dropped as `infeasible`. (Pinned in Task 1 `test_unknown_constraint_blocks_consensus_and_appears_unresolved`.)
2. **Non-finite / `bool`-as-`int` / zero-magnitude objective guards:** Passing `NaN`, `inf`, or `bool` as numeric objective raises `ValueError`; when optimal objective $z^*(s) = 0$, relative regret uses $\max(|z^*(s)|, 10^{-12})$ without `ZeroDivisionError`. (Pinned in Task 1 `test_numeric_guards_and_zero_optimum_regret`.)
3. **Multi-root non-monotonic 1D reversals and discontinuous feasibility cliffs:** When a continuous parameter flips `A -> B -> A` (two roots) or crosses a hard constraint discontinuity (`feasible <-> infeasible`), `scan_reversal_boundaries` must report all bracketed crossings and converge within `tol` without infinite loops. (Pinned in Task 1 `test_scan_reversal_boundaries_multi_root_and_cliff`.)
4. **`model_sha256` cache isolation and conservative coarse-pruning safety:** Two distinct parameter tuples compiling to the identical `Model` JSON share replay artifacts while keeping separate `candidate_id` and `params` in `evaluations`; Stage-1 coarse pruning must NEVER drop a candidate within `coarse_margin` of the best coarse bound or with `unknown` coarse feasibility. (Pinned in Task 2 `test_cache_isolation_and_conservative_coarse_pruning`.)
5. **All-infeasible scenarios, `budget_k >= |C|`, and degenerate SVG coordinates:** When a scenario has zero feasible candidates or `budget_k >= len(candidates)` or all plotted points share identical `x`/`y`, `pareto_frontier`, `select_shortlist`, and `export_dse_svg` must return valid structured outputs and well-formed escaped SVG without dividing by zero. (Pinned in Task 1 `test_degenerate_all_infeasible_budget_and_svg`.)

---

## File Structure

- **Task 1 (D0 · Pure Layer 1 Kernel):**
  - Create: `infrarig/analysis/dse.py`
  - Modify: `infrarig/analysis/__init__.py` (re-export Layer 1 public API)
  - Test: `tests/analysis/test_dse.py`
- **Task 2 (D1 · Native Layer 2 Orchestrator):**
  - Create: `infrarig/library/dse.py`
  - Modify: `infrarig/library/__init__.py` (re-export Layer 2 public API)
  - Test: `tests/library/test_workspace_dse.py`
- **Task 3 (D2a · Offline Cross-Structure Phase 3 Benchmarks):**
  - Create: `experiments/validation/dse_v03a_benchmarks.py`
  - Test: `tests/research/test_dse_v03a_benchmarks.py`
- **Task 4 (D2b · Standalone Copyable Example & Docs Sync):**
  - Create: `examples/constrained_dse_v03a.py`
  - Test: `tests/integration/test_constrained_dse_example.py`
  - Modify: `docs/zh/ARCHITECTURE_V03A.md`, `docs/en/ARCHITECTURE_V03A.md`, `docs/zh/DEVELOPMENT.md`, `docs/en/DEVELOPMENT.md`, `docs/zh/ROADMAP.md`, `docs/en/ROADMAP.md`

---

### Task 1: Layer 1 Pure Decision & Boundary Kernel (`infrarig/analysis/dse.py`)

**Files:**
- Create: `infrarig/analysis/dse.py`
- Modify: `infrarig/analysis/__init__.py`
- Test: `tests/analysis/test_dse.py`

**Interfaces:**
- Consumes: Python stdlib only (`dataclasses`, `fractions`, `html`, `itertools`, `json`, `math`, `typing`). Zero `infrarig.library` imports.
- Produces:
  - `ObjectiveSpec(name: str, direction: Literal["lower", "higher"], unit: str, boundary: str, tie_fraction: float = 0.03)`
  - `ConstraintSpec(name: str, op: Literal["<=", "<", ">=", ">", "=="], limit: float | Fraction | bool, unit: str = "", hard: bool = True)`
  - `EvaluationRecord(candidate_id: str, scenario_id: str, params: dict[str, Any], objectives: dict[str, float | Fraction], constraints: dict[str, bool | None], status: Literal["feasible", "unknown", "infeasible"], model_sha256: str | None = None, bottleneck: dict[str, Any] | None = None, eval_wall_s: float = 0.0, fidelity: Literal["coarse", "exact", "hybrid"] = "exact", evidence: str = "workspace_des")`
  - `evaluate_constraints(metrics: Mapping[str, Any], constraints: Sequence[ConstraintSpec]) -> tuple[dict[str, bool | None], Literal["feasible", "unknown", "infeasible"]]`
  - `pareto_frontier(records: Sequence[EvaluationRecord], objectives: Sequence[ObjectiveSpec], *, tie_fraction: float = 0.03) -> dict[str, Any]`
  - `select_shortlist(records_by_scenario: Mapping[str, Sequence[EvaluationRecord]], objectives: Sequence[ObjectiveSpec], *, budget_k: int = 1, tie_fraction: float = 0.03, primary_objective: str | None = None, max_exact_combinations: int = 50_000) -> dict[str, Any]`
  - `scan_reversal_boundaries(evaluate_at: Callable[[float], Sequence[EvaluationRecord]], param_name: str, lo: float, hi: float, *, objectives: Sequence[ObjectiveSpec], constraints: Sequence[ConstraintSpec] = (), nominal: float | None = None, grid_points: int = 9, tol: float = 1e-3, max_iters: int = 16, tie_fraction: float = 0.03, primary_objective: str | None = None) -> dict[str, Any]`
  - `scan_2d_phase_diagram(evaluate_at: Callable[[float, float], Sequence[EvaluationRecord]], x_name: str, x_values: Sequence[float], y_name: str, y_values: Sequence[float], *, objectives: Sequence[ObjectiveSpec], constraints: Sequence[ConstraintSpec] = (), tie_fraction: float = 0.03, primary_objective: str | None = None) -> dict[str, Any]`
  - `export_dse_markdown(report: Mapping[str, Any]) -> str`
  - `export_dse_svg(report: Mapping[str, Any], *, x_objective: str | None = None, y_objective: str | None = None, mode: Literal["pareto", "boundary1d", "phase2d"] = "pareto") -> str`

- [ ] **Step 1: Write failing unit tests in `tests/analysis/test_dse.py`**
  Pin exact tests for:
  - `test_evaluate_constraints_three_valued_logic`: checks `True`, `False`, `None`, soft constraints (`hard=False` does not mark `infeasible`), and numeric/Fraction comparisons.
  - `test_pareto_frontier_strict_epsilon_dominated_and_infeasible`: 2-objective `(latency lower, throughput higher)` dataset verifying `front`, `epsilon_band`, `dominated` (with `dominated_by`), and `infeasible`.
  - `test_unknown_constraint_blocks_consensus_and_appears_unresolved` (Review Focus #1).
  - `test_numeric_guards_and_zero_optimum_regret` (Review Focus #2).
  - `test_select_shortlist_unanimous_exclusion_exact_and_greedy`: checks unanimous exclusions (infeasible & dominated), strict `K=1` abstention vs unique consensus, exact `exact_enum` minimax-regret optimality vs brute force on 6 candidates × 3 scenarios (`K=1,2,3`), and deterministic `greedy_exchange` fallback when `max_exact_combinations` is forced small.
  - `test_scan_reversal_boundaries_multi_root_and_cliff` (Review Focus #3): analytic non-monotonic `A -> B -> A` (two `ranking_reversals` accurate to `< tol`) plus discontinuous `p95(x)` crossing `13.0` (`feasibility_cliffs` accurate to `< tol`) and nominal safety margins.
  - `test_scan_2d_phase_diagram_and_l1_exports`: verifies 2D grid cells, `export_dse_markdown` sections, and `export_dse_svg` (`<svg` ... `</svg>`, escaped text, all 3 modes).
  - `test_degenerate_all_infeasible_budget_and_svg` (Review Focus #5).

- [ ] **Step 2: Run failing tests**
  Run: `uv run --offline --no-project --with pytest python -m pytest tests/analysis/test_dse.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'infrarig.analysis.dse'`).

- [ ] **Step 3: Implement `infrarig/analysis/dse.py` and re-export in `infrarig/analysis/__init__.py`**
  - Include complete four-section English math docstring per `CONTRIBUTING.md`.
  - Use exact rational or validated finite float arithmetic (`type(v) is bool` rejected for numeric values; `math.isfinite` enforced).
  - In `select_shortlist`, define per-scenario feasible relative regret `(z(c,s) - z*(s)) / max(abs(z*(s)), 1e-12)` for feasible `c`, `inf` for infeasible/unknown, and minimize `max_s min_{c in T} regret(c,s)` over `|T| <= K` (break ties deterministically by mean regret, then lexicographical sorted tuple of `candidate_id`).
  - In `scan_reversal_boundaries`, preserve all bracketed adjacent sign/winner changes across `grid_points`, bisect each bracket to `hi - lo <= tol` or `max_iters`, and compute `margin_abs` / `margin_rel` if `nominal` is provided.
  - In `export_dse_svg`, escape all labels with `html.escape`, handle degenerate spans (`span == 0 -> span = 1.0`), and render clean L1 SVG matching `topology_export.py` conventions.

- [ ] **Step 4: Run tests and boundary checks**
  Run: `uv run --offline --no-project --with pytest python -m pytest tests/analysis/test_dse.py tests/test_boundaries.py tests/integration/test_first_trial.py -v`
  Expected: ALL PASS, and `first_trial.py` SHA-256 unchanged.

---

### Task 2: Layer 2 Workspace/Model-Native Orchestrator (`infrarig/library/dse.py`)

**Files:**
- Create: `infrarig/library/dse.py`
- Modify: `infrarig/library/__init__.py`
- Test: `tests/library/test_workspace_dse.py`

**Interfaces:**
- Consumes: Task 1 exports from `infrarig.analysis.dse`, `infrarig.assembly.Model`, `infrarig.core.schedulers.HeapScheduler`, `infrarig.library.workspace.Workspace`, `infrarig.library.runner.replay_with_artifacts`.
- Produces:
  - `DesignAxis(name: str, values: Sequence[Any] = (), *, continuous_bounds: tuple[float, float] | None = None, unit: str = "")`
  - `DesignSpace(axes: Sequence[DesignAxis], *, where: Callable[[dict[str, Any]], bool] | None = None, sampler: Literal["grid", "lhs", "seeded"] = "grid", max_samples: int | None = None, seed: int = 0, reference_id: str | None = None)` with `.materialize() -> tuple[list[tuple[str, dict[str, Any]]], int]`
  - `extract_bottleneck(artifacts: Mapping[str, Any]) -> dict[str, Any]`
  - `detect_bottleneck_shifts(evaluations: Sequence[Mapping[str, Any]], *, reference_id: str | None = None) -> list[dict[str, Any]]`
  - `run_workspace_dse(space: DesignSpace, build_model: Callable[[dict[str, Any], dict[str, Any]], Model | Workspace], extract_metrics: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], tuple[dict[str, float | Fraction], dict[str, Any]]], *, scenarios: Mapping[str, Mapping[str, Any]], objectives: Sequence[ObjectiveSpec], constraints: Sequence[ConstraintSpec] = (), budget_k: int = 1, tie_fraction: float = 0.03, primary_objective: str | None = None, coarse_builder: Callable[[dict[str, Any], dict[str, Any]], tuple[dict[str, float | Fraction], dict[str, Any]]] | None = None, coarse_margin: float = 0.10, verify_simpy_sample: int = 0, scheduler=HeapScheduler, evidence: str = "workspace_des", replay_fn: Callable[[Model], dict[str, Any]] | None = None, reversal_scans: Sequence[Mapping[str, Any]] = ()) -> dict[str, Any]`

- [ ] **Step 1: Write failing integration tests in `tests/library/test_workspace_dse.py`**
  Pin exact tests for:
  - `test_design_space_grid_where_prune_and_deterministic_samplers`: checks Cartesian order, `where` static pruning counts, and deterministic repeatability of `"lhs"` and `"seeded"` samplers for identical `seed`.
  - `test_run_workspace_dse_native_compilation_and_schema_v1_report`: builds real `Workspace` models (e.g., `command_ring_buffer@1` / `Flow` service pipeline), verifies all `schema: 1` top-level keys, `space_digest` determinism, `json.dumps(..., allow_nan=False)`, and `bottleneck` / `bottleneck_shifts` detection.
  - `test_cache_isolation_and_conservative_coarse_pruning` (Review Focus #4): verifies duplicate `model.sha256` increments `cost_accounting["cache_hits"]` while emitting distinct `EvaluationRecord`s, and verifies Stage-1 coarse pruning drops strictly dominated points beyond `coarse_margin` while NEVER dropping near-margin or `unknown`-feasibility candidates.
  - `test_simpy_dual_backend_parity_and_v02b_hybrid_replay_hook`: verifies `verify_simpy_sample=2` confirms `HeapScheduler == SimPyScheduler` parity (with `simpy==4.1.2`), and tests passing `replay_fn` backed by `infrarig.analysis.hybrid_replay.run_hybrid_replay`.
  - `test_workspace_dse_reversal_scans_and_l1_exports`: runs `reversal_scans` inside `run_workspace_dse` and pipes the report directly into `export_dse_markdown` and `export_dse_svg`.

- [ ] **Step 2: Run failing tests**
  Run: `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest tests/library/test_workspace_dse.py -v`
  Expected: FAIL (`ModuleNotFoundError: No module named 'infrarig.library.dse'`).

- [ ] **Step 3: Implement `infrarig/library/dse.py` and re-export in `infrarig/library/__init__.py`**
  - Include four-section English math docstring per `CONTRIBUTING.md`.
  - Memoize compiled `Model` replays strictly by `model.sha256`.
  - For `extract_bottleneck`, inspect `report["by_scope"]` (largest `busy_ns` / `sum_ns` scope), `report["global"]`, and `report["actor_reports"]` (`sync_wait_ns`, `ring_backpressure_ns`, `peak_residents`) cleanly without assuming any single workload schema.
  - For `verify_simpy_sample > 0`, lazily import `SimPyScheduler` from `infrarig.core.schedulers`; if `simpy` is missing, record `status="skipped_missing_simpy"`; otherwise assert exact equality on `simulation_end_ns` and extracted objectives for sampled shortlisted/boundary models.

- [ ] **Step 4: Run tests and boundary checks**
  Run: `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest tests/library/test_workspace_dse.py tests/test_boundaries.py -v`
  Expected: ALL PASS.

---

### Task 3: Offline Cross-Structure Phase 3 Validation Benchmarks (`experiments/validation/dse_v03a_benchmarks.py`)

**Files:**
- Create: `experiments/validation/dse_v03a_benchmarks.py`
- Test: `tests/research/test_dse_v03a_benchmarks.py`

**Interfaces:**
- Consumes: `infrarig.analysis.dse` (Task 1) + read-only archived Phase 3 artifacts (`experiments/grouped/subcore_model.py`, `experiments/grouped/v2_shapes_frozen.json`, `experiments/grouped/v2_shapes_observed.json`, `experiments/qwen/service_mixed_cold_frozen.json`, `experiments/qwen/data/service_mixed_cold_observed.jsonl`, `experiments/qwen/prefill_8192_diagnosis.py`, `experiments/colocation/coloc_qos_frozen.json`, `experiments/colocation/data/coloc_qos_holdout_observed.json`).
- Produces:
  - `run_grouped_dse_benchmark() -> dict[str, Any]`
  - `run_qwen_dse_benchmark() -> dict[str, Any]`
  - `run_coloc_dse_benchmark() -> dict[str, Any]`
  - `run_all_benchmarks() -> dict[str, Any]`
  - CLI entrypoint `python -m experiments.validation.dse_v03a_benchmarks`

- [ ] **Step 1: Write failing benchmark tests in `tests/research/test_dse_v03a_benchmarks.py`**
  Pin exact tests verifying:
  - `run_grouped_dse_benchmark()` returns exact `K=1,2,3` shortlist regret vs exact random-K expectation and fixed heuristics on T6 36-pt + V2 6-pt archived data, with `0.0%` regret at `K=2` on V2 and `<= 5%` on T6.
  - `run_qwen_dse_benchmark()` confirms unanimous exclusion of `8192` (`+33.31%` makespan regret avoided vs `always_max_8192`), `K=2` shortlist `[2048, 4096]` achieves **`0.0%` real observed regret** on `service-mixed-cold`, and 1D `scan_reversal_boundaries` over `V_cap ∈ [0.87, 0.96]` automatically discovers the exact `2048 ↔ 4096 ↔ 8192` reversal thresholds.
  - `run_coloc_dse_benchmark()` computes constrained Pareto front `(be_units ↑, p95_itl ↓)`, achieves `0.0%` regret at `K=2` (`['h9.5_s6500', 'h11.0_s3500']`) vs naive baselines, and locates the exact `p95 = 13.0 ms` feasibility cliff via `scan_reversal_boundaries`.
  - All outputs are pure JSON-serializable (`allow_nan=False`) and clearly distinguish measured ground truth vs frozen model predictions vs post-hoc boundary scans.

- [ ] **Step 2: Run failing tests**
  Run: `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest tests/research/test_dse_v03a_benchmarks.py -v`
  Expected: FAIL (`ModuleNotFoundError`).

- [ ] **Step 3: Implement `experiments/validation/dse_v03a_benchmarks.py`**
  - Read-only consumption of all archived Phase 3 files (zero edits to frozen artifacts).
  - Include four-section English math docstring per `CONTRIBUTING.md`.
  - Report exact CPU wall time, shortlist reduction %, unanimous exclusions, observed regret vs random-K exact expectation and naive fixed policies, and discovered reversal/cliff thresholds.

- [ ] **Step 4: Run tests and CLI**
  Run: `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest tests/research/test_dse_v03a_benchmarks.py -v; uv run --offline --no-project --with simpy==4.1.2 python -m experiments.validation.dse_v03a_benchmarks`
  Expected: ALL PASS and clean summary output.

---

### Task 4: Standalone Copyable Example & Documentation Status Sync

**Files:**
- Create: `examples/constrained_dse_v03a.py`
- Test: `tests/integration/test_constrained_dse_example.py`
- Modify: `docs/zh/ARCHITECTURE_V03A.md`, `docs/en/ARCHITECTURE_V03A.md`, `docs/zh/DEVELOPMENT.md`, `docs/en/DEVELOPMENT.md`, `docs/zh/ROADMAP.md`, `docs/en/ROADMAP.md`

**Interfaces:**
- Consumes: `infrarig.library.dse` (Task 2), `infrarig.analysis.dse` (Task 1), `infrarig.library.Workspace`, `infrarig.library.blocks`.
- Produces:
  - `build_serving_dse_demo(*, verify_simpy_sample: int = 2) -> dict[str, Any]`
  - CLI entrypoint `python -m examples.constrained_dse_v03a [--save-json PATH] [--save-svg PATH]`

- [ ] **Step 1: Write failing integration test `tests/integration/test_constrained_dse_example.py`**
  Verify `build_serving_dse_demo(verify_simpy_sample=2)` runs cleanly, returns `schema == 1`, passes `simpy_parity`, populates `pareto_by_scenario`, `unanimous_exclusions`, `shortlist`, `reversal_boundaries`, `bottleneck_shifts`, and generates valid Markdown + `<svg` output.

- [ ] **Step 2: Implement `examples/constrained_dse_v03a.py`**
  - Clean, self-contained copyable `Workspace` DSE example exploring a 2D serving grid (`chunk_size × cmd_ring_depth`) with `command_ring_buffer@1` + nonlinear spill/contention scenario sweep, Stage-1 coarse bound pruning, `model_sha256` memoization, 1D reversal boundary bisection, bottleneck shift detection, `verify_simpy_sample`, and L1 Markdown + SVG export.

- [ ] **Step 3: Sync documentation status (`D0–D2` implemented & verified)**
  - Update `docs/{zh,en}/ARCHITECTURE_V03A.md` status line and record verified offline benchmark results from Task 3 (clearly separating archived measurements vs offline DSE scores, leaving D3 prospective 5090 D blind test marked pending).
  - Add `infrarig.analysis.dse` and `infrarig.library.dse` to the public entrypoint table in `docs/{zh,en}/DEVELOPMENT.md`.
  - Update `docs/{zh,en}/ROADMAP.md` `v0.3A` row status (`D0–D2 已完成，D3 前瞻盲测待启`).

- [ ] **Step 4: Run tests, example CLI, and link checks**
  Run: `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest tests/integration/test_constrained_dse_example.py -v; uv run --offline --no-project --with simpy==4.1.2 python -m examples.constrained_dse_v03a`
  Expected: ALL PASS and clean L1 Markdown report printed.

---

## Self-Review Checklist
- Spec coverage: Layer 1 (`pareto_frontier`, `select_shortlist`, `scan_reversal_boundaries`, `scan_2d_phase_diagram`, `export_dse_markdown`, `export_dse_svg`) -> Task 1; Layer 2 (`DesignAxis`, `DesignSpace`, `extract_bottleneck`, `detect_bottleneck_shifts`, `run_workspace_dse`, `model_sha256` cache, coarse-to-fine, `v0.2B` hook, SimPy parity) -> Task 2; Phase 3 offline cross-structure validation -> Task 3; standalone example & docs sync -> Task 4.
- Review Focus coverage: All 5 failure modes explicitly pinned to named tests in Tasks 1 and 2.
- Boundary compliance: `infrarig/analysis/dse.py` has zero `infrarig.library` imports; `first_trial.py` stays untouched.
