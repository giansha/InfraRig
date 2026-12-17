<div align="center">

[中文](../zh/CONTRIBUTING.md) | English

</div>

# Contributing to InfraRig

Engineers and AI agents follow the same engineering and evidence standards. See the [Code of Conduct](CODE_OF_CONDUCT.md) for review and handoff norms. The [Development Guide](DEVELOPMENT.md) owns module boundaries, public entrypoints, and verification commands; update it alongside [the boundary test suite](../../tests/test_boundaries.py) whenever changing package layering.

## Define the Behavior to Verify First

Write down the engineering question, input conditions, and observable outputs before editing code. When fixing bugs, start with a minimal reproducing test capturing the prior behavior. When refactoring, preserve a comparable baseline and verify public entrypoints, event ordering, and decision outcomes. Before altering execution semantics, provide the invariant that existing primitives cannot preserve together with a minimal counterexample, and document the change against the [Core Contract](ARCHITECTURE_V01.md).

## Reuse First, Refine Locally

**Workspaces own system topology.** Keep hardware selection, routing placement, scheduling policies, and wiring inside [user Python workspaces](WORKSPACE.md). Wrap reusable subgraphs with `@subsystem`. Keep full serving applications in user workspaces and promote only independently tested building blocks or hardware templates into the runtime package. Verify during review that users can copy a single workspace file outside the repository and change system topology against an installed wheel.

1. Query [Model Library & Templates](MODEL_LIBRARY.md) with `python -m infrarig.library`, then inspect [reusable components](../../infrarig/components), [assembly contracts](../../infrarig/assembly), and [existing experiments](../../experiments). Check ports, units, shared resource identity, cost ownership, and validity assumptions against source code and measurements, recording chosen block versions and parameter provenance.
2. Start with the simplest composition able to answer the question, trying parameter calibration, rewiring, or policy swaps first. If multiple explanations match total metrics, identify distinguishing observations or minimal measurements and expand only regions that affect candidate ranking or violate physical invariants.
3. Feed identical inputs before and after subsystem replacement and verify boundary outputs, resource acquisition, and releases. Child components must assume the parent's `costs` ownership to prevent double counting; retain the coarse baseline so granularity gains and runtime cost remain measurable.
4. Implement missing runtime behaviors via `Workspace(extra=...)` or locally within an experiment first, promoting into the runtime catalog only after validating generality across two systems or independent counterexamples per [Adding a System](DEVELOPMENT.md#adding-a-system). Keep raw experiment slices, host constants, and framework-specific branches inside `experiments/`.

## Separate Observations, Assumptions, and Predictions

- Keep data extraction, simulation models, calibration, and scoring cleanly separated. Record source summaries, hardware/software versions, workload and fault regimes, units, timing windows, and correlation methods. Keep bulky raw traces at the source and commit only sanitized, standalone replay slices.
- Declare calibration, diagnostic, and holdout splits before fitting. Model predictions must not peek at holdout targets; if post-hoc inspection triggers model revisions, mark the pass retrospective and hold out fresh unseen conditions.
- Report end-to-end error, key timeline decomposition errors, and candidate ranking together. Small total error can hide canceling sub-errors; keep negative results and unseparated mechanisms visible, noting what measurement could falsify the conclusion.

## Document Mathematical Models Explicitly

Every module, class, or builder participating in performance, capacity, rate, scheduling, caching, hardware, quantization, architecture, or calibration modeling must document its exact mathematical assumptions in English source docstrings (matching the rest of the runtime codebase):

1. **Full four-section model specification in implementations** (covering [core](../../infrarig/core), [components](../../infrarig/components), [analysis/intervals.py](../../infrarig/analysis/intervals.py), [library/{arch,quant,calibration,hardware}](../../infrarig/library), and model prototypes in [experiments](../../experiments)):
   - **Mathematical Model**: Exact equations, units, state transitions, or arbitration rules matching the implemented code line by line.
   - **Reference(s)**: Supporting academic papers, hardware datasheets/whitepapers, open-source engine implementations, or [Principles](INFERENCE_SIMULATION_PRINCIPLES.md) / [Core Contract](ARCHITECTURE_V01.md).
   - **Applicability**: Valid architecture families, regime/parameter bounds, and when a finer model or microbenchmark calibration is needed.
   - **Simplifications & Omissions**: Explicitly stated physical effects, non-linear couplings, or runtime overheads omitted or folded into efficiency factors.
2. **Single source of truth for block builders**: Workspace builders under [infrarig/library/blocks](../../infrarig/library/blocks) carry concise user-facing English docstrings summarizing usage and units while cross-referencing the underlying implementation docstring and [Model Library](MODEL_LIBRARY.md) to prevent formula drift.
3. **Contract parity**: Verify `param_specs` in [catalog/inference](../../infrarig/library/inference.py) match the implemented formulas and bounds.

## Verify by Change Scope

| Change Scope | Required Verification |
|---|---|
| Docs or examples | Verify links and execute touched example commands |
| Model equations or param specs | Verify four-section docstring parity against code, `param_specs`, and unit tests |
| Components or assembly | Unit tests in layer plus cross-component scenarios covering nominal, reject, contention, and failure bounds |
| Kernel or scheduler backend | Validate against [minimal counterexamples](../../tests/integration/test_minimal_counterexamples.py), Heap vs SimPy parity, and trace-toggle invariance |
| Experiments | Replay directly from repo slices, compare baseline vs revised predictions, verify holdout isolation and provenance |
| Package layout or public API | Build wheel, inspect manifest, and test installation, imports, and CLI outside the source tree |

Run targeted tests first, then execute the full regression suite and static checks per [Verification](DEVELOPMENT.md#verification). Report exact executed commands, results, and unverified scope, distinguishing passed, skipped, and failed items explicitly.

## Git & Handoffs

Inspect `git status --short --branch` and active diffs before starting. When collaborating across multiple engineers or agents, keep modified files clearly partitioned. Stage changes explicitly path by path, inspect `git diff --cached` and `git diff --cached --check`, and separate pure refactors, behavior changes, and experiment updates into clean reviewable commits.

In handoffs, list changes made, evidence, rerun entrypoints, and untested regimes. See the [Roadmap](ROADMAP.md) for capability scope and priorities.
