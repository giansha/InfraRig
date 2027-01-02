<div align="center">

[中文](../zh/CONTRIBUTING.md) | English

</div>

# Contributing to InfraRig

Engineers and AI agents follow the same engineering and evidence standards. See the [Code of Conduct](CODE_OF_CONDUCT.md) for review and handoff norms. The [Development Guide](DEVELOPMENT.md) owns module boundaries, public entrypoints, and verification commands; update it alongside [the boundary test suite](../../tests/test_boundaries.py) whenever changing package layering.

## Define the Behavior to Verify First

Write down the engineering question, input conditions, and observable outputs before editing code. When fixing bugs, start with a minimal reproducing test capturing the prior behavior. When refactoring, preserve a comparable baseline and verify public entrypoints, event ordering, and decision outcomes. Before altering execution semantics, provide the invariant that existing primitives cannot preserve together with a minimal counterexample, and document the change against the [Core Contract](CORE_CONTRACT.md).

## Reuse First, Refine Locally

**Workspaces own system topology.** Keep hardware selection, routing placement, scheduling policies, and wiring inside [user Python workspaces](WORKSPACE.md). Wrap reusable subgraphs with `@subsystem`. Keep full serving applications in user workspaces and promote only independently tested building blocks or hardware templates into the runtime package. Verify during review that users can copy a single workspace file outside the repository and change system topology against an installed wheel.

1. Query [Model Library & Templates](MODEL_LIBRARY.md) with `python -m infrarig.library`, then inspect [reusable components](../../infrarig/components), [assembly contracts](../../infrarig/assembly), and [existing experiments](../../experiments). Check ports, units, shared resource identity, cost ownership, and validity assumptions against source code and measurements, recording chosen block versions and parameter provenance.
2. Start with the simplest composition able to answer the question, trying parameter calibration, rewiring, or policy swaps first. If multiple explanations match total metrics, identify distinguishing observations or minimal measurements and expand only regions that affect candidate ranking or violate physical invariants.
3. Feed identical inputs before and after subsystem replacement and verify boundary outputs, resource acquisition, and releases. Child components must assume the parent's `costs` ownership to prevent double counting; retain the coarse baseline so granularity gains and runtime cost remain measurable.
4. Implement missing runtime behaviors via `Workspace(extra=...)` or locally within an experiment first, promoting into the runtime catalog only after validating generality across two systems or independent counterexamples per [Adding a System](DEVELOPMENT.md#adding-a-system). Keep raw experiment slices, host constants, and framework-specific branches inside `experiments/`.

<a id="reference-established-simulators"></a>
## Reference Established Simulator Implementations First

When existing blocks cannot capture a newly encountered bottleneck or system-level discrepancy, **do not invent ad-hoc empirical fudge constants in isolation**. Consult the lookup table below and the [Simulator Source Survey](../research/en/SIMULATOR_SURVEY.md) first to inspect upstream reference implementations, extract **lightweight, falsifiable structural invariants**, and cite the exact upstream source and simplification boundaries in the docstring `Reference(s)` section:

| Modeling Domain | Priority Reference Simulators & Upstream Mechanisms | Absorbed in InfraRig | Explicit Anti-Patterns (Do Not Copy) |
|---|---|---|---|
| **Single-Device Operators & Microarchitecture (v0.2A)** | **GPGPU-Sim / Accel-Sim**: `shader.cc` (sub-core `i % P` warp assignment & `barrier_set_t` CTA-scoped barriers), `scoreboard.cc` (register collision & static MLP), `abstract_hardware_model.cc` (`ldst_unit` wavefront counting & 32 B sector coalescing), `gpu-cache.cc` (`mshr_table` in-flight cap) | `infrarig/library/subcore.py` (`subcore_analytical`, `parse_sass_loop`) | Cycle-level instruction execution; target-run dynamic NVBit `.tracez` replay; coupling third-party floating-point tile solvers (e.g., historical optional `TileSight`) into the main path |
| **Host Submission, Async Backpressure & Sync (Execution)** | **gem5**: `src/dev/hsa/hsa_packet_processor.cc` (bounded `AQLRingBuffer` & `BLOCKED_BBIT` sync barrier), `src/gpu-compute/dispatcher.cc` (launch invalidate & slot backpressure), `src/mem/cache/mshr_queue.cc` (`demandReserve` demand-vs-prefetch isolation) | `command_ring_buffer@1` (`infrarig/components/execution/command_queue.py`) | Full-system OS/driver cycle-level simulation or per-packet DMA emulation |
| **Serving Scheduling & Decomposed Host Cost (Device)** | **Vidur**: `vllm_replica_scheduler.py` vs `sarathi_replica_scheduler.py` (Non-Hybrid / Hybrid batching contracts, watermarks & Swap/LIFO preemption), `sklearn_execution_time_predictor.py` (5-way decomposed CPU overheads, NCCL skew & quadratic chunked-prefill aggregation) | `allow_mixed_batch` on all four batchers; physics-prior × residual calibration rule | Pure black-box Random Forest replacing analytical priors (zero unseen-kernel/hardware extrapolation) |
| **Hybrid Offloading & Hierarchical Radix Caching (Operator / Device)** | **SGLang** (`RadixCache` / `HiCache` / hybrid-SSM `UnifiedRadixCache`), **vLLM** (PagedAttention & Swap), **Strata / Fiddler / FlexGen / llama.cpp** (expert LRU offloading & host pinned-RAM bounds) | `radix_prefix_cache@1` (page-level tail trimming & lazy fork checkpoints), `expert_cache_op@1`, `host_pin_overflow` audit, `effective_kv_page_size`, `topk_select_budget` | Hardcoding engine- or hardware-specific empirical magic constants that break unified `GPU / NPU / TPU` contracts |
| **Resource Sharing, Nonlinear Contention & Faults (Core / Cluster)** | **SimGrid**: `src/kernel/lmm/maxmin.cpp` (`SHARED` / `FATPIPE` / `NONLINEAR` concurrency-dependent capacity callbacks), SMPI/LV08 piecewise latency/bandwidth factors + reverse ACK cross-traffic, time-series `Profile` injection | `ResourcePolicy` (`infrarig/core/rates.py`), `fault_profile@1` | Breaking exact rational determinism or introducing silent floating-point drift |
| **Hierarchical Collectives & Hybrid Trace DAGs (Comm / v0.2B)** | **ASTRA-sim v2.0**: `Sys.cc` (multi-dim RS→AR→AG decomposition, chunk pipelining, deadlock-free split phase queues & Themis inter-dim scheduling), `Workload.cc` (Chakra ET hybrid trace-replay + analytical DAG), LogGP `MemBus` | `hier_collective@1` (`infrarig/components/comm/hier_collective.py`), `infrarig/analysis/hybrid_replay.py` | Replacing dynamic arrivals, continuous batching, and KV lifecycles with static synchronous training DAGs |
| **Cloud-Native Colocation QoS & Live Migration (Cluster / v0.5)** | **Koordinator / C-Koordinator / ColocationSim / KWOK / Llumnix**: multi-tier QoS delayed-telemetry suppression & eviction loops (capturing lag overshoot), CPI/LLC/MBW interference multipliers folded into `NONLINEAR`, faithful control-plane contracts, two-stage KV migration (Pre-copy + Stop-and-copy) | `qos_controller@1` (`infrarig/components/comm/cluster_control.py`) | Zero-lag instantaneous control assumptions |

Follow a strict promotion path: **upstream source inspection → zero-fit causal ablation in `experiments/` → cross-system & counterexample verification (including Heap/SimPy parity) → library promotion and [SIMULATOR_SURVEY.md](../research/en/SIMULATOR_SURVEY.md) sync**.

## Separate Observations, Assumptions, and Predictions

- Keep data extraction, simulation models, calibration, and scoring cleanly separated. Record source summaries, hardware/software versions, workload and fault regimes, units, timing windows, and correlation methods. Keep bulky raw traces at the source and commit only sanitized, standalone replay slices.
- Declare calibration, diagnostic, and holdout splits before fitting. Model predictions must not peek at holdout targets; if post-hoc inspection triggers model revisions, mark the pass retrospective and hold out fresh unseen conditions.
- Report end-to-end error, key timeline decomposition errors, and candidate ranking together. Small total error can hide canceling sub-errors; keep negative results and unseparated mechanisms visible, noting what measurement could falsify the conclusion.

## Document Mathematical Models Explicitly

Every module, class, or builder participating in performance, capacity, rate, scheduling, caching, hardware, quantization, architecture, or calibration modeling must document its exact mathematical assumptions in English source docstrings (matching the rest of the runtime codebase):

1. **Full four-section model specification in implementations** (covering [core](../../infrarig/core), [components](../../infrarig/components), [analysis/intervals.py](../../infrarig/analysis/intervals.py), [library/{arch,quant,calibration,hardware}](../../infrarig/library), and model prototypes in [experiments](../../experiments)):
   - **Mathematical Model**: Exact equations, units, state transitions, or arbitration rules matching the implemented code line by line.
   - **Reference(s)**: Supporting academic papers, hardware datasheets/whitepapers, open-source engine implementations, or [Principles](INFERENCE_SIMULATION_PRINCIPLES.md) / [Core Contract](CORE_CONTRACT.md).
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
