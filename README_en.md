<div align="center">

[中文](./README.md) | English

</div>

<div align="center">

<img src="docs/assets/logo.svg" alt="InfraRig" width="360">

<h3>Discrete-Event Simulation, Bottleneck Attribution, and Tuning Workbench for LLM Inference Infrastructure</h3>

<p>
  First-Principles Operator Modeling · Heterogeneous Hardware (GPU / NPU / TPU) · Microbenchmark Calibration with Roofline Fallback · Zero-Code Replay
</p>

<p>
  <img src="https://img.shields.io/badge/Status-Active_Development-F59E0B?style=flat-square" alt="Status: Active Development">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/DES_Kernel-Exact_Rational-0EA5E9?style=flat-square" alt="Exact Rational DES Kernel">
  <img src="https://img.shields.io/badge/Catalog-52_Blocks_%C2%B7_7_Layers-10B981?style=flat-square" alt="Catalog 52 Blocks">
  <img src="https://img.shields.io/badge/Backends-Heap_%7C_SimPy-6366F1?style=flat-square" alt="Heap and SimPy Backends">
  <img src="https://img.shields.io/badge/Exports-Perfetto_%7C_Mermaid_%7C_SVG-F59E0B?style=flat-square" alt="Trace and Topology Exports">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License">
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#why-infrarig">Design Philosophy</a> ·
  <a href="#layers">7-Layer Model Library</a> ·
  <a href="#calibration">First-Principles &amp; Calibration</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#docs">Documentation</a>
</p>

</div>

---

> [!NOTE]
> **Project Status: This project is still under active development.** The model library, API contracts, and documentation are evolving rapidly and may include breaking changes.

**InfraRig** is a general-purpose discrete-event simulation (DES) and performance tuning workbench built for inference infrastructure engineers and AI agents. Before committing expensive multi-GPU or multi-node clusters to exhaustive benchmarking, compose hardware specs, model architectures, schedulers, and interconnect topologies in standard Python to analyze resource contention, cache lifecycles, traffic bursts, link degradation, and multi-granularity bottlenecks.

**Current status · 0.2.0.dev6 (Phase 4 `v0.3A` D0–D3 closed, unlocking `v0.3B`):** Completed all three Phase 3 prospective blind-test gates ([scorecard](docs/en/SUFFICIENCY.md#phase3-gates)), `v0.2B` hybrid trace replay & earliest divergence, `v0.5a` single-node colocation/fault blocks, and agent-free two-layer native constrained DSE ([ARCHITECTURE_V03A.md](docs/en/ARCHITECTURE_V03A.md), passing `5/5` RTX 5090 D 12-candidate 3D prospective blind gates with **`0.000%`** `K=2` regret, **`83.33%`** reduction, **`2.563%`** MAPE, and **`97.96%`** pairwise accuracy). Next milestone is **`v0.3B` (Agent Autonomous Research)**.

<a id="why-infrarig"></a>
## 🎯 Why InfraRig?

Conventional inference evaluation relies either on costly brute-force runs on live hardware or on static latency budgets and black-box curve fitting—approaches that routinely invert candidate rankings under **concurrent contention, compute–transfer overlap, tiered cache eviction, closed-loop multi-turn traffic, and heterogeneous hardware switches**.

| Capability | Black-Box Curve Fitting / Fixed Latency Estimates | InfraRig |
|---|---|---|
| **Shared Resource Contention** | Treats concurrent transfers as exclusive bandwidth or adds fixed overlap | Dynamically recomputes rates over unique physical resource identities using exact rational flow solvers |
| **Execution Boundaries & Causality** | Collapses host prep, queuing, DMA, and consumption into one duration | Explicitly separates `Intent → Submission → Span → Visibility` and lease lifecycles |
| **Pre-Measurement Prediction** | Requires end-to-end serving sweeps before fitting curves | Derives per-operator pipelines directly from `DeviceSpec` + HF `ModelArch` + `QuantPolicy` |
| **Microbenchmarks & Theoretical Bounds** | Single black-box replay with no per-operator tuning baseline | Loads per-layer CSV microbenchmarks (`CalibrationStore`) with automatic Roofline fallback; one-line `EfficiencySpec.roofline()` upper-bound sweeps |
| **Topology Freedom** | Hardcodes specific serving engine or cluster templates inside the engine | **Library owns building blocks; user workspaces own topology** — mix granularities with `@subsystem`, `refine`, and `expand` |
| **Auditability & Replay** | Simulation logic tightly coupled to ad-hoc Python scripts | Standard-block workspaces compile into zero-code Schema v1 JSON for bit-equivalent replay across `Heap` and `SimPy` backends |

<a id="quickstart"></a>
## ⚡️ Quickstart

### 1. Install or Run Out of the Box

```powershell
# Option A: Editable install (recommended, includes pytest and SimPy verification backend)
python -m pip install -e ".[test]"

# Option B: Run directly in an isolated environment via uv without touching host packages
uv run --no-project python -m examples.hybrid_moe_serving
```

> The default heap scheduler uses **only the Python 3.11+ standard library** with zero third-party runtime dependencies; `SimPy` is strictly optional for cross-backend equivalence verification.

### 2. Build Your First Simulation Workspace in Python

Create `my_sim.py` in any directory (pure standard-library blocks compile to self-contained zero-code JSON):

```python
from infrarig.library import GPU, NodeSpec, Workspace, node, replay, subsystem
from infrarig.library.blocks import host_thread, operator_source, roofline_op


@subsystem
def gpu_worker(w, host, dev, *, cycles: int):
    src = w.add("source", operator_source(), scope="driver")
    cpu = w.add("thread", host_thread(host, cycles=cycles), scope="cpu")
    op = w.add("compute", roofline_op(dev.compute("matmul"), dev.memory(), streams=2), scope="gpu0")
    w.connect(src["send"], cpu["work"])
    w.connect(cpu["submitted"], op["work"])
    w.connect(op["done"], src["result"])
    return src["arrive"]


w = Workspace(stages=["submit", "compute"], overlap=["submit", "compute"])
n0 = w.add("node0", node(NodeSpec(devices=(GPU(compute=8, memory=100),), host=2, local=50, tx=10, rx=10)))

entry = w.add("worker", gpu_worker(n0.host, n0.devices[0], cycles=4))
w.send(0, entry, ["req_a", 32, 16])
w.send(0, entry, ["req_b", 16, 8])

model = w.compile()
model.save("my_sim.json")
report = replay(model)
print("end_ns =", report["simulation_end_ns"], "overlap_ns =", report["global"]["overlap_ns"])
```

### 3. Inspect Catalog, Replay JSON, and Export Diagnostics

```powershell
# Inspect the 7-layer standard catalog and parameter contracts (52 blocks, 7 templates)
python -m infrarig.library
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1
python -m infrarig.library --templates

# Replay standalone JSON and export Perfetto trace, collapsible topology, and standalone SVG timeline
python -m infrarig examples/moe_ep.json `
  --export-trace "$env:TEMP\moe.perfetto.json" `
  --export-mermaid "$env:TEMP\moe.mmd" `
  --export-svg "$env:TEMP\moe.svg" `
  --collapse dispatch --collapse combine
```

<a id="layers"></a>
## 🧱 7-Layer Standard Model Library

The standard catalog is organized across inference system scales with vendor-neutral hardware roles (`compute` / `memory`), letting subsystems across layers bind deterministically to the same physical hardware instance:

| Structural Layer (`layer`) | Core Blocks & Abstractions (**52** Registered Blocks) | Physical Mechanisms & Contention Boundaries |
|---|---|---|
| **1. Operator** (`operator`) | `gemm_op@1`, `gqa_attention_op@1` (`kv_budget`/`kv_stride`), `linear_attn_op@1`, `grouped_moe_op@1`, `elementwise_op@1`, `attention_op@1`, `roofline_op@1`, `curve_op@1`, `expert_stage@1`, `expert_work@1`, `batch_join@1`, `step_finish@1` | FLOPs and required memory bytes, precision multiplier `precision_mult`, active-expert expansion and routing skew, microbenchmark `calib_points` calibrated `Flow` |
| **2. Thread & Execution Stream** (`execution`) | `command_ring_buffer@1` (bounded Host–GPU command ring & explicit sync barrier), `request_ingress@1` (HTTP/tokenizer/IPC host stream with `max_worker_rate` per-core cap), `launch_overhead_op@1` (Eager vs Graph + phase-specific host cost), `host_thread@1`, `fork_join@1`, `submit_tail@1`, `submit_burst@1`, `pair_sequence@1` | In-stream FIFO ordering, bounded queue backpressure, graph capture batch limits (`graph_max_tokens` / `graph_max_seqs`), and host submission partial order |
| **3. Sub-Device & Device** (`device`) | `DeviceSpec` (`GPU` unified compute / `NPU` decoupled Cube+Vector / `TPU` MXU+VPU); schedulers & caches: `continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_serving_batcher@1` (separate Draft+Verify, `allow_mixed_batch`), `state_pool_gate@1`, `prefix_cache@1`, `tiered_cache@1`, `admission@1`, `staging@1`, `compute@1` | Paged KV leases, prefix hit skip & L2 host reload, recurrent state-pool admission, speculative verification throughput, and driver throttling |
| **4. Node** (`node@1` / `gpu_node@1`) | `NodeSpec` (homogeneous & multi-arch heterogeneous multi-device nodes), `device@1`, `gpu@1` | Multi-core `host` cycles, intra-node `local` interconnect, unidirectional NIC `tx` / `rx` physical boundaries |
| **5. Communication & Collectives** (`comm`) | `hier_collective@1` (two-tier intra/inter-node pipelined collective), `topk_router@1`, `barrier@1`, `loopback@1`, `p2p_link@1`, `rdma_path@1`, `rdma_compute_path@1`, `all_reduce@1`, `all_reduce_compute@1`, `kv_transfer@1`, `batch_transfer_op@1` | $\alpha$-$\beta$ link contention, hierarchical pipeline overlap, reduction compute sharing with GPU operators, and KV lease backpressure |
| **6. Network & Cluster** (`cluster`) | `qos_controller@1` (delayed-telemetry closed-loop suppression), `fault_profile@1` (timed degradation/outage/recovery), `rate_control@1` | Online colocation QoS suppression, delayed-feedback overshoot, and exact-timestamp link brownout/fault injection |
| **7. Cross-Cutting Workloads** (`workload`) | `open_workload@1`, `closed_loop_source@1`, `request_source@1`, `operator_source@1`, `cache_driver@1`, `comm_driver@1` | Constant / Poisson / multi-phase burst open traffic, plus closed-loop multi-turn conversations with `think_jitter_ns`, cumulative context truncation, and per-session SLO violation stats |

<a id="calibration"></a>
## 🔬 First-Principles Modeling, Calibration & Roofline Analysis

For unfamiliar hardware or model architectures, InfraRig follows a three-step workflow: **Zero-Measurement Prior Derivation → Incremental Microbenchmark Calibration → Theoretical Roofline Comparison**:

1. **Zero-Measurement Prior Derivation**: Parse HuggingFace config and hardware specs directly into operator parameters with automatic mixed-precision splitting (such as `shared_ffn`):
   ```python
   arch = ModelArch.from_hf_config(hf_cfg)
   quant = QuantPolicy.from_hf_config(hf_cfg)
   params = derive_layer_params(arch, device_spec, quant, ParallelSpec(tp=1, ep=1), EfficiencySpec())
   ```
2. **Optional Per-Op CSV Calibration (Automatic Roofline Fallback)**: Generate deduplicated layer benchmark plans skipping cached entries via `build_bench_plan()`, execute locally or remotely via `run_microbench()` / `python -m infrarig.library.calibration run` to save CSVs, and load via `derive_layer_params(..., calibration="calib_store/")`. Matched `(hardware_id, backend, op_kind, layer_signature)` entries inline `calib_points` into calibrated `Flow` activities while preserving concurrent resource contention; misses seamlessly fall back to analytical Roofline formulas.
3. **100% Roofline Upper-Bound Sweep**: Swap in `EfficiencySpec.roofline()` on the exact same workspace to measure theoretical hardware ceiling gains in one command.

Output of [examples/hybrid_moe_serving.py](examples/hybrid_moe_serving.py) (first-principles pre-measurement sweep across a 40-layer GDN+GQA+256-expert hybrid MoE from published specs and default efficiency priors — not machine-calibrated measurements):

```text
First-principles prediction across heterogeneous devices (prompt=4096, new_tokens=32)
scenario           weights_GB    TTFT_ms    TPOT_ms       top_bottleneck
gpu_nvfp4_graph         18.19      91.65      1.634    grouped_moe (44%)
gpu_nvfp4_eager         18.19      91.65      2.842    grouped_moe (35%)
gpu_chunk512            18.19     188.69      1.634    grouped_moe (63%)
gpu_nvfp4_spec          18.19      91.65      1.042    grouped_moe (54%)
gpu_spec_skew           18.19      72.06      0.726    grouped_moe (40%)
npu_w8a8_graph          31.89     111.41      2.785    grouped_moe (50%)
tpu_fp8_xla             31.89      86.61      2.748    grouped_moe (58%)
```

<a id="examples"></a>
## 📂 Runnable Example Workspaces

Copy any example outside the repository into your own directory and freely customize hardware specs, placement, and wiring:

| Example Workspace | Scenario Covered | Command |
|---|---|---|
| [constrained_dse_v03a.py](examples/constrained_dse_v03a.py) | `v0.3A` native 2D constrained DSE (coarse pruning, Pareto, minimax-regret shortlist, 1D reversal scan, bottleneck shifts & SVG) | `python -m examples.constrained_dse_v03a` |
| [colocation_and_cluster_v05.py](examples/colocation_and_cluster_v05.py) | `v0.5a` nonlinear colocation contention, `qos_controller@1` closed-loop suppression, `fault_profile@1` & `hier_collective@1` | `python -m examples.colocation_and_cluster_v05` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | Hybrid GDN+GQA+MoE across GPU/NPU/TPU: operator attribution, CUDA/device graph capture & speculative decoding | `python -m examples.hybrid_moe_serving` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | Closed-loop multi-turn agents mixed with open bursts, `prefix_cache` & speculative acceptance length | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | Chunked vs non-chunked prefill, OOM preemption, and `curve_op` baseline comparison | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host two-tier KV cache (`write_through` / `write_back` eviction and concurrent host reloads) | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | Multi-node Expert Parallelism (EP), hot-expert skew, link degradation & selective subsystem expansion | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | Two-batch compute–communication overlap (TBO) ranking inversion under SM contention | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | Colocated vs Prefill–Decode disaggregation and cross-node KV link throttling latency comparison | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | Per-domain backfill and release | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | Optional TileSight with calibrated H200 preset | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | Minimal host submission thread + multi-stream Roofline operator contention model | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | [staging.json](examples/staging.json) exclusive approximation vs shared-resource contention decision inversion | `python -m examples.compare_granularity` |

Offline evidence slices and verification studies live under [experiments](experiments) (run `python -m experiments` completely offline without GPUs).

## 📦 Repository Layout

```text
InfraRig/
├── infrarig/
│   ├── core/          # Pure stdlib kernel: virtual clock, exact rational flow solver, capacity leases, views, schedulers
│   ├── components/    # Layered state machines & callbacks (operators / execution / device / comm / workloads)
│   ├── assembly/      # Port/contract checks, Schema v1 JSON loader, @subsystem expansion & graph expand
│   ├── analysis/      # Span/scope stats, `v0.2B` hybrid replay, `v0.3A` decision/boundary kernel, Perfetto / Mermaid / DOT / SVG exporters
│   ├── library/       # Heterogeneous DeviceSpec, DType/QuantPolicy, ModelArch, CalibrationStore, Workspace, native DSE & 52-block catalog
│   └── pipeline/      # Built-in bounded staging pipeline registry & policy swap runner
├── docs/              # Bilingual docs (zh/ & en/): principles, contracts, library spec, workspace & dev guides (+ assets/)
├── examples/          # Self-contained copyable Python example workspaces and JSON fixtures
├── experiments/       # Offline measurement slices and verification studies (excluded from wheel builds)
├── tests/             # Unit tests, C1–C11 counterexample matrix, boundary enforcement, and research slice tests
└── AGENTS.md          # Engineering & coding-agent entry point
```

<a id="docs"></a>
## 📚 Documentation

| Document | Overview |
|---|---|
| [Workspace Guide](docs/en/WORKSPACE.md) | Responsibility boundaries, `@subsystem` encapsulation, mixed granularity, open/closed workloads & export CLI |
| [Model Library Spec](docs/en/MODEL_LIBRARY.md) | 7-layer standard blocks, domain port contracts, operator parameter semantics & local refinement invariants |
| [Analytical reference](docs/en/ARCHITECTURE_V02A.md#reference) | T0–T3 workspaces, cost contract, TileSight and DES replay |
| [Analytical experiments](docs/en/T4_T6_RESULTS.md) | T4 grouped execution, T5 retrospective, T6 independent scoring |
| [Native Constrained DSE (v0.3A)](docs/en/ARCHITECTURE_V03A.md) | Two-layer agent-free DSE contract, minimax-regret shortlists, 1D/2D reversal bisection & offline benchmarks |
| [Sufficiency & Phase 3 Gates](docs/en/SUFFICIENCY.md#phase3-gates) | Three prospective blind-test gates, WDDM VRAM spill diagnosis & live colocation validation |
| [Simulator Source Survey (zh)](docs/zh/SIMULATOR_SURVEY.md) | Structural invariant mappings from gem5 / GPGPU-Sim / SimGrid / ASTRA-sim / Vidur / colocation simulators |
| [Core Contract](docs/en/ARCHITECTURE_V01.md) | 5-phase microstep scheduling, leases & in-place overwrite semantics, Schema v1 JSON spec, C1–C11 counterexamples |
| [Simulation Principles](docs/en/INFERENCE_SIMULATION_PRINCIPLES.md) | Research principles, confidence & stopping criteria, cross-architecture transfer & 24 references |
| [Development Guide](docs/en/DEVELOPMENT.md) | Directory ownership, dependency boundaries, adding offline system studies, verification & packaging commands |
| [Roadmap](docs/en/ROADMAP.md) | Current capabilities, model sufficiency, independent validation and planned releases |
| [Contributing](docs/en/CONTRIBUTING.md) · [Code of Conduct](docs/en/CODE_OF_CONDUCT.md) | Verification scope matrix, separating measured vs predicted results, Git & collaboration norms |

## 🧪 Testing & Development Verification

```powershell
# Run full test suite (with SimPy cross-backend checks and pure-stdlib mode)
uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
uv run --offline --no-project --with pytest python -m pytest -q

# Lint and formatting checks
uv run --offline --no-project --with ruff ruff check infrarig experiments examples review tests
uv run --offline --no-project --with ruff ruff format --check infrarig experiments examples tests
```

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
