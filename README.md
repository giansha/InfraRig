<div align="center">

English | [简体中文](./README_zh.md)

<img src="docs/assets/logo.svg" alt="InfraRig" width="340">

<h3>Zero-Dependency Discrete-Event Simulator &amp; What-If Workbench for LLM Inference Infrastructure</h3>

<p>
  Predict VRAM cliffs, compute–communication overlap traps, and serving trade-offs before touching a GPU cluster.
</p>

<p>
  <a href="https://github.com/giansha/InfraRig/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/giansha/InfraRig/ci.yml?branch=main&style=flat-square&label=CI" alt="CI Status"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.6.0-6366F1?style=flat-square" alt="Release v0.6.0"></a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/Runtime_Deps-Zero_(Stdlib)-10B981?style=flat-square" alt="Zero Runtime Dependencies">
  <img src="https://img.shields.io/badge/Catalog-62_Blocks_%C2%B7_7_Layers-0EA5E9?style=flat-square" alt="62 Blocks across 7 Layers">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License"></a>
</p>

<p>
  <a href="#quickstart">Quickstart</a> ·
  <a href="#ai-agents">Use with AI Agents</a> ·
  <a href="#benchmarks">Verified Accuracy</a> ·
  <a href="#local-sizing">Local GPU Sizing</a> ·
  <a href="#why-infrarig">Why InfraRig</a> ·
  <a href="#layers">Model Library</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#docs">Docs</a>
</p>

</div>

---

**InfraRig** is a deterministic discrete-event simulation (DES) and counterfactual performance workbench built for inference infrastructure engineers and AI coding agents. Compose hardware specs (`GPU` / `NPU` / `TPU`), HuggingFace model architectures, schedulers, caches, and interconnect topologies in pure Python—no GPU required to explore design spaces, detect hidden bottlenecks, and verify serving optimizations against real traces.

- **Verified against real traces**: `-1.16%` wall-time error on DeepSeek-V3 H800 EP32 Prefill and `+2.15%` on EP128 Decode after single-GPU/1-layer calibration; `0.75%` peak VRAM MAPE and `7/7` risk-tier match on live RTX 5090 D 128K–524K long-context holdouts.
- **Pure Python 3.11+ stdlib**: Zero third-party runtime dependencies, exact rational-arithmetic flow solver, and zero-code JSON export with Perfetto, Mermaid, and SVG timelines.
- **Built for both engineers & AI agents**: Native constrained DSE, `WhatIfSandbox` critical-path headroom, extrapolation drift guardrails, and static structural audits.

<p align="center">
  <img src="docs/assets/terminal_demo.svg" alt="InfraRig local hardware advisor and What-If sandbox terminal demo" width="94%">
</p>

<a id="quickstart"></a>
## ⚡️ 30-Second Quickstart

### 1. Run Immediately (No GPU Required)

```bash
git clone https://github.com/giansha/InfraRig.git
cd InfraRig

# Run the local hardware advisor & What-If walkthrough in an isolated environment
uv run --no-project python -m examples.local_env_advisor --preset rtx-5090d-32g

# Or install editable with pytest + optional SimPy equivalence backend
python -m pip install -e ".[test]"
```

> Pass no `--preset` flag to auto-probe your own machine's NVIDIA GPU, VRAM, CPU, and RAM via `nvidia-smi`.

### 2. Build & Replay Your First Simulation in Python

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

### 3. CLI Catalog, Replay & Visual Exports

```bash
# Browse the 7-layer catalog (62 standard blocks, 7 hardware/topology templates)
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1

# Replay standalone Model JSON and export Perfetto trace, Mermaid topology, and SVG timeline
python -m infrarig examples/moe_ep.json \
  --export-trace /tmp/moe.perfetto.json \
  --export-mermaid /tmp/moe.mmd \
  --export-svg /tmp/moe.svg \
  --collapse dispatch --collapse combine
```

<a id="ai-agents"></a>
## 🤖 Use with AI Coding Agents

InfraRig is designed to be driven directly by coding agents (Claude Code, Codex, Cursor, Antigravity). Its catalog is self-describing (`python -m infrarig.library`), and `WhatIfSandbox` automatically reports overlap-aware headroom, causal deltas, and extrapolation drift warnings so agents can iterate safely without hallucinating speedups.

Copy-paste this prompt into your coding agent inside the repository:

```text
Read infrarig/library/ and docs/en/WORKSPACE.md. Build a standard-block simulation
for serving <your-model> on <your-GPU/cluster> under <your-context & concurrency>,
audit VRAM headroom and structural invariants, then run WhatIfSandbox to find the
best latency/throughput trade-offs and list any microbenchmarks needed to verify
extrapolated assumptions.
```

In blind, answer-free evaluations on H800 multi-node sandboxes and RTX 5090 D 128K-context serving, external coding agents reading only the library source and docs scored **`100.0 / 100.0`** (0 invalid levers) and discovered **two zero-spill serving configurations** verified directly on live hardware.

<a id="benchmarks"></a>
## 📊 Verified Accuracy & What-If Strategy Discovery

Every benchmark strictly separates **zero-fit analytical priors**, **single-GPU/single-layer calibrated extrapolation**, and **held-out hardware measurements**.

### 1. Real Multi-Node Trace Accuracy (DeepSeek-V3 H800 Public Profiling)

Cross-checked against real H800 Chrome traces from [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data) (Prefill: 4-node EP32, 61 layers, 16,384 tok/GPU, 4K prompt, measured `2120.38 ms`; Decode: 16-node EP128, 60 layers, 128 reqs/GPU, 4K KV, measured `95.90 ms`):

| Workload | Modeling Tier | Evidence Boundary | Predicted Wall | Measured Wall | Wall Error | 8-Stage MAPE |
|---|---|---|---:|---:|---:|---:|
| **Prefill (EP32)** | Naive Zero-Fit | Default priors, symmetric attention, omits comm sync/glue | `1958.73 ms` | `2120.38 ms` | `-7.62%` | `41.63%` |
| **Prefill (EP32)** | Structurally Complete Zero-Fit | **Zero target fitting**; asymmetric MLA, EP glue, comm sync & tail | `2260.45 ms` | `2120.38 ms` | `+6.61%` | `20.16%` |
| **Prefill (EP32)** | **Single-GPU / 1-Layer Calibrated** | Same multi-node DES + single-GPU MFU/MBU & 1-layer IB/sync | **`2095.77 ms`** | `2120.38 ms` | **`-1.16%`** | **`0.71%`** |
| **Decode (EP128)** | Naive Zero-Fit | Default priors, separate K+V, omits RDMA hooks & gaps | `45.98 ms` | `95.90 ms` | `-52.05%` | `55.89%` |
| **Decode (EP128)** | Structurally Complete Zero-Fit | **Zero target fitting**; shared-latent MLA, absorbed `bmm`, hooks | `67.68 ms` | `95.90 ms` | `-29.42%` | `23.07%` |
| **Decode (EP128)** | **Single-GPU / 1-Layer Calibrated** | Same multi-node DES + single-GPU small-batch MBU & 1-layer hook | **`97.96 ms`** | `95.90 ms` | **`+2.15%`** | **`2.80%`** |

### 2. Counterfactual What-If Sandbox: Catching Traps, Synergies & Regime Flips

<p align="center">
  <img src="docs/assets/whatif_simulation_model.svg" alt="InfraRig Standard-Block Simulation Models and Agent What-If Exploration Loop" width="100%">
</p>

| Scenario & Evidence Boundary | Why Naive Intuition Fails | Winning Strategy Discovered in `WhatIfSandbox` |
|---|---|---|
| **Overlapped Prefill Compute & Comm**<br>DeepSeek-V3 H800 EP32 (*1-GPU/1-layer extrap.*) | Doubling IB yields only **`+3.20%`** (`689.8 ms` hidden behind compute); FP4 alone hits the comm cliff at **`+17.85%`** | Pairs across streams: **`FP4 + 2× IB`** unlocks **`+17.33 pp`** super-additive synergy (`+63.68%` full stack, `12,796 tok/s/GPU`); pinpoints **`1.5× IB`** (`98.3%` of gain) and rules out 2× NVLink (`< 0.15 pp`) |
| **Long-Context Decode Regime Flip**<br>DeepSeek-V3 H800 EP128 `4K→32K` (*1-GPU/1-layer extrap.*) | Scaling HBM `2.39×` at 4K gives only **`1.29×`** TPOT; porting 4K software + MTP tweaks to 32K **breaks the 500 tok/s/GPU SLA** (`-20% to -31%` regression) | Context-aware policy: `CUDA Graph + hook reduction + FP4 + MTP` at 4K (**`-61.39%`** TPOT); disable MTP at 32K and rely on **FlashMLA-FP8** + batch rightsizing (**`-66.32% to -73.29%`** TPOT) |
| **Conflicting-Objective Live Holdout**<br>RTX 5090 D Serving (*zero-refit live holdout*) | Oversized token budgets trigger a hidden WDDM VRAM spill cliff; throughput and TPOT require opposite configs | From a single AR baseline with zero refit: **`13/13 (100%)`** pairwise direction accuracy, catches spill cliff (`+18.96%` pred vs `+27.86%` obs), **`0.000%`** regret on both winners |
| **Blind AI Agent Trial**<br>H800 Prefill + Decode (*answer-free blind eval*) | Zero hints or preset strategies—only library source & neutral starter | Runs **55 branching trials** using headroom, causal deltas & drift guardrails to score **`100.0 / 100.0`** (0 invalid levers) with a risk-ranked single-GPU probe plan |

- **Additional Verified Capabilities**:
  - **Constrained DSE & Cross-Model Migration (Live RTX 5090 D)**: 3D constrained DSE achieved **`0.000%`** `K=2` regret (`83.33%` search reduction, `2.56%` MAPE); cross-model transfer (`Qwen3.8-27B → DeepSeek-R1-32B`) achieved **`1.47%`** VRAM MAPE and **`3.47%`** TPOT MAPE after 1 probe.
  - **Ultra-Long Context & Tiered Eviction (Live 8K–502K Agent Runs)**: 16 runs, `0` OOM, **`2.57%`** 500K/8K slope error across page-level Radix eviction, hybrid-SSM lazy checkpoints, and L2 swap/recompute preemption.
  - **PD Disaggregation & Live Migration (Public Anchors)**: Reproduces [pd-bench](https://github.com/mantuoluozk/pd-bench) 24-GPU `1P2D` sizing and [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) expert balancing; [Llumnix](https://github.com/AlibabaPAI/llumnix) two-stage Pre-copy maintains $O(1)$ Stage-2 pause across `4K → 128K` with zero pool leak on link outage. See [Cluster Validation Report](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md) & [What-If Validation Report](experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md).

<a id="local-sizing"></a>
## 🔬 Local GPU Sizing, Calibration & Live Verification (RTX 5090 D · 128K Context)

Running a **128K shared-prefix + 6-request staggered concurrent wave** (`614,400` prompt tokens/round, `221,952` peak unique KV) on a single **RTX 5090 D 32 GB** workstation through the full loop: **hardware probe → quantization & VRAM headroom → 100% Roofline ceiling → single-stream anchor extrapolation → blind Agent What-If discovery → live GPU verification**:

<p align="center">
  <img src="docs/assets/local_longctx_advisor_model.svg" alt="RTX 5090 D Ultra-Long-Context Hybrid Serving Model and 6-Step Local Advisor Loop" width="100%">
</p>

1. **Hardware & Quantization Screening**: Rejects `Qwen4-35B-A3B` BF16 (`68–76 GiB`) and FP8 (`36–40 GiB`) as **OOM**; sizes NVFP4 MoE + FP4 KV + DFlash2 within `0.75%` peak VRAM MAPE across all 7 live runs.
2. **Roofline Ceiling vs. Single-Stream Calibration**: `EfficiencySpec.roofline()` bounds AR at `9.02 s` and DFlash2 at `7.39 s`. Using **only single-stream (`concurrency=1`) anchors** (zero `concurrency >= 2` or `524K` data), the blind agent catches 3 hidden traps—(a) default `11` recurrent-state slots silently cap speculative concurrency `4` down to `2`, (b) expanding to `21` slots adds `+1,020 MiB` and triggers cold-start spill under `chunk=8192`, and (c) `524K` KV pool exceeds the soft watermark at idle—and discovers **2 new zero-spill configurations**:
   - **Balanced Primary Winner**: Keep `262K` KV pool and default **`11` recurrent-state slots**, enable **DFlash2**, explicitly cap **concurrency at `2`**, and tighten **chunked-prefill from `8192` to `4096`** to stay below the soft watermark without paying extra state-pool VRAM.
   - **Zero-Spill Concurrency-4 Option**: Expand recurrent-state slots to **`21`** to unlock true **concurrency `4`**, while shrinking **chunked-prefill to `2048`** so smaller per-step activation scratch offsets the `+1,020 MiB` state pool.

| Configuration | Origin | Blind / Live Steady (Err) | Blind / Live Cold `W0` | `W0 − Med` | Blind / Live Peak (Err) | Live TPOT | Risk Tier |
|---|---|---:|---:|---:|---:|---:|---|
| AR baseline (`262K`, `chunk=2048`, conc. `1`) | Anchor | `13.94 / 14.93 s` (`-6.6%`) | `13.94 / 15.39 s` | `+0.47 s` | `26.5 / 26.6 GiB` (`-0.32%`) | `6.07 ms` | `SAFE` |
| DFlash2 single-stream (`262K`, `chunk=4096`, conc. `1`) | Anchor | `10.67 / 11.50 s` (`-7.2%`) | `10.67 / 11.83 s` | `+0.33 s` | `28.7 / 29.0 GiB` (`-0.92%`) | **`2.68 ms`** | `TIGHT_JITTER` |
| **DFlash2 primary (`262K`, `chunk=4096`, conc. `2`, `11` slots)** | **New Pick** | `10.20 /` **`10.85 s`** (`-6.0%`) | `10.20 /` **`11.44 s`** | **`+0.58 s`** | `28.9 /` **`29.2 GiB`** (`-1.07%`) | **`4.29 ms`** | `TIGHT_JITTER` |
| DFlash2 large chunk, capped (`chunk=8192`, `11` slots → `2`) | Control | `11.56 / 11.21 s` (`+3.1%`) | `11.56 / 12.86 s` | **`+1.65 s`** | `29.8 / 30.3 GiB` (`-1.57%`) | `4.39 ms` | `TRANSIENT_SPILL` |
| **DFlash2 zero-spill conc. 4 (`262K`, `chunk=2048`, conc. `4`, `21` slots)** | **New Pick** | `10.74 /` **`11.51 s`** (`-6.8%`) | `10.74 /` **`11.68 s`** | **`+0.16 s`** | `29.3 /` **`29.5 GiB`** (`-0.78%`) | `7.43 ms` | `TIGHT_JITTER` |
| DFlash2 `524K` trap (`524K`, `chunk=8192`, conc. `2`, `11` slots) | Control | `10.10 / 11.63 s` (`-13.2%`) | **`15.90 / 16.00 s`** | **`+4.37 s`** | `31.3 / 31.2 GiB` (`+0.42%`) | `4.60 ms` | `TRANSIENT_SPILL` |
| DFlash2 peak steady (`262K`, `chunk=8192`, conc. `4`, `21` slots) | Control | `9.87 /` **`10.17 s`** (`-2.9%`) | **`13.95 / 13.07 s`** | **`+2.90 s`** | `30.6 / 30.5 GiB` (`+0.14%`) | `5.64 ms` | `TRANSIENT_SPILL` |

> **Result**: `7/7` risk tiers matched live behavior; the primary recommendation (`chunk=4096`, conc. `2`, `11` slots) strictly beats `chunk=8192` + `11` slots (`-363 ms` steady, `-1,426 ms` cold start, `-1.0 GiB` VRAM) and beats unlocked `chunk=8192` + `21` slots on cold start (`-12.5%`), VRAM (`-1.3 GiB`), and TPOT (`-23.9%`). Full reports: [Live Advisor Report](experiments/qwen/LONGCTX_ADVISOR_LIVE_REPORT.md) · [Blind Agent Report](experiments/qwen/LONGCTX_BLIND_AGENT_WHATIF.md) · [Known Open Residuals](docs/en/ROADMAP.md#open-issues).

<a id="why-infrarig"></a>
## 🎯 Why InfraRig?

| Capability | Static Budgets / Black-Box Curve Fits | InfraRig |
|---|---|---|
| **Shared Resource Contention** | Treats concurrent flows as exclusive bandwidth or fixed overlap | Exact rational flow solver over unique physical resource identities (linear sharing, ceilings, nonlinear concurrency curves) |
| **Execution Boundaries** | Collapses prep, queuing, DMA, and compute into one duration | Explicit `Intent → Submission → Span → Visibility` and capacity lease lifecycles |
| **Pre-Measurement Modeling** | Requires live end-to-end sweeps before fitting | First-principles derivation from `DeviceSpec` + HuggingFace `ModelArch` + `QuantPolicy`, with optional per-layer CSV `CalibrationStore` |
| **Topology Freedom** | Hardcodes specific serving engine templates inside the simulator | **Library owns building blocks; user workspaces own topology** — mix granularities with `@subsystem`, `refine`, and `expand` |
| **Auditability & Replay** | Ad-hoc scripts tied to local environments | Standard workspaces compile to zero-code JSON, verified bit-equivalent across `Heap` and `SimPy` backends |

<a id="layers"></a>
## 🧱 7-Layer Standard Model Library (62 Blocks)

| Layer | Representative Blocks | Physical Mechanisms Modeled |
|---|---|---|
| **1. Operator** (`operator`) | `gemm_op@1`, `gqa_attention_op@1`, `linear_attn_op@1`, `grouped_moe_op@1`, `expert_cache_op@1`, `elementwise_op@1`, `roofline_op@1` | FLOPs/bytes, asymmetric & latent MLA, sparse Top-K page selection, sector alignment, EP stragglers, CPU/GPU expert cache warming, microbench `calib_points` |
| **2. Execution** (`execution`) | `command_ring_buffer@1`, `request_ingress@1`, `launch_overhead_op@1`, `host_thread@1`, `fork_join@1` | Bounded Host–GPU command rings, host tokenization/IPC rate limits, Eager vs. Graph capture batch limits |
| **3. Device** (`device`) | `GPU`/`NPU`/`TPU` specs, `spec_serving_batcher@1`, `radix_prefix_cache@1`, `tiered_cache@1`, `state_pool_gate@1` | Paged KV leases, watermark `swap`/`recompute` preemption, hierarchical Radix eviction, coupled hybrid SSM state pools, speculative draft+verify |
| **4. Node** (`node`) | `NodeSpec`, `node@1`, `device@1` | Multi-core `host` cycles, intra-node `local` interconnect, unidirectional NIC `tx`/`rx` boundaries |
| **5. Comm** (`comm`) | `hier_collective@1`, `rdma_path@1`, `all_reduce@1`, `kv_transfer@1`, `topk_router@1` | $\alpha$-$\beta$ link contention, intra/inter-node pipelining, protocol steps, launch skew, KV lease backpressure |
| **6. Cluster** (`cluster`) | `pd_router@1`, `live_kv_migrator@1`, `qos_controller@1`, `qos_escalation_controller@1`, `fault_profile@1` | `xPyD` PD disaggregation, two-stage Pre-copy live KV migration, delayed-telemetry QoS suppression, timed fault injection |
| **7. Workload** (`workload`) | `open_workload@1`, `closed_loop_source@1`, `request_source@1`, `migration_driver@1` | Constant/Poisson/burst open traffic, closed-loop multi-turn sessions with think-time jitter and SLO tracking |

Full parameter contracts and port schemas: [Model Library Specification](docs/en/MODEL_LIBRARY.md).

<a id="examples"></a>
## 📂 Runnable Examples

| Example | What It Demonstrates | Command |
|---|---|---|
| [local_env_advisor.py](examples/local_env_advisor.py) | Local GPU probe → VRAM & quantization fit → Roofline gap → What-If optimization → live error check | `python -m examples.local_env_advisor --preset rtx-5090d-32g` |
| [whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py) | Calibrated H800 What-If sandbox (overlap-aware headroom, drift guardrails & ledger export) | `python -m examples.whatif_h800_sandbox_starter` |
| [constrained_dse.py](examples/constrained_dse.py) | 2D constrained DSE (Pareto front, minimax-regret shortlist, reversal-boundary bisection & SVG) | `python -m examples.constrained_dse` |
| [llm_migration_study.py](examples/llm_migration_study.py) | Cross-model migration pre-assessment, negative-transfer audit & prioritized probe plan | `python -m examples.llm_migration_study` |
| [colocation_and_cluster.py](examples/colocation_and_cluster.py) | Nonlinear colocation contention, closed-loop QoS suppression, fault injection & hierarchical collectives | `python -m examples.colocation_and_cluster` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | Hybrid GDN+GQA+MoE across GPU/NPU/TPU with graph capture & speculative decoding | `python -m examples.hybrid_moe_serving` |

<details>
<summary><b>View all 18 runnable examples</b></summary>

| Example | Scenario | Command |
|---|---|---|
| [multi_opt_comparison.py](examples/multi_opt_comparison.py) | Multi-optimization structural diff, competing-hypothesis probes & review report | `python -m examples.multi_opt_comparison` |
| [uncertainty_sensitivity.py](examples/uncertainty_sensitivity.py) | Parametric distributions & no-prior full-spectrum sensitivity reports | `python -m examples.uncertainty_sensitivity` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | Closed-loop multi-turn agents mixed with open bursts & prefix cache | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | Chunked vs. non-chunked prefill & OOM preemption | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host two-tier KV cache (`write_through` / `write_back`) | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | Multi-node Expert Parallelism, hot-expert skew & selective expansion | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | Two-batch compute–comm overlap (TBO) ranking inversion under SM contention | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | Colocated vs. Prefill–Decode disaggregation & KV link throttling | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | Device domain residency, per-domain backfill & independent release | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | Optional TileSight analytical backend with H200 FlashMLA preset | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | Minimal host submission thread + multi-stream Roofline contention | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | Exclusive approximation vs. shared-resource contention ranking inversion | `python -m examples.compare_granularity` |

</details>

<a id="docs"></a>
## 📚 Documentation

- **User Guides**:
  [Workspace Guide](docs/en/WORKSPACE.md) ·
  [Model Library Spec](docs/en/MODEL_LIBRARY.md) ·
  [Constrained DSE](docs/en/CONSTRAINED_DSE.md) ·
  [Migration & Review](docs/en/MIGRATION_AND_REVIEW.md) ·
  [Cluster & Live Migration](docs/en/CLUSTER_AND_MIGRATION.md) ·
  [What-If Sandbox](docs/en/WHATIF_SANDBOX.md) ·
  [Simulation Principles](docs/en/INFERENCE_SIMULATION_PRINCIPLES.md)
- **Internals, Roadmap & Contributing**:
  [Core Execution Contract](docs/en/CORE_CONTRACT.md) ·
  [Analytical Model Contract](docs/en/ANALYTICAL_MODEL.md#reference) ·
  [Model Sufficiency](docs/research/en/SUFFICIENCY.md) ·
  [Simulator Survey](docs/research/en/SIMULATOR_SURVEY.md) ·
  [Roadmap](docs/en/ROADMAP.md) ·
  [Changelog](CHANGELOG.md) ·
  [Contributing](docs/en/CONTRIBUTING.md)

## 🧪 Running Tests

```bash
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
```

## 🙏 Credits & References

InfraRig extracts testable structural invariants and public validation anchors from the following open-source projects while keeping its runtime kernel pure Python standard library:

- **Simulators**: [gem5](https://github.com/gem5/gem5), [GPGPU-Sim](https://github.com/gpgpu-sim/gpgpu-sim_distribution), [Accel-Sim](https://github.com/accel-sim/accel-sim-framework), [SimGrid](https://simgrid.org/), [ASTRA-sim](https://github.com/astra-sim/astra-sim), [Vidur](https://github.com/microsoft/vidur), [Ptolemy II](https://ptolemy.berkeley.edu/ptolemyII/ptII10.0/ptII10.0.1/doc/main.htm), [SystemC TLM](https://systemc.org/overview/systemc-tlm/)
- **Serving Engines & Systems**: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [Alibaba Koordinator](https://github.com/koordinator-sh/koordinator), [Llumnix](https://github.com/AlibabaPAI/llumnix), [DeepEP](https://github.com/deepseek-ai/DeepEP), [EPLB](https://github.com/deepseek-ai/EPLB), [llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Public Traces & Benchmarks**: [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data), [deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index), [mantuoluozk/pd-bench](https://github.com/mantuoluozk/pd-bench)

## 📄 License

Licensed under the [Apache License 2.0](LICENSE).
