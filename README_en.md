<div align="center">

[中文](./README.md) | English

</div>

<div align="center">

<img src="docs/assets/logo.svg" alt="InfraRig" width="360">

<h3>Discrete-Event Simulation, Bottleneck Attribution, and Design Space Exploration for LLM Inference Infrastructure</h3>

<p>
  First-Principles Operator Modeling · Heterogeneous Hardware (GPU / NPU / TPU) · Native Constrained DSE &amp; Hybrid Trace Replay · Zero-Code Replay
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/DES_Kernel-Exact_Rational-0EA5E9?style=flat-square" alt="Exact Rational DES Kernel">
  <img src="https://img.shields.io/badge/Catalog-62_Blocks_%C2%B7_7_Layers-10B981?style=flat-square" alt="Catalog 62 Blocks">
  <img src="https://img.shields.io/badge/Exports-Perfetto_%7C_Mermaid_%7C_SVG-F59E0B?style=flat-square" alt="Trace and Topology Exports">
  <img src="https://img.shields.io/badge/License-Apache_2.0-blue?style=flat-square" alt="Apache-2.0 License">
</p>

<p>
  <a href="#benchmarks">Verified Accuracy</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#why-infrarig">Design Philosophy</a> ·
  <a href="#layers">7-Layer Model Library</a> ·
  <a href="#calibration">First-Principles &amp; Calibration</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#docs">Documentation</a>
</p>

</div>

---

**InfraRig** is a general-purpose discrete-event simulation (DES) and performance tuning workbench built for inference infrastructure engineers and AI agents. Compose hardware specs, model architectures, schedulers, and interconnect topologies in standard Python to analyze resource contention, cache lifecycles, traffic bursts, colocation suppression, and link degradation—screen constrained design spaces before committing live hardware, and isolate earliest divergences once real traces arrive.

<a id="benchmarks"></a>
## 📊 Measured Accuracy & Verified Capabilities

InfraRig ships offline-reproducible validation across live single-node GPU holdouts and public large-scale cluster traces, strictly separating **zero-fit analytical priors**, **single-GPU/single-layer calibrated extrapolation**, and **held-out hardware measurements**.

### 1. Real Multi-Node Trace Accuracy (DeepSeek-V3 H800 Public Profiling)

Cross-checked against real H800 Chrome traces from [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data) (Prefill: 4-node EP32, 61 layers, 16,384 tok/GPU, 4K prompt, measured wall `2120.38 ms`; Decode: 16-node EP128, 60 layers, 128 reqs/GPU, 4K KV, measured wall `95.90 ms`), showing clear three-tier error convergence:

| Workload | Modeling Tier | Evidence Boundary | Predicted Wall (ms) | Measured Wall (ms) | Wall Error | 8-Stage MAPE |
|---|---|---|---:|---:|---:|---:|
| **Prefill (EP32)** | Naive Zero-Fit | Default efficiency priors, symmetric attention, omits comm sync / glue / launch gaps | `1958.73` | `2120.38` | `-7.62%` | `41.63%` |
| **Prefill (EP32)** | Structurally Complete Zero-Fit | **Zero target fitting**; adds asymmetric MLA, EP glue, comm sync & boundary tail | `2260.45` | `2120.38` | `+6.61%` | `20.16%` |
| **Prefill (EP32)** | **Single-GPU / 1-Layer Calibrated** | Same multi-node DES with single-GPU op MFU/MBU & 1-layer IB/sync calibration | **`2095.77`** | `2120.38` | **`-1.16%`** | **`0.71%`** |
| **Decode (EP128)** | Naive Zero-Fit | Default efficiency priors, separate K+V, omits compute-stream RDMA hooks & launch gaps | `45.98` | `95.90` | `-52.05%` | `55.89%` |
| **Decode (EP128)** | Structurally Complete Zero-Fit | **Zero target fitting**; adds shared-latent MLA, BF16 absorbed `bmm`, RDMA hooks & gaps | `67.68` | `95.90` | `-29.42%` | `23.07%` |
| **Decode (EP128)** | **Single-GPU / 1-Layer Calibrated** | Same multi-node DES with single-GPU small-batch MBU & 1-layer RDMA hook calibration | **`97.96`** | `95.90` | **`+2.15%`** | **`2.80%`** |

### 2. Counterfactual What-If Strategy Discovery: Avoiding Traps, Unlocking Synergies & Regime Reversals

Once a baseline is calibrated, InfraRig's **What-If Iterative Sandbox (`WhatIfSandbox`)** lets engineers and AI agents iterate through optimization hypotheses before committing cluster time—providing **overlap-aware critical-path headroom**, **parallel-stream absorption attribution**, and **extrapolation drift guardrails** that separate validated gains from assumptions needing single-GPU microbenchmarks:

<p align="center">
  <img src="docs/assets/whatif_simulation_model.svg" alt="InfraRig Standard-Block Simulation Models and Agent What-If Exploration Loop" width="100%">
</p>

> The diagram shows the **EP32 Prefill dual-stream overlap topology** (dominant Compute stream vs. 91.2%-overlapped Comm stream plus 5/58 exposed tail layers), the **EP128 Decode pipeline** (shared-latent MLA, `~30 ms` RDMA-hook floor, and optional MTP), the shared physical hardware pool, and the 5-step closed-loop What-If exploration cycle.

| Scenario & Evidence Boundary | Why Naive Intuition Fails | Winning Strategy Discovered in the Sandbox |
|---|---|---|
| **Overlapped Prefill Compute & Comm**<br>DeepSeek-V3 H800 EP32<br>(*Single-GPU / 1-Layer Extrapolation*) | Doubling IB for the largest kernel yields only **`+3.20%`** (`689.8 ms` hidden behind parallel compute); switching to FP4 alone hits the comm cliff at **`+17.85%`** | Flags overlap traps upfront and pairs across streams: **`FP4 + 2× IB`** unlocks **`+17.33 pp`** super-additive synergy and **`+63.68%`** full-stack throughput (`12,796 tok/s/GPU`); pinpoints the **`1.5× IB (57 GB/s)`** knee capturing `98.3%` of full gain and rules out a 2× NVLink upgrade (`< 0.15 pp`) |
| **Long-Context Decode Regime Flip**<br>DeepSeek-V3 H800 EP128 `4K→32K`<br>(*Single-GPU / 1-Layer Extrapolation*) | Scaling HBM **`2.39×`** at 4K gives only **`1.29×`** TPOT (rigid floor + compute-bound 128-head BF16 MLA); porting 4K software + MTP tweaks to 32K **breaks the 500 tok/s/GPU SLA**, with MTP inverting to **`-20% to -31%`** regression | Derives a **context-aware routing policy**: enable `CUDA Graph + RDMA hook reduction + FP4 weights + MTP` at 4K (**`-61.39%`** TPOT), then disable MTP at 32K and rely on **FlashMLA-FP8** (the sole SLA-restoring gatekeeper) + batch rightsizing for **`-66.32% to -73.29%`** TPOT reduction |
| **Conflicting-Objective Live Holdout**<br>RTX 5090 D Serving<br>(*Zero-Refit Live Holdout Backtest*) | Oversized token budgets trigger a hidden WDDM VRAM spill cliff that erodes speculative gains, while throughput and mean TPOT demand opposite configs | Starting from a single autoregressive baseline with zero refitting, achieves **`13/13 (100%)`** decidable pairwise direction accuracy, catches the spill cliff (`+18.96%` pred vs `+27.86%` obs), and hits **both** conflicting hardware winners with **`0.000%`** regret |
| **Zero-Hint External AI Agent Trial**<br>H800 Prefill + Decode Sandboxes<br>(*Answer-Free Blind Evaluation*) | Given zero hints or reference answers—only library source and the neutral starter | Autonomously runs **55 branching trials** using headroom, causal deltas, and drift guardrails to score **`100.0 / 100.0`** (0 invalid levers), outputting a risk-ranked **minimal single-GPU verification probe plan** |

> Full results and provenance live in the [What-If Sandbox Validation Report](experiments/whatif/V05C_WHATIF_SANDBOX_RESULTS.md). Try it directly via [examples/whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py) or reproduce offline with `uv run --offline --no-project --with pytest --with simpy==4.1.2 python -m pytest -q tests/research/test_v05c_whatif_studies.py`.

### 3. Additional Single-Node Holdout & Cluster Validation Highlights

- **Constrained DSE & Cross-Model Migration (Live RTX 5090 D Holdouts)**: 12-candidate 3D constrained DSE achieved **`0.000%`** `K=2` selection regret (`83.33%` search reduction, `2.56%` end-to-end MAPE); cross-model migration (`Qwen3.8-27B → DeepSeek-R1-32B`) hit **`1.47%`** VRAM MAPE and **`3.47%`** TPOT MAPE after a single microbenchmark probe.
- **Ultra-Long Context & Tiered Eviction (Live 8K–502K Coding Agent Runs)**: 16 runs with `0` OOM and **`2.57%`** 500K/8K scaling slope error, backed by page-level Radix tail eviction, hybrid-SSM lazy branch checkpoints, and L2 swap/recompute preemption.
- **PD Disaggregation, Live Migration & Cluster DSE ([Public Anchors](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md) + Blind Trial)**: Reproduces the published [pd-bench](https://github.com/mantuoluozk/pd-bench) 24-GPU `1P2D` sizing anchor and [deepseek-ai/EPLB](https://github.com/deepseek-ai/EPLB) expert-balancing example while bisecting the exact RDMA throttling reversal point; [Llumnix](https://github.com/AlibabaPAI/llumnix) two-stage Pre-copy keeps Stage-2 pause $O(1)$ across `4K → 128K` with zero pool leak on link outage; a zero-hint external Coding Agent reading only docs and catalog achieved **`0.000%`** selection regret on a 4-GPU cluster DSE benchmark (see the [Multi-Node Cluster & Public Benchmark Validation Report](experiments/cluster/V05B_CLUSTER_VALIDATION_RESULTS.md)).

<a id="why-infrarig"></a>
## 🎯 Why InfraRig?

Conventional inference evaluation relies either on costly brute-force runs on live hardware or on static latency budgets and black-box curve fitting—approaches that routinely invert candidate rankings under **concurrent contention, compute–transfer overlap, tiered cache eviction, closed-loop multi-turn traffic, and heterogeneous hardware switches**.

| Capability | Black-Box Curve Fitting / Fixed Latency Estimates | InfraRig |
|---|---|---|
| **Shared Resource Contention** | Treats concurrent transfers as exclusive bandwidth or adds fixed overlap | Dynamically recomputes rates over unique physical resource identities using exact rational flow solvers (linear sharing, non-contending ceilings, and nonlinear concurrency curves) |
| **Execution Boundaries & Causality** | Collapses host prep, queuing, DMA, and consumption into one duration | Explicitly separates `Intent → Submission → Span → Visibility` and capacity lease lifecycles |
| **Pre-Measurement Prediction** | Requires end-to-end serving sweeps before fitting curves | Derives per-operator pipelines directly from `DeviceSpec` + HuggingFace `ModelArch` + `QuantPolicy` |
| **Microbenchmarks & Theoretical Bounds** | Single black-box replay with no per-operator tuning baseline | Loads per-layer CSV microbenchmarks (`CalibrationStore`) with automatic Roofline fallback; one-line `EfficiencySpec.roofline()` upper-bound sweeps |
| **Topology Freedom** | Hardcodes specific serving engine or cluster templates inside the engine | **Library owns building blocks; user workspaces own topology** — mix granularities with `@subsystem`, `refine`, and `expand` |
| **Exploration & Trace Alignment** | Manual trial-and-error and end-to-end comparisons hide reversal points and root causes | Built-in native constrained DSE (Pareto fronts, minimax-regret shortlists, continuous reversal-boundary bisection, bottleneck shifts) and hybrid trace replay |
| **Auditability & Replay** | Simulation logic tightly coupled to ad-hoc Python scripts | Standard-block workspaces compile into zero-code JSON for bit-equivalent replay across `Heap` and `SimPy` backends |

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
# Inspect the 7-layer standard catalog and parameter contracts (62 blocks, 7 templates)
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

# Structural model diff, cross-model migration audit, and review report CLI
python -m infrarig.research --help
```

<a id="layers"></a>
## 🧱 7-Layer Standard Model Library

The standard catalog is organized across inference system scales with vendor-neutral hardware roles (`compute` / `memory`), letting subsystems across layers bind deterministically to the same physical hardware instance:

| Structural Layer (`layer`) | Core Blocks & Abstractions (**62** Registered Blocks) | Physical Mechanisms & Contention Boundaries |
|---|---|---|
| **1. Operator** (`operator`) | `gemm_op@1`, `gqa_attention_op@1` (`v_head_dim`/`shared_kv_latent` asymmetric & latent MLA, `kv_budget`/`kv_stride`/`topk_select_budget`/`sector_bytes` & exact multi-request slices), `linear_attn_op@1`, `grouped_moe_op@1` (including hot-rank `straggler_factor`), `expert_cache_op@1` (CPU/GPU hybrid MoE expert LRU cache, stateful warming & H2D link isolation), `elementwise_op@1` (optional `fixed_ns` launch/hook floor), `attention_op@1`, `roofline_op@1`, `curve_op@1`, `expert_stage@1`, `expert_work@1`, `batch_fork@1`, `batch_join@1`, `step_finish@1` | FLOPs and required memory bytes, precision multiplier `precision_mult`, sector alignment amplification, sparse-indexer Top-K selection, EP straggler scaling, active-expert warming and offloaded H2D bandwidth contention, microbenchmark `calib_points` calibrated `Flow` |
| **2. Thread & Execution Stream** (`execution`) | `command_ring_buffer@1` (bounded Host–GPU command ring & explicit sync barrier), `request_ingress@1` (HTTP/tokenizer/IPC host stream with `max_worker_rate` per-core cap), `launch_overhead_op@1` (Eager vs Graph + phase-specific host cost), `host_thread@1`, `fork_join@1`, `submit_tail@1`, `submit_burst@1`, `pair_sequence@1` | In-stream FIFO ordering, bounded queue backpressure, graph capture batch limits (`graph_max_tokens` / `graph_max_seqs`), and host submission partial order |
| **3. Sub-Device & Device** (`device`) | `DeviceSpec` (`GPU` unified compute / `NPU` decoupled Cube+Vector / `TPU` MXU+VPU); schedulers & caches: `continuous_batcher@1`, `serving_batcher@1`, `cached_serving_batcher@1`, `spec_batcher@1` (uncached separate Draft+Verify), `spec_serving_batcher@1` (cached Draft+Verify, supports `use_cache=False`, `allow_mixed_batch`, `watermark_pages`, and `recompute/swap` preemption), `state_pool_gate@1`, `prefix_cache@1`, `tiered_cache@1` (hit-threshold & async L1↔L2 write-through), `radix_prefix_cache@1` (hierarchical partial prefix hits, node/page-level tail LRU eviction, lazy branching checkpoints & optional coupled auxiliary state pool), `admission@1`, `staging@1`, `compute@1` | Paged KV leases & watermark admission protection, L2 swap vs recompute preemption, prefix-tree partial hits & page-level eviction, hybrid recurrent state-slot eviction & lazy branching checkpoints, speculative verification throughput, and driver throttling |
| **4. Node** (`node@1` / `gpu_node@1`) | `NodeSpec` (homogeneous & multi-arch heterogeneous multi-device nodes), `device@1`, `gpu@1` | Multi-core `host` cycles, intra-node `local` interconnect, unidirectional NIC `tx` / `rx` physical boundaries |
| **5. Communication & Collectives** (`comm`) | `hier_collective@1` (two-tier intra/inter-node pipelined collectives with protocol steps, launch skew, and straggler/inter-node scaling), `topk_router@1`, `barrier@1`, `loopback@1`, `p2p_link@1`, `rdma_path@1`, `rdma_compute_path@1`, `all_reduce@1`, `all_reduce_compute@1`, `kv_transfer@1` (with prealloc/transfer two-queue breakdown), `batch_transfer_op@1` | $\alpha$-$\beta$ link contention, hierarchical pipeline overlap, protocol latency steps and reverse ACK overhead, multi-rank launch skew, EP straggler scaling, reduction compute sharing, and KV lease backpressure |
| **6. Network & Cluster** (`cluster`) | `qos_controller@1` (delayed-telemetry closed-loop suppression), `qos_escalation_controller@1` (sustained-breach escalation to migration), `fault_profile@1` (timed degradation/outage/recovery), `rate_control@1`, `live_kv_migrator@1` (two-stage live KV migration with zero-leak rollback), `pd_router@1`, `pd_prefill_endpoint@1`, `pd_decode_endpoint@1` (`xPyD` Prefill–Decode disaggregation with optional D-side prefix sharing) | Online colocation QoS suppression & migration escalation, exact-timestamp link brownout/fault injection, concurrent Pre-copy + Stop-and-copy TPOT spike accounting, and joint TTFT/TPOT Goodput across `xPyD` clusters |
| **7. Cross-Cutting Workloads** (`workload`) | `open_workload@1`, `closed_loop_source@1`, `request_source@1` (optional `ingress_ns_per_token`), `operator_source@1`, `cache_driver@1`, `comm_driver@1`, `migration_driver@1` | Constant / Poisson / multi-phase burst open traffic, optional client ingress parsing delay, closed-loop multi-turn conversations with `think_jitter_ns` and per-session SLO violation stats, and standalone live KV migration driving |

<a id="calibration"></a>
## 🔬 Local Environment Sizing, Calibration & What-If Optimization Loop

On an **RTX 5090 D workstation** (`32,607 MiB` VRAM, `PCIe Gen5 x16`, `63.37 GiB` host RAM, WSL2), this end-to-end walkthrough runs a **128K shared-prefix + 6-request staggered concurrent wave** (`614,400` prompt tokens/round, `221,952` peak unique KV tokens) through **hardware probe → quantization & VRAM headroom → 100% Roofline gap → single-stream Qwen4 calibration extrapolation → blind Agent What-If discovery → live verification**:

<p align="center">
  <img src="docs/assets/local_longctx_advisor_model.svg" alt="RTX 5090 D Ultra-Long-Context Hybrid Serving Model and 6-Step Local Advisor Loop" width="100%">
</p>

1. **Probe local hardware**: Live inspection reports `NVIDIA GeForce RTX 5090 D` (`32,607 MiB`, max SM `3090 MHz`, `575 W`, `PCIe Gen5 x16`), `Core Ultra 7 265K` (20 threads), and `63.37 GiB` host RAM (`50 GiB` WSL2).
2. **Evaluate deployable models & quantization tiers (with headroom)**: `ModelArch.from_hf_config()` + `QuantPolicy` + `RecurrentStateMemorySpec` + `RuntimeMemorySpec` evaluated against `92%` usable capacity (`29,998 MiB`) and the soft paging watermark (`29,346 MiB`):
   - `Qwen4-35B-A3B` in **BF16** (`68–76 GiB`) and **FP8** (`36–40 GiB`) are immediately rejected (**OOM**);
   - **NVFP4 MoE + FP4 KV** (`5,760 B/tok` main KV + `320 B/tok` compressed sparse indexer, effective page size `64`) idles at **`26.0 GiB`** at a `262K` KV pool, or **`27.8–29.0 GiB`** with **DFlash2 speculative decoding** (`524K` KV pool idles at **`29.6 GiB`**, already past the soft watermark). Across all 7 live runs, **peak VRAM MAPE is `0.75%`**.
3. **Compare against the 100% Roofline ceiling**: On the identical workload, `EfficiencySpec.roofline()` puts the autoregressive theoretical ceiling at **`9.02 s`** (vs. `15.90 s` default analytical prior: `59.15%` operator efficiency, `44.43%` active system efficiency), and **`7.39 s`** with DFlash2 speculative decoding.
4. **Single-stream Qwen4 anchor extrapolation vs. live error**: A zero-hint blind agent received **only single-stream (`cap=1`) anchors** (AR `128K` single request + DFlash2 `cap=1` idle VRAM and acceptance profile—**zero `cap >= 2` or `524K` measurements**). Baseline AR (`262K` pool, `chunk=2048`, concurrency `1`): pred **`13.94 s`** vs. live **`14.93 s`** (`-6.6%`); single-stream DFlash2 (`chunk=4096`, concurrency `1`): pred **`10.67 s`** vs. live **`11.50 s`** (`-7.2%`), TPOT **`2.49` vs. `2.68 ms/tok`**.
5. **Agent What-If exploration — traps caught & 2 new winning configs discovered**:
   - **3 hidden traps caught proactively**: (a) Default `11` recurrent-state slots with `5` slots/request under speculative decoding silently caps configured concurrency `4` down to **`2`**; (b) raising state slots to `21` unlocks true concurrency `4`, but adds **`+1,020 MiB`** of VRAM—paired with `chunk=8192`, peak memory crosses the soft watermark and triggers a cold-start spill cliff; (c) a `524K` KV pool already exceeds the soft watermark at idle (`TRANSIENT_SPILL`).
   - **2 new zero-spill configurations discovered in the sandbox**:
     - **Balanced Primary Winner (zero spill, fastest cold start, lower TPOT)**: Keep the `262K` KV pool and default **`11` recurrent-state slots**, enable **DFlash2 speculative decoding**, explicitly set **concurrency cap to `2`**, and tighten **chunked-prefill size from `8192` down to `4096`**—pulling peak memory back below the soft watermark without paying the extra state-pool memory tax.
     - **Zero-Spill High-Concurrency Option (flattest cold-start curve)**: Expand recurrent-state slots from `11` **to `21`** to unlock true **concurrency `4`**, while shrinking **chunked-prefill size further to `2048`** so smaller per-step activation scratch offsets the `+1,020 MiB` state pool expansion and keeps peak memory near the safe boundary.
6. **Apply strategies & verify on live RTX 5090 D**:

| Configuration (Plain Description) | Origin | Blind / Live Steady (Err) | Blind / Live Cold `W0` | `W0 − Med` | Blind / Live Peak (Err) | Live TPOT | Risk Tier (Blind) |
|---|---|---:|---:|---:|---:|---:|---|
| AR baseline (`262K` pool, `chunk=2048`, conc. `1`) | Anchor | `13.94 s / 14.93 s` (`-6.6%`) | `13.94 s / 15.39 s` | `+0.47 s` | `26.5 / 26.6 GiB` (`-0.32%`) | `6.07 ms` | `SAFE` |
| DFlash2 single-stream (`262K` pool, `chunk=4096`, conc. `1`) | Anchor | `10.67 s / 11.50 s` (`-7.2%`) | `10.67 s / 11.83 s` | `+0.33 s` | `28.7 / 29.0 GiB` (`-0.92%`) | **`2.68 ms`** | `TIGHT_JITTER` |
| **DFlash2 primary (`262K` pool, `chunk=4096`, conc. `2`, `11` slots)** | **New Pick** | `10.20 s /` **`10.85 s`** (`-6.0%`) | `10.20 s /` **`11.44 s`** | **`+0.58 s`** | `28.9 /` **`29.2 GiB`** (`-1.07%`) | **`4.29 ms`** | `TIGHT_JITTER` |
| DFlash2 large chunk, capped (`chunk=8192`, req. `4` w/ `11` slots → `2`) | Control | `11.56 s / 11.21 s` (`+3.1%`) | `11.56 s / 12.86 s` | **`+1.65 s`** | `29.8 / 30.3 GiB` (`-1.57%`) | `4.39 ms` | `TRANSIENT_SPILL` |
| **DFlash2 zero-spill conc. 4 (`262K` pool, `chunk=2048`, conc. `4`, `21` slots)** | **New Pick** | `10.74 s /` **`11.51 s`** (`-6.8%`) | `10.74 s /` **`11.68 s`** | **`+0.16 s`** | `29.3 /` **`29.5 GiB`** (`-0.78%`) | `7.43 ms` | `TIGHT_JITTER` |
| DFlash2 `524K` trap (`524K` pool, `chunk=8192`, conc. `2`, `11` slots) | Control | `10.10 s / 11.63 s` (`-13.2%`) | **`15.90 s / 16.00 s`** | **`+4.37 s`** | `31.3 / 31.2 GiB` (`+0.42%`) | `4.60 ms` | `TRANSIENT_SPILL` |
| DFlash2 peak steady (`262K` pool, `chunk=8192`, conc. `4`, `21` slots) | Control | `9.87 s /` **`10.17 s`** (`-2.9%`) | **`13.95 s / 13.07 s`** | **`+2.90 s`** | `30.6 / 30.5 GiB` (`+0.14%`) | `5.64 ms` | `TRANSIENT_SPILL` |

> **Key takeaways**: (1) **`7/7` risk tiers matched live behavior**—zero-spill configs stayed within **`+0.16 to +0.58 s`** cold-to-warm delta, while `TRANSIENT_SPILL` configs spiked **`+1.65 to +4.37 s`** in exact monotonic order vs. `f_cold`; (2) the new sandbox primary (`chunk=4096`, concurrency `2`, `11` slots) strictly dominates the older `chunk=8192` + `11` slots config (`-363 ms` steady, `-1,426 ms` cold start, `-1.0 GiB` VRAM) and beats unlocked `chunk=8192` + `21` slots on cold start (**`-1,632 ms` / `-12.5%`**), VRAM (**`-1.3 GiB`**), and TPOT (**`-23.9%`**); (3) full reports and raw JSONs live in the [Live Advisor Report](experiments/qwen/LONGCTX_ADVISOR_LIVE_REPORT.md), [Blind Agent Report](experiments/qwen/LONGCTX_BLIND_AGENT_WHATIF.md), and [Open Issues in the Roadmap](docs/en/ROADMAP.md#open-issues). For a quick local probe script, run [examples/local_env_advisor.py](examples/local_env_advisor.py) (`python -m examples.local_env_advisor --preset campus-target`).

<a id="examples"></a>
## 📂 Runnable Example Workspaces

Copy any example outside the repository into your own directory and freely customize hardware specs, placement, and wiring:

| Example Workspace | Scenario Covered | Command |
|---|---|---|
| [local_env_advisor.py](examples/local_env_advisor.py) | End-to-end local GPU probe → model/quant VRAM fit → Roofline gap → Qwen4 calibrated error → What-If search → live verification | `python -m examples.local_env_advisor --preset campus-target` |
| [whatif_h800_sandbox_starter.py](examples/whatif_h800_sandbox_starter.py) | Calibrated What-If iterative sandbox starter (overlap-aware critical-path headroom, drift guardrails, legal lever bounds & ledger export) | `python -m examples.whatif_h800_sandbox_starter` |
| [llm_migration_study_v03b.py](examples/llm_migration_study_v03b.py) | Cross-model migration pre-assessment (memory budget delta, 4-tier operator coverage, negative-transfer risks & prioritized microbench plan) | `python -m examples.llm_migration_study_v03b` |
| [multi_opt_comparison_v03b.py](examples/multi_opt_comparison_v03b.py) | Multi-optimization structural comparison (model diff audit, competing-hypothesis probe planning, multi-metric trade-offs & review report) | `python -m examples.multi_opt_comparison_v03b` |
| [uncertainty_sensitivity_v03b.py](examples/uncertainty_sensitivity_v03b.py) | Parametric uncertainty distributions & no-prior full-spectrum sensitivity reports (speculative acceptance, sparse attention indexing & shape checks) | `python -m examples.uncertainty_sensitivity_v03b` |
| [constrained_dse_v03a.py](examples/constrained_dse_v03a.py) | 2D constrained design space exploration (coarse pruning, Pareto fronts, minimax-regret shortlist, 1D reversal scan, bottleneck shifts & SVG export) | `python -m examples.constrained_dse_v03a` |
| [colocation_and_cluster_v05.py](examples/colocation_and_cluster_v05.py) | Nonlinear colocation contention, `qos_controller@1` closed-loop suppression, `fault_profile@1` fault injection & `hier_collective@1` collectives | `python -m examples.colocation_and_cluster_v05` |
| [hybrid_moe_serving.py](examples/hybrid_moe_serving.py) | Hybrid GDN+GQA+MoE across GPU/NPU/TPU: operator attribution, CUDA/device graph capture & speculative decoding | `python -m examples.hybrid_moe_serving` |
| [closed_loop_serving.py](examples/closed_loop_serving.py) | Closed-loop multi-turn agents mixed with open bursts, `prefix_cache` & speculative acceptance length | `python -m examples.closed_loop_serving` |
| [continuous_batching.py](examples/continuous_batching.py) | Chunked vs non-chunked prefill, OOM preemption, and `curve_op` baseline comparison | `python -m examples.continuous_batching` |
| [tiered_kv_cache.py](examples/tiered_kv_cache.py) | GPU/Host two-tier KV cache (`write_through` / `write_back` eviction and concurrent host reloads) | `python -m examples.tiered_kv_cache` |
| [moe_ep.py](examples/moe_ep.py) | Multi-node Expert Parallelism (EP), hot-expert skew, link degradation & selective subsystem expansion | `python -m examples.moe_ep` |
| [moe_tbo.py](examples/moe_tbo.py) | Two-batch compute–communication overlap (TBO) ranking inversion under SM contention | `python -m examples.moe_tbo` |
| [pd_disagg.py](examples/pd_disagg.py) | Colocated vs Prefill–Decode disaggregation and cross-node KV link throttling latency comparison | `python -m examples.pd_disagg` |
| [analytical_device.py](examples/analytical_device.py) | Device domain residency, per-domain backfill and independent release | `python -m examples.analytical_device` |
| [tilesight_flashmla.py](examples/tilesight_flashmla.py) | Optional TileSight analytical backend with calibrated H200 FlashMLA preset | `python -m examples.tilesight_flashmla --splits 4` |
| [operator_stream.py](examples/operator_stream.py) | Minimal host submission thread + multi-stream Roofline operator contention model | `python -m examples.operator_stream` |
| [compare_granularity.py](examples/compare_granularity.py) | [staging.json](examples/staging.json) exclusive approximation vs shared-resource contention decision inversion | `python -m examples.compare_granularity` |

<a id="docs"></a>
## 📚 Documentation

### User Guides

| Document | Overview |
|---|---|
| [Workspace Guide](docs/en/WORKSPACE.md) | Responsibility boundaries, `@subsystem` encapsulation, mixed granularity, open/closed workloads & export CLI |
| [Model Library Spec](docs/en/MODEL_LIBRARY.md) | 7-layer standard blocks, domain port contracts, operator parameter semantics & local refinement invariants |
| [Constrained DSE Guide](docs/en/ARCHITECTURE_V03A.md) | `Workspace` / `Model` native constrained search, Pareto fronts, minimax-regret shortlists & reversal-boundary bisection |
| [Migration & Research Review Guide](docs/en/ARCHITECTURE_V03B.md) | Structural model diff, cross-model migration & negative-transfer audit, discriminating probe planning & multi-variant review report CLI |
| [Cluster, Live Migration & Resilience Guide](docs/en/ARCHITECTURE_V05B.md) | `xPyD` PD disaggregation routing, two-stage live KV migration with zero-leak rollback, EP straggler skew & throttle→migrate governance |
| [What-If Counterfactual Sandbox Guide](docs/en/ARCHITECTURE_V05C.md) | `WhatIfSandbox` / `WhatIfLedger` critical-path headroom, overlap absorption & stream-flip cliffs, extrapolation drift guardrails & `headroom` / `whatif-report` CLI |
| [Simulation Principles](docs/en/INFERENCE_SIMULATION_PRINCIPLES.md) | General inference simulation framework, decision regret, confidence bounds & cross-architecture transfer |

### Development & Research

Contracts, engineering guidelines, roadmap, and empirical studies for contributors and maintainers:

- **Contributing & Roadmap**: [Development Guide](docs/en/DEVELOPMENT.md) · [Contributing](docs/en/CONTRIBUTING.md) · [Code of Conduct](docs/en/CODE_OF_CONDUCT.md) · [Roadmap](docs/en/ROADMAP.md)
- **Kernel Contracts & Research**: [Core Execution Contract](docs/en/ARCHITECTURE_V01.md) · [Analytical Performance Contract](docs/en/ARCHITECTURE_V02A.md#reference) · [Model Sufficiency & Validation](docs/research/en/SUFFICIENCY.md) · [Simulator Source Survey](docs/research/en/SIMULATOR_SURVEY.md)

## 🧪 Running Tests

```powershell
uv run --no-project --with pytest --with simpy==4.1.2 python -m pytest -q
```

See the [Development Guide](docs/en/DEVELOPMENT.md#verification) for full verification, linting, and wheel-build commands.

## 🙏 Credits & References

InfraRig extracts testable structural invariants and public validation anchors from the following open-source simulators, serving engines, and benchmark suites while keeping the runtime kernel pure Python standard library:

- **Architecture & Distributed Simulators**: [gem5](https://github.com/gem5/gem5), [GPGPU-Sim](https://github.com/gpgpu-sim/gpgpu-sim_distribution), [Accel-Sim](https://github.com/accel-sim/accel-sim-framework), [SimGrid](https://simgrid.org/), [ASTRA-sim](https://github.com/astra-sim/astra-sim), [Vidur](https://github.com/microsoft/vidur), [Ptolemy II](https://ptolemy.berkeley.edu/ptolemyII/ptII10.0/ptII10.0.1/doc/main.htm), [SystemC TLM](https://systemc.org/overview/systemc-tlm/)
- **Serving Engines, Schedulers & Colocation**: [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), [Alibaba Koordinator](https://github.com/koordinator-sh/koordinator), [Llumnix](https://github.com/AlibabaPAI/llumnix), [DeepEP](https://github.com/deepseek-ai/DeepEP), [EPLB](https://github.com/deepseek-ai/EPLB), [llama.cpp](https://github.com/ggml-org/llama.cpp)
- **Public Profiling & Benchmark Anchors**: [deepseek-ai/profile-data](https://github.com/deepseek-ai/profile-data), [deepseek-ai/open-infra-index](https://github.com/deepseek-ai/open-infra-index), [mantuoluozk/pd-bench](https://github.com/mantuoluozk/pd-bench)

See the [External Simulator & Engine Survey](docs/research/en/SIMULATOR_SURVEY.md) for detailed mechanism mappings and non-goal boundaries.

## 📄 License

This project is licensed under the [Apache License 2.0](LICENSE).
