# Changelog

All notable changes to InfraRig are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.6.0] - 2027-01-02

First public release of **InfraRig** — a zero-dependency Python 3.11+ discrete-event simulation (DES), bottleneck attribution, and counterfactual What-If exploration platform for LLM inference infrastructure.

### Highlights

- **Exact Rational DES Kernel (`infrarig.core`)**:
  - Bit-exact rational-arithmetic flow solver (`GlobalFractionRateSolver`) supporting linear bandwidth sharing, non-contending ceilings, and nonlinear concurrency degradation curves.
  - Explicit `Intent → Submission → Span → Visibility` execution boundaries and capacity lease lifecycles, verified bit-equivalent across the default pure-stdlib `HeapScheduler` and optional `SimPyScheduler`.
- **7-Layer Vendor-Neutral Standard Model Library (62 Blocks)**:
  - **Operators**: GEMM, GQA/MLA attention (including asymmetric `v_head_dim`, `shared_kv_latent`, sparse Top-K page selection, sector alignment), linear/SSM attention, grouped MoE (with hot-rank stragglers & CPU/GPU expert cache), elementwise/launch floors, microbenchmark `CalibrationStore` with automatic Roofline fallback.
  - **Execution & Device**: Bounded Host–GPU command rings, host ingress streams, CUDA/device graph capture limits, continuous/chunked/speculative batchers with watermark preemption (`swap` / `recompute`), hierarchical Radix prefix cache with page-level LRU eviction, coupled recurrent state pools, and tiered L1↔L2 write-through/write-back caches.
  - **Node, Comm & Cluster**: Heterogeneous `GPU` / `NPU` / `TPU` abstractions, hierarchical two-tier collectives with protocol steps & launch skew, `xPyD` Prefill–Decode disaggregation routing, two-stage Pre-copy live KV migration with zero-leak fault rollback, delayed-telemetry QoS suppression, and fault profile injection.
- **Constrained DSE, Cross-Model Migration & What-If Sandbox (`infrarig.analysis`)**:
  - Native Pareto front screening, minimax-regret shortlists, continuous reversal-boundary bisection, and bottleneck-shift attribution.
  - Structural Model Diff, cross-model migration & negative-transfer audit, parametric uncertainty sensitivity sweeps, and `WhatIfSandbox` / `WhatIfLedger` with overlap-aware critical-path headroom, extrapolation drift guardrails, and static structural audits (`audit_model_invariants`).
- **Zero-Code Replay & Visual Exports**:
  - Compile pure-library workspaces to standalone JSON and export Perfetto Chrome traces, collapsible Mermaid topologies, and standalone SVG timelines.
- **Verified Benchmarks & Examples**:
  - Cross-checked against public DeepSeek-V3 H800 traces (`-1.16%` EP32 Prefill / `+2.15%` EP128 Decode wall error after single-GPU/1-layer calibration), public `pd-bench` / `EPLB` cluster anchors, and live single-GPU RTX 5090 D ultra-long-context (128K–524K) holdouts (`0.75%` peak VRAM MAPE, `7/7` risk-tier match).
