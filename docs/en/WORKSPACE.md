<div align="center">

[中文](../zh/WORKSPACE.md) | English

</div>

# Building Models in Your Own Python Workspace

InfraRig supports composing the **7-layer standard model library**, **heterogeneous hardware abstractions**, **open/closed-loop workloads**, **operator microbenchmark calibration**, and **native constrained DSE** ([CONSTRAINED_DSE.md](CONSTRAINED_DSE.md)) inside standalone Python files. Copy any example—[operator stream](../../examples/operator_stream.py), [4-GPU MoE](../../examples/moe_ep.py), [heterogeneous hybrid MoE](../../examples/hybrid_moe_serving.py), [continuous batching](../../examples/continuous_batching.py), [closed-loop multi-turn mixed serving](../../examples/closed_loop_serving.py), [tiered KV cache](../../examples/tiered_kv_cache.py), [MoE TBO](../../examples/moe_tbo.py), [PD disaggregation](../../examples/pd_disagg.py), [colocation & fault injection](../../examples/colocation_and_cluster.py), or [native constrained DSE](../../examples/constrained_dse.py)—into your own directory and customize freely. Each example depends solely on an installed InfraRig package and the Python standard library.

> **Prerequisites**:
> - **Recommended (`python my_model.py` from any folder)**: install InfraRig in editable mode from the repository root via `python -m pip install -e .` (or install a wheel from `dist/`).
> - **Running directly inside an uninstalled source checkout**: run as a module from the repo root via `python -m my_dir.my_model`, or set `PYTHONPATH=.` before `python my_dir/my_model.py` (Python otherwise puts only the script's parent directory on `sys.path`, causing `ModuleNotFoundError: No module named 'infrarig'`).

## Design Pattern and Responsibility Boundaries

InfraRig follows a **Python Workspace + Composable Blocks + `@subsystem` Decorator + Compiled Assembly** architecture. Modelers own the full serving topology; the runtime library does not hardcode opinionated cluster recipes (for instance, there is no built-in `moe_ep_cluster()`), providing instead stable building blocks, hardware resource templates, namespace encapsulation, and static contract checks.

```mermaid
flowchart TB
    subgraph LIB["InfraRig Layered Standard Library"]
        A["Operators & Roofline"]
        B["Host Threads & Streams"]
        C["Heterogeneous Devices & Nodes"]
        D["Top-K Routing"]
        E["Links & Collectives"]
        F["Barriers & Controls"]
    end

    subgraph USER["User Workspace · Python"]
        G["User-Defined @subsystem"]
        H["Hardware Instances & Params"]
        I["Topology Wiring & Dependencies"]
        J["Workloads, Policies & Faults"]
    end

    LIB --> USER
    USER --> K["Workspace.compile()"]
    K --> L["Assembly & Contract Checks"]
    L --> M["Self-Contained Model JSON"]
    M --> N["Generic DES Kernel"]
    N --> O["Trace & Scope Analytics"]
```

| Modeling Element | Standard Model Library Owns | User Workspace Owns |
|---|---|---|
| Hardware & Nodes | Sub-device primitives, `DeviceSpec` (`GPU` / `NPU` / `TPU`) & `NodeSpec` contention semantics | Device specs, precision peak tables, device counts, heterogeneity & efficiency configs |
| Operators | Roofline solving and workload execution | Operator shapes, workload sizes & execution dependencies |
| Threads | FIFO ordering, queuing & concurrent execution | Thread counts, task assignment & synchronization |
| Routing | Top-K selection & sharding mechanics | Expert placement, routing affinity & input scores |
| Communication | Coupled multi-resource rate solving | Network topology, path routing & communication ordering |
| Subsystems | Hierarchical namespacing, instantiation & contract checks | Internal composition & exposed boundary ports |
| Experiments | Simulation execution & metric summarization | Scenarios, workloads, assumptions & evaluation metrics |

## Where Code Lives

| Change You Want to Make | Where to Put It | Example |
|---|---|---|
| Change study conditions | Your own Python file | Choose device counts, expert placement, Top-K, traffic, bandwidth & failure times in `build()` |
| Change architecture or policy | Workspace functions & `@subsystem` | Pick routing in `path()`, wire barriers in `exchange()`, expand host threads only on selected rank in `submitted_expert()` |
| Reuse existing behaviors | Import from [infrarig/library/blocks](../../infrarig/library/blocks) (or layered subpackages `operators`/`execution`/`device`/`comm`/`cluster`/`workloads`) | Contention, FIFO queues, operator pipelines, routing, ack checks, rate control |
| Define novel runtime behavior | Implement `ComponentType` in workspace & pass `Workspace(extra=...)` | Custom scheduler, router, or cache eviction policy isolated from other workspaces |
| Run or hand off | Keep Python source in workspace; save JSON as deterministic run artifact | Pure standard-block graphs replay directly on another machine with the same InfraRig version |

The library supplies blocks, hardware groups, execution semantics, and static checks. Users own complete topologies. You can also bypass hardware templates altogether—e.g. declare a shared link with `w.flow` and pass the same handle into multiple blocks—without adding per-experiment flags to the core library.

## Minimal Complete Workspace

Save the snippet below as `my_model.py` and run it. `@subsystem` turns a plain Python function into a reusable sub-graph factory: calling `worker(...)` binds arguments lazily, while `w.add(...)` expands the body under its own hierarchical namespace. Returned ports define the public boundary. Nothing is registered globally.

```python
from infrarig.library import Workspace, subsystem
from infrarig.library.blocks import host_thread, operator_source, roofline_op


@subsystem
def worker(w, host, compute, memory):
    source = w.add("input", operator_source())
    thread = w.add("thread", host_thread(host, cycles=2), scope="cpu")
    dev = w.add("op", roofline_op(compute, memory), scope="dev0")
    w.connect(source["send"], thread["work"])
    w.connect(thread["submitted"], dev["work"])
    w.connect(dev["done"], source["result"])
    return source["arrive"]


w = Workspace(stages=["submit", "compute"], overlap=["submit", "compute"])
cpu = w.flow("cpu", "cycle/ns", 2)
compute = w.flow("compute", "FLOP/ns", 2)
memory = w.flow("memory", "B/ns", 10)
for name in ("left", "right"):
    arrival = w.add(name, worker(cpu, compute, memory))
    w.send(0, arrival, [name, 6, 2])

print(w.run()["simulation_end_ns"])
w.compile().save("my_model.json")
```

Two host threads consume `4` cycles total over a shared `2 cycle/ns` CPU flow, followed by two compute ops totaling `12` FLOP over a shared `2 FLOP/ns` compute engine, completing at `8 ns`. To compare independent accelerators instead, attach a separate `device(spec)` (or separate `compute`/`memory` handles) per instance inside the loop and vary their `scope`. Changing instance names or `scope` alone never alters physical contention.

- `w.add("name", block, scope=...)` mounts a component or subsystem instance. Adding twice allocates distinct internal state; sharing a resource handle shares physical capacity/rate. Nested names flatten cleanly on compilation to stable paths such as `left/op`.
- `scope` groups observability reports while `cost_scope` tracks non-overlapping work accounting. Two operators on one GPU can share an observation scope while maintaining distinct cost scopes.
- `w.connect(src, dst, delay_ns=...)` wires ports, and `w.send(at_ns, port, payload)` schedules external arrivals. Assembly validates port directions, schemas, units, resource identities, costs, and permissions; handles never mix across workspaces.
- `w.compile()` produces a [Model](../../infrarig/assembly/model.py) snapshot and records `@subsystem` template names, hierarchy trees, child resources, and exposed boundary ports into `metadata.hierarchy` for lossless topology collapse and visualization. `w.run()` executes using the workspace's local registry, while standalone JSON replay requires zero user assembly code.

To run custom Python logic at simulation time, mount `Block("my_policy@1", params=..., bind=...)` with `Workspace(extra={"my_policy@1": my_type})` (see [workspace extension tests](../../tests/library/test_workspace.py)). Saved JSON records only block type names, links, and configs, so receivers also need the trusted Python implementation and version; the generic CLI never imports executable code from JSON, and workspaces cannot override built-in standard block types.

## Customizing Topologies in a 4-GPU MoE

Run directly from the repository root:

```powershell
python -m infrarig.library
python -m infrarig.library --layer operator
python -m infrarig.library grouped_moe_op@1
python -m infrarig.library --templates
python -m examples.operator_stream
python -m examples.moe_ep
python -m examples.hybrid_moe_serving
python -m examples.continuous_batching
python -m examples.closed_loop_serving
python -m examples.tiered_kv_cache
python -m examples.moe_tbo
python -m examples.pd_disagg
python -m examples.moe_ep --case thread --save-model "$env:TEMP\my-ep.json"
python -m infrarig "$env:TEMP\my-ep.json"
python -m infrarig examples/moe_ep.json --export-trace "$env:TEMP\moe.perfetto.json" --export-mermaid "$env:TEMP\moe.mmd" --export-dot "$env:TEMP\moe.dot" --export-svg "$env:TEMP\moe.svg" --collapse dispatch --collapse combine
```

### Configuring Open/Closed Workloads, Prefix Caches & Speculative Decoding

Beyond static schedules via `w.send(at_ns, ...)`, the library includes three composable workload sources that connect concurrently into `serving_batcher@1` or `cached_serving_batcher@1` (`arrive` supports `fanin=True`, `completed` supports `fanout=True`, and compiled JSON remains bit-identical across CLI, Heap, and SimPy):

- **`open_workload@1` (Configurable Open-Loop Source)**: Triggered by a single `begin@1` event, supporting `mode="constant"` (uniform spacing), `"poisson"` (seeded Poisson arrivals), and `"phases"` (multi-phase bursts `[[start_ns, interval_ns, count], ...]`), sampling mixed prompt/decode/prefix profiles via weighted `profiles`.
- **`closed_loop_source@1` (Closed-Loop Multi-Turn / Agent Session Source)**: Accepts `session@1`, awaits `request_done@1`, simulates seeded jittered `think_time_ns` (`think_jitter_ns`, emitted as real `Span` events so Perfetto and SVG directly reveal tool/user wait ↔ GPU serving loops), and launches the next turn. Supports `accumulate_context=True` with `max_context_tokens` truncation, reporting `slo_violations`, `session_timeout_rate`, and `turn_timeout_rate`.
- **`request_source@1` (Deterministic Trace Replay Source)**: Feeds external `w.send` arrival tables into the same scheduler alongside open and closed workloads.
- **Prefix Caching, State-Pool Admission & Two-Phase Speculative Decoding**: Swap `serving_batcher` for `cached_serving_batcher` (or `spec_serving_batcher` when drafting runs on a separate model/subsystem) and wire `prefix_cache(kv_pool)` (GPU RadixCache) or `tiered_cache(l1_pool, l2_pool, pcie_link)` (GPU + Host HiCache) to model prefix-hit prefill skipping, single-pool KV accounting without double charging, eviction under VRAM pressure, blocking L2 reloads, and growing multi-turn prefixes. To model full serving frontends (HTTP/tokenization/ZMQ) or hybrid recurrent state pools (Mamba/GDN), chain `request_ingress(host, ..., workers=N, max_worker_rate=per_core_rate)` (sizing `host` to total multi-core capacity while capping single-thread workers at `max_worker_rate`) and `state_pool_gate(state_pool, slots_per_req=..., allow_prefix_cache=...)` upstream, fanning `completed` back into `state_pool_gate["release"]`. For independent draft forwards (DFLASH / EAGLE / MTP), wire any `@subsystem` onto `spec_serving_batcher`'s `draft_dispatch` / `draft_done` (`spec_draft_steps=1` for block drafts, `k` for autoregressive drafts). All batchers support `policy="fcfs"` and return `prompt_tokens` and `generated_tokens` per request under `requests[rid]`.
  - **TTFT Accounting Note**: When chaining `request_ingress` or `state_pool_gate` upstream, `client["requests"][rid]["ttft_ns"]` (`request_source` / `open_workload` / `closed_loop_source`) measures **end-to-end TTFT** including frontend tokenization and gate queuing, whereas `sched["requests"][rid]["ttft_ns"]` measures **engine-internal TTFT** starting at scheduler admission; their difference equals upstream ingress and admission queuing delay.

See [examples/closed_loop_serving.py](../../examples/closed_loop_serving.py) for complete `calm`, `mixed_burst`, and `cached_spec` scenarios.

### Exporting Perfetto Traces, Layered Topologies & SVG Timelines

Any standard-block JSON model exports diagnostic views on replay via [infrarig/analysis](../../infrarig/analysis) (completely read-only; `--export-trace` never alters scheduling):

- `--export-trace PATH`: Writes Perfetto / Chrome Trace JSON with `scope`/stage lanes, exact nanosecond intervals, active concurrency counters, causal flow arrows, and `Visibility` instant events.
- `--export-mermaid PATH` / `--export-dot PATH`: Emits nested subsystem graphs from `metadata.hierarchy` with dashed physical resource nodes (`--show-resources bound` default; options `shared` / `all` / `none`) and optional `--collapse <subsystem>` flattening.
- `--export-svg PATH`: Generates a standalone zero-dependency SVG swimlane chart with hover tooltips viewable in any browser or editor.
- **Automatic Stage Discovery**: When `Workspace` omits explicit `stages=`, both `replay()` and `python -m infrarig <model.json>` automatically collect all non-zero fine-grained stages (`launch`, `gqa_attention`, `grouped_moe`, `ingress`, `ple_h2d`, etc.) into `by_scope` and `global`.

Outside the repo with the wheel installed, run `python moe_ep.py --case degraded --save-model model.json` followed by `infrarig model.json`. The checked-in [moe_ep.json](../../examples/moe_ep.json) captures the `degraded` scenario. Edit your Python workspace and re-save JSON whenever changing experiments.

The [4-GPU MoE workspace](../../examples/moe_ep.py) defines all scenario logic explicitly:

1. `build` configures two 2-GPU nodes with 8 experts placed as `(0,1,2,3,0,1,2,3)`, generating `64` tokens per source rank across top-2 experts.
2. `assemble` mounts two `gpu_node` instances sharing a cross-node fabric alongside per-node `tx`/`rx` ports and `local` interconnects, wiring routing, Dispatch, compute, Combine, and final acknowledgments.
3. `path` distinguishes local same-card loopback, intra-node shared interconnect, and cross-node transfers co-consuming sender `tx`, `fabric`, and receiver `rx` bandwidth (with reverse bindings for Combine). Traffic charges per expert assignment without coalescing two targets on the same GPU.
4. `exchange` instantiates both Dispatch and Combine using one `@subsystem`, enumerating all $R^2$ paths behind a per-batch global barrier (`0`-byte routes still emit explicit acks). Phases within one batch serialize, while distinct batches can pipeline concurrently.
5. `submitted_expert` demonstrates mixed fidelity within one graph: only `rank 2` expands host submission threads (`host_thread@1`) plus `roofline_op@1`, while ranks `0`, `1`, and `3` stay on coarse `expert_stage@1`, all exposing uniform `work` and `done` ports. For post-export programmatic expansion on saved JSON, use `refine` or `infrarig.assembly.expand` (note runtime `event.source` becomes the expanded child name).

```mermaid
flowchart LR
    R["Top-K Router"] --> D["Dispatch"]

    D --> G0["GPU 0 · Coarse"]
    D --> G1["GPU 1 · Coarse"]

    subgraph GPU2["GPU 2 · Custom Fine @subsystem"]
        P["Expert Work"] --> H["Host Thread"]
        H --> S["Device Stream"]
        S --> OP["Roofline Op"]
    end

    D --> P
    D --> G3["GPU 3 · Coarse"]

    G0 --> C["Combine"]
    G1 --> C
    OP --> C
    G3 --> C
```

### Reading Output Reports

`TokenBatch` accepts per-token expert scores ordered by source rank (ties favor lower expert ID) or defaults to deterministic round-robin with configurable hotspot weights. Each GPU reads weights once per active expert per batch alongside per-assignment activation reads/writes, bounded concurrently by effective compute and HBM flows (`cycles` on host threads, `B/ns` on interconnects and memory).

| Synthetic Scenario | Batch-1 Expert Assignments per Rank | Batch-1 Latency (ns) |
|---|---|---:|
| `balanced` | 128 / 128 / 128 / 128 | 31,897.26 |
| `hot` | 0 / 0 / 512 / 0 | 62,423.04 |
| `degraded` | 0 / 0 / 512 / 0 | 138,309.12 |
| `thread` | 0 / 0 / 512 / 0 | 64,423.04 |
| `burst` | 128 / 128 / 128 / 128 | 35,983.56 |

In `hot`, experts `2` and `6` both sit on `rank 2`, receiving `256` assignments each. `degraded` throttles Node 1 `rx` bandwidth from `50` to `10 B/ns` at `2,000 ns`. `thread` adds an `8,000`-cycle host submission at `4 cycle/ns` on `rank 2`. `burst` injects two additional batches at `500 ns`.

`actor_reports.router.batches` reports per-batch latencies, per-expert totals, and source-to-expert/rank matrices. `global` tracks whole-graph time concurrency while `by_scope` aggregates busy/overlap durations per workspace scope (note the example assigns communication cost once to the receiving expert's scope rather than duplicating across both NIC endpoints). Static scopes without explicit partitions (such as [staging.json](../../examples/staging.json)) return pipeline-level summary metrics directly (see [Schema v1 Manifest](CORE_CONTRACT.md#11-model-json-manifest-format)).

**Evidence Boundary**: Numbers above come from a synthetic single-layer EP graph—not full end-to-end serving, continuous batching, KV lifecycles, router compute, packet framing, or switch buffering. Link throttling models bandwidth changes without failover rerouting or recovery, and real single-GPU traces and cluster accuracy require independent verification.

## Independent Workspace Layout & Agent Boundaries

Single-file workspaces suffice for focused tasks (see [operator_stream.py](../../examples/operator_stream.py), [moe_ep.py](../../examples/moe_ep.py), or [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py)). For complex systems or iterative agent modeling, organize a dedicated workspace folder:

> **Recommended First-Principles, Optional Microbenchmark & Roofline Ceiling Workflow**:
> 1. **Zero-Measurement Prior Modeling**: Combine `DeviceSpec` (`GPU` / `NPU` / `TPU`), `ModelArch.from_hf_config` + `QuantPolicy.from_hf_config` (auto-parsing `compressed-tensors` / `fp8` / `awq` / `gptq` W4A4/W8A8/W4A16 & `ignore` lists) + `derive_layer_params()` (automatically splitting mixed-precision `shared_ffn` layers and sizing speculative verification graphs via `graph_max_seqs`) with operator pipelines (`launch_overhead_op` → `elementwise_op` → `gemm_op` → `gqa_attention_op` / `linear_attn_op` → `grouped_moe_op` → `step_finish`).
> 2. **Optional Operator Microbenchmark Calibration (External CSV + Seamless Formula Fallback)**: To eliminate fixed MFU/MBU guesswork when real hardware is available, generate a deduplicated plan via `build_bench_plan(arch, device, quant, parallel, hardware_id=..., backend=..., existing=store)` skipping cached entries; benchmark locally via `run_microbench(plan, runner, save_dir="calib_store/")` (using lazy `make_pytorch_runner()` or any custom SGLang/FlashInfer/Triton/CANN callback) or remotely via `plan.save("plan.json")` + `python -m infrarig.library.calibration run plan.json --out calib_store/`. CSVs under `<dir>/<hardware_id>/<op_kind>.csv` lazy-load in `derive_layer_params(..., calibration="calib_store/", hardware_id=..., backend=...)` strictly matching `(hardware_id, backend, op_kind, layer geometry & quant signature)`: hits embed `calib_points` into calibrated `Flow` activities (preserving multi-stream contention and Roofline extrapolation while surfacing hit/miss lists and faster-than-nominal-Roofline warnings in `params["calibration_report"]`); misses fall back to geometric Roofline formulas. Compiled `Model JSON` files embed all calibration anchors inline and replay offline without the CSV directory.
> 3. **Theoretical Roofline Ceiling & Accounting Alignment**: Never fold host CPU tokenization (`ingress`), eager host dispatch (`launch`), or closed-loop client wait (`think`) into a "hardware Roofline ceiling". Separate comparisons into three explicit tiers:
>    - **Pure-Device Silicon Roofline**: Run `EfficiencySpec.roofline()` with `derive_layer_params(..., ideal_launch=True)` (without `calibration`), then pass both `replay()` reports into `infrarig.analysis.roofline_gap(base_rep, roof_rep, device_scopes=(...))` to separate **pure operator silicon efficiency** (`operator_efficiency_pct`, excluding `ingress`/`launch`/`think`) from **active system efficiency** (`active_system_efficiency_pct`, excluding client `think`) and per-stage headroom; propagate `efficiency=eff` and zero launch into any standalone draft `@subsystem`.
>    - **Ingress & Speculative Alignment**: Match `request_ingress` to the actual benchmark endpoint—charge per-token `cycles_per_token` only for text-tokenizing endpoints (e.g. `/v1/completions`), and set `cycles_per_token=0` with lightweight JSON/IPC fixed cycles for pre-tokenized `input_ids` endpoints (e.g. `/generate`). Likewise align `spec_accept_weights` with the benchmark corpus and sampling regime (natural text vs synthetic token IDs, greedy vs stochastic) so TPOT is not shifted by acceptance-length mismatch.
>    - **Full-Stack Device Memory Pre-Check**: Call `estimate_memory_budget(params["summary"], device, kv_total_tokens=..., recurrent_state_slots=..., recurrent_state_multiplier=..., extra_weight_bytes=..., graph_and_runtime_bytes=..., activation_scratch_bytes=..., usable_memory_fraction_bps=...)` alongside native `peak_kv_pages_used` / `peak_kv_pool_pages_used` / `peak_l1_bytes` / `peak_l2_bytes` reports to flag OOM or shared-memory paging (e.g. WSL2/WDDM) risk before running hardware tests. Reserve `curve_op@1` strictly for black-box lookup proxies where internal operator tuning is not required. See [hybrid_moe_serving.py](../../examples/hybrid_moe_serving.py).

```text
my_simulation/
├── hardware.py          # Hardware specs & physical resource instantiation
├── routing.py           # Routing policies & expert placement
├── communication.py     # Link paths & collective wiring
├── subsystems.py        # User @subsystem composite blocks
├── workload.py          # Request arrivals, sessions & fault injection
├── model.py             # Complete Workspace assembly
├── experiment.py        # Comparative scenarios & metric reporting
└── models/
    ├── baseline.json
    └── refined.json
```

An agent's default working boundary is this standalone workspace—without mutating the shared runtime library. When a serving mechanism lacks a standard block, register a trusted local `ComponentType` via `Workspace(extra=...)` instead of polluting the shared catalog. Mind the replay boundary between the two artifacts:

- **Pure Standard-Block Graphs**: `Workspace.compile()` expands `@subsystem` trees into code-free `Model` JSON that replays via `infrarig <model.json>` anywhere with matching runtime version.
- **Models with Workspace-Local Extensions**: JSON stores type IDs, edges, and configs only; standalone replay requires bundling the trusted Python component implementation and version.
