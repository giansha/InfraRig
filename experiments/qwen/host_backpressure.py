"""Unified non-hybrid batching, decomposed host CPU, and CommandRingBuffer ablation for Qwen4.

Mathematical Model:
    Replaces ``v3_burst.json``'s monolithic serial ``prefill_fixed_host_ns = 15 ms`` step overhead
    with a work-conserving, ``K``-segment pipelined Host-GPU forward actor pair coupled through a
    bounded ``CapacityResource("cmd_ring", capacity=D)`` ring buffer:

    1. **Work-Conserving Step GPU Cost:**
       For each dispatched ``batch@1 = (batch_id, p, d, c, B_seq, S_kv)``, computes the exact
       rational service duration ``T_gpu(batch)`` by evaluating the untouched 10-operator
       ``forward/ple_h2d -> ... -> forward/lm_head`` chain from ``v3_burst.json`` in isolation,
       memoized by ``(p, d, c, B_seq, S_kv)``. Prefill steps split GPU time evenly into
       ``K = segments_per_prefill`` segments (``T_gpu / K``); decode steps use ``K = 1``.

    2. **Decomposed Host Overhead (Vidur-style):**
       - ``schedule_ns = sched_fixed_ns + sched_per_seq_ns * B_seq`` (runs before segment 0).
       - ``use_graph = (graph_max_seqs > 0) and (p == 0 or graph_prefill) and (B_seq <= graph_max_seqs)``
       - ``launch_ns = graph_replay_ns if use_graph else kernels_per_step * eager_per_kernel_ns``
       - ``prep_ns = prep_fixed_ns + prep_per_seq_ns * B_seq``
       - Each segment executes ``seg_host_ns = (prep_ns + launch_ns) / K`` on the Host stream.
       - ``post_ns = post_fixed_ns + post_per_seq_ns * B_seq`` (runs after segment ``K - 1`` finishes).

    3. **Bounded Ring Backpressure & Explicit Sync Barrier (gem5 AQLRingBuffer + BLOCKED_BBIT):**
       Before each segment ``i in {0..K-1}``, Host acquires 1 slot from ``cmd_ring``
       (``Acquire(..., mode="ATOMIC", on_busy="WAIT")``). Wait time between request and grant
       accumulates into ``ring_backpressure_ns``. Each GPU segment holds its slot lease until
       ``Finished`` and then emits ``Release`` + ``Retire``.
       When ``sync_blocking=True`` on prefill steps (modeling QSA's per-layer
       ``cudaStreamSynchronize``), Host blocks segment ``i + 1`` until GPU segment ``i`` finishes;
       the blocked interval accumulates into ``sync_wait_ns`` and exposes ``seg_host_ns`` as a GPU
       idle bubble. When ``sync_blocking=False``, ``sync_wait_ns == 0``; excess host lead shifts
       into ``ring_backpressure_ns`` while intra-step GPU bubbles disappear.

    4. **Exposed Host Accounting:**
       ``exposed_host_ns = sum_steps (T_step_wall - T_gpu(batch))``.

Reference(s):
    - gem5 ``src/dev/hsa/hsa_packet_processor.cc`` (``AQLRingBuffer``, ``BLOCKED_BBIT``).
    - Vidur ``sklearn_execution_time_predictor.py`` & ``vllm_replica_scheduler.py``.
    - ``experiments/qwen/data/p0_serving.jsonl``, ``p0_serving_batches.json``,
      ``p0_serving_trace.json``, and ``qsa_toggle_trace.json``.
    - Design spec ``docs/superpowers/specs/2026-12-24-qwen4-nonhybrid-host-backpressure-design.md``.

Applicability:
    Offline structural ablations over the checked-in Qwen4 ``v3_burst.json`` snapshot on RTX 5090 D
    (``4 x 10K`` burst and ``128K`` long prompts, ``cap = 2``).

Simplifications & Omissions:
    - Splits step GPU work uniformly across ``K`` segments rather than modeling per-layer shape
      asymmetry (e.g., GQA every 4th layer vs GDN linear attention layers).
    - Uses illustrative host decomposition defaults anchored to the ``~1.3-1.9 ms``
      ``preceding_scheduler_get`` scale observed in ``p0_serving_trace.json`` (not fitted to
      ``8192`` wall times; zero MFU/MBU tuning).
    - Does not model ``8192`` per-step nonlinear GPU/runtime slowdown (reported as residual gap).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from statistics import median
from typing import Any

from infrarig import Model
from infrarig.assembly.contracts import ComponentType, Port
from infrarig.components.device import batching as device_batching
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library import components

from .sensitivity import BASE, LOADS

DATA_DIR = Path(__file__).with_name("data")
OBSERVED_SPEC12_WEIGHTS = [80, 20, 0, 0, 0, 0, 0, 0]
_BATCH_UNIT = "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens"
_STEP_DONE_UNIT = "batch_id,status"


@dataclass(frozen=True)
class HostBackpressureConfig:
    """Parameters controlling K-segment host decomposition and CommandRingBuffer semantics."""

    segments_per_prefill: int = 10
    queue_depth: int = 4
    sync_blocking: bool = True
    sched_fixed_ns: int = 1_400_000
    sched_per_seq_ns: int = 100_000
    prep_fixed_ns: int = 300_000
    prep_per_seq_ns: int = 100_000
    post_fixed_ns: int = 200_000
    post_per_seq_ns: int = 50_000
    eager_per_kernel_ns: int = 5_000
    kernels_per_step: int = 242
    graph_replay_ns: int = 2_000
    graph_max_seqs: int = 2
    graph_prefill: bool = False

    def __post_init__(self) -> None:
        if type(self.segments_per_prefill) is not int or self.segments_per_prefill < 1:
            raise ValueError("segments_per_prefill must be an integer >= 1")
        if type(self.queue_depth) is not int or self.queue_depth < 1:
            raise ValueError("queue_depth must be an integer >= 1")
        if type(self.sync_blocking) is not bool:
            raise ValueError("sync_blocking must be a bool")
        if type(self.graph_prefill) is not bool:
            raise ValueError("graph_prefill must be a bool")
        for field_name in (
            "sched_fixed_ns",
            "sched_per_seq_ns",
            "prep_fixed_ns",
            "prep_per_seq_ns",
            "post_fixed_ns",
            "post_per_seq_ns",
            "eager_per_kernel_ns",
            "kernels_per_step",
            "graph_replay_ns",
            "graph_max_seqs",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val < 0:
                raise ValueError(f"{field_name} must be a non-negative integer")


def _extract_forward_chain(doc: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Build a minimal standalone Model document for the 10 forward GPU operators."""
    fwd_names = [
        name
        for name in doc["components"]
        if name.startswith("forward/") and name not in ("forward/launch", "forward/finish")
    ]
    links = [
        link
        for link in doc["links"]
        if link[0].split(".")[0] in fwd_names and link[1].split(".")[0] in fwd_names
    ]
    used_resources = {
        res for name in fwd_names for res in doc["components"][name].get("bind", {}).values()
    }
    mini = {
        "version": 1,
        "metadata": {"scenario": "qwen4_single_step_gpu_probe"},
        "resources": {k: copy.deepcopy(doc["resources"][k]) for k in sorted(used_resources)},
        "components": {name: copy.deepcopy(doc["components"][name]) for name in fwd_names},
        "costs": {name: copy.deepcopy(doc["costs"][name]) for name in fwd_names},
        "links": links,
        "inputs": [],
    }
    return mini, fwd_names


def make_gpu_step_oracle(doc: dict[str, Any]):
    """Return a memoized exact ``Fraction`` evaluator for ``forward/*`` GPU step service time."""
    mini_template, fwd_names = _extract_forward_chain(doc)
    registry = components()
    # Identify chain entry and exit from link topology.
    targets = {link[1].split(".")[0] for link in mini_template["links"]}
    sources = {link[0].split(".")[0] for link in mini_template["links"]}
    entry = next(name for name in fwd_names if name not in targets)
    exit_node = next(name for name in fwd_names if name not in sources)
    cache: dict[tuple[int, int, int, int, int], Fraction] = {}

    batch_port = Port("batch@1", _BATCH_UNIT, validate=device_batching.validate_batch)
    src_type = ComponentType(
        lambda ctx: lambda state, event, view: (None, (Emit("out", event.payload),)),
        inputs={"start": replace(batch_port, external=True)},
        outputs={"out": batch_port},
    )
    sink_type = ComponentType(
        lambda ctx: lambda state, event, view: (view.now, ()),
        inputs={"in": batch_port},
        outputs={},
        finish=lambda state, params: state,
    )
    probe_registry = {**registry, "probe_src@1": src_type, "probe_sink@1": sink_type}

    def evaluate(batch: tuple) -> Fraction:
        _, p, d, c, active_seqs, total_kv = batch
        key = (p, d, c, active_seqs, total_kv)
        if key in cache:
            return cache[key]
        mini = copy.deepcopy(mini_template)
        mini["components"]["_src"] = {
            "type": "probe_src@1",
            "scope": "_src",
            "bind": {},
            "params": {},
        }
        mini["components"]["_sink"] = {
            "type": "probe_sink@1",
            "scope": "_sink",
            "bind": {},
            "params": {},
        }
        mini["costs"]["_src"] = []
        mini["costs"]["_sink"] = []
        mini["links"].append(["_src.out", f"{entry}.work"])
        mini["links"].append([f"{exit_node}.next", "_sink.in"])
        mini["inputs"] = [
            {
                "at_ns": 0,
                "to": "_src.start",
                "payload": ["probe", p, d, c, active_seqs, total_kv],
            }
        ]
        result = Model(mini).build(probe_registry).run()
        if result.reason != "Completed":
            raise RuntimeError(f"GPU step probe failed: {result.reason}")
        duration = Fraction(result.now)
        cache[key] = duration
        return duration

    return evaluate


def _make_gpu_segment_type(gpu_oracle):
    """Create a work-conserving downstream ``batch@1 -> step_done@1`` GPU segment adapter."""

    def factory(ctx):
        seg_prefill = ctx.params["segments_per_prefill"]
        seg_decode = ctx.params["segments_per_decode"]
        actor = ctx.actor

        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                if state is not None:
                    raise RuntimeError(f"{actor}: overlapping GPU segment received")
                batch = event.payload
                seg_id, p = batch[0], batch[1]
                k = seg_prefill if p > 0 else seg_decode
                dur = gpu_oracle(batch) / k
                aid = f"{actor}:{seg_id}:gpu"
                return (seg_id, aid), (Start(aid, Fixed(dur), correlation_ids=(seg_id,)),)
            if isinstance(event, Finished) and event.outcome == "COMPLETED":
                if state is None or event.activity_id != state[1]:
                    raise RuntimeError(f"{actor}: unexpected Finished {event!r}")
                return None, (Emit("done", (state[0], "ok")),)
            raise RuntimeError(f"{actor}: unexpected event {event!r}")

        return react

    return ComponentType(
        factory,
        inputs={"work": Port("batch@1", _BATCH_UNIT, validate=device_batching.validate_batch)},
        outputs={
            "done": Port(
                "step_done@1", _STEP_DONE_UNIT, validate=device_batching.validate_step_done
            )
        },
        costs=("compute", "transfer"),
    )


def _prepare_doc(
    load: str,
    budget: int,
    cap: int,
    *,
    allow_mixed_batch: bool,
    policy: str,
    spec_accept_weights: list[int] | None,
) -> dict[str, Any]:
    doc = copy.deepcopy(BASE.document)
    tokens, count, _ = LOADS[load]
    doc["inputs"] = doc["inputs"][:count]
    for item in doc["inputs"]:
        item["payload"][1] = tokens
    sched = doc["components"]["sched"]["params"]
    sched.update(
        max_num_batched_tokens=budget,
        max_num_seqs=cap,
        allow_mixed_batch=allow_mixed_batch,
        policy=policy,
    )
    if spec_accept_weights is not None:
        sched["spec_accept_weights"] = list(spec_accept_weights)
    return doc


def _replace_forward_with_ring(
    doc: dict[str, Any], cfg: HostBackpressureConfig
) -> tuple[dict[str, Any], Any]:
    gpu_oracle = make_gpu_step_oracle(doc)
    patched = copy.deepcopy(doc)
    removed = [name for name in patched["components"] if name.startswith("forward/")]
    for name in removed:
        del patched["components"][name]
        patched["costs"].pop(name, None)
    patched["links"] = [
        link
        for link in patched["links"]
        if link[0].split(".")[0] not in removed and link[1].split(".")[0] not in removed
    ]
    patched["resources"]["cmd_ring"] = {
        "kind": "pool",
        "capacity": cfg.queue_depth,
        "unit": "slot",
    }
    ring_params = {
        "segments_per_prefill": cfg.segments_per_prefill,
        "segments_per_decode": 1,
        "sync_blocking": cfg.sync_blocking,
        "sched_fixed_ns": cfg.sched_fixed_ns,
        "sched_per_seq_ns": cfg.sched_per_seq_ns,
        "prep_fixed_ns": cfg.prep_fixed_ns,
        "prep_per_seq_ns": cfg.prep_per_seq_ns,
        "post_fixed_ns": cfg.post_fixed_ns,
        "post_per_seq_ns": cfg.post_per_seq_ns,
        "kernels_per_step": cfg.kernels_per_step,
        "eager_per_kernel_ns": cfg.eager_per_kernel_ns,
        "graph_replay_ns": cfg.graph_replay_ns,
        "graph_max_tokens": 0,
        "graph_max_seqs": cfg.graph_max_seqs,
        "graph_prefill": cfg.graph_prefill,
        "stage": "cmd_ring",
    }
    patched["components"]["forward"] = {
        "type": "command_ring_buffer@1",
        "scope": "forward",
        "bind": {"cmd_ring": "cmd_ring"},
        "params": ring_params,
    }
    patched["components"]["forward_gpu"] = {
        "type": "gpu_segment_oracle@1",
        "scope": "forward_gpu",
        "bind": {},
        "params": {"segments_per_prefill": cfg.segments_per_prefill, "segments_per_decode": 1},
    }
    patched["costs"]["forward"] = ["submit"]
    patched["costs"]["forward_gpu"] = ["compute", "transfer"]
    patched["links"].append(["sched.dispatch", "forward.work"])
    patched["links"].append(["forward.issue", "forward_gpu.work"])
    patched["links"].append(["forward_gpu.done", "forward.segment_done"])
    patched["links"].append(["forward.done", "sched.step_done"])
    meta = patched.get("metadata", {})
    if "analysis" in meta and "scopes" in meta["analysis"]:
        for name in removed:
            meta["analysis"]["scopes"].pop(name, None)
        meta["analysis"]["scopes"]["forward"] = "host"
        meta["analysis"]["scopes"]["forward_gpu"] = "gpu0"
    if "hierarchy" in meta and "forward" in meta["hierarchy"]:
        meta["hierarchy"]["forward"]["components"] = ["forward", "forward_gpu"]
        meta["hierarchy"]["forward"]["exposed"] = {
            "work": "forward.work",
            "done": "forward.done",
        }
    return patched, gpu_oracle


def run_scenario(
    load: str,
    budget: int,
    cap: int = 2,
    *,
    allow_mixed_batch: bool = False,
    policy: str = "prefill_first",
    host_mode: str = "ring",
    config: HostBackpressureConfig | None = None,
    spec_accept_weights: list[int] | None = None,
    backend: str = "heap",
) -> dict[str, Any]:
    """Run one Qwen4 serving configuration and return exact timing, batch, and wait-shift metrics."""
    if host_mode not in ("ring", "serial_15ms", "serial_host0"):
        raise ValueError(f"unsupported host_mode: {host_mode!r}")
    if backend not in ("heap", "simpy"):
        raise ValueError(f"unsupported backend: {backend!r}")

    doc = _prepare_doc(
        load,
        budget,
        cap,
        allow_mixed_batch=allow_mixed_batch,
        policy=policy,
        spec_accept_weights=spec_accept_weights,
    )
    registry = components()
    dispatches: list[tuple] = []

    if host_mode == "ring":
        cfg = config if config is not None else HostBackpressureConfig()
        doc, gpu_oracle = _replace_forward_with_ring(doc, cfg)
        registry["gpu_segment_oracle@1"] = _make_gpu_segment_type(gpu_oracle)
    else:
        doc["components"]["forward/launch"]["params"]["prefill_fixed_host_ns"] = (
            15_000_000 if host_mode == "serial_15ms" else 0
        )
        sched_type = doc["components"]["sched"]["type"]
        orig_sched = registry[sched_type]

        def attach_probe(binding):
            react = orig_sched.factory(binding)

            def step(state, event, view):
                updated, effects = react(state, event, view)
                dispatches.extend(
                    e.payload for e in effects if isinstance(e, Emit) and e.port == "dispatch"
                )
                return updated, effects

            return step

        registry[sched_type] = replace(orig_sched, factory=attach_probe)

    sched_cls = HeapScheduler if backend == "heap" else SimPyScheduler
    result = Model(doc).build(registry, scheduler=sched_cls).run()
    if result.reason != "Completed":
        raise RuntimeError(result.reason)

    reports = {}
    for actor, node in doc["components"].items():
        finish = registry[node["type"]].finish
        if finish:
            reports[actor] = finish(result.states[actor], node["params"])

    requests = reports["client"]["requests"]
    wall = float(max(r["completed_ns"] for r in requests.values())) / 1e6
    ttfts = [float(r["ttft_ns"]) / 1e6 for r in requests.values()]
    tpots = [
        float((r["latency_ns"] - r["ttft_ns"]) / (r["generated_tokens"] - 1)) / 1e6
        for r in requests.values()
    ]
    summary: dict[str, Any] = {
        "wall_ms": wall,
        "drain_ms": float(result.now) / 1e6,
        "ttft_med_ms": median(ttfts),
        "tpot_med_ms": median(tpots),
        "target_forward_steps": reports["sched"]["steps"],
    }
    if host_mode == "ring":
        fwd = reports["forward"]
        summary.update(
            prefill_steps=fwd["prefill_steps"],
            decode_steps=fwd["decode_steps"],
            mixed_steps=fwd["mixed_steps"],
            new_prefill_tokens=fwd["new_prefill_tokens"],
            total_gpu_ns=float(fwd["total_gpu_ns"]),
            exposed_host_ns=float(fwd["exposed_host_ns"]),
            sync_wait_ns=float(fwd["sync_wait_ns"]),
            ring_backpressure_ns=float(fwd["ring_backpressure_ns"]),
            prefill_shapes=fwd["prefill_shapes"],
        )
    else:
        prefill = [(p, d, n) for _, p, d, _, n, _ in dispatches if p > 0]
        summary.update(
            prefill_steps=len(prefill),
            decode_steps=len(dispatches) - len(prefill),
            mixed_steps=sum(d > 0 for _, d, _ in prefill),
            new_prefill_tokens=sum(p for p, _, _ in prefill),
            prefill_shapes=[
                {"prefill": p, "decode": d, "sequences": n, "steps": sum(1 for _ in g)}
                for (p, d, n), g in groupby(prefill)
            ],
        )
    return summary


def _load_live_reference() -> dict[str, Any]:
    obs_path = DATA_DIR / "p0_serving.jsonl"
    rows = [json.loads(line) for line in obs_path.read_text("utf-8").splitlines() if line.strip()]
    out: dict[str, Any] = {}
    for load in LOADS:
        out[load] = {}
        for budget in (4096, 8192):
            sub = [r for r in rows if r["load"] == load and r["budget"] == budget]
            walls = [max(req["wall_s"] * 1000 for req in r["requests"]) for r in sub]
            ttfts = [req["ttft_s"] * 1000 for r in sub for req in r["requests"]]
            tpots = [req["tpot_proxy_s"] * 1000 for r in sub for req in r["requests"]]
            accs = [req["spec_accept_length"] for r in sub for req in r["requests"]]
            out[load][str(budget)] = {
                "n_runs": len(sub),
                "wall_med_ms": median(walls),
                "ttft_med_ms": median(ttfts),
                "tpot_med_ms": median(tpots),
                "spec_accept_med": median(accs),
            }
        out[load]["ratio_8192_to_4096"] = (
            out[load]["8192"]["wall_med_ms"] / out[load]["4096"]["wall_med_ms"]
        )
    return out


def study() -> dict[str, Any]:
    """Run the full unified ablation matrix across burst/long loads and 4096/8192 budgets."""
    variants_spec: list[tuple[str, dict[str, Any]]] = [
        (
            "legacy_hybrid_15ms",
            dict(allow_mixed_batch=True, policy="fcfs", host_mode="serial_15ms"),
        ),
        (
            "legacy_hybrid_host0",
            dict(allow_mixed_batch=True, policy="fcfs", host_mode="serial_host0"),
        ),
        (
            "nonhybrid_15ms",
            dict(allow_mixed_batch=False, policy="prefill_first", host_mode="serial_15ms"),
        ),
        (
            "nonhybrid_host0",
            dict(allow_mixed_batch=False, policy="prefill_first", host_mode="serial_host0"),
        ),
        (
            "nonhybrid_ring_sync_on_d4",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=4, sync_blocking=True
                ),
            ),
        ),
        (
            "nonhybrid_ring_sync_off_d4",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=4, sync_blocking=False
                ),
            ),
        ),
        (
            "nonhybrid_ring_sync_off_d1",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=1, sync_blocking=False
                ),
            ),
        ),
        (
            "nonhybrid_ring_sync_off_d2",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=2, sync_blocking=False
                ),
            ),
        ),
        (
            "nonhybrid_ring_sync_off_d8",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=8, sync_blocking=False
                ),
            ),
        ),
        (
            "nonhybrid_ring_spec12_sync_on_d4",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=4, sync_blocking=True
                ),
                spec_accept_weights=OBSERVED_SPEC12_WEIGHTS,
            ),
        ),
        (
            "nonhybrid_ring_spec12_sync_off_d4",
            dict(
                allow_mixed_batch=False,
                policy="prefill_first",
                host_mode="ring",
                config=HostBackpressureConfig(
                    segments_per_prefill=10, queue_depth=4, sync_blocking=False
                ),
                spec_accept_weights=OBSERVED_SPEC12_WEIGHTS,
            ),
        ),
    ]

    live = _load_live_reference()
    loads_out: dict[str, Any] = {}
    for load in LOADS:
        variants: dict[str, Any] = {}
        for name, kwargs in variants_spec:
            r4096 = run_scenario(load, 4096, 2, **kwargs)
            r8192 = run_scenario(load, 8192, 2, **kwargs)
            variants[name] = {
                "4096": r4096,
                "8192": r8192,
                "wall_4096_ms": r4096["wall_ms"],
                "wall_8192_ms": r8192["wall_ms"],
                "ratio_8192_to_4096": r8192["wall_ms"] / r4096["wall_ms"],
            }
        loads_out[load] = {"live_reference": live[load], "variants": variants}

    return {
        "evidence": "offline structural ablation (zero MFU/MBU fitting)",
        "source_model_sha256": BASE.sha256,
        "loads": loads_out,
    }


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
