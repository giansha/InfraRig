"""Inference block declarations. Runtime behavior lives in components."""

from dataclasses import replace

from infragym.assembly import ComponentType, Port
from infragym.components import (
    batching,
    collective,
    comm_ops,
    execution,
    operators,
    routing,
    serving_ops,
    tiered_cache,
    workloads,
)

from .definitions import Card, Expansion

_PLAN = Port("routed_plan@1", "id,B,placement,counts,traffic,load,assignments,phase")
_ACK = Port("collective_ack@1", "plan,phase,src,dst")
_WORK = Port("operator_work@1", "id,FLOP,B", validate=execution.validate_work)
_COMM = Port("comm_op@1", "op_id,bytes", validate=comm_ops.validate_comm_op)
_REQUEST = Port(
    "request@1",
    "req_id,prompt_tokens,max_new_tokens,prefix_key,kv_bytes_per_token,slo_ns",
    external=True,
    validate=batching.validate_request,
)
_INTERNAL_REQUEST = replace(_REQUEST, external=False)
_REQUEST_DONE = Port(
    "request_done@1",
    "req_id,prompt_tokens,generated_tokens,prefix_key,ttft_ns,completed_ns",
    validate=batching.validate_request_done,
)
_SESSION = Port(
    "session@1",
    "session_id,turns,base_prompt,new_prompt_per_turn,max_new_tokens,think_time_ns,prefix_key,kv_bytes_per_token,slo_ns",
    external=True,
    validate=workloads.validate_session,
)
_BEGIN = Port("begin@1", "signal", external=True)
_BATCH = Port(
    "batch@1",
    "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    validate=batching.validate_batch,
)
_STEP_DONE = Port("step_done@1", "batch_id,status", validate=batching.validate_step_done)
_CACHE_OP = Port(
    "cache_op@1",
    "op_id,action,key,units,bytes",
    validate=tiered_cache.validate_cache_op,
)
_CACHE_SLICE = Port(
    "cache_slice@1",
    "op_id,key,outcome,units,transferred_bytes,ref,version",
    validate=tiered_cache.validate_cache_slice,
)
_BANDWIDTH = ("flow", "B/ns")
_DEVICE = {"sm": ("flow", "FLOP/ns"), "hbm": _BANDWIDTH}
_PARAMS = ("rank", "flops_per_token", "weight_bytes", "streams")


def _host_expansion(spec, evidence):
    params = spec["params"].copy()
    streams = params.pop("streams")
    return dict(
        components={
            "project": {"type": "expert_work@1", "params": params},
            "thread": {
                "type": "host_thread@1",
                "bind": {"host": evidence["host"]},
                "params": {"cycles": evidence["cycles"]},
            },
            "device": {
                "type": "roofline_op@1",
                "params": {"streams": streams, "stage": "expert_gemm"},
                "bind": spec["bind"],
            },
        },
        links=[
            ["project.launch", "thread.work"],
            ["thread.submitted", "device.work"],
            ["device.done", "project.result"],
        ],
        inputs={"work": "project.work"},
        outputs={"done": "project.done"},
    )


def inference_cards():

    def path(*resources):
        return ComponentType(
            collective.path,
            {"work": _PLAN},
            {"done": _ACK},
            {name: _BANDWIDTH for name in resources},
            ("transfer",),
        )

    routing_type = ComponentType(
        routing.topk,
        {
            "arrive": Port(
                "token_batch@1",
                "id,tokens_by_rank,B,scores?",
                external=True,
                validate=routing.validate_batch,
            ),
            "done": _PLAN,
        },
        {"routed": replace(_PLAN, fanout=True)},
        finish=routing.routing_report,
    )
    barrier = ComponentType(
        collective.barrier,
        {"ack": replace(_ACK, fanin=True)},
        {"ready": replace(_PLAN, fanout=True)},
        finish=collective.barrier_report,
    )
    control = ComponentType(
        collective.control,
        {"capacity": Port("capacity@1", "B/ns", external=True)},
        {},
        {"link": _BANDWIDTH},
    )
    source = ComponentType(
        execution.source,
        {"arrive": replace(_WORK, external=True), "result": _WORK},
        {"send": _WORK},
        finish=execution.source_report,
    )
    project = ComponentType(
        operators.project, {"work": _PLAN, "result": _WORK}, {"launch": _WORK, "done": _ACK}
    )
    kernel = ComponentType(
        execution.device, {"work": _WORK}, {"done": _WORK}, _DEVICE, ("compute",)
    )
    stage = ComponentType(
        operators.expert_stage, {"work": _PLAN}, {"done": _ACK}, _DEVICE, ("submit", "compute")
    )
    thread = ComponentType(
        execution.thread,
        {"work": _WORK},
        {"submitted": _WORK},
        {"host": ("flow", "cycle/ns")},
        ("submit",),
    )
    batcher = ComponentType(
        batching.continuous_batcher,
        {"arrive": _REQUEST, "step_done": _STEP_DONE},
        {"dispatch": _BATCH},
        {"kv_pool": ("pool", "page")},
        finish=batching.batcher_report,
    )
    serving_sched = ComponentType(
        batching.serving_batcher,
        {"arrive": replace(_INTERNAL_REQUEST, fanin=True), "step_done": _STEP_DONE},
        {"dispatch": _BATCH, "completed": replace(_REQUEST_DONE, fanout=True)},
        {"kv_pool": ("pool", "page")},
        finish=batching.batcher_report,
    )
    cached_sched = ComponentType(
        batching.cached_serving_batcher,
        {
            "arrive": replace(_INTERNAL_REQUEST, fanin=True),
            "step_done": _STEP_DONE,
            "cache_res": _CACHE_SLICE,
        },
        {
            "dispatch": _BATCH,
            "completed": replace(_REQUEST_DONE, fanout=True),
            "cache_req": _CACHE_OP,
        },
        {"kv_pool": ("pool", "page")},
        finish=batching.batcher_report,
    )
    req_src = ComponentType(
        workloads.request_source,
        {"arrive": _REQUEST, "done": _REQUEST_DONE},
        {"send": _INTERNAL_REQUEST},
        finish=workloads.request_source_report,
    )
    open_src = ComponentType(
        workloads.open_workload,
        {"begin": _BEGIN, "done": _REQUEST_DONE},
        {"send": _INTERNAL_REQUEST},
        finish=workloads.open_workload_report,
    )
    closed_src = ComponentType(
        workloads.closed_loop_source,
        {"arrive": _SESSION, "done": _REQUEST_DONE},
        {"send": _INTERNAL_REQUEST},
        finish=workloads.closed_loop_report,
    )
    attention = ComponentType(
        serving_ops.attention_op,
        {"work": _BATCH},
        {"done": _STEP_DONE},
        _DEVICE,
        ("compute",),
    )
    curve = ComponentType(
        serving_ops.curve_op,
        {"work": _BATCH},
        {"done": _STEP_DONE},
        {"sm": ("flow", "FLOP/ns")},
        ("compute",),
    )
    cache_drv = ComponentType(
        tiered_cache.cache_driver,
        {"arrive": replace(_CACHE_OP, external=True), "result": _CACHE_SLICE},
        {"request": _CACHE_OP},
        finish=tiered_cache.driver_report,
    )
    p_cache = ComponentType(
        tiered_cache.prefix_cache,
        {"request": _CACHE_OP},
        {"result": _CACHE_SLICE},
        {"l1_pool": ("pool", "page")},
        ("cache",),
        finish=tiered_cache.prefix_cache_report,
    )
    t_cache = ComponentType(
        tiered_cache.tiered_cache,
        {"request": _CACHE_OP},
        {"result": _CACHE_SLICE},
        {
            "l1_pool": ("pool", "page"),
            "l2_pool": ("pool", "page"),
            "restore_link": _BANDWIDTH,
            "evict_link": _BANDWIDTH,
        },
        ("cache",),
        finish=tiered_cache.cache_report,
    )
    comm_drv = ComponentType(
        comm_ops.comm_driver,
        {"arrive": replace(_COMM, external=True), "done": _COMM},
        {"send": _COMM},
        finish=comm_ops.comm_driver_report,
    )
    allreduce = ComponentType(
        comm_ops.all_reduce,
        {"work": _COMM},
        {"done": _COMM},
        {"link": _BANDWIDTH},
        ("transfer",),
    )
    allreduce_sm = ComponentType(
        comm_ops.all_reduce_sm,
        {"work": _COMM},
        {"done": _COMM},
        {"link": _BANDWIDTH, "sm": ("flow", "FLOP/ns")},
        ("transfer",),
    )
    rdma_sm = ComponentType(
        comm_ops.rdma_sm_path,
        {"work": _PLAN},
        {"done": _ACK},
        {"tx": _BANDWIDTH, "fabric": _BANDWIDTH, "rx": _BANDWIDTH, "sm": ("flow", "FLOP/ns")},
        ("transfer",),
    )
    kv_xfer = ComponentType(
        comm_ops.kv_transfer,
        {"work": _COMM},
        {"done": _COMM},
        {
            "tx": _BANDWIDTH,
            "fabric": _BANDWIDTH,
            "rx": _BANDWIDTH,
            "kv_pool": ("pool", "page"),
        },
        ("transfer",),
    )
    endpoints = ("src", "dst", "phase")
    endpoint_specs = {
        "src": "int>=0: source rank index in the collective topology.",
        "dst": "int>=0: destination rank index in the collective topology.",
        "phase": "nonempty str (e.g. 'dispatch' or 'combine'): collective phase label.",
    }
    expert_specs = {
        "rank": "int>=0: local GPU rank handled by this stage.",
        "flops_per_token": "int>=1 FLOP: compute work per routed token.",
        "weight_bytes": "int>=1 B: expert weight read size charged once per active expert.",
        "streams": "int>=1 (default 1): concurrent FIFO device streams.",
    }
    batcher_specs = {
        "max_num_batched_tokens": "int>=1: unified per-step prefill+decode token budget.",
        "max_num_seqs": "int>=1: maximum concurrently running sequences.",
        "page_size": "int>=1 (default 16): KV cache tokens per kernel pool page.",
        "chunked_prefill": "bool (default True): split long prompts across step budgets.",
        "policy": (
            "'decode_first' (default) | 'prefill_first' | 'fcfs': step scheduling priority "
            "(fcfs advances running requests in arrival order before admitting waiting)."
        ),
        "preemption": "'recompute' (default): evict newest running sequence when kv_pool is full.",
        "spec_draft_tokens": (
            "int>=0 (default 0): speculative draft tokens per decode step; when k>=1, each decode "
            "request submits up to k+1 verification tokens into batch.decode."
        ),
        "spec_accept_weights": (
            "list[int>=0] (default []): length spec_draft_tokens+1 weight table for accepting "
            "1..k+1 tokens per decode step (empty uses uniform weights when k>=1)."
        ),
        "seed": "int>=0 (default 0): deterministic RNG seed for speculative acceptance length.",
    }
    batcher_needs = (
        "max_num_batched_tokens",
        "max_num_seqs",
        "page_size",
        "chunked_prefill",
        "policy",
        "preemption",
        "spec_draft_tokens",
        "spec_accept_weights",
        "seed",
    )
    allreduce_specs = {
        "ranks": "int>=2: participating worker count.",
        "algo": "'ring' (default, 2*(N-1)/N) | 'tree' (2) | 'flat' (N-1).",
        "alpha_ns": "int>=0 (default 0): fixed startup latency per collective op in ns.",
        "bw_curve": (
            "list[[bytes>=0, rate_B_per_ns>=1]] (default []): optional piecewise-linear "
            "bus-bandwidth cap by message size; empty uses full link capacity."
        ),
        "stage": "nonempty str (default 'all_reduce'): span stage label.",
    }
    return {
        "operator_source@1": Card(
            source,
            "workload",
            ("operator_arrivals",),
            "Externally supplied id, FLOP and byte counts.",
        ),
        "expert_work@1": Card(
            project,
            "projection",
            ("grouped_experts",),
            "Charge weights once per active expert per batch.",
            _PARAMS[:-1],
            param_specs={k: expert_specs[k] for k in _PARAMS[:-1]},
        ),
        "topk_router@1": Card(
            routing_type,
            "routing",
            ("distinct_topk", "score_routing", "placement"),
            "Token scores or deterministic cyclic routing. Zero routing time.",
            ("ranks", "placement", "top_k", "hot"),
            param_specs={
                "ranks": "int>=1: total number of EP ranks.",
                "placement": "list[int] of expert_id -> owner rank index.",
                "top_k": "int>=1: distinct experts selected per token.",
                "hot": "list[int] (default []): optional expert IDs prioritized during cyclic routing.",
            },
        ),
        "barrier@1": Card(
            barrier,
            "collective",
            ("fanin", "fanout", "full_barrier"),
            "All coordinates including empty paths must acknowledge each batch.",
            ("ranks", "phase"),
            param_specs={
                "ranks": "int>=1: number of ranks synchronizing at this barrier.",
                "phase": "nonempty str: phase tag emitted after all ranks acknowledge.",
            },
        ),
        "loopback@1": Card(
            path(),
            "collective",
            ("local_bypass",),
            "Same rank, no communication.",
            endpoints,
            param_specs=endpoint_specs,
        ),
        "p2p_link@1": Card(
            path("link"),
            "collective",
            ("one_hop",),
            "One shared bandwidth budget.",
            endpoints,
            param_specs=endpoint_specs,
        ),
        "rdma_path@1": Card(
            path("tx", "fabric", "rx"),
            "collective",
            ("coupled_path",),
            "Concurrent sender, fabric and receiver demands. No packet queues.",
            endpoints,
            param_specs=endpoint_specs,
        ),
        "rate_control@1": Card(control, "control", ("capacity_change",), "One controlled link."),
        "host_thread@1": Card(
            thread,
            "stream",
            ("host_submit",),
            "One FIFO thread on a shared CPU. Fixed cycles per operator.",
            ("cycles",),
            param_specs={"cycles": "int>=1: host CPU cycles consumed per submitted operator."},
        ),
        "roofline_op@1": Card(
            kernel,
            "operator",
            ("roofline", "fifo_streams"),
            "Coupled FLOP and bandwidth constraints for each operator.",
            ("streams", "stage"),
            param_specs={
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'compute'): span stage label.",
            },
        ),
        "expert_stage@1": Card(
            stage,
            "expert_stage",
            ("roofline", "fifo_streams"),
            "Immediate submission. Shared FLOP and byte budgets.",
            _PARAMS,
            Expansion(
                "host_submit",
                ("host", "cycles"),
                ("expert_work@1", "host_thread@1", "roofline_op@1"),
                _host_expansion,
            ),
            param_specs=expert_specs,
        ),
        "continuous_batcher@1": Card(
            batcher,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "preemption_recompute",
                "speculative_decoding",
            ),
            "Unified token-budget scheduler backed by a kernel KV page pool. Zero host CPU cost.",
            batcher_needs,
            param_specs=batcher_specs,
        ),
        "serving_batcher@1": Card(
            serving_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
                "speculative_decoding",
            ),
            "Composable continuous batcher with fan-in request arrivals and fan-out completion receipts.",
            batcher_needs,
            param_specs=batcher_specs,
        ),
        "cached_serving_batcher@1": Card(
            cached_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
                "prefix_cache_lookup",
                "shared_kv_eviction",
                "speculative_decoding",
            ),
            (
                "Composable continuous batcher wired to prefix_cache@1 or tiered_cache@1 via "
                "cache_req/cache_res. Skips cached prefix tokens in prefill, pins matched blocks, "
                "avoids double-charging shared kv_pool pages, and evicts idle cache blocks on pressure."
            ),
            (*batcher_needs, "cache_prefix_write"),
            param_specs={
                **batcher_specs,
                "cache_prefix_write": (
                    "'on_complete' (default) | 'none': whether to populate the prefix cache "
                    "with full page-aligned prompt+generated context when a request completes."
                ),
            },
        ),
        "request_source@1": Card(
            req_src,
            "workload",
            ("trace_replay", "slo_tracking"),
            "Exact external request@1 trace driver feeding serving_batcher@1.",
        ),
        "open_workload@1": Card(
            open_src,
            "workload",
            ("open_loop", "constant_rate", "poisson_arrivals", "tidal_phases", "mixed_profiles"),
            "Deterministic open-loop workload generator (constant, poisson or multi-phase tidal/burst).",
            ("mode", "seed", "count", "interval_ns", "phases", "profiles", "prefix_pool"),
            param_specs={
                "mode": "'constant' (default) | 'poisson' | 'phases'.",
                "seed": "int>=0 (default 0): deterministic RNG seed for arrivals and profile sampling.",
                "count": "int>=0 (default 0): total requests in constant/poisson modes (ignored in phases).",
                "interval_ns": "int>=1 (default 100): inter-arrival gap (constant) or mean gap (poisson) in ns.",
                "phases": (
                    "list[[start_ns>=0, interval_ns>=1, count>=1]] (default []): nondecreasing "
                    "start_ns phase windows for mode='phases' (burst/tidal traffic)."
                ),
                "profiles": (
                    "nonempty list[[weight>=1, prompt_tokens>=1, max_new_tokens>=1, "
                    "kv_bytes_per_token>=1, slo_ns>=0]]: weighted request templates."
                ),
                "prefix_pool": (
                    "list[str] (default []): optional prefix keys sampled uniformly per request; "
                    "empty emits ''."
                ),
            },
        ),
        "closed_loop_source@1": Card(
            closed_src,
            "workload",
            (
                "closed_loop",
                "multi_turn_sessions",
                "context_accumulation",
                "context_clamping",
                "jittered_think_spans",
                "session_timeout_rate",
            ),
            (
                "Closed-loop multi-turn / agentic session generator with think spans and per-session "
                "SLO metrics. External session@1 payload: "
                "[session_id, turns>=1, base_prompt>=1, new_prompt_per_turn>=0, max_new_tokens>=1, "
                "think_time_ns>=0, prefix_key, kv_bytes_per_token>=1, slo_ns>=0]."
            ),
            ("accumulate_context", "max_context_tokens", "think_jitter_ns", "seed", "stage"),
            param_specs={
                "accumulate_context": (
                    "bool (default True): if True, turn k prompt = prev_prompt + prev_generated + "
                    "new_prompt_per_turn; if False, base_prompt + new_prompt_per_turn."
                ),
                "max_context_tokens": (
                    "int>=0 (default 0): upper clamp for accumulated prompt_tokens (0 disables)."
                ),
                "think_jitter_ns": (
                    "int>=0 (default 0): deterministic uniform jitter +-J ns around think_time_ns "
                    "(clamped at 0), seeded by (seed, session_id, turn)."
                ),
                "seed": "int>=0 (default 0): RNG seed for think_jitter_ns.",
                "stage": "nonempty str (default 'think'): span stage label for client think intervals.",
            },
        ),
        "attention_op@1": Card(
            attention,
            "serving_operator",
            ("hybrid_batch_roofline", "two_regime_attention", "launch_overhead", "fifo_streams"),
            "Prefill quadratic + decode KV-scan roofline with optional fixed launch overhead.",
            (
                "flops_per_token",
                "attention_flops_per_kv_token",
                "weight_bytes",
                "kv_bytes_per_token",
                "launch_overhead_ns",
                "streams",
                "stage",
            ),
            param_specs={
                "flops_per_token": "int>=1 FLOP: dense/FFN FLOPs per prefill or decode token.",
                "attention_flops_per_kv_token": (
                    "int>=0 FLOP: attention FLOPs per (query_token * kv_token) interaction."
                ),
                "weight_bytes": "int>=1 B: model weights read once per step.",
                "kv_bytes_per_token": "int>=1 B: KV bytes read/written per active KV token.",
                "launch_overhead_ns": "int>=0 (default 0): fixed pre-compute launch span in ns.",
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'attention'): compute span stage label.",
            },
        ),
        "curve_op@1": Card(
            curve,
            "serving_operator",
            ("empirical_curve", "piecewise_linear", "fifo_streams"),
            (
                "Piecewise-linear additive latency table mapped onto a shared SM flow: "
                "solo_ns = base_ns + interp(prefill_points, prefill) + "
                "interp(decode_points, decode) + interp(kv_points, total_kv). "
                "Empty table or x=0 contributes 0; 0<x<=x0 scales linearly from origin (or returns y0 "
                "if x0==0); x>x_last extrapolates with the last segment slope."
            ),
            (
                "ref_sm_rate",
                "base_ns",
                "prefill_points",
                "decode_points",
                "kv_points",
                "streams",
                "stage",
            ),
            param_specs={
                "ref_sm_rate": "int>=1 FLOP/ns: reference SM rate scaling solo_ns into Flow work.",
                "base_ns": "int>=0 (default 0): constant per-step baseline latency in ns.",
                "prefill_points": (
                    "list[[prefill_tokens>=0, ns>=0]] (default []): strictly increasing x, "
                    "nondecreasing ns; x=0 contributes 0."
                ),
                "decode_points": (
                    "list[[decode_tokens>=0, ns>=0]] (default []): strictly increasing x, "
                    "nondecreasing ns; x=0 contributes 0."
                ),
                "kv_points": (
                    "list[[total_kv_tokens>=0, ns>=0]] (default []): strictly increasing x, "
                    "nondecreasing ns; x=0 contributes 0."
                ),
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'compute'): span stage label.",
            },
        ),
        "cache_driver@1": Card(
            cache_drv,
            "workload",
            ("cache_arrivals",),
            "External workload driver and result collector for tiered_cache@1.",
        ),
        "prefix_cache@1": Card(
            p_cache,
            "cache",
            (
                "l1_prefix_cache",
                "nonblocking_probe",
                "lease_protected_eviction",
                "on_demand_evict",
            ),
            (
                "Single-tier GPU L1 prefix cache (RadixCache) sharing cache_op@1/cache_slice@1 "
                "ports with tiered_cache@1 without requiring L2 pools or PCIe links."
            ),
        ),
        "tiered_cache@1": Card(
            t_cache,
            "cache",
            (
                "l1_l2_hierarchy",
                "nonblocking_probe",
                "blocking_restore",
                "lease_protected_eviction",
            ),
            "Two-tier SlotCache over kernel L1/L2 page pools with restore, write_through and write_back.",
            ("write_policy", "restore_overhead_ns", "evict_overhead_ns"),
            param_specs={
                "write_policy": "'write_back' (default) | 'write_through' | 'none'.",
                "restore_overhead_ns": "int>=0 (default 0): fixed setup latency before L2->L1 restore.",
                "evict_overhead_ns": "int>=0 (default 0): fixed setup latency before L1->L2 write-back.",
            },
        ),
        "comm_driver@1": Card(
            comm_drv,
            "workload",
            ("comm_arrivals",),
            "External workload driver and completion collector for comm_op@1.",
        ),
        "all_reduce@1": Card(
            allreduce,
            "collective",
            ("all_reduce", "alpha_beta", "size_efficiency_curve"),
            "Collective AllReduce with ring/tree/flat factor, startup alpha and piecewise busbw curve.",
            ("ranks", "algo", "alpha_ns", "bw_curve", "stage"),
            param_specs=allreduce_specs,
        ),
        "all_reduce_sm@1": Card(
            allreduce_sm,
            "collective",
            ("all_reduce", "alpha_beta", "size_efficiency_curve", "sm_contention"),
            "Collective AllReduce that also consumes GPU SM capacity while transmitting.",
            ("ranks", "algo", "alpha_ns", "bw_curve", "stage", "sm_flops_per_byte"),
            param_specs={
                **allreduce_specs,
                "sm_flops_per_byte": (
                    "int>=1 FLOP/B: SM demand coupled with every transferred byte during comm."
                ),
            },
        ),
        "rdma_sm_path@1": Card(
            rdma_sm,
            "collective",
            ("coupled_path", "alpha_beta", "sm_contention"),
            "Coupled RDMA path with optional startup alpha and GPU SM contention (e.g. DeepEP).",
            ("src", "dst", "phase", "alpha_ns", "sm_flops_per_byte"),
            param_specs={
                **endpoint_specs,
                "alpha_ns": "int>=0 (default 0): fixed startup latency per transfer in ns.",
                "sm_flops_per_byte": (
                    "int>=0 (default 0) FLOP/B: SM demand coupled per byte (0 disables SM contention)."
                ),
            },
        ),
        "kv_transfer@1": Card(
            kv_xfer,
            "collective",
            ("coupled_path", "lease_backpressure", "pd_transfer"),
            "Coupled 3-hop RDMA KV transfer holding a kernel kv_pool lease until completion.",
            ("bytes_per_page", "alpha_ns", "stage"),
            param_specs={
                "bytes_per_page": "int>=1 B: bytes per kv_pool page held while transfer is in flight.",
                "alpha_ns": "int>=0 (default 0): fixed startup latency per KV transfer in ns.",
                "stage": "nonempty str (default 'kv_transfer'): span stage label.",
            },
        ),
    }
