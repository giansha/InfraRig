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
        ),
        "topk_router@1": Card(
            routing_type,
            "routing",
            ("distinct_topk", "score_routing", "placement"),
            "Token scores or deterministic cyclic routing. Zero routing time.",
            ("ranks", "placement", "top_k", "hot"),
        ),
        "barrier@1": Card(
            barrier,
            "collective",
            ("fanin", "fanout", "full_barrier"),
            "All coordinates including empty paths must acknowledge each batch.",
            ("ranks", "phase"),
        ),
        "loopback@1": Card(
            path(), "collective", ("local_bypass",), "Same rank, no communication.", endpoints
        ),
        "p2p_link@1": Card(
            path("link"), "collective", ("one_hop",), "One shared bandwidth budget.", endpoints
        ),
        "rdma_path@1": Card(
            path("tx", "fabric", "rx"),
            "collective",
            ("coupled_path",),
            "Concurrent sender, fabric and receiver demands. No packet queues.",
            endpoints,
        ),
        "rate_control@1": Card(control, "control", ("capacity_change",), "One controlled link."),
        "host_thread@1": Card(
            thread,
            "stream",
            ("host_submit",),
            "One FIFO thread on a shared CPU. Fixed cycles per operator.",
            ("cycles",),
        ),
        "roofline_op@1": Card(
            kernel,
            "operator",
            ("roofline", "fifo_streams"),
            "Coupled FLOP and bandwidth constraints for each operator.",
            ("streams", "stage"),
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
        ),
        "continuous_batcher@1": Card(
            batcher,
            "scheduler",
            ("unified_token_budget", "decode_first", "chunked_prefill", "preemption_recompute"),
            "Unified token-budget scheduler backed by a kernel KV page pool. Zero host CPU cost.",
            (
                "max_num_batched_tokens",
                "max_num_seqs",
                "page_size",
                "chunked_prefill",
                "policy",
                "preemption",
            ),
        ),
        "serving_batcher@1": Card(
            serving_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "chunked_prefill",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
            ),
            "Composable continuous batcher with fan-in request arrivals and fan-out completion receipts.",
            (
                "max_num_batched_tokens",
                "max_num_seqs",
                "page_size",
                "chunked_prefill",
                "policy",
                "preemption",
            ),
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
            "Closed-loop multi-turn / agentic session generator with think spans and per-session SLO metrics.",
            ("accumulate_context", "max_context_tokens", "think_jitter_ns", "seed", "stage"),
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
        ),
        "curve_op@1": Card(
            curve,
            "serving_operator",
            ("empirical_curve", "piecewise_linear", "fifo_streams"),
            "Piecewise-linear latency table mapped onto a shared SM flow for contention scaling.",
            (
                "ref_sm_rate",
                "base_ns",
                "prefill_points",
                "decode_points",
                "kv_points",
                "streams",
                "stage",
            ),
        ),
        "cache_driver@1": Card(
            cache_drv,
            "workload",
            ("cache_arrivals",),
            "External workload driver and result collector for tiered_cache@1.",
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
        ),
        "all_reduce_sm@1": Card(
            allreduce_sm,
            "collective",
            ("all_reduce", "alpha_beta", "size_efficiency_curve", "sm_contention"),
            "Collective AllReduce that also consumes GPU SM capacity while transmitting.",
            ("ranks", "algo", "alpha_ns", "bw_curve", "stage", "sm_flops_per_byte"),
        ),
        "rdma_sm_path@1": Card(
            rdma_sm,
            "collective",
            ("coupled_path", "alpha_beta", "sm_contention"),
            "Coupled RDMA path with optional startup alpha and GPU SM contention (e.g. DeepEP).",
            ("src", "dst", "phase", "alpha_ns", "sm_flops_per_byte"),
        ),
        "kv_transfer@1": Card(
            kv_xfer,
            "collective",
            ("coupled_path", "lease_backpressure", "pd_transfer"),
            "Coupled 3-hop RDMA KV transfer holding a kernel kv_pool lease until completion.",
            ("bytes_per_page", "alpha_ns", "stage"),
        ),
    }
