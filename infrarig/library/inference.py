"""Inference block declarations organized by structural scale. Runtime lives in components."""

from dataclasses import replace

from infrarig.assembly import ComponentType, Port
from infrarig.components import cluster, comm, device, execution, operators, workloads
from infrarig.components.device import residency, routed

from .definitions import Card, Expansion

_PLAN = Port("routed_plan@1", "id,B,placement,counts,traffic,load,assignments,phase")
_ACK = Port("collective_ack@1", "plan,phase,src,dst")
_WORK = Port("operator_work@1", "id,FLOP,B", validate=operators.validate_work)
_COMM = Port("comm_op@1", "op_id,bytes", validate=comm.validate_comm_op)
_REQUEST = Port(
    "request@1",
    "req_id,prompt_tokens,max_new_tokens,prefix_key,kv_bytes_per_token,slo_ns",
    external=True,
    validate=device.validate_request,
)
_INTERNAL_REQUEST = replace(_REQUEST, external=False)
_REQUEST_DONE = Port(
    "request_done@1",
    "req_id,prompt_tokens,generated_tokens,prefix_key,first_token_ns,completed_ns",
    validate=device.validate_request_done,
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
    validate=device.validate_batch,
)
_STEP_DONE = Port("step_done@1", "batch_id,status", validate=device.validate_step_done)
_CACHE_OP = Port(
    "cache_op@1",
    "op_id,action,key,units,bytes",
    validate=device.validate_cache_op,
)
_CACHE_SLICE = Port(
    "cache_slice@1",
    "op_id,key,outcome,units,transferred_bytes,ref,version",
    validate=device.validate_cache_slice,
)
_MIG_REQ = Port(
    "migration_req@1",
    "mig_id,kv_tokens,remaining_tokens,prefix_key,kv_bytes_per_token,slo_ns,aux_state_bytes",
    external=False,
    validate=cluster.validate_migration_req,
)
_ROUTED_PD_REQ = Port(
    "routed_pd_req@1",
    "instance_id,req,xfer_bytes",
    validate=cluster.validate_routed_pd_req,
)
_ROUTED_PD_DONE = Port(
    "routed_pd_done@1",
    "instance_id,req_done",
    validate=cluster.validate_routed_pd_done,
)
_BANDWIDTH = ("flow", "B/ns")
_COMPUTE = ("flow", "FLOP/ns")
_DEVICE = {"compute": _COMPUTE, "memory": _BANDWIDTH}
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
            comm.path,
            {"work": _PLAN},
            {"done": _ACK},
            {name: _BANDWIDTH for name in resources},
            ("transfer",),
        )

    routing_type = ComponentType(
        comm.topk,
        {
            "arrive": Port(
                "token_batch@1",
                "id,tokens_by_rank,B,scores?",
                external=True,
                validate=comm.validate_batch,
            ),
            "done": _PLAN,
        },
        {"routed": replace(_PLAN, fanout=True)},
        finish=comm.routing_report,
    )
    barrier = ComponentType(
        comm.barrier,
        {"ack": replace(_ACK, fanin=True)},
        {"ready": replace(_PLAN, fanout=True)},
        finish=comm.barrier_report,
    )
    control = ComponentType(
        comm.control,
        {"capacity": Port("capacity@1", "B/ns", external=True)},
        {},
        {"link": _BANDWIDTH},
    )
    qos_ctrl = ComponentType(
        cluster.qos_controller,
        {
            "control": Port(
                "qos_signal@1",
                "signal",
                external=True,
                validate=cluster.validate_qos_signal,
            )
        },
        {},
        {"link": _BANDWIDTH},
        finish=cluster.qos_controller_report,
    )
    qos_esc = ComponentType(
        cluster.qos_escalation_controller,
        {
            "control": Port(
                "qos_signal@1",
                "signal",
                external=True,
                validate=cluster.validate_qos_signal,
            )
        },
        {"escalate": replace(_MIG_REQ, fanout=True)},
        {"link": _BANDWIDTH},
        finish=cluster.qos_escalation_report,
    )
    fault_prof = ComponentType(
        cluster.fault_profile,
        {
            "arm": Port(
                "fault_arm@1",
                "signal",
                external=True,
                validate=cluster.validate_fault_arm,
            )
        },
        {},
        {"link": _BANDWIDTH},
        finish=cluster.fault_profile_report,
    )
    live_mig = ComponentType(
        cluster.live_kv_migrator,
        {"arrive": replace(_MIG_REQ, fanin=True)},
        {
            "handoff": replace(_INTERNAL_REQUEST, fanout=True),
            "fallback": replace(_INTERNAL_REQUEST, fanout=True),
        },
        {
            "src_pool": ("pool", "page"),
            "dst_pool": ("pool", "page"),
            "tx": _BANDWIDTH,
            "fabric": _BANDWIDTH,
            "rx": _BANDWIDTH,
        },
        ("transfer",),
        finish=cluster.live_kv_migrator_report,
    )
    mig_drv = ComponentType(
        workloads.migration_driver,
        {
            "arrive": replace(_MIG_REQ, external=True),
            "handoff": replace(_INTERNAL_REQUEST, fanin=True),
            "fallback": replace(_INTERNAL_REQUEST, fanin=True),
        },
        {"send": _MIG_REQ},
        finish=workloads.migration_driver_report,
    )
    pd_rtr = ComponentType(
        cluster.pd_router,
        {
            "arrive": replace(_INTERNAL_REQUEST, fanin=True),
            "p_done": replace(_ROUTED_PD_DONE, fanin=True),
            "d_done": replace(_ROUTED_PD_DONE, fanin=True),
        },
        {
            "p_dispatch": replace(_ROUTED_PD_REQ, fanout=True),
            "d_dispatch": replace(_ROUTED_PD_REQ, fanout=True),
            "completed": replace(_REQUEST_DONE, fanout=True),
        },
        finish=cluster.pd_router_report,
    )
    pd_p_ep = ComponentType(
        cluster.pd_prefill_endpoint,
        {
            "dispatch": replace(_ROUTED_PD_REQ, fanin=True),
            "batcher_done": replace(_REQUEST_DONE, fanin=True),
        },
        {
            "to_batcher": replace(_INTERNAL_REQUEST, fanout=True),
            "done": replace(_ROUTED_PD_DONE, fanout=True),
        },
    )
    pd_d_ep = ComponentType(
        cluster.pd_decode_endpoint,
        {
            "dispatch": replace(_ROUTED_PD_REQ, fanin=True),
            "xfer_done": replace(_COMM, fanin=True),
            "batcher_done": replace(_REQUEST_DONE, fanin=True),
        },
        {
            "to_xfer": replace(_COMM, fanout=True),
            "to_batcher": replace(_INTERNAL_REQUEST, fanout=True),
            "done": replace(_ROUTED_PD_DONE, fanout=True),
        },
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
        operators.roofline_op, {"work": _WORK}, {"done": _WORK}, _DEVICE, ("compute",)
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
    ingress = ComponentType(
        execution.request_ingress,
        {"arrive": replace(_INTERNAL_REQUEST, fanin=True)},
        {"forward": _INTERNAL_REQUEST},
        {"host": ("flow", "cycle/ns")},
        ("ingress",),
    )
    cmd_ring = ComponentType(
        execution.command_ring_buffer,
        {"work": _BATCH, "segment_done": _STEP_DONE},
        {"issue": _BATCH, "done": _STEP_DONE},
        {"cmd_ring": ("pool", "slot")},
        ("submit",),
        finish=execution.command_ring_report,
    )
    batcher = ComponentType(
        device.continuous_batcher,
        {"arrive": _REQUEST, "step_done": _STEP_DONE},
        {"dispatch": _BATCH},
        {"kv_pool": ("pool", "page")},
        finish=device.batcher_report,
    )
    serving_sched = ComponentType(
        device.serving_batcher,
        {"arrive": replace(_INTERNAL_REQUEST, fanin=True), "step_done": _STEP_DONE},
        {"dispatch": _BATCH, "completed": replace(_REQUEST_DONE, fanout=True)},
        {"kv_pool": ("pool", "page")},
        finish=device.batcher_report,
    )
    cached_sched = ComponentType(
        device.cached_serving_batcher,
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
        finish=device.batcher_report,
    )
    spec_uncached_sched = ComponentType(
        device.spec_batcher,
        {
            "arrive": replace(_INTERNAL_REQUEST, fanin=True),
            "draft_done": _STEP_DONE,
            "step_done": _STEP_DONE,
        },
        {
            "draft_dispatch": _BATCH,
            "dispatch": _BATCH,
            "completed": replace(_REQUEST_DONE, fanout=True),
        },
        {"kv_pool": ("pool", "page")},
        finish=device.batcher_report,
    )
    spec_sched = ComponentType(
        device.spec_serving_batcher,
        {
            "arrive": replace(_INTERNAL_REQUEST, fanin=True),
            "draft_done": _STEP_DONE,
            "step_done": _STEP_DONE,
            "cache_res": _CACHE_SLICE,
        },
        {
            "draft_dispatch": _BATCH,
            "dispatch": _BATCH,
            "completed": replace(_REQUEST_DONE, fanout=True),
            "cache_req": _CACHE_OP,
        },
        {"kv_pool": ("pool", "page")},
        finish=device.batcher_report,
    )
    state_gate = ComponentType(
        device.state_pool_gate,
        {
            "arrive": replace(_INTERNAL_REQUEST, fanin=True),
            "release": _REQUEST_DONE,
        },
        {"admitted": _INTERNAL_REQUEST},
        {"state_pool": ("pool", "slot")},
        finish=device.state_pool_gate_report,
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
        operators.attention_op,
        {"work": _BATCH},
        {"done": _STEP_DONE},
        _DEVICE,
        ("compute",),
    )
    curve = ComponentType(
        operators.curve_op,
        {"work": _BATCH},
        {"done": _STEP_DONE},
        {"compute": _COMPUTE},
        ("compute",),
    )
    gemm = ComponentType(
        operators.gemm_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        _DEVICE,
        ("compute",),
    )
    gqa_attn = ComponentType(
        operators.gqa_attention_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        _DEVICE,
        ("compute",),
    )
    linear_attn = ComponentType(
        operators.linear_attn_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        _DEVICE,
        ("compute",),
    )
    grouped_moe = ComponentType(
        operators.grouped_moe_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        _DEVICE,
        ("compute",),
    )
    expert_cache = ComponentType(
        operators.expert_cache_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        {"link": _BANDWIDTH},
        ("transfer",),
        finish=operators.expert_cache_report,
    )
    elementwise = ComponentType(
        operators.elementwise_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        {"memory": _BANDWIDTH},
        ("compute",),
    )
    launch_oh = ComponentType(
        execution.launch_overhead_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        {},
        ("submit",),
    )
    b_fork = ComponentType(
        operators.batch_fork,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
    )
    b_join = ComponentType(
        operators.batch_join,
        {"work": replace(_BATCH, fanin=True)},
        {"next": replace(_BATCH, fanout=True)},
    )
    s_finish = ComponentType(
        operators.step_finish,
        {"work": replace(_BATCH, fanin=True)},
        {"done": _STEP_DONE},
    )
    cache_drv = ComponentType(
        device.cache_driver,
        {"arrive": replace(_CACHE_OP, external=True), "result": _CACHE_SLICE},
        {"request": _CACHE_OP},
        finish=device.driver_report,
    )
    p_cache = ComponentType(
        device.prefix_cache,
        {"request": _CACHE_OP},
        {"result": _CACHE_SLICE},
        {"l1_pool": ("pool", "page")},
        ("cache",),
        finish=device.prefix_cache_report,
    )
    t_cache = ComponentType(
        device.tiered_cache,
        {"request": _CACHE_OP},
        {"result": _CACHE_SLICE},
        {
            "l1_pool": ("pool", "page"),
            "l2_pool": ("pool", "page"),
            "restore_link": _BANDWIDTH,
            "evict_link": _BANDWIDTH,
        },
        ("cache",),
        finish=device.cache_report,
    )
    r_cache = ComponentType(
        device.radix_prefix_cache,
        {"request": _CACHE_OP},
        {"result": _CACHE_SLICE},
        {
            "l1_pool": ("pool", "page"),
            "l2_pool": ("pool", "page"),
            "restore_link": _BANDWIDTH,
            "evict_link": _BANDWIDTH,
        },
        ("cache",),
        finish=device.radix_prefix_cache_report,
    )
    comm_drv = ComponentType(
        comm.comm_driver,
        {"arrive": replace(_COMM, external=True), "done": _COMM},
        {"send": _COMM},
        finish=comm.comm_driver_report,
    )
    allreduce = ComponentType(
        comm.all_reduce,
        {"work": _COMM},
        {"done": _COMM},
        {"link": _BANDWIDTH},
        ("transfer",),
    )
    allreduce_compute = ComponentType(
        comm.all_reduce_compute,
        {"work": _COMM},
        {"done": _COMM},
        {"link": _BANDWIDTH, "compute": _COMPUTE},
        ("transfer",),
    )
    hier_coll = ComponentType(
        comm.hier_collective,
        {"work": _COMM},
        {"done": _COMM},
        {"intra_link": _BANDWIDTH, "inter_link": _BANDWIDTH},
        ("transfer",),
    )
    rdma_compute = ComponentType(
        comm.rdma_compute_path,
        {"work": _PLAN},
        {"done": _ACK},
        {"tx": _BANDWIDTH, "fabric": _BANDWIDTH, "rx": _BANDWIDTH, "compute": _COMPUTE},
        ("transfer",),
    )
    kv_xfer = ComponentType(
        comm.kv_transfer,
        {"work": _COMM},
        {"done": _COMM},
        {
            "tx": _BANDWIDTH,
            "fabric": _BANDWIDTH,
            "rx": _BANDWIDTH,
            "kv_pool": ("pool", "page"),
        },
        ("transfer",),
        finish=comm.kv_transfer_report,
    )
    batch_xfer = ComponentType(
        comm.batch_transfer_op,
        {"work": _BATCH},
        {"next": replace(_BATCH, fanout=True)},
        {"link": _BANDWIDTH},
        ("transfer",),
    )

    endpoints = ("src", "dst", "phase")
    endpoint_specs = {
        "src": "int>=0: source rank index in the collective topology.",
        "dst": "int>=0: destination rank index in the collective topology.",
        "phase": "nonempty str (e.g. 'dispatch' or 'combine'): collective phase label.",
    }
    expert_specs = {
        "rank": "int>=0: local device rank handled by this stage.",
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
        "preemption": (
            "'recompute' (default): evict newest running sequence when kv_pool is full "
            "(cached batchers also accept 'swap' to swap private pages out to L1/L2 cache)."
        ),
        "preemption_mode": (
            "optional str (default None): alias for preemption ('recompute' or 'swap' on cached batchers)."
        ),
        "spec_draft_tokens": (
            "int>=0 (default 0): speculative draft tokens per decode step; when k>=1, each decode "
            "request submits up to k+1 verification tokens into batch.decode."
        ),
        "spec_accept_weights": (
            "list[int>=0] (default []): length spec_draft_tokens+1 weight table for accepting "
            "1..k+1 tokens per decode step (empty uses uniform weights when k>=1)."
        ),
        "spec_accept_by_req": (
            "dict[str, list[int>=0]] (default {}): exact req_id -> weight table override "
            "(length spec_draft_tokens+1, sum>0); valid only when spec_draft_tokens>=1."
        ),
        "spec_accept_by_prefix": (
            "dict[str, list[int>=0]] (default {}): prefix-key regime override using longest "
            "'/'-segment-boundary match ('' matches only empty prefix_key); valid only when "
            "spec_draft_tokens>=1."
        ),
        "seed": "int>=0 (default 0): deterministic RNG seed for speculative acceptance length.",
        "allow_mixed_batch": (
            "bool (default True): allow mixing prefill and decode tokens in the same step; "
            "False enforces phase-pure prefill or decode batches (vLLM/SGLang non-hybrid mode)."
        ),
        "max_consecutive_prefill_steps": (
            "int>=0 (default 0): decode stall guard (0 disables). Tracks consecutive pure-prefill "
            "dispatches (prefill>0 and decode==0; reset when decode>0); once reached and a running "
            "sequence is ready to decode, temporarily overrides ordering to 'decode_first'."
        ),
        "max_prefill_tokens": (
            "int>=0 (default 0): separated total step admission budget (0 disables, else requires "
            ">= max_num_batched_tokens). Per-request prefill chunk cap and decode token ceiling "
            "remain bounded by max_num_batched_tokens."
        ),
        "chunk_align_pages": (
            "bool (default False): when True, rounds split prefill chunks (take < rem) with "
            "take >= page_size down to (take // page_size) * page_size (never shrinking below 1)."
        ),
        "watermark_pages": (
            "int>=0 (default 0): free kv_pool pages reserved against new waiting admissions "
            "(running decodes may draw from the reserve without triggering preemption)."
        ),
        "emit_prefill_slices": (
            "bool (default False): when True, appends 7th tuple element ((p_i, c_i), ...) to "
            "batch@1 for exact per-request quadratic causal-pair accounting."
        ),
        "assume_prefilled": (
            "bool (default False): when True, incoming requests start directly in decode with "
            "computed=prompt_tokens (zero redundant prefill FLOPs) for disaggregated D / migration targets."
        ),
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
        "ranks": "int>=1: participating worker count (N=1 yields zero communication cost).",
        "algo": "'ring' (default, 2*(N-1)/N) | 'tree' (2) | 'flat' (1).",
        "alpha_ns": "int>=0 (default 0): fixed startup latency per collective op in ns.",
        "bw_curve": (
            "list[[bytes>=0, eff_pct in 1..100]] (default []): optional piecewise-linear "
            "bus-bandwidth efficiency curve by message size; empty uses full link capacity."
        ),
        "protocol_steps": (
            "list[[min_bytes>=1, step_alpha_ns>=0]] (default []): optional piecewise Eager->Rendezvous "
            "startup latency step table with strictly increasing min_bytes."
        ),
        "ack_overhead_bps": (
            "int in 0..10000 (default 0): reverse ACK/control cross-traffic overhead scaling link "
            "wire demand only (never GPU SM compute demand)."
        ),
        "rank_skew_ns": (
            "int>=0 (default 0) ns: multi-rank launch/barrier synchronization skew added once per op "
            "when ranks > 1."
        ),
        "stage": "nonempty str (default 'all_reduce'): span stage label.",
    }

    return {
        "routed_device@1": Card(
            ComponentType(
                routed.factory,
                {"work": _PLAN},
                {"done": _ACK},
                costs=("device_execution",),
                finish=routed.report,
                resource_layout=routed.layout,
            ),
            "routed_device",
            ("residency", "grouped_experts", "local_contention"),
            "One materialized projection per active batch on this rank.",
            tuple(routed.PARAMS),
            param_specs=routed.PARAMS,
            layer="device",
        ),
        "execution_device@1": Card(
            ComponentType(
                residency.DeviceExecutionScheduler,
                {
                    "submit": Port("plan_id@1", "id", external=True),
                    "cancel": Port("plan_id@1", "id", external=True),
                    "limit": Port("rate_limit@1", "role,units/ns", external=True),
                },
                {},
                costs=("device_execution",),
                finish=residency.report,
                resource_layout=residency.resource_layout,
                validate_schedule=residency.validate_schedule,
            ),
            "execution_device",
            ("residency", "phase_service", "local_contention"),
            "Finite materialized launches. Static domain resources derived from hardware.",
            tuple(residency.PARAMS),
            param_specs=residency.PARAMS,
            layer="device",
        ),
        # 1. Operator layer
        "roofline_op@1": Card(
            kernel,
            "operator",
            ("roofline", "fifo_streams"),
            "Coupled compute and memory bandwidth constraints for each operator_work@1 job.",
            ("streams", "stage"),
            param_specs={
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'compute'): span stage label.",
            },
            layer="operator",
        ),
        "expert_work@1": Card(
            project,
            "projection",
            ("grouped_experts",),
            "Charge weights once per active expert per batch.",
            _PARAMS[:-1],
            param_specs={k: expert_specs[k] for k in _PARAMS[:-1]},
            layer="operator",
        ),
        "expert_stage@1": Card(
            stage,
            "expert_stage",
            ("roofline", "fifo_streams"),
            "Immediate submission. Shared compute FLOP and memory byte budgets.",
            _PARAMS,
            Expansion(
                "host_submit",
                ("host", "cycles"),
                ("expert_work@1", "host_thread@1", "roofline_op@1"),
                _host_expansion,
            ),
            param_specs=expert_specs,
            layer="operator",
        ),
        "attention_op@1": Card(
            attention,
            "serving_operator",
            ("hybrid_batch_roofline", "two_regime_attention", "launch_overhead", "fifo_streams"),
            "Coarse prefill quadratic + decode KV-scan roofline with optional fixed launch overhead.",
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
                "multi_req_prefill_mode": (
                    "'aggregate' (default) | 'balanced': fallback prefill causal-pair split when "
                    "7-tuple prefill_slices is omitted."
                ),
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'attention'): compute span stage label.",
            },
            layer="operator",
        ),
        "curve_op@1": Card(
            curve,
            "serving_operator",
            ("empirical_curve", "piecewise_linear", "fifo_streams"),
            (
                "Piecewise-linear additive latency table mapped onto a shared compute flow: "
                "solo_ns = base_ns + interp(prefill_points, prefill) + "
                "interp(decode_points, decode) + interp(kv_points, total_kv). "
                "Empty table or x=0 contributes 0; 0<x<=x0 scales linearly from origin (or returns y0 "
                "if x0==0); x>x_last extrapolates with the last segment slope."
            ),
            (
                "ref_compute_rate",
                "base_ns",
                "prefill_points",
                "decode_points",
                "kv_points",
                "streams",
                "stage",
            ),
            param_specs={
                "ref_compute_rate": "int>=1 FLOP/ns: reference compute rate scaling solo_ns into Flow work.",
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
            layer="operator",
        ),
        "gemm_op@1": Card(
            gemm,
            "serving_operator",
            ("roofline", "quantized_gemm", "batch_pipeline", "fifo_streams"),
            (
                "First-principles quantized dense GEMM / projection / dense-FFN / LM-head roofline "
                "passing batch@1 downstream via next (fanout=True). Binds shared compute and memory."
            ),
            (
                "in_features",
                "out_features",
                "layers",
                "matrices",
                "weight_bits",
                "act_bits",
                "precision_mult",
                "mfu_bps",
                "mbu_bps",
                "token_mode",
                "streams",
                "stage",
                "calib_points",
                "calib_ref_compute_rate",
                "calib_ref_memory_rate",
            ),
            param_specs={
                "in_features": "int>=1: input matrix K dimension.",
                "out_features": "int>=1: output matrix N dimension.",
                "layers": "int>=1 (default 1): number of identical layers aggregated in this op.",
                "matrices": "int>=1 (default 1): matrices per layer (e.g. 3 for SwiGLU dense MLP).",
                "weight_bits": (
                    "int>=1 or 'p/q' rational (default 16): bits per weight including scale metadata "
                    "(e.g. 16 BF16, 8 FP8/INT8, '9/2' NVFP4, '17/4' MXFP4, '33/8' W4A16-g128)."
                ),
                "act_bits": "int>=1 or 'p/q' rational (default 16): bits per activation element.",
                "precision_mult": (
                    "int>=1 or 'p/q' rational (default 1): peak compute ratio vs bound compute flow."
                ),
                "mfu_bps": "int in 1..10000 (default 10000): achievable compute utilization in bps.",
                "mbu_bps": "int in 1..10000 (default 10000): achievable memory bandwidth utilization in bps.",
                "token_mode": (
                    "'all' (default) | 'prefill_only' | 'decode_only' | 'active_seqs' "
                    "(use 'active_seqs' for lm_head projecting 1 logit per active sequence)."
                ),
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'gemm'): span stage label.",
                "calib_points": (
                    "optional list[[tokens>=1, per_layer_ns>=1]] (default []): microbenchmark "
                    "calibration anchors scaling the roofline Flow; empty uses pure roofline."
                ),
                "calib_ref_compute_rate": (
                    "optional int>=0 FLOP/ns (default 0): reference compute flow rate when calibrated."
                ),
                "calib_ref_memory_rate": (
                    "optional int>=0 B/ns (default 0): reference memory flow rate when calibrated."
                ),
            },
            layer="operator",
        ),
        "gqa_attention_op@1": Card(
            gqa_attn,
            "serving_operator",
            (
                "roofline",
                "gqa_attention",
                "sparse_kv_budget",
                "compressed_indexer",
                "separate_qk_pv_precision",
                "spec_verify_kv_reuse",
                "batch_pipeline",
                "fifo_streams",
            ),
            (
                "First-principles MHA/GQA/Sparse/Sliding-Window/Indexer attention roofline with "
                "causal prefill, optional kv_budget & kv_stride compression, decode KV scan, "
                "shared-KV speculative verification FLOP scaling, and independent QK^T vs PV precision."
            ),
            (
                "num_q_heads",
                "num_kv_heads",
                "head_dim",
                "layers",
                "kv_bits",
                "act_bits",
                "qk_precision_mult",
                "pv_precision_mult",
                "kv_budget",
                "kv_stride",
                "include_pv",
                "tile_union_factor",
                "topk_select_budget",
                "sparse_gather_mbu_bps",
                "mfu_bps",
                "mbu_bps",
                "streams",
                "stage",
                "calib_points",
                "calib_ref_compute_rate",
                "calib_ref_memory_rate",
            ),
            param_specs={
                "num_q_heads": "int>=1: query attention heads per device.",
                "num_kv_heads": "int>=1 (<= num_q_heads): key/value heads per device.",
                "head_dim": "int>=1: per-head query/key dimension d_k.",
                "v_head_dim": (
                    "int>=0 (default 0): optional asymmetric value head dimension d_v for MLA; "
                    "0 defaults to head_dim."
                ),
                "shared_kv_latent": (
                    "bool (default False): when True, reads/writes a single shared compressed KV "
                    "latent tensor of width head_dim per KV head (matrix-absorbed MLA decode)."
                ),
                "layers": "int>=1 (default 1): number of full-attention layers represented.",
                "kv_bits": "int>=1 or 'p/q' rational (default 16): bits per KV element.",
                "act_bits": "int>=1 or 'p/q' rational (default 16): bits per Q/O activation element.",
                "qk_precision_mult": "int>=1 or 'p/q' rational (default 1): peak compute ratio for QK^T.",
                "pv_precision_mult": "int>=1 or 'p/q' rational (default 1): peak compute ratio for PV.",
                "kv_budget": (
                    "int>=0 (default 0): 0 = full dense causal attention; >0 = max KV tokens "
                    "attended per query (sliding window, top-K sparse, DSA/QSA)."
                ),
                "kv_stride": (
                    "int>=1 (default 1): KV compression stride (e.g. >1 for low-res sparse indexers)."
                ),
                "include_pv": (
                    "bool (default True): True = full QK^T + PV with K/V and Q/O traffic; "
                    "False = score-only QK^T with K-only and Q-only traffic (e.g. DSA/QSA indexers)."
                ),
                "tile_union_factor": (
                    "int>=1 or 'p/q' rational >= 1 (default 1): prefill block-sparse tile-union "
                    "amplification factor scaling effective prefill kv_budget (capped by causal length)."
                ),
                "topk_select_budget": (
                    "int>=0 (default 0): when include_pv=False and >0, adds O((L/kv_stride)*log2(k)) "
                    "sparse-indexer Top-K score buffer I/O and comparison selection work."
                ),
                "sparse_gather_mbu_bps": (
                    "int in 0..10000 (default 0): optional distinct MBU in bps for sparse KV reads "
                    "when kv_budget > 0; 0 reuses mbu_bps."
                ),
                "sector_bytes": (
                    "int>=0 (default 0) B: optional minimum memory transaction sector granularity "
                    "amplifying sparse KV reads when kv_budget > 0; 0 disables sector rounding."
                ),
                "multi_req_prefill_mode": (
                    "'aggregate' (default) | 'balanced': fallback prefill causal-pair split across "
                    "active prefill sequences when 7-tuple prefill_slices is omitted."
                ),
                "mfu_bps": "int in 1..10000 (default 10000): achievable compute utilization in bps.",
                "mbu_bps": "int in 1..10000 (default 10000): achievable memory bandwidth utilization in bps.",
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'gqa_attention'): span stage label.",
                "calib_points": (
                    "optional list[['prefill'|'decode'|'any', tokens>=1, kv_len>=1, per_layer_ns>=1]] "
                    "(default []): 2D phase-tagged microbenchmark anchors; empty uses pure roofline."
                ),
                "calib_ref_compute_rate": (
                    "optional int>=0 FLOP/ns (default 0): reference compute flow rate when calibrated."
                ),
                "calib_ref_memory_rate": (
                    "optional int>=0 B/ns (default 0): reference memory flow rate when calibrated."
                ),
            },
            layer="operator",
        ),
        "linear_attn_op@1": Card(
            linear_attn,
            "serving_operator",
            (
                "roofline",
                "linear_attention_o1_state",
                "gated_deltanet",
                "chunkwise_prefill",
                "batch_pipeline",
                "fifo_streams",
            ),
            (
                "First-principles Gated DeltaNet / Mamba linear-attention operator with O(1) recurrent "
                "state memory round-trip per active sequence and chunkwise prefill FLOPs."
            ),
            (
                "num_k_heads",
                "num_v_heads",
                "key_head_dim",
                "value_head_dim",
                "layers",
                "chunk_size",
                "state_bits",
                "act_bits",
                "conv_kernel",
                "precision_mult",
                "mfu_bps",
                "mbu_bps",
                "streams",
                "stage",
                "calib_points",
                "calib_ref_compute_rate",
                "calib_ref_memory_rate",
            ),
            param_specs={
                "num_k_heads": "int>=1: linear key/query heads per device.",
                "num_v_heads": "int>=1: linear value/state heads per device.",
                "key_head_dim": "int>=1: per-head key dimension d_k.",
                "value_head_dim": "int>=1: per-head value dimension d_v.",
                "layers": "int>=1 (default 1): number of linear-attention layers represented.",
                "chunk_size": "int>=1 (default 64): chunkwise prefill block size C.",
                "state_bits": "int>=1 or 'p/q' rational (default 32): bits per recurrent state element.",
                "act_bits": "int>=1 or 'p/q' rational (default 16): bits per Q/K/V/O activation element.",
                "conv_kernel": "int>=0 (default 4): short causal depthwise conv1d kernel width.",
                "precision_mult": "int>=1 or 'p/q' rational (default 1): peak compute ratio vs compute flow.",
                "mfu_bps": "int in 1..10000 (default 10000): achievable compute utilization in bps.",
                "mbu_bps": "int in 1..10000 (default 10000): achievable memory bandwidth utilization in bps.",
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'linear_attn'): span stage label.",
                "calib_points": (
                    "optional list[['prefill'|'decode'|'any', tokens>=1, per_layer_ns>=1]] "
                    "(default []): phase-tagged microbenchmark anchors; empty uses pure roofline."
                ),
                "calib_ref_compute_rate": (
                    "optional int>=0 FLOP/ns (default 0): reference compute flow rate when calibrated."
                ),
                "calib_ref_memory_rate": (
                    "optional int>=0 B/ns (default 0): reference memory flow rate when calibrated."
                ),
            },
            layer="operator",
        ),
        "grouped_moe_op@1": Card(
            grouped_moe,
            "serving_operator",
            (
                "roofline",
                "sparse_moe",
                "coupon_collector_occupancy",
                "shared_expert",
                "routing_skew",
                "batch_pipeline",
                "fifo_streams",
            ),
            (
                "First-principles sparse MoE + shared-expert roofline. Estimates unique active "
                "experts from coupon-collector occupancy with routing_skew_bps interpolation."
            ),
            (
                "hidden_size",
                "moe_intermediate_size",
                "num_experts",
                "top_k",
                "shared_intermediate_size",
                "matrices_per_expert",
                "layers",
                "weight_bits",
                "act_bits",
                "routing_skew_bps",
                "precision_mult",
                "mfu_bps",
                "mbu_bps",
                "streams",
                "stage",
                "calib_points",
                "calib_ref_compute_rate",
                "calib_ref_memory_rate",
            ),
            param_specs={
                "hidden_size": "int>=1: model hidden dimension H.",
                "moe_intermediate_size": "int>=1: per-expert FFN intermediate width.",
                "num_experts": "int>=1: local routed experts residing on this device.",
                "top_k": "int>=1 (<= num_experts): routed experts activated per token.",
                "shared_intermediate_size": (
                    "int>=0 (default 0): permanently active shared-expert intermediate width."
                ),
                "matrices_per_expert": "int>=1 (default 3): weight matrices per expert (3 for SwiGLU).",
                "layers": "int>=1 (default 1): number of MoE layers represented.",
                "weight_bits": "int>=1 or 'p/q' rational (default 16): bits per expert weight.",
                "act_bits": "int>=1 or 'p/q' rational (default 16): bits per activation element.",
                "routing_skew_bps": (
                    "int in 0..10000 (default 0): 0 = uniform coupon collector across num_experts; "
                    "10000 = maximally skewed (every token hits the same top_k hot experts)."
                ),
                "sector_bytes": (
                    "int>=0 (default 0) B: optional minimum memory transaction sector granularity "
                    "rounding up expected per-expert activation slices; 0 disables sector rounding."
                ),
                "straggler_factor": (
                    "int>=1 or 'p/q' rational >= 1 (default 1): EP straggler-rank load multiplier "
                    "scaling routed-expert FLOPs, active-expert occupancy, and routed activations "
                    "(DP-replicated shared experts remain 1x)."
                ),
                "precision_mult": "int>=1 or 'p/q' rational (default 1): peak compute ratio vs compute flow.",
                "mfu_bps": "int in 1..10000 (default 10000): achievable compute utilization in bps.",
                "mbu_bps": "int in 1..10000 (default 10000): achievable memory bandwidth utilization in bps.",
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'grouped_moe'): span stage label.",
                "calib_points": (
                    "optional list[[tokens>=1, per_layer_ns>=1]] (default []): microbenchmark "
                    "calibration anchors scaling the roofline Flow; empty uses pure roofline."
                ),
                "calib_ref_compute_rate": (
                    "optional int>=0 FLOP/ns (default 0): reference compute flow rate when calibrated."
                ),
                "calib_ref_memory_rate": (
                    "optional int>=0 B/ns (default 0): reference memory flow rate when calibrated."
                ),
            },
            layer="operator",
        ),
        "elementwise_op@1": Card(
            elementwise,
            "serving_operator",
            ("roofline", "memory_bound_elementwise", "batch_pipeline", "fifo_streams"),
            (
                "Memory-bandwidth-bound elementwise stage (RMSNorm, RoPE, residual add, SwiGLU, "
                "dynamic quantize/dequantize) forwarding batch@1 via next."
            ),
            (
                "bytes_per_token",
                "layers",
                "mbu_bps",
                "streams",
                "stage",
                "calib_points",
                "calib_ref_memory_rate",
            ),
            param_specs={
                "bytes_per_token": "int>=1 B: total memory read+write bytes per token per layer.",
                "layers": "int>=1 (default 1): number of layers represented.",
                "fixed_ns": (
                    "int>=0 (default 0) ns: optional per-layer fixed micro-kernel launch or "
                    "compute-stream async comm hook latency executed before HBM traffic."
                ),
                "mbu_bps": "int in 1..10000 (default 10000): achievable memory bandwidth utilization in bps.",
                "streams": "int>=1 (default 1): concurrent FIFO device streams.",
                "stage": "nonempty str (default 'elementwise'): span stage label.",
                "calib_points": (
                    "optional list[[tokens>=1, per_layer_ns>=1]] (default []): microbenchmark "
                    "calibration anchors scaling the memory Flow; empty uses pure roofline."
                ),
                "calib_ref_memory_rate": (
                    "optional int>=0 B/ns (default 0): reference memory flow rate when calibrated."
                ),
            },
            layer="operator",
        ),
        "expert_cache_op@1": Card(
            expert_cache,
            "serving_operator",
            (
                "hybrid_moe_offload",
                "expert_lru_cache",
                "h2d_bandwidth_contention",
                "batch_pipeline",
                "fifo_streams",
            ),
            (
                "CPU/GPU hybrid MoE expert LRU cache & H2D transfer stage on batch@1 contending "
                "on shared physical link (B/ns). Uses coupon-collector active expert occupancy "
                "with Zipf skew or explicit prefill/decode hit-rate overrides."
            ),
            (
                "num_experts",
                "top_k",
                "cache_slots",
                "expert_weight_bytes",
                "layers",
                "routing_skew_bps",
                "miss_overhead_ns",
                "streams",
                "stage",
            ),
            param_specs={
                "num_experts": "int>=1: total routed experts per MoE layer.",
                "top_k": "int in 1..num_experts: routed experts activated per token.",
                "cache_slots": "int in 0..num_experts: GPU-resident LRU expert slots per MoE layer.",
                "expert_weight_bytes": "int>=1 B: byte size of one routed expert in one layer.",
                "layers": "int>=1 (default 1): number of MoE layers.",
                "routing_skew_bps": (
                    "int in 0..10000 (default 0): routing hot-expert concentration in bps "
                    "(0 = uniform coupon-collector; higher values boost LRU hit rate when active "
                    "working set fits within cache_slots)."
                ),
                "miss_overhead_ns": (
                    "int>=0 (default 0): fixed host/driver staging latency per missed expert fetch (ns)."
                ),
                "prefill_hit_bps": (
                    "optional int in 0..10000 (default None): explicit steady-state hit-rate "
                    "override for prefill steps; None uses the analytical skewed LRU law."
                ),
                "decode_hit_bps": (
                    "optional int in 0..10000 (default None): explicit steady-state hit-rate "
                    "override for pure-decode steps; None uses the analytical skewed LRU law."
                ),
                "stateful_warmup": (
                    "bool (default False): when True, evolves resident expert slot occupancy "
                    "across steps from initial_resident_slots toward cache_slots."
                ),
                "initial_resident_slots": (
                    "int in 0..cache_slots (default 0): pre-populated GPU expert slots per layer "
                    "when stateful_warmup=True."
                ),
                "cold_max_rate": (
                    "optional int>=1 or 'p/q' rational B/ns (default None): bandwidth cap applied "
                    "to first-time cold slot fills while resident_slots < cache_slots."
                ),
                "max_rate": (
                    "optional int>=1 or 'p/q' rational B/ns (default None): steady-state single-flow "
                    "bandwidth cap on link."
                ),
                "max_inflight_bytes": (
                    "int>=0 (default 0) B: Little's Law in-flight byte window (paired with link_latency_ns > 0)."
                ),
                "link_latency_ns": (
                    "int>=0 (default 0) ns: Little's Law round-trip link latency (paired with max_inflight_bytes > 0)."
                ),
                "flow_weight": (
                    "int>=1 or 'p/q' rational (default 1): weighted max-min fair sharing weight on "
                    "link (for foreground demand vs background prefetch isolation)."
                ),
                "streams": "int>=1 (default 1): concurrent FIFO copy streams.",
                "stage": "nonempty str (default 'expert_h2d'): span stage label.",
            },
            layer="operator",
        ),
        "batch_fork@1": Card(
            b_fork,
            "serving_operator",
            ("fanout", "batch_pipeline"),
            "Zero-time fan-out splitter duplicating one batch@1 to parallel downstream branches.",
            (),
            param_specs={},
            layer="operator",
        ),
        "batch_join@1": Card(
            b_join,
            "serving_operator",
            ("fanin", "fanout", "batch_pipeline"),
            "Synchronize parallel batch@1 operator branches before forwarding a single batch@1.",
            ("branches",),
            param_specs={"branches": "int>=1 (default 2): parallel batch@1 branches to join."},
            layer="operator",
        ),
        "step_finish@1": Card(
            s_finish,
            "serving_operator",
            ("fanin", "batch_pipeline", "step_receipt"),
            "Terminate a batch@1 operator pipeline and emit step_done@1 back to the batcher.",
            ("branches",),
            param_specs={
                "branches": "int>=1 (default 1): batch@1 branches required to finish the step."
            },
            layer="operator",
        ),
        # 2. Thread & execution-stream layer
        "host_thread@1": Card(
            thread,
            "stream",
            ("host_submit",),
            "One FIFO thread on a shared host CPU. Fixed cycles per submitted operator.",
            ("cycles",),
            param_specs={"cycles": "int>=1: host CPU cycles consumed per submitted operator."},
            layer="execution",
        ),
        "request_ingress@1": Card(
            ingress,
            "stream",
            ("host_frontend", "tokenization", "api_ipc", "per_worker_rate_cap"),
            (
                "Host CPU request ingress stage on request@1 modeling HTTP/IPC fixed overhead plus "
                "per-prompt-token tokenization cycles with concurrent worker threads and optional "
                "per-worker rate cap (modeling multi-core aggregate host capacity with single-core workers)."
            ),
            ("fixed_cycles", "cycles_per_token", "workers", "max_worker_rate", "stage"),
            param_specs={
                "fixed_cycles": "int>=0 (default 0): fixed host cycles per request (HTTP/ZMQ/dispatch).",
                "cycles_per_token": "int>=0 (default 0): host cycles per prompt token (tokenization).",
                "workers": "int>=1 (default 1): concurrent FIFO host frontend worker threads.",
                "max_worker_rate": (
                    "0 (default, unlimited) | positive int | 'p/q' rational (cycle/ns): per-worker "
                    "rate cap so single-threaded workers cannot exceed one core while still contending "
                    "on aggregate multi-core host capacity."
                ),
                "stage": "nonempty str (default 'ingress'): span stage label.",
            },
            layer="execution",
        ),
        "launch_overhead_op@1": Card(
            launch_oh,
            "stream",
            ("eager_launch_overhead", "graph_replay", "phase_host_overhead", "batch_pipeline"),
            (
                "Mode-aware kernel launch stage: applies graph_replay_ns when device graph captures "
                "the step (prefill==0 or graph_prefill, within graph_max_tokens and/or graph_max_seqs), "
                "else kernels_per_step * eager_per_kernel_ns, plus fixed_host_ns and phase-specific "
                "prefill_fixed_host_ns / decode_fixed_host_ns."
            ),
            (
                "kernels_per_step",
                "eager_per_kernel_ns",
                "graph_replay_ns",
                "graph_max_tokens",
                "graph_max_seqs",
                "graph_prefill",
                "fixed_host_ns",
                "prefill_fixed_host_ns",
                "decode_fixed_host_ns",
                "stage",
            ),
            param_specs={
                "kernels_per_step": "int>=1: total device kernels launched per forward pass in eager mode.",
                "eager_per_kernel_ns": "int>=0 (default 5000): host-to-device launch latency per kernel (ns).",
                "graph_replay_ns": "int>=0 (default 2000): device graph single-replay launch latency (ns).",
                "graph_max_tokens": (
                    "int>=0 (default 0): max step tokens captured by device graph (0 = no token cap)."
                ),
                "graph_max_seqs": (
                    "int>=0 (default 0): max active_seqs captured by device graph (0 = no batch-size "
                    "cap; use for sequence-keyed decode/spec-verify graphs such as --cuda-graph-max-bs)."
                ),
                "graph_prefill": (
                    "bool (default False): whether steps with prefill>0 can use piecewise graphs."
                ),
                "fixed_host_ns": "int>=0 (default 0): constant per-step host scheduler/sampler overhead (ns).",
                "prefill_fixed_host_ns": (
                    "int>=0 (default 0): additional host prep overhead on steps with prefill>0 (ns)."
                ),
                "decode_fixed_host_ns": (
                    "int>=0 (default 0): additional host overhead on pure-decode steps (ns)."
                ),
                "stage": "nonempty str (default 'launch'): span stage label.",
            },
            layer="execution",
        ),
        "command_ring_buffer@1": Card(
            cmd_ring,
            "stream",
            (
                "command_ring_backpressure",
                "decomposed_host_overhead",
                "explicit_sync_barrier",
                "wait_shifting",
                "batch_pipeline",
            ),
            (
                "Bounded host-to-device submission ring buffer over a kernel slot pool (cmd_ring) "
                "combining Vidur-style decomposed host CPU overheads (schedule, prep, eager/graph "
                "launch, postprocess) with gem5-style ring backpressure and toggleable inter-segment "
                "sync barriers (BLOCKED_BBIT) over any downstream batch@1 -> step_done@1 device chain."
            ),
            (
                "segments_per_prefill",
                "segments_per_decode",
                "sync_blocking",
                "sched_fixed_ns",
                "sched_per_seq_ns",
                "prep_fixed_ns",
                "prep_per_seq_ns",
                "post_fixed_ns",
                "post_per_seq_ns",
                "kernels_per_step",
                "eager_per_kernel_ns",
                "graph_replay_ns",
                "graph_max_tokens",
                "graph_max_seqs",
                "graph_prefill",
                "stage",
            ),
            param_specs={
                "segments_per_prefill": (
                    "int>=1 (default 1): Host-GPU command segments per step with prefill>0."
                ),
                "segments_per_decode": (
                    "int>=1 (default 1): Host-GPU command segments per pure-decode step."
                ),
                "sync_blocking": (
                    "bool (default False): when True and K>1, block Host between segments until "
                    "the preceding device segment completes (BLOCKED_BBIT sync barrier)."
                ),
                "sched_fixed_ns": (
                    "int>=0 (default 0): fixed pre-step host scheduling latency (ns)."
                ),
                "sched_per_seq_ns": (
                    "int>=0 (default 0): per-active-sequence host scheduling latency (ns)."
                ),
                "prep_fixed_ns": (
                    "int>=0 (default 0): fixed host input-preparation latency per step (ns)."
                ),
                "prep_per_seq_ns": (
                    "int>=0 (default 0): per-active-sequence host input-preparation latency (ns)."
                ),
                "post_fixed_ns": (
                    "int>=0 (default 0): fixed post-step sampler/output host latency (ns)."
                ),
                "post_per_seq_ns": (
                    "int>=0 (default 0): per-active-sequence post-step host latency (ns)."
                ),
                "kernels_per_step": (
                    "int>=1 (default 1): total device kernels launched per step in eager mode."
                ),
                "eager_per_kernel_ns": (
                    "int>=0 (default 5000): host-to-device launch latency per kernel (ns)."
                ),
                "graph_replay_ns": (
                    "int>=0 (default 2000): device graph single-replay launch latency (ns)."
                ),
                "graph_max_tokens": (
                    "int>=0 (default 0): max step tokens captured by device graph (0 = no cap)."
                ),
                "graph_max_seqs": (
                    "int>=0 (default 0): max active_seqs captured by device graph (0 = no cap)."
                ),
                "graph_prefill": (
                    "bool (default False): whether steps with prefill>0 can use device graphs."
                ),
                "stage": "nonempty str (default 'cmd_ring'): span stage label.",
            },
            layer="execution",
        ),
        # 4. Device layer (local schedulers & caches)
        "continuous_batcher@1": Card(
            batcher,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "non_hybrid_batching",
                "preemption_recompute",
                "speculative_decoding",
            ),
            "Unified token-budget scheduler backed by a kernel KV page pool. Zero host CPU cost.",
            batcher_needs,
            param_specs=batcher_specs,
            layer="device",
        ),
        "serving_batcher@1": Card(
            serving_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "non_hybrid_batching",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
                "speculative_decoding",
            ),
            "Composable continuous batcher with fan-in request arrivals and fan-out completion receipts.",
            batcher_needs,
            param_specs=batcher_specs,
            layer="device",
        ),
        "cached_serving_batcher@1": Card(
            cached_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "non_hybrid_batching",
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
            layer="device",
        ),
        "spec_batcher@1": Card(
            spec_uncached_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "non_hybrid_batching",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
                "speculative_decoding",
                "independent_draft_stage",
            ),
            (
                "Two-stage speculative serving batcher WITHOUT prefix-cache wiring: dispatches "
                "draft forward passes on draft_dispatch/draft_done before target verification on "
                "dispatch/step_done, requiring no cache_req/cache_res links."
            ),
            (*batcher_needs, "spec_draft_steps"),
            param_specs={
                **batcher_specs,
                "spec_draft_steps": (
                    "int>=1 (default 1): sequential draft_dispatch passes per speculative decode "
                    "step (1 = single-pass block draft such as DFLASH/MTP-1; k = k-step "
                    "autoregressive draft such as EAGLE/draft LLM)."
                ),
            },
            layer="device",
        ),
        "spec_serving_batcher@1": Card(
            spec_sched,
            "scheduler",
            (
                "unified_token_budget",
                "decode_first",
                "fcfs",
                "chunked_prefill",
                "non_hybrid_batching",
                "preemption_recompute",
                "composable_sources",
                "completion_feedback",
                "prefix_cache_lookup",
                "shared_kv_eviction",
                "speculative_decoding",
                "independent_draft_stage",
            ),
            (
                "Two-stage speculative cached serving batcher: dispatches draft forward passes on "
                "draft_dispatch/draft_done (1 pass for block/diffusion draft like DFLASH/MTP-1, or "
                "k sequential passes for autoregressive draft like EAGLE/draft-LLM) before target "
                "verification on dispatch/step_done."
            ),
            (*batcher_needs, "cache_prefix_write", "spec_draft_steps"),
            param_specs={
                **batcher_specs,
                "cache_prefix_write": (
                    "'on_complete' (default) | 'none': whether to populate the prefix cache "
                    "with full page-aligned prompt+generated context when a request completes."
                ),
                "spec_draft_steps": (
                    "int>=1 (default 1): sequential draft_dispatch passes per speculative decode "
                    "step (1 = single-pass block draft such as DFLASH/MTP-1; k = k-step "
                    "autoregressive draft such as EAGLE/draft LLM)."
                ),
            },
            layer="device",
        ),
        "state_pool_gate@1": Card(
            state_gate,
            "admission",
            (
                "fixed_slot_state_pool",
                "hybrid_recurrent_admission",
                "prefix_cache_checkpoint_gate",
            ),
            (
                "Fixed-slot recurrent/hybrid state-pool admission gate (e.g. Mamba/GDN cache slots). "
                "Acquires slots_per_req atomic kernel pool leases before forwarding request@1 to any "
                "batcher and releases them on request_done@1; optional allow_prefix_cache=False strips "
                "prefix_key when recurrent state checkpoints are disabled."
            ),
            ("slots_per_req", "allow_prefix_cache"),
            param_specs={
                "slots_per_req": (
                    "int>=1 (default 1): state_pool slots held per admitted request from entry to completion."
                ),
                "allow_prefix_cache": (
                    "bool (default True): if False, clears prefix_key to '' to model uncheckpointed "
                    "recurrent state that cannot reuse prefix caches."
                ),
            },
            layer="device",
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
                "Single-tier L1 device prefix cache (RadixCache) sharing cache_op@1/cache_slice@1 "
                "ports with tiered_cache@1 without requiring L2 pools or host links."
            ),
            layer="device",
        ),
        "tiered_cache@1": Card(
            t_cache,
            "cache",
            (
                "l1_l2_hierarchy",
                "nonblocking_probe",
                "blocking_restore",
                "lease_protected_eviction",
                "deferred_async_write_through",
            ),
            "Two-tier SlotCache over kernel L1/L2 page pools with restore, write_through (blocking/async/hit-threshold) and write_back.",
            (
                "write_policy",
                "restore_overhead_ns",
                "evict_overhead_ns",
                "write_through_min_hits",
                "write_through_async",
                "aux_state_bytes_per_entry",
            ),
            param_specs={
                "write_policy": "'write_back' (default) | 'write_through' | 'none'.",
                "restore_overhead_ns": "int>=0 (default 0): fixed setup latency before L2->L1 restore.",
                "evict_overhead_ns": "int>=0 (default 0): fixed setup latency before L1->L2 write-back.",
                "write_through_min_hits": (
                    "int>=0 (default 0): 0 writes through on put; >=1 defers L1->L2 copy until "
                    "the entry reaches >= write_through_min_hits L1 hits."
                ),
                "write_through_async": (
                    "bool (default False): when True, runs write-through L1->L2 Flow concurrently "
                    "under a Borrow(READ) lease without blocking the triggering cache_op response."
                ),
                "aux_state_bytes_per_entry": (
                    "int>=0 (default 0): auxiliary per-entry checkpoint state bytes added to L1<->L2 "
                    "transfer Flows (e.g. hybrid recurrent SSM state)."
                ),
            },
            layer="device",
        ),
        "radix_prefix_cache@1": Card(
            r_cache,
            "cache",
            (
                "radix_prefix_tree",
                "partial_prefix_hit",
                "leaf_first_lru_eviction",
                "l1_l2_hierarchy",
                "deferred_async_write_through",
                "coupled_aux_state_eviction",
            ),
            (
                "Hierarchical /-delimited Radix prefix tree over L1/L2 kernel page pools supporting "
                "longest-prefix partial hits, leaf-first LRU eviction, async/threshold write-through, "
                "L2 suffix restore, and optional coupled recurrent-state slot eviction."
            ),
            (
                "write_policy",
                "restore_overhead_ns",
                "evict_overhead_ns",
                "write_through_min_hits",
                "write_through_async",
                "aux_state_bytes_per_entry",
                "aux_state_capacity",
                "evict_granularity",
                "lazy_branch_checkpoint",
            ),
            param_specs={
                "write_policy": "'write_back' (default) | 'write_through' | 'none'.",
                "restore_overhead_ns": "int>=0 (default 0): fixed setup latency before L2->L1 suffix restore.",
                "evict_overhead_ns": "int>=0 (default 0): fixed setup latency before L1->L2 write-back.",
                "write_through_min_hits": (
                    "int>=0 (default 0): 0 writes through on put; >=1 defers L1->L2 copy until "
                    "the prefix branch reaches >= write_through_min_hits L1 hits."
                ),
                "write_through_async": (
                    "bool (default True): when True (preserving historical non-blocking behavior), "
                    "runs write-through L1->L2 Flow concurrently under Borrow(READ) leases without "
                    "blocking the triggering cache_op response; when False, holds the triggering "
                    "put/get cache_slice@1 reply until all chain nodes needing L2 backing finish."
                ),
                "write_through_overhead_ns": (
                    "int>=0 (default 0): per-node fixed 'wt_setup' span emitted before each "
                    "write-through L1->L2 Flow."
                ),
                "aux_state_bytes_per_entry": (
                    "int>=0 (default 0): auxiliary per-entry checkpoint state bytes added to L1<->L2 "
                    "transfer Flows."
                ),
                "aux_state_capacity": (
                    "int>=0 (default 0): 0 = disabled (pure Transformer); >0 = bounded LRU auxiliary "
                    "recurrent-state slots whose eviction truncates usable prefix depth to the "
                    "deepest surviving checkpoint."
                ),
                "evict_granularity": (
                    "'node' (default) | 'page': 'node' evicts whole LRU leaves; 'page' trims only "
                    "the exact deficit pages from the next eligible clean or L2-backed leaf tail "
                    "and restores only the missing tail on L2 revisit."
                ),
                "lazy_branch_checkpoint": (
                    "bool (default False): when True, straight-line puts checkpoint only the leaf "
                    "endpoint; strict ancestors are checkpointed lazily on put after a prior fork "
                    "get misses them."
                ),
            },
            layer="device",
        ),
        # 6. Communication & collective layer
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
            layer="comm",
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
            layer="comm",
        ),
        "loopback@1": Card(
            path(),
            "collective",
            ("local_bypass",),
            "Same rank, no communication.",
            endpoints,
            param_specs=endpoint_specs,
            layer="comm",
        ),
        "p2p_link@1": Card(
            path("link"),
            "collective",
            ("one_hop",),
            "One shared bandwidth budget.",
            endpoints,
            param_specs=endpoint_specs,
            layer="comm",
        ),
        "rdma_path@1": Card(
            path("tx", "fabric", "rx"),
            "collective",
            ("coupled_path",),
            "Concurrent sender, fabric and receiver demands. No packet queues.",
            endpoints,
            param_specs=endpoint_specs,
            layer="comm",
        ),
        "all_reduce@1": Card(
            allreduce,
            "collective",
            ("all_reduce", "alpha_beta", "size_efficiency_curve"),
            "Collective AllReduce with ring/tree/flat factor, startup alpha and piecewise busbw curve.",
            ("ranks", "algo", "alpha_ns", "bw_curve", "stage"),
            param_specs=allreduce_specs,
            layer="comm",
        ),
        "all_reduce_compute@1": Card(
            allreduce_compute,
            "collective",
            ("all_reduce", "alpha_beta", "size_efficiency_curve", "compute_contention"),
            "Collective AllReduce that also consumes device compute capacity while transmitting.",
            ("ranks", "algo", "alpha_ns", "bw_curve", "stage", "compute_flops_per_byte"),
            param_specs={
                **allreduce_specs,
                "compute_flops_per_byte": (
                    "int>=1 FLOP/B: device compute demand coupled with every transferred byte."
                ),
            },
            layer="comm",
        ),
        "rdma_compute_path@1": Card(
            rdma_compute,
            "collective",
            ("coupled_path", "alpha_beta", "compute_contention"),
            "Coupled RDMA path with optional startup alpha and device compute contention (e.g. DeepEP).",
            ("src", "dst", "phase", "alpha_ns", "compute_flops_per_byte"),
            param_specs={
                **endpoint_specs,
                "alpha_ns": "int>=0 (default 0): fixed startup latency per transfer in ns.",
                "compute_flops_per_byte": (
                    "int>=0 (default 0) FLOP/B: compute demand coupled per byte (0 disables contention)."
                ),
                "protocol_steps": (
                    "list[[min_bytes>=1, step_alpha_ns>=0]] (default []): optional Eager->Rendezvous "
                    "startup latency step table."
                ),
                "ack_overhead_bps": (
                    "int in 0..10000 (default 0): reverse ACK/control wire overhead scaling link "
                    "demand only."
                ),
            },
            layer="comm",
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
            layer="comm",
        ),
        "batch_transfer_op@1": Card(
            batch_xfer,
            "collective",
            ("batch_pipeline", "offload_transfer", "link_contention", "fifo_streams"),
            (
                "Per-step data movement on batch@1 over a shared physical link (e.g. PCIe H2D for "
                "offloaded embeddings, expert weights, or LoRA adapters), contending physically "
                "with tiered_cache restores or other link users."
            ),
            (
                "fixed_bytes",
                "bytes_per_token",
                "bytes_per_seq",
                "token_mode",
                "alpha_ns",
                "streams",
                "stage",
            ),
            param_specs={
                "fixed_bytes": "int>=0 (default 0) B: fixed bytes transferred per active step.",
                "bytes_per_token": (
                    "int>=0 (default 0) B: bytes transferred per selected token (e.g. offloaded embeddings)."
                ),
                "bytes_per_seq": "int>=0 (default 0) B: bytes transferred per active sequence.",
                "token_mode": (
                    "'all' (default) | 'prefill_only' | 'decode_only': which step tokens trigger transfer."
                ),
                "alpha_ns": "int>=0 (default 0) ns: fixed DMA startup latency before non-empty transfers.",
                "max_rate": (
                    "optional int>=1 or 'p/q' rational B/ns (default None): single-flow bandwidth cap on link."
                ),
                "max_inflight_bytes": (
                    "int>=0 (default 0) B: Little's Law in-flight byte window (paired with link_latency_ns > 0)."
                ),
                "link_latency_ns": (
                    "int>=0 (default 0) ns: Little's Law round-trip link latency (paired with max_inflight_bytes > 0)."
                ),
                "flow_weight": (
                    "int>=1 or 'p/q' rational (default 1): weighted max-min fair sharing weight on link."
                ),
                "streams": "int>=1 (default 1): concurrent FIFO copy streams.",
                "stage": "nonempty str (default 'h2d_transfer'): span stage label.",
            },
            layer="comm",
        ),
        "hier_collective@1": Card(
            hier_coll,
            "collective",
            (
                "hierarchical_2d",
                "chunk_pipelining",
                "all_reduce",
                "reduce_scatter",
                "all_gather",
                "all_to_all",
                "bw_curve",
                "link_contention",
            ),
            (
                "ASTRA-sim v2.0 2D hierarchical collective (intra-node + inter-node) with "
                "chunk-level pipelining, deadlock-free separate phase lanes, and piecewise "
                "bandwidth efficiency curves."
            ),
            (
                "collective",
                "intra_ranks",
                "inter_ranks",
                "chunks",
                "alpha_intra_ns",
                "alpha_inter_ns",
                "bw_curve_intra",
                "bw_curve_inter",
                "stage",
            ),
            param_specs={
                "collective": "'all_reduce' (default) | 'reduce_scatter' | 'all_gather' | 'all_to_all'.",
                "intra_ranks": "int>=1 (default 8): ranks per intra-node domain on intra_link.",
                "inter_ranks": "int>=1 (default 2): inter-node domains on inter_link.",
                "chunks": "int>=1 (default 1): pipelined chunks overlapped across intra_link and inter_link.",
                "alpha_intra_ns": "int>=0 (default 0) ns: per-chunk startup latency on intra_link.",
                "alpha_inter_ns": "int>=0 (default 0) ns: per-chunk startup latency on inter_link.",
                "bw_curve_intra": (
                    "list[[bytes>=0, eff_pct in 1..100]] (default []): piecewise efficiency curve on intra_link."
                ),
                "bw_curve_inter": (
                    "list[[bytes>=0, eff_pct in 1..100]] (default []): piecewise efficiency curve on inter_link."
                ),
                "protocol_steps_intra": (
                    "list[[min_bytes>=1, step_alpha_ns>=0]] (default []): optional intra-node "
                    "Eager->Rendezvous startup step table evaluated at per-chunk size."
                ),
                "protocol_steps_inter": (
                    "list[[min_bytes>=1, step_alpha_ns>=0]] (default []): optional inter-node "
                    "Eager->Rendezvous startup step table evaluated at per-chunk inter payload."
                ),
                "ack_overhead_bps": (
                    "int in 0..10000 (default 0): reverse ACK/control wire overhead scaling link demand."
                ),
                "rank_skew_ns": (
                    "int>=0 (default 0) ns: multi-rank barrier skew applied once on chunk 0 phase 0."
                ),
                "straggler_factor": (
                    "int>=1 or 'p/q' rational >= 1 (default 1): EP hotspot rank traffic multiplier."
                ),
                "inter_traffic_scale": (
                    "int or 'p/q' rational in [0, 2] (default 1): group-limited / locality cross-node "
                    "traffic scaling factor on inter_link (0 bypasses inter bytes)."
                ),
                "stage": "nonempty str (default 'hier_collective'): span stage label.",
            },
            layer="comm",
        ),
        # 7. Network & cluster control layer
        "rate_control@1": Card(
            control, "control", ("capacity_change",), "One controlled link.", layer="cluster"
        ),
        "qos_controller@1": Card(
            qos_ctrl,
            "control",
            ("colocation_qos", "delayed_telemetry", "hysteresis_suppression", "capacity_change"),
            (
                "Koordinator/C-Koordinator closed-loop BE suppression controller reading delayed "
                "telemetry Snapshots and throttling/restoring a bound flow resource via SetCapacity."
            ),
            (
                "source_id",
                "metric_key",
                "interval_ns",
                "horizon_ns",
                "nominal_capacity",
                "min_capacity",
                "high_watermark",
                "low_watermark",
                "suppress_bps",
                "restore_bps",
                "stage",
            ),
            param_specs={
                "source_id": "nonempty str: telemetry Snapshot source_id declared in actor sources.",
                "metric_key": "nonempty str: telemetry key polled via view.read(source_id, metric_key).",
                "interval_ns": "int>=1 ns: periodic closed-loop polling interval.",
                "horizon_ns": "int>=1 ns: simulation horizon at which periodic polling terminates.",
                "nominal_capacity": "int>=1: nominal unthrottled BE flow capacity.",
                "min_capacity": "int>=0 (default 0, <= nominal_capacity): minimum BE flow floor.",
                "high_watermark": "int>=1: LS interference metric above which BE is suppressed.",
                "low_watermark": "int>=0 (<= high_watermark): LS metric below which BE recovers.",
                "suppress_bps": "int in 1..9999 (default 5000): multiplicative throttle ratio (bps).",
                "restore_bps": "int in 1..10000 (default 2500): additive recovery step (% of nominal in bps).",
                "stage": "nonempty str (default 'qos_ctrl'): span stage label.",
            },
            layer="cluster",
        ),
        "fault_profile@1": Card(
            fault_prof,
            "control",
            ("fault_injection", "link_degradation", "outage_recovery", "capacity_change"),
            (
                "SimGrid time-series resource degradation/outage/recovery injector applying "
                "scheduled SetCapacity transitions to a bound flow resource."
            ),
            ("schedule", "stage"),
            param_specs={
                "schedule": "list[[at_ns>=0, capacity>=0]]: strictly increasing timestamps and target capacities.",
                "stage": "nonempty str (default 'fault_profile'): span stage label.",
            },
            layer="cluster",
        ),
        "qos_escalation_controller@1": Card(
            qos_esc,
            "control",
            (
                "colocation_qos",
                "delayed_telemetry",
                "hysteresis_suppression",
                "capacity_change",
                "migration_escalation",
            ),
            (
                "Two-tier Koordinator/Llumnix governance controller: throttles bound BE link on "
                "telemetry breach and escalates sustained breaches to live_kv_migrator@1 with "
                "cooldown gating."
            ),
            (
                "source_id",
                "metric_key",
                "interval_ns",
                "horizon_ns",
                "nominal_capacity",
                "min_capacity",
                "high_watermark",
                "low_watermark",
                "suppress_bps",
                "restore_bps",
                "stage",
                "escalate_after_ticks",
                "escalate_cooldown_ticks",
                "migration_plan",
            ),
            param_specs={
                "source_id": "nonempty str: telemetry Snapshot source_id declared in actor sources.",
                "metric_key": "nonempty str: telemetry key polled via view.read(source_id, metric_key).",
                "interval_ns": "int>=1 ns: periodic closed-loop polling interval.",
                "horizon_ns": "int>=1 ns: simulation horizon at which periodic polling terminates.",
                "nominal_capacity": "int>=1: nominal unthrottled BE flow capacity.",
                "min_capacity": "int>=0 (default 0, <= nominal_capacity): minimum BE flow floor.",
                "high_watermark": "int>=1: strict > threshold triggering BE suppression and breach streak.",
                "low_watermark": "int>=0 (<= high_watermark): strict < threshold triggering BE recovery.",
                "suppress_bps": "int in 1..9999 (default 5000): multiplicative throttle ratio (bps).",
                "restore_bps": "int in 1..10000 (default 2500): additive recovery step (% of nominal in bps).",
                "stage": "nonempty str (default 'qos_esc'): span stage label.",
                "escalate_after_ticks": "int>=1 (default 3): consecutive breach ticks before escalating.",
                "escalate_cooldown_ticks": (
                    "int>=0 (default 2): suppressed ticks after each escalation (next eligible at k+K+1)."
                ),
                "migration_plan": (
                    "list[[mig_id, kv_tokens, remaining_tokens, prefix_key, kv_bytes_per_token, "
                    "slo_ns, aux_state_bytes]] (default []): queued migration requests emitted on escalation."
                ),
            },
            layer="cluster",
        ),
        "live_kv_migrator@1": Card(
            live_mig,
            "migration",
            (
                "live_kv_migration",
                "two_stage_precopy",
                "stop_and_copy_freeze",
                "borrow_read_pinning",
                "zero_leak_rollback",
                "aux_state_transfer",
            ),
            (
                "Llumnix-style two-stage append-only live KV migrator: concurrent Stage 1 pre-copy "
                "under source Borrow(READ) while source decode continues, brief Stage 2 Stop-and-copy "
                "(incremental KV + aux recurrent state), and zero-leak timeout/busy fallback."
            ),
            (
                "page_size",
                "src_step_ns",
                "max_precopy_rounds",
                "stop_copy_threshold_pages",
                "alpha_ns",
                "stage2_alpha_ns",
                "src_on_busy",
                "dst_on_busy",
                "abort_timeout_ns",
                "flow_weight",
                "stage",
            ),
            param_specs={
                "page_size": "int>=1 (default 16): KV tokens per pool page.",
                "src_step_ns": "int>=1 ns: source active decode step interval during Stage 1 pre-copy.",
                "max_precopy_rounds": "int>=0 (default 3): Stage 1 rounds (0 = pure Stop-and-copy).",
                "stop_copy_threshold_pages": (
                    "int>=1 (default 2): enter Stage 2 once dirty uncopied pages <= threshold."
                ),
                "alpha_ns": "int>=0 (default 0) ns: per-round Stage 1 RDMA startup latency.",
                "stage2_alpha_ns": "int>=0 (default 0) ns: Stage 2 freeze handshake + RDMA startup latency.",
                "src_on_busy": "'WAIT' (default) | 'REJECT': initial src_pool acquisition policy.",
                "dst_on_busy": "'WAIT' (default) | 'REJECT': upfront dst_pool preallocation policy.",
                "abort_timeout_ns": (
                    "int>=0 (default 0) ns: watchdog timeout triggering zero-leak fallback (0 disables)."
                ),
                "flow_weight": (
                    "int>=1 or 'p/q' rational (default 1): link fair-share weight on (tx, fabric, rx)."
                ),
                "stage": "nonempty str (default 'kv_migrate'): span stage label.",
            },
            layer="cluster",
        ),
        "pd_router@1": Card(
            pd_rtr,
            "pd_disagg",
            (
                "pd_disaggregation",
                "xpyd_routing",
                "prefix_affinity",
                "d_shared_prefix_directory",
                "joint_sla_goodput",
            ),
            (
                "Disaggregated xPyD Prefill-Decode cluster router with round-robin, least-inflight, "
                "or deterministic CRC32 prefix-affinity routing, optional bounded D-side shared "
                "prefix directory, single-token D-bypass, and per-request joint (TTFT, TPOT) Goodput."
            ),
            ("num_p", "num_d", "p_policy", "d_policy", "d_shared_prefix_caching"),
            param_specs={
                "num_p": "int>=1: number of Prefill worker instances.",
                "num_d": "int>=1: number of Decode worker instances.",
                "p_policy": "'least_inflight' (default) | 'round_robin' | 'prefix_affinity'.",
                "d_policy": "'least_inflight' (default) | 'round_robin' | 'prefix_affinity'.",
                "affinity_max_load_skew": (
                    "int>=0 (default 2): inflight skew threshold above which prefix_affinity spills "
                    "to least_inflight."
                ),
                "d_shared_prefix_caching": (
                    "bool (default False): track per-D shared prefix hits to transfer only uncached "
                    "KV suffix bytes over P->D kv_transfer@1."
                ),
                "page_size": "int>=1 (default 16): page granularity for D-side prefix directory.",
                "d_prefix_max_tokens": (
                    "int>=0 (default 0): optional cap on flat-key shared prefix match length (0 = prompt-1)."
                ),
                "d_cache_capacity_pages": (
                    "int>=0 (default 0): bounded per-D LRU directory page capacity (0 = unbounded)."
                ),
                "ttft_slo_ns": "int>=0 (default 0) ns: optional per-request E2E TTFT SLA for Goodput.",
                "tpot_slo_ns": "int>=0 (default 0) ns: optional per-request Decode TPOT SLA for Goodput.",
            },
            layer="cluster",
        ),
        "pd_prefill_endpoint@1": Card(
            pd_p_ep,
            "pd_disagg",
            ("pd_disaggregation", "prefill_worker_adapter"),
            "Filters routed_pd_req@1 for instance_id and dispatches max_new_tokens=1 to local P batcher.",
            ("instance_id",),
            param_specs={
                "instance_id": "int>=0: Prefill worker instance index matched by pd_router@1."
            },
            layer="cluster",
        ),
        "pd_decode_endpoint@1": Card(
            pd_d_ep,
            "pd_disagg",
            ("pd_disaggregation", "decode_worker_adapter", "kv_transfer_handoff"),
            "Filters routed_pd_req@1 for instance_id, runs kv_transfer@1, then forwards to D batcher.",
            ("instance_id",),
            param_specs={
                "instance_id": "int>=0: Decode worker instance index matched by pd_router@1."
            },
            layer="cluster",
        ),
        # Cross-cutting workload sources & drivers
        "operator_source@1": Card(
            source,
            "workload",
            ("operator_arrivals",),
            "Externally supplied id, FLOP and byte counts.",
            layer="workload",
        ),
        "request_source@1": Card(
            req_src,
            "workload",
            ("trace_replay", "slo_tracking", "optional_ingress_delay"),
            "Exact external request@1 trace driver feeding serving_batcher@1.",
            ("ingress_ns_per_token",),
            param_specs={
                "ingress_ns_per_token": (
                    "int>=0 (default 0): optional client-side ingress/serialization delay per "
                    "prompt token emitted before handing the request to the scheduler."
                ),
            },
            layer="workload",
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
            layer="workload",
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
            layer="workload",
        ),
        "cache_driver@1": Card(
            cache_drv,
            "workload",
            ("cache_arrivals",),
            "External workload driver and result collector for prefix_cache@1 / tiered_cache@1.",
            layer="workload",
        ),
        "comm_driver@1": Card(
            comm_drv,
            "workload",
            ("comm_arrivals",),
            "External workload driver and completion collector for comm_op@1.",
            layer="workload",
        ),
        "migration_driver@1": Card(
            mig_drv,
            "workload",
            ("migration_arrivals",),
            "External migration_req@1 driver and handoff/fallback collector for live_kv_migrator@1.",
            layer="workload",
        ),
    }
