"""Inference block declarations. Runtime behavior lives in components."""

from dataclasses import replace

from infragym.assembly import ComponentType, Port
from infragym.components import collective, execution, operators, routing

from .definitions import Card, Expansion

_PLAN = Port("routed_plan@1", "id,B,placement,counts,traffic,load,assignments,phase")
_ACK = Port("collective_ack@1", "plan,phase,src,dst")
_WORK = Port("operator_work@1", "id,FLOP,B", validate=execution.validate_work)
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
    }
