"""Copy this workspace anywhere. Edit build for workloads, assemble for wiring."""

import argparse
from pathlib import Path

from infrarig.library import (
    GPU,
    NodeSpec,
    TokenBatch,
    Workspace,
    node,
    replay,
    subsystem,
)
from infrarig.library.blocks import (
    barrier,
    expert_stage,
    expert_work,
    host_thread,
    loopback,
    p2p_link,
    rate_control,
    rdma_path,
    roofline_op,
    topk_router,
)

CASES = ("balanced", "hot", "degraded", "burst", "thread")


def path(phase, src, dst, owners, fabric):
    """This experiment shares one local fabric per node. Combine reverses the route."""
    sender, receiver = (src, dst) if phase == "dispatch" else (dst, src)
    a, b = owners[sender], owners[receiver]
    if sender == receiver:
        return loopback(phase, src, dst)
    if a is b:
        return p2p_link(phase, src, dst, link=a.local)
    return rdma_path(phase, src, dst, tx=a.tx, fabric=fabric, rx=b.rx)


@subsystem
def exchange(w, phase, incoming, owners, fabric):
    """User-defined all-to-all with a full barrier, including zero-volume peers."""
    ranks = range(len(owners))
    join = w.add("join", barrier(phase, len(owners)), scope="control")
    for src in ranks:
        for dst in ranks:
            route = path(phase, src, dst, owners, fabric)
            lane = w.add(f"{src}-{dst}", route, scope=f"gpu{dst}")
            w.connect(incoming, lane["work"])
            w.connect(lane["done"], join["ack"])
    return join["ready"]


@subsystem
def submitted_expert(w, dev, host, cycles, streams, **params):
    """An optional local replacement with the same work and done ports."""
    owner = f"gpu{params['rank']}"
    projection = w.add("project", expert_work(**params), scope=owner)
    cpu = w.add("thread", host_thread(host, cycles=cycles), scope=host.name)
    op = w.add(
        "device",
        roofline_op(dev.compute("moe"), dev.memory(), streams=streams, stage="expert_gemm"),
        scope=owner,
    )
    w.connect(projection["launch"], cpu["work"])
    w.connect(cpu["submitted"], op["work"])
    w.connect(op["done"], projection["result"])
    return {"work": projection["work"], "done": projection["done"]}


def assemble(
    nodes,
    *,
    fabric,
    placement,
    top_k,
    batches,
    flops_per_token,
    weight_bytes,
    hot=(),
    streams=1,
    changes=(),
    submit_cycles=None,
    projection=None,
):
    """Choose topology, costs, traffic attribution and synchronization in this file."""
    w = Workspace(
        metadata={
            "assumptions": [
                "Synthetic hardware and costs",
                "One MoE layer per batch",
                "Full barriers",
                "Transfer charged to expert rank",
            ]
        },
        stages=["dispatch", "submit", "expert_gemm", "combine"],
        overlap=[["dispatch", "combine"], "expert_gemm"],
    )
    machines = [w.add(f"n{i}", node(spec)) for i, spec in enumerate(nodes)]
    devices = [dev for m in machines for dev in m.devices]
    owners = [m for m in machines for _ in m.devices]
    shared = w.flow("fabric", "B/ns", fabric)
    ranks = len(devices)

    router = w.add("router", topk_router(ranks=ranks, placement=placement, top_k=top_k, hot=hot))
    dispatched = w.add("dispatch", exchange("dispatch", router["routed"], owners, shared))

    computed = w.add("expert_gemm", barrier("expert_gemm", ranks), scope="control")
    for rank, dev in enumerate(devices):
        params = dict(rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes)
        if projection is not None:
            stage = projection(rank, dev)
        elif submit_cycles and rank in submit_cycles:
            stage = submitted_expert(dev, owners[rank].host, submit_cycles[rank], streams, **params)
        else:
            stage = expert_stage(dev.compute("moe"), dev.memory(), streams=streams, **params)
        worker = w.add(f"gpu{rank}", stage)
        w.connect(dispatched, worker["work"])
        w.connect(worker["done"], computed["ack"])

    combined = w.add("combine", exchange("combine", computed["ready"], owners, shared))
    w.connect(combined, router["done"])
    for batch in batches:
        w.send(batch.at_ns, router["arrive"], batch.payload())

    links = {link.name: link for node in machines for link in (node.tx, node.rx, node.local)}
    links[shared.name] = shared
    controls = {}
    for t, name, rate in changes:
        if name not in controls:
            controls[name] = w.add(f"fault{len(controls)}", rate_control(links[name]))
        w.send(t, controls[name]["capacity"], rate)
    return w.compile()


def build(case):
    if case not in CASES:
        raise ValueError("unknown scenario")
    gpu_spec = GPU(compute=100_000, memory=3_000)
    machine_spec = NodeSpec(devices=(gpu_spec, gpu_spec), local=400, tx=50, rx=50, host=4)
    batches = [TokenBatch("b0", (64, 64, 64, 64), 4096)]
    if case == "burst":
        batches.extend(
            [
                TokenBatch("b1", (8, 4, 2, 1), 4096, at_ns=500),
                TokenBatch("b2", (16, 0, 16, 0), 4096, at_ns=500),
            ]
        )
    return assemble(
        [machine_spec, machine_spec],
        fabric=80,
        placement=(0, 1, 2, 3, 0, 1, 2, 3),
        top_k=2,
        batches=batches,
        flops_per_token=4_000_000,
        weight_bytes=8_000_000,
        hot=(2, 6) if case in ("hot", "degraded", "thread") else (),
        streams=2,
        changes=[(2000, "n1/rx", 10)] if case == "degraded" else [],
        submit_cycles={2: 8000} if case == "thread" else {},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--save-model", type=Path)
    args = parser.parse_args()
    if args.save_model and not args.case:
        parser.error("choose --case to save one model")
    for case in [args.case] if args.case else CASES:
        model = build(case)
        report = replay(model)
        if args.save_model:
            model.save(args.save_model)
        for name, batch in report["actor_reports"]["router"]["batches"].items():
            print(
                case,
                name,
                "assignments by rank",
                batch["tokens_by_rank"],
                "latency (ns)",
                round(float(batch["latency_ns"]), 2),
            )


if __name__ == "__main__":
    main()
