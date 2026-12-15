"""Individual block templates. Connections, placement, paths and policies are caller choices."""

from .workspace import Block


def operator_source():
    return Block("operator_source@1")


def host_thread(host, *, cycles):
    return Block("host_thread@1", dict(cycles=cycles), {"host": host})


def roofline_op(sm, hbm, *, streams=1, stage="compute"):
    return Block("roofline_op@1", dict(streams=streams, stage=stage), {"sm": sm, "hbm": hbm})


def expert_stage(sm, hbm, *, rank, flops_per_token, weight_bytes, streams=1):
    return Block(
        "expert_stage@1",
        dict(
            rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes, streams=streams
        ),
        {"sm": sm, "hbm": hbm},
    )


def expert_work(*, rank, flops_per_token, weight_bytes):
    return Block(
        "expert_work@1", dict(rank=rank, flops_per_token=flops_per_token, weight_bytes=weight_bytes)
    )


def topk_router(*, ranks, placement, top_k, hot=()):
    return Block("topk_router@1", dict(ranks=ranks, placement=placement, top_k=top_k, hot=hot))


def barrier(phase, ranks):
    return Block("barrier@1", dict(phase=phase, ranks=ranks))


def loopback(phase, src, dst):
    return Block("loopback@1", dict(phase=phase, src=src, dst=dst))


def p2p_link(phase, src, dst, *, link):
    return Block("p2p_link@1", dict(phase=phase, src=src, dst=dst), {"link": link})


def rdma_path(phase, src, dst, *, tx, fabric, rx):
    return Block(
        "rdma_path@1", dict(phase=phase, src=src, dst=dst), {"tx": tx, "fabric": fabric, "rx": rx}
    )


def rate_control(link):
    return Block("rate_control@1", bind={"link": link}, controls=(link,))
