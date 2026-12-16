"""Communication and collective level block builders."""

from infragym.library.workspace import Block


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


def all_reduce(
    link,
    *,
    ranks,
    algo="ring",
    alpha_ns=0,
    bw_curve=(),
    stage="all_reduce",
):
    return Block(
        "all_reduce@1",
        dict(
            ranks=ranks,
            algo=algo,
            alpha_ns=alpha_ns,
            bw_curve=[list(pair) for pair in bw_curve],
            stage=stage,
        ),
        {"link": link},
    )


def all_reduce_compute(
    link,
    compute,
    *,
    ranks,
    compute_flops_per_byte,
    algo="ring",
    alpha_ns=0,
    bw_curve=(),
    stage="all_reduce",
):
    return Block(
        "all_reduce_compute@1",
        dict(
            ranks=ranks,
            algo=algo,
            alpha_ns=alpha_ns,
            bw_curve=[list(pair) for pair in bw_curve],
            stage=stage,
            compute_flops_per_byte=compute_flops_per_byte,
        ),
        {"link": link, "compute": compute},
    )


def rdma_compute_path(
    phase,
    src,
    dst,
    *,
    tx,
    fabric,
    rx,
    compute,
    alpha_ns=0,
    compute_flops_per_byte=0,
):
    return Block(
        "rdma_compute_path@1",
        dict(
            src=src,
            dst=dst,
            phase=phase,
            alpha_ns=alpha_ns,
            compute_flops_per_byte=compute_flops_per_byte,
        ),
        {"tx": tx, "fabric": fabric, "rx": rx, "compute": compute},
    )


def kv_transfer(
    *,
    tx,
    fabric,
    rx,
    kv_pool,
    bytes_per_page,
    alpha_ns=0,
    stage="kv_transfer",
):
    return Block(
        "kv_transfer@1",
        dict(bytes_per_page=bytes_per_page, alpha_ns=alpha_ns, stage=stage),
        {"tx": tx, "fabric": fabric, "rx": rx, "kv_pool": kv_pool},
    )


def batch_transfer_op(
    link,
    *,
    fixed_bytes=0,
    bytes_per_token=0,
    bytes_per_seq=0,
    token_mode="all",
    alpha_ns=0,
    streams=1,
    stage="h2d_transfer",
):
    return Block(
        "batch_transfer_op@1",
        dict(
            fixed_bytes=fixed_bytes,
            bytes_per_token=bytes_per_token,
            bytes_per_seq=bytes_per_seq,
            token_mode=token_mode,
            alpha_ns=alpha_ns,
            streams=streams,
            stage=stage,
        ),
        {"link": link},
    )
