"""Communication and collective level block builders."""

from infrarig.library.workspace import Block


def topk_router(*, ranks, placement, top_k, hot=()):
    """Build a ``topk_router@1`` routing ``token_batch@1`` into rank traffic matrices in ``0`` ns.

    Uses explicit token scores if supplied, else deterministic cyclic placement prioritizing ``hot``.
    Full rules and omissions live in ``infrarig.components.comm.routing.route``.
    """
    return Block("topk_router@1", dict(ranks=ranks, placement=placement, top_k=top_k, hot=hot))


def barrier(phase, ranks):
    """Build a ``barrier@1`` batch synchronization gate across ``ranks`` (``ranks^2`` comm acks or ``ranks`` compute acks).

    See ``infrarig.components.comm.collective.barrier``.
    """
    return Block("barrier@1", dict(phase=phase, ranks=ranks))


def loopback(phase, src, dst):
    """Build a zero-cost same-rank ``loopback@1`` path for ``src == dst`` cells of ``routed_plan@1``.

    See ``infrarig.components.comm.collective.path``.
    """
    return Block("loopback@1", dict(phase=phase, src=src, dst=dst))


def p2p_link(phase, src, dst, *, link):
    """Build a single-hop ``p2p_link@1`` transfer over shared ``link`` [B/ns] on ``routed_plan@1``.

    See ``infrarig.components.comm.collective.path``.
    """
    return Block("p2p_link@1", dict(phase=phase, src=src, dst=dst), {"link": link})


def rdma_path(phase, src, dst, *, tx, fabric, rx):
    """Build a coupled 3-hop ``rdma_path@1`` across ``(tx, fabric, rx)`` [B/ns] without SM contention.

    See ``infrarig.components.comm.collective.path``.
    """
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
    """Build an ``all_reduce@1`` collective flow: ``alpha_ns + S * gamma(N, algo) / (eta(S) * C_link)``.

    ``gamma`` is ``0`` (``ranks=1``), ``2*(N-1)/N`` (``ring``), ``2`` (``tree``), or ``1`` (``flat``).
    Full Hockney equations, references, and omissions live in ``infrarig.components.comm.comm_ops._build_all_reduce``.
    """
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
    """Build an ``all_reduce_compute@1`` contending simultaneously on ``link`` [B/ns] and ``compute`` [FLOP/ns].

    Couples ``compute_flops_per_byte`` onto transmitted effective bytes to model SM contention (TBO/DBO).
    Full model lives in ``infrarig.components.comm.comm_ops._build_all_reduce``.
    """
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
    """Build a ``rdma_compute_path@1`` coupled 3-hop path with optional ``alpha_ns`` and SM contention.

    Full joint-bottleneck model and omissions live in ``infrarig.components.comm.comm_ops.rdma_compute_path``.
    """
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
    """Build a ``kv_transfer@1`` 3-hop RDMA transfer holding destination ``kv_pool`` leases until completion.

    Full backpressure model and omissions live in ``infrarig.components.comm.comm_ops.kv_transfer``.
    """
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
    max_rate=None,
    max_inflight_bytes=0,
    link_latency_ns=0,
    flow_weight=1,
    streams=1,
    stage="h2d_transfer",
):
    """Build a ``batch_transfer_op@1`` step-level link transfer contending with cache/other DMA flows.

    Transfers ``fixed_bytes + bytes_per_token * T + bytes_per_seq * active_seqs`` after optional
    ``alpha_ns`` startup latency, with optional ``max_rate`` / Little's Law in-flight bandwidth
    ceiling and ``flow_weight`` link priority. Default-valued optional fields are omitted to
    preserve frozen Model JSON hashes. Full model lives in
    ``infrarig.components.comm.batch_transfer.batch_transfer_op``.
    """
    params = dict(
        fixed_bytes=fixed_bytes,
        bytes_per_token=bytes_per_token,
        bytes_per_seq=bytes_per_seq,
        token_mode=token_mode,
        alpha_ns=alpha_ns,
        streams=streams,
        stage=stage,
    )
    if max_rate is not None:
        params["max_rate"] = max_rate
    if type(max_inflight_bytes) is bool or max_inflight_bytes != 0:
        params["max_inflight_bytes"] = max_inflight_bytes
    if type(link_latency_ns) is bool or link_latency_ns != 0:
        params["link_latency_ns"] = link_latency_ns
    if type(flow_weight) is bool or flow_weight != 1:
        params["flow_weight"] = flow_weight
    return Block(
        "batch_transfer_op@1",
        params,
        {"link": link},
    )


def hier_collective(
    intra_link,
    inter_link,
    *,
    collective="all_reduce",
    intra_ranks=8,
    inter_ranks=2,
    chunks=1,
    alpha_intra_ns=0,
    alpha_inter_ns=0,
    bw_curve_intra=(),
    bw_curve_inter=(),
    stage="hier_collective",
):
    """Build a 2D ``hier_collective@1`` over ``intra_link`` and ``inter_link`` [B/ns] with chunk pipelining.

    Implements ASTRA-sim v2.0 2D collective decomposition (``all_reduce`` RS->AR->AG,
    ``reduce_scatter``, ``all_gather``, ``all_to_all``) with deadlock-free separate phase lanes
    and piecewise link efficiency curves. See ``infrarig.components.comm.hier_collective.hier_collective``.
    """
    return Block(
        "hier_collective@1",
        dict(
            collective=collective,
            intra_ranks=intra_ranks,
            inter_ranks=inter_ranks,
            chunks=chunks,
            alpha_intra_ns=alpha_intra_ns,
            alpha_inter_ns=alpha_inter_ns,
            bw_curve_intra=[list(pair) for pair in bw_curve_intra],
            bw_curve_inter=[list(pair) for pair in bw_curve_inter],
            stage=stage,
        ),
        {"intra_link": intra_link, "inter_link": inter_link},
    )
