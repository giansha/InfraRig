"""Thread and execution-stream level block builders."""

from infrarig.library.workspace import Block


def host_thread(host, *, cycles):
    return Block("host_thread@1", dict(cycles=cycles), {"host": host})


def request_ingress(
    host,
    *,
    fixed_cycles=0,
    cycles_per_token=0,
    workers=1,
    max_worker_rate=0,
    stage="ingress",
):
    return Block(
        "request_ingress@1",
        dict(
            fixed_cycles=fixed_cycles,
            cycles_per_token=cycles_per_token,
            workers=workers,
            max_worker_rate=max_worker_rate,
            stage=stage,
        ),
        {"host": host},
    )


def launch_overhead_op(
    *,
    kernels_per_step,
    eager_per_kernel_ns=5_000,
    graph_replay_ns=2_000,
    graph_max_tokens=0,
    graph_max_seqs=0,
    graph_prefill=False,
    fixed_host_ns=0,
    prefill_fixed_host_ns=0,
    decode_fixed_host_ns=0,
    stage="launch",
):
    return Block(
        "launch_overhead_op@1",
        dict(
            kernels_per_step=kernels_per_step,
            eager_per_kernel_ns=eager_per_kernel_ns,
            graph_replay_ns=graph_replay_ns,
            graph_max_tokens=graph_max_tokens,
            graph_max_seqs=graph_max_seqs,
            graph_prefill=graph_prefill,
            fixed_host_ns=fixed_host_ns,
            prefill_fixed_host_ns=prefill_fixed_host_ns,
            decode_fixed_host_ns=decode_fixed_host_ns,
            stage=stage,
        ),
    )
