"""Thread and execution-stream level block builders."""

from infragym.library.workspace import Block


def host_thread(host, *, cycles):
    return Block("host_thread@1", dict(cycles=cycles), {"host": host})


def launch_overhead_op(
    *,
    kernels_per_step,
    eager_per_kernel_ns=5_000,
    graph_replay_ns=2_000,
    graph_max_tokens=0,
    graph_prefill=False,
    fixed_host_ns=0,
    stage="launch",
):
    return Block(
        "launch_overhead_op@1",
        dict(
            kernels_per_step=kernels_per_step,
            eager_per_kernel_ns=eager_per_kernel_ns,
            graph_replay_ns=graph_replay_ns,
            graph_max_tokens=graph_max_tokens,
            graph_prefill=graph_prefill,
            fixed_host_ns=fixed_host_ns,
            stage=stage,
        ),
    )
