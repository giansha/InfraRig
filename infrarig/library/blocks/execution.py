"""Thread and execution-stream level block builders."""

from infrarig.library.workspace import Block


def host_thread(host, *, cycles):
    """Build a single-lane FIFO ``host_thread@1`` consuming ``cycles`` per job on ``host`` [cycle/ns].

    Mathematical model and omitted context-switch terms are documented in
    ``infrarig.components.execution.host.thread`` and ``MODEL_LIBRARY.md``.
    """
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
    """Build a ``request_ingress@1`` host frontend queue (``fixed_cycles + cycles_per_token * prompt``).

    Supports ``workers`` concurrent FIFO lanes with optional per-worker ceiling ``max_worker_rate``
    [cycle/ns, ``0`` unlimited] sharing aggregate ``host``. Full equations, references, and omitted
    detokenization terms live in ``infrarig.components.execution.ingress.request_ingress``.
    """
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
    """Build a ``launch_overhead_op@1`` Eager vs Device-Graph step dispatch overhead stage [ns].

    Applies ``graph_replay_ns`` when captured within ``graph_max_tokens``/``graph_max_seqs`` and
    ``graph_prefill`` rules, else ``kernels_per_step * eager_per_kernel_ns``, plus fixed host and
    phase-specific overheads. Full model details live in
    ``infrarig.components.execution.launch.launch_overhead_op``.
    """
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
