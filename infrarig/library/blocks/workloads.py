"""Configurable open-loop, closed-loop, and driver workload block builders."""

from infrarig.library.workspace import Block


def operator_source():
    """Build an ``operator_source@1`` external ``operator_work@1`` trace driver and collector.

    See ``infrarig.components.execution.host.source`` and ``MODEL_LIBRARY.md``.
    """
    return Block("operator_source@1")


def request_source(*, ingress_ns_per_token=0):
    """Build a ``request_source@1`` external trace driver computing TTFT, latency, and SLO timeouts.

    Optional ``ingress_ns_per_token`` (> 0) delays emitting each arrived request by
    ``prompt_tokens * ingress_ns_per_token`` ns to model client-side tokenization or JSON
    deserialization separately from engine compute. When ``0`` (default), ``params`` stays empty
    for exact backward compatibility. See ``infrarig.components.workloads.sources.request_source``
    and ``MODEL_LIBRARY.md``.
    """
    params = (
        {"ingress_ns_per_token": ingress_ns_per_token}
        if (type(ingress_ns_per_token) is bool or ingress_ns_per_token != 0)
        else {}
    )
    return Block("request_source@1", params)


def open_workload(
    *,
    mode="constant",
    profiles,
    count=0,
    interval_ns=100,
    phases=(),
    prefix_pool=(),
    seed=0,
):
    """Build an ``open_workload@1`` generator for constant, quantized Poisson, or tidal arrivals.

    ``profiles`` entries follow ``[weight>=1, prompt_tokens>=1, max_new>=1, kv_bytes>=1, slo_ns>=0]``;
    ``phases`` entries follow ``[start_ns>=0, interval_ns>=1, count>=1]``. Full statistical model and
    omissions live in ``infrarig.components.workloads.sources.open_workload``.
    """
    return Block(
        "open_workload@1",
        dict(
            mode=mode,
            seed=seed,
            count=count,
            interval_ns=interval_ns,
            phases=[list(row) for row in phases],
            profiles=[list(row) for row in profiles],
            prefix_pool=list(prefix_pool),
        ),
    )


def closed_loop_source(
    *,
    accumulate_context=True,
    max_context_tokens=0,
    think_jitter_ns=0,
    seed=0,
    stage="think",
):
    """Build a ``closed_loop_source@1`` multi-turn session driver with context clamping & jittered think times.

    External ``session@1`` inputs specify ``[session_id, turns, base_prompt, new_per_turn, max_new,
    think_ns, prefix_key, kv_bytes, slo_ns]``. Full closed-loop model, references, and omissions live in
    ``infrarig.components.workloads.sources.closed_loop_source``.
    """
    return Block(
        "closed_loop_source@1",
        dict(
            accumulate_context=accumulate_context,
            max_context_tokens=max_context_tokens,
            think_jitter_ns=think_jitter_ns,
            seed=seed,
            stage=stage,
        ),
    )


def cache_driver():
    """Build a ``cache_driver@1`` external workload driver and result recorder for cache blocks.

    See ``infrarig.components.device.tiered_cache.cache_driver``.
    """
    return Block("cache_driver@1")


def comm_driver():
    """Build a ``comm_driver@1`` external workload driver for ``all_reduce*`` and ``kv_transfer``.

    See ``infrarig.components.comm.comm_ops.comm_driver``.
    """
    return Block("comm_driver@1")


def migration_driver():
    """Build a ``migration_driver@1`` external workload driver for ``live_kv_migrator@1``.

    See ``infrarig.components.workloads.drivers.migration_driver``.
    """
    return Block("migration_driver@1")
