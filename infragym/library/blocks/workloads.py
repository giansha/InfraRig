"""Configurable open-loop, closed-loop, and driver workload block builders."""

from infragym.library.workspace import Block


def operator_source():
    return Block("operator_source@1")


def request_source():
    return Block("request_source@1")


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
    return Block("cache_driver@1")


def comm_driver():
    return Block("comm_driver@1")
