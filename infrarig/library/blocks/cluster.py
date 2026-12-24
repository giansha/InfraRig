"""Network and cluster level block builders (fault injection, rate control, colocation QoS)."""

from infrarig.library.workspace import Block


def rate_control(link):
    """Build a ``rate_control@1`` actor updating a bound ``flow`` capacity [B/ns] mid-simulation.

    Receives non-negative integer capacities on external port ``capacity`` (``0`` stalls in-flight
    transfers immediately via ``FlowNetwork.set_capacity``). See ``infrarig.components.comm.collective.control``.
    """
    return Block("rate_control@1", bind={"link": link}, controls=(link,))


def qos_controller(
    link,
    *,
    source_id,
    metric_key,
    interval_ns,
    horizon_ns,
    nominal_capacity,
    min_capacity=0,
    high_watermark,
    low_watermark,
    suppress_bps=5000,
    restore_bps=2500,
    stage="qos_ctrl",
):
    """Build a ``qos_controller@1`` delayed-telemetry closed-loop BE suppression controller.

    Reads ``view.read(source_id, metric_key)`` every ``interval_ns`` up to ``horizon_ns`` and
    throttles/restores bound ``link`` via ``SetCapacity`` with hysteresis. Full equations live
    in ``infrarig.components.comm.cluster_control.qos_controller``.
    """
    return Block(
        "qos_controller@1",
        dict(
            source_id=source_id,
            metric_key=metric_key,
            interval_ns=interval_ns,
            horizon_ns=horizon_ns,
            nominal_capacity=nominal_capacity,
            min_capacity=min_capacity,
            high_watermark=high_watermark,
            low_watermark=low_watermark,
            suppress_bps=suppress_bps,
            restore_bps=restore_bps,
            stage=stage,
        ),
        {"link": link},
        controls=(link,),
        sources=(source_id,),
    )


def fault_profile(link, *, schedule, stage="fault_profile"):
    """Build a ``fault_profile@1`` time-series resource degradation/outage/recovery injector.

    Applies strictly increasing ``[[at_ns, capacity], ...]`` updates to bound ``link`` via
    ``SetCapacity`` after external ``arm``. See ``infrarig.components.comm.cluster_control.fault_profile``.
    """
    return Block(
        "fault_profile@1",
        dict(schedule=[list(pair) for pair in schedule], stage=stage),
        {"link": link},
        controls=(link,),
    )
