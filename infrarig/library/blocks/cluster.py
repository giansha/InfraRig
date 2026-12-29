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
    ``SetCapacity`` after external ``arm``. See ``infrarig.components.cluster.control.fault_profile``.
    """
    return Block(
        "fault_profile@1",
        dict(schedule=[list(pair) for pair in schedule], stage=stage),
        {"link": link},
        controls=(link,),
    )


def qos_escalation_controller(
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
    stage="qos_esc",
    escalate_after_ticks=3,
    escalate_cooldown_ticks=2,
    migration_plan=(),
):
    """Build a ``qos_escalation_controller@1`` pairing BE throttling with cooldown-gated migration.

    See ``infrarig.components.cluster.control.qos_escalation_controller``.
    """
    return Block(
        "qos_escalation_controller@1",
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
            escalate_after_ticks=escalate_after_ticks,
            escalate_cooldown_ticks=escalate_cooldown_ticks,
            migration_plan=[list(item) for item in migration_plan],
        ),
        {"link": link},
        controls=(link,),
        sources=(source_id,),
    )


def live_kv_migrator(
    src_pool,
    dst_pool,
    *,
    link=None,
    tx=None,
    fabric=None,
    rx=None,
    page_size=16,
    src_step_ns,
    max_precopy_rounds=3,
    stop_copy_threshold_pages=2,
    alpha_ns=0,
    stage2_alpha_ns=0,
    src_on_busy="WAIT",
    dst_on_busy="WAIT",
    abort_timeout_ns=0,
    flow_weight=1,
    stage="kv_migrate",
):
    """Build a ``live_kv_migrator@1`` two-stage append-only live KV migrator.

    Pass either a single shared ``link`` (bound to ``tx=fabric=rx=link``) or explicit 3-hop
    ``(tx, fabric, rx)``. See ``infrarig.components.cluster.live_migration.live_kv_migrator``.
    """
    if link is not None:
        if any(hop is not None for hop in (tx, fabric, rx)):
            raise ValueError("pass either link=... or explicit tx/fabric/rx, not both")
        tx = fabric = rx = link
    elif any(hop is None for hop in (tx, fabric, rx)):
        raise ValueError("live_kv_migrator requires link=... or all of tx, fabric, rx")

    if not isinstance(flow_weight, (int, str)) or isinstance(flow_weight, bool):
        fw_param = str(flow_weight)
    else:
        fw_param = flow_weight

    return Block(
        "live_kv_migrator@1",
        dict(
            page_size=page_size,
            src_step_ns=src_step_ns,
            max_precopy_rounds=max_precopy_rounds,
            stop_copy_threshold_pages=stop_copy_threshold_pages,
            alpha_ns=alpha_ns,
            stage2_alpha_ns=stage2_alpha_ns,
            src_on_busy=src_on_busy,
            dst_on_busy=dst_on_busy,
            abort_timeout_ns=abort_timeout_ns,
            flow_weight=fw_param,
            stage=stage,
        ),
        {
            "src_pool": src_pool,
            "dst_pool": dst_pool,
            "tx": tx,
            "fabric": fabric,
            "rx": rx,
        },
    )


def pd_router(
    *,
    num_p,
    num_d,
    p_policy="least_inflight",
    d_policy="least_inflight",
    affinity_max_load_skew=2,
    d_shared_prefix_caching=False,
    page_size=16,
    d_prefix_max_tokens=0,
    d_cache_capacity_pages=0,
    ttft_slo_ns=0,
    tpot_slo_ns=0,
):
    """Build a ``pd_router@1`` disaggregated ``xPyD`` router with D-cache directory and goodput.

    Optional parameters are omitted from ``Block.params`` when at their defaults.
    See ``infrarig.components.cluster.pd_disagg.pd_router``.
    """
    params = dict(
        num_p=num_p,
        num_d=num_d,
        p_policy=p_policy,
        d_policy=d_policy,
        d_shared_prefix_caching=d_shared_prefix_caching,
    )
    if affinity_max_load_skew != 2 or type(affinity_max_load_skew) is bool:
        params["affinity_max_load_skew"] = affinity_max_load_skew
    if page_size != 16 or type(page_size) is bool:
        params["page_size"] = page_size
    if d_prefix_max_tokens != 0 or type(d_prefix_max_tokens) is bool:
        params["d_prefix_max_tokens"] = d_prefix_max_tokens
    if d_cache_capacity_pages != 0 or type(d_cache_capacity_pages) is bool:
        params["d_cache_capacity_pages"] = d_cache_capacity_pages
    if ttft_slo_ns != 0 or type(ttft_slo_ns) is bool:
        params["ttft_slo_ns"] = ttft_slo_ns
    if tpot_slo_ns != 0 or type(tpot_slo_ns) is bool:
        params["tpot_slo_ns"] = tpot_slo_ns
    return Block("pd_router@1", params)


def pd_prefill_endpoint(instance_id):
    """Build a ``pd_prefill_endpoint@1`` adapter for Prefill worker ``instance_id``."""
    return Block("pd_prefill_endpoint@1", {"instance_id": instance_id})


def pd_decode_endpoint(instance_id):
    """Build a ``pd_decode_endpoint@1`` adapter for Decode worker ``instance_id``."""
    return Block("pd_decode_endpoint@1", {"instance_id": instance_id})
