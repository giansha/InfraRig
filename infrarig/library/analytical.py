"""Workspace entry point for materialized device plans.

Mathematical Model:
    Divide device compute rates by N homogeneous domains. Preserve shared
    tier/copy capacities once per physical service. See device.geometry.
Reference(s):
    ARCHITECTURE_V02A.md sections 2-5 and DeviceSpec.compute_specs.
Applicability:
    Explicit signature-to-rate mappings on homogeneous devices.
Simplifications & Omissions:
    No implicit mapping from storage precision or cross-engine contention.
"""

from fractions import Fraction

from infrarig.components.device.geometry import HardwareSpec
from infrarig.components.device.plans import (
    ComputeSignature,
    ExecutionPlan,
    KernelCost,
    seconds_to_ns,
    number,
    quantity,
    integer,
)
from infrarig.components.device.residency import resource_layout
from .subcore import StaticLoopSummary, parse_sass_loop, subcore_analytical
from .workspace import subsystem, Block

__all__ = [
    "HardwareSpec",
    "ComputeSignature",
    "ExecutionPlan",
    "KernelCost",
    "StaticLoopSummary",
    "parse_sass_loop",
    "subcore_analytical",
    "seconds_to_ns",
    "execution_device",
    "routed_device",
    "from_device",
]


def from_device(device, *, domains, space, signatures, granularity=None):
    """Project a DeviceSpec into domains, requiring an explicit rate key per signature."""
    integer(domains)
    units = device.compute_specs
    local = {k: Fraction(v.base_rate, domains) for k, v in units.items()}
    shared = {k: v.bandwidth for k, v in device.memory_specs.items()}
    if device.copy_specs.keys() & shared.keys():
        raise ValueError("conflicting copy and memory roles")
    peaks = {}
    for sig, key in signatures.items():
        if sig.engine not in units:
            raise ValueError("unknown engine")
        peaks[sig] = Fraction(units[sig.engine].rate_for(key, fallback=False), domains)
    return HardwareSpec(
        domains,
        space,
        local,
        shared | dict(device.copy_specs),
        peaks,
        granularity or {},
        source=device.arch_family,
    )


@subsystem
def execution_device(
    w, hardware, plans, *, policy="backfill", latency_multiplier=None, shared=None
):
    """Mount a materialized device. Submit plan keys, cancel keys or limit rates in units/ns.

    See components.device.residency for placement and lifecycle semantics.
    Supply existing shared handles to contend with other workspace components.
    """
    shared = shared or {}
    if shared.keys() - hardware.shared.keys():
        raise ValueError("undeclared shared binding")
    params = dict(
        hardware=hardware.record(),
        plans=[p.record() for p in plans],
        policy=policy,
        latency_multiplier=None
        if latency_multiplier is None
        else number(quantity(latency_multiplier)),
    )
    return _mount(w, hardware, params, shared, "execution_device@1")


@subsystem
def routed_device(w, hardware, rank, projections, *, shared=None):
    """Bind batch id -> (hidden bytes, plan). See components.device.routed for exact coverage."""
    shared = shared or {}
    if shared.keys() - hardware.shared.keys():
        raise ValueError("undeclared shared binding")
    params = dict(
        hardware=hardware.record(),
        plans=[p.record() for _, p in projections.values()],
        policy="backfill",
        latency_multiplier=None,
    )
    coverage = [
        [batch, p.key, width, [[m["expert"], m["m"]] for m in p.details["products"]]]
        for batch, (width, p) in projections.items()
    ]
    return _mount(w, hardware, params, shared, "routed_device@1", rank=rank, coverage=coverage)


def _mount(w, hardware, params, shared, kind, **extra):
    bind = {}
    controls = []
    for role, (resource_kind, unit, cap) in resource_layout(params).items():
        if resource_kind == "flow":
            bind[role] = shared.get(role) or w.flow(role, unit, number(cap))
            controls.append(bind[role])
        else:
            bind[role] = w.pool(role, unit, cap)
    return w.add(
        "scheduler",
        Block(kind, params | extra, bind, controls=tuple(controls)),
        scope=f"gpu{extra['rank']}" if "rank" in extra else None,
    )
