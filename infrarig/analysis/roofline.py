"""Pure-device vs system-wall Roofline headroom decomposition for replay() reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

DEFAULT_OVERHEAD_STAGES: tuple[str, ...] = ("ingress", "launch", "draft_launch")
DEFAULT_CLIENT_WAIT_STAGES: tuple[str, ...] = ("think",)
DEFAULT_NON_DEVICE_SCOPES: frozenset[str] = frozenset({"client", "host"})


def _as_fraction(value: Any) -> Fraction:
    if isinstance(value, Fraction):
        return value
    if type(value) is int:
        return Fraction(value)
    if isinstance(value, (float, str)):
        return Fraction(str(value))
    raise ValueError(f"expected numeric nanosecond value, got {value!r}")


@dataclass(frozen=True)
class RooflineGap:
    """Decoupled pure-device Roofline ceiling vs host/launch overhead and end-to-end wall report.

    Mathematical Model:
        Given ``baseline_report`` and ``roofline_report`` from ``replay()``, let ``S_dev`` be
        the selected accelerator scopes (explicit ``device_scopes`` or all scopes in ``by_scope``
        excluding ``{'client', 'host'}``), ``E_oh`` the non-silicon overhead stages (default
        ``{'ingress', 'launch', 'draft_launch'}``), and ``E_wait`` client idle/think stages
        (default ``{'think'}``):

            T_ops_base  = sum_{s in S_dev, k not in E_oh U E_wait} sum_ns_base[s][k]
            T_ops_roof  = sum_{s in S_dev, k not in E_oh U E_wait} sum_ns_roof[s][k]
            T_oh_base   = sum_{k in E_oh} global_sum_ns_base[k]
            T_wait_base = sum_{k in E_wait} global_sum_ns_base[k]
            T_active    = max(0, simulation_end_ns_base - T_wait_base)

        Derives two distinct, unpolluted efficiency metrics:
        - ``operator_efficiency_pct = 100 * T_ops_roof / T_ops_base`` (pure accelerator operator
          utilization vs 100% MFU/MBU silicon roofline, unaffected by CPU ingress, eager launch,
          or closed-loop think sleep).
        - ``active_system_efficiency_pct = 100 * T_ops_roof / T_active`` (ratio of pure silicon
          operator roofline to active end-to-end wall time excluding client think wait).

        Per-stage headroom records ``headroom_ns = baseline_ns - roofline_ns`` for each stage in
        ``S_dev`` plus explicitly tracked overhead stages.

    Reference(s):
        Williams et al., "Roofline: An Insightful Visual Performance Model" (CACM 2009);
        InfraRig ``WORKSPACE.md`` three-tier Roofline & end-to-end accounting conventions.

    Applicability:
        Single- or multi-accelerator serving comparisons pairing a prior/calibrated model against
        an ``EfficiencySpec.roofline()`` (+ optional ``ideal_launch=True``) upper-bound run.

    Simplifications & Omissions:
        - Sums per-stage ``sum_ns`` inside ``device_scopes``; when multiple independent device
          scopes run concurrently in parallel (e.g. DP/TP/PP), ``device_ops_ns`` reflects aggregate
          accelerator-time across ``S_dev`` while ``active_wall_ns`` reflects wall-clock duration.
        - Relies on stage naming conventions (``E_oh``, ``E_wait``) and scope naming unless
          explicitly overridden via ``device_scopes``, ``overhead_stages``, and ``wait_stages``.
    """

    device_scopes: tuple[str, ...]
    baseline_wall_ns: Fraction
    roofline_wall_ns: Fraction
    baseline_active_wall_ns: Fraction
    baseline_device_ops_ns: Fraction
    roofline_device_ops_ns: Fraction
    baseline_overhead_ns: Fraction
    baseline_client_wait_ns: Fraction
    operator_headroom_ns: Fraction
    active_system_headroom_ns: Fraction
    operator_efficiency_pct: float
    active_system_efficiency_pct: float
    overhead_breakdown_ns: dict[str, Fraction]
    stage_headroom_ns: dict[str, dict[str, Fraction]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize gap breakdown into JSON-compatible numeric floats (milliseconds + ns)."""
        return {
            "device_scopes": list(self.device_scopes),
            "baseline_wall_ns": float(self.baseline_wall_ns),
            "roofline_wall_ns": float(self.roofline_wall_ns),
            "baseline_active_wall_ns": float(self.baseline_active_wall_ns),
            "baseline_device_ops_ns": float(self.baseline_device_ops_ns),
            "roofline_device_ops_ns": float(self.roofline_device_ops_ns),
            "baseline_overhead_ns": float(self.baseline_overhead_ns),
            "baseline_client_wait_ns": float(self.baseline_client_wait_ns),
            "operator_headroom_ns": float(self.operator_headroom_ns),
            "active_system_headroom_ns": float(self.active_system_headroom_ns),
            "operator_efficiency_pct": self.operator_efficiency_pct,
            "active_system_efficiency_pct": self.active_system_efficiency_pct,
            "overhead_breakdown_ns": {k: float(v) for k, v in self.overhead_breakdown_ns.items()},
            "stage_headroom_ns": {
                k: {mk: float(mv) for mk, mv in v.items()}
                for k, v in self.stage_headroom_ns.items()
            },
        }


def roofline_gap(
    baseline_report: Mapping[str, Any],
    roofline_report: Mapping[str, Any],
    *,
    device_scopes: Sequence[str] | None = None,
    overhead_stages: Sequence[str] = DEFAULT_OVERHEAD_STAGES,
    wait_stages: Sequence[str] = DEFAULT_CLIENT_WAIT_STAGES,
) -> RooflineGap:
    """Compare a baseline ``replay()`` report against a 100%-MFU/MBU Roofline ``replay()`` report.

    Mathematical Model:
        See ``RooflineGap`` for exact scope/stage partitioning, pure-silicon vs active-system
        efficiency definitions, and per-stage headroom calculation.
    """
    base_by_scope = baseline_report.get("by_scope", {})
    roof_by_scope = roofline_report.get("by_scope", {})
    if device_scopes is None:
        all_scopes = sorted(set(base_by_scope.keys()) | set(roof_by_scope.keys()))
        selected = tuple(s for s in all_scopes if s not in DEFAULT_NON_DEVICE_SCOPES)
        if not selected:
            selected = tuple(all_scopes)
    else:
        selected = tuple(device_scopes)

    oh_set = set(overhead_stages)
    wait_set = set(wait_stages)
    excluded = oh_set | wait_set

    base_ops_by_stage: dict[str, Fraction] = {}
    roof_ops_by_stage: dict[str, Fraction] = {}
    for scope in selected:
        for stage, raw_ns in base_by_scope.get(scope, {}).get("sum_ns", {}).items():
            if stage in excluded:
                continue
            val = _as_fraction(raw_ns)
            if val > 0:
                base_ops_by_stage[stage] = base_ops_by_stage.get(stage, Fraction(0)) + val
        for stage, raw_ns in roof_by_scope.get(scope, {}).get("sum_ns", {}).items():
            if stage in excluded:
                continue
            val = _as_fraction(raw_ns)
            if val > 0:
                roof_ops_by_stage[stage] = roof_ops_by_stage.get(stage, Fraction(0)) + val

    base_dev_ops = sum(base_ops_by_stage.values(), Fraction(0))
    roof_dev_ops = sum(roof_ops_by_stage.values(), Fraction(0))

    base_global_sum = baseline_report.get("global", {}).get("sum_ns", {})
    overhead_breakdown: dict[str, Fraction] = {}
    for stage in overhead_stages:
        if stage in base_global_sum:
            val = _as_fraction(base_global_sum[stage])
            if val > 0:
                overhead_breakdown[stage] = val
    base_oh = sum(overhead_breakdown.values(), Fraction(0))

    base_wait = Fraction(0)
    for stage in wait_stages:
        if stage in base_global_sum:
            base_wait += _as_fraction(base_global_sum[stage])

    base_wall = _as_fraction(baseline_report["simulation_end_ns"])
    roof_wall = _as_fraction(roofline_report["simulation_end_ns"])
    base_active_wall = max(Fraction(0), base_wall - base_wait)

    op_headroom = base_dev_ops - roof_dev_ops
    sys_headroom = base_active_wall - roof_dev_ops
    op_eff = round(float(100 * roof_dev_ops / base_dev_ops), 2) if base_dev_ops > 0 else 100.0
    sys_eff = (
        round(float(100 * roof_dev_ops / base_active_wall), 2) if base_active_wall > 0 else 100.0
    )

    all_op_stages = sorted(
        set(base_ops_by_stage.keys()) | set(roof_ops_by_stage.keys()),
        key=lambda k: (
            -(base_ops_by_stage.get(k, Fraction(0)) - roof_ops_by_stage.get(k, Fraction(0)))
        ),
    )
    stage_headroom: dict[str, dict[str, Fraction]] = {}
    for stg in all_op_stages:
        b = base_ops_by_stage.get(stg, Fraction(0))
        r = roof_ops_by_stage.get(stg, Fraction(0))
        stage_headroom[stg] = {
            "baseline_ns": b,
            "roofline_ns": r,
            "headroom_ns": b - r,
        }

    return RooflineGap(
        device_scopes=selected,
        baseline_wall_ns=base_wall,
        roofline_wall_ns=roof_wall,
        baseline_active_wall_ns=base_active_wall,
        baseline_device_ops_ns=base_dev_ops,
        roofline_device_ops_ns=roof_dev_ops,
        baseline_overhead_ns=base_oh,
        baseline_client_wait_ns=base_wait,
        operator_headroom_ns=op_headroom,
        active_system_headroom_ns=sys_headroom,
        operator_efficiency_pct=op_eff,
        active_system_efficiency_pct=sys_eff,
        overhead_breakdown_ns=overhead_breakdown,
        stage_headroom_ns=stage_headroom,
    )
