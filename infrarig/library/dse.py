"""Layer 2 Workspace/Model-native constrained DSE orchestrator.

Mathematical Model:
    Given a declarative design space D = (A_1 x ... x A_d) filtered by a static
    predicate where(params), Stage 0 materializes discrete Cartesian points
    (sampler="grid") or deterministic stdlib Latin Hypercube / seeded samples
    (sampler="lhs" or "seeded") and counts rejected tuples as static_pruned.

    When a Stage-1 coarse estimator coarse_builder(params, scenario) is supplied,
    let z_m(c, s) = sigma_m * y_m^{coarse}(c, s) be the signed coarse objective
    vector under direction signs sigma_m in {+1 (lower), -1 (higher)}, and let
    F_c(s) be the coarse-feasible set. A feasible candidate a conservatively
    dominates a feasible candidate b beyond relative safety margin delta >= 0
    (coarse_margin) in scenario s iff:

        forall m:  z_m(a, s) + delta * max(|z_m(a, s)|, 1e-12) < z_m(b, s).

    A candidate is pruned prior to Stage-2 exact DES ONLY if it is conservatively
    dominated in every scenario and never has coarse status "unknown". Near-margin,
    trade-off, infeasible-unverified, and unknown-feasibility points are retained
    for exact evaluation so Stage-1 pruning preserves exact Pareto candidates up
    to the declared coarse error bound.

    Stage 2 compiles every surviving (candidate, scenario) pair into a Schema v1
    Model and memoizes replay outputs strictly by canonical model.sha256. Distinct
    parameter tuples compiling to identical Model JSON share the cached replay
    artifacts while preserving distinct candidate_id and params entries in
    evaluations. Bottleneck extraction summarizes report["by_scope"] (dominant
    busy_ns/sum_ns scope), report["global"], and actor_reports (sync_wait_ns,
    ring_backpressure_ns, peak_residents, peak_ring_occupancy) to detect both
    scope shifts and wait-regime shifts across candidates and 1D reversal scans.

    Optional SimPy dual-backend parity verification lazily imports SimPyScheduler
    when verify_simpy_sample > 0, checks exact equality on simulation_end_ns and
    extracted objectives for up to N shortlisted/frontier/cached models, and
    reports "skipped_missing_simpy" if simpy is not installed.

Reference(s):
    docs/zh/ARCHITECTURE_V03A.md (Sections 4 and 5),
    docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md,
    infrarig/analysis/dse.py (Layer 1 decision and boundary-scanning kernel), and
    infrarig/library/runner.py (replay_with_artifacts contract).

Applicability:
    Parameter sweeps over InfraRig Workspace / Schema v1 Model graphs, including
    standard catalog blocks, custom Workspace(extra=...) prototypes, and optional
    v0.2B hybrid trace replay hooks via replay_fn. Stdlib-only by default; simpy
    is imported only when verify_simpy_sample > 0.

Simplifications & Omissions:
    - Stage-1 coarse pruning safety relies on the caller-provided coarse_margin
      bounding coarse-to-exact objective error; it cannot guard against unmodeled
      discontinuities larger than coarse_margin.
    - Discrete LHS/seeded sampling deduplicates canonical parameter tuples and
      may return fewer than max_samples points when where(params) rejects most of
      the space.
    - Bottleneck attribution summarizes aggregate actor counters (sync_wait_ns,
      ring_backpressure_ns, exposed_host_ns) and scope busy_ns/sum_ns; custom
      replay_fn formats without those fields fall back to timeline duration maxima.
    - Dual-backend SimPy parity checks are skipped when a custom replay_fn is
      supplied because arbitrary replay hooks may use non-catalog registries.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    _canonical_json_key,
    _constraint_to_dict,
    _json_number,
    _json_sanitize,
    _objective_to_dict,
    _record_to_dict,
    _signed_value,
    _validate_finite_real,
    _validate_nonempty_str,
    _validate_nonneg_int,
    _validate_objectives,
    evaluate_constraints,
    scan_2d_phase_diagram,
    scan_reversal_boundaries,
    select_shortlist,
)
from infrarig.assembly import Model
from infrarig.core.schedulers import HeapScheduler

from .runner import replay_with_artifacts
from .workspace import Workspace

SamplerKind = Literal["grid", "lhs", "seeded"]
_VALID_SAMPLERS = ("grid", "lhs", "seeded")
_EPS_DENOM = 1e-12


def _id_token(value: Any) -> str:
    if isinstance(value, bool):
        return "T" if value else "F"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, Fraction):
        return f"{value.numerator}d{value.denominator}" if value.denominator != 1 else str(value.numerator)
    raw = str(value)
    cleaned = "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in raw)
    return cleaned or "val"


def _to_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, (int, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    return None


def _to_number_or_zero(value: Any) -> float:
    out = _to_float_or_none(value)
    return 0.0 if out is None else out


def _obj_numeric_equal(a: int | float | Fraction, b: int | float | Fraction) -> bool:
    if isinstance(a, (int, Fraction)) and isinstance(b, (int, Fraction)):
        return a == b
    return float(a) == float(b)


def _bn_label(bn: Mapping[str, Any] | None) -> str | None:
    if not bn:
        return None
    for key in ("id", "primary_scope", "scope", "name", "kind"):
        val = bn.get(key)
        if isinstance(val, str) and val:
            return val
    return None


@dataclass(frozen=True)
class DesignAxis:
    """Declarative discrete or continuous parameter axis for a DesignSpace."""

    name: str
    values: tuple[Any, ...] = ()
    continuous_bounds: tuple[float, float] | None = None
    unit: str = ""

    def __init__(
        self,
        name: str,
        values: Sequence[Any] = (),
        *,
        continuous_bounds: tuple[float, float] | None = None,
        unit: str = "",
    ) -> None:
        _validate_nonempty_str(name, "DesignAxis.name")
        if isinstance(values, (str, bytes)):
            raise ValueError("DesignAxis.values must be a sequence of axis values, not str/bytes")
        vals = tuple(values)
        if not isinstance(unit, str):
            raise ValueError("DesignAxis.unit must be a string")
        bounds: tuple[float, float] | None = None
        if continuous_bounds is not None:
            if len(continuous_bounds) != 2:
                raise ValueError("DesignAxis.continuous_bounds must be a (lo, hi) pair")
            lo = float(_validate_finite_real(continuous_bounds[0], f"axis[{name!r}].lo"))
            hi = float(_validate_finite_real(continuous_bounds[1], f"axis[{name!r}].hi"))
            if not (lo < hi):
                raise ValueError(
                    f"axis[{name!r}] continuous_bounds requires lo < hi, got ({lo}, {hi})"
                )
            bounds = (lo, hi)
        if not vals and bounds is None:
            raise ValueError(
                f"DesignAxis {name!r} must specify non-empty values or continuous_bounds"
            )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "continuous_bounds", bounds)
        object.__setattr__(self, "unit", unit)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "values": [_json_sanitize(v) for v in self.values],
            "continuous_bounds": (
                None if self.continuous_bounds is None else list(self.continuous_bounds)
            ),
            "unit": self.unit,
        }


class DesignSpace:
    """Declarative parameterized design space with static pruning and deterministic sampling."""

    def __init__(
        self,
        axes: Sequence[DesignAxis],
        *,
        where: Callable[[dict[str, Any]], bool] | None = None,
        sampler: SamplerKind = "grid",
        max_samples: int | None = None,
        seed: int = 0,
        reference_id: str | None = None,
    ) -> None:
        axis_tuple = tuple(axes)
        if not axis_tuple:
            raise ValueError("DesignSpace requires at least one DesignAxis")
        seen_names: set[str] = set()
        for ax in axis_tuple:
            if not isinstance(ax, DesignAxis):
                raise TypeError(f"expected DesignAxis, got {type(ax).__name__}")
            if ax.name in seen_names:
                raise ValueError(f"duplicate DesignAxis name: {ax.name!r}")
            seen_names.add(ax.name)
        if where is not None and not callable(where):
            raise TypeError("DesignSpace.where must be callable or None")
        if sampler not in _VALID_SAMPLERS:
            raise ValueError(f"sampler must be one of {_VALID_SAMPLERS}, got {sampler!r}")
        if max_samples is not None:
            _validate_nonneg_int(max_samples, "max_samples", minimum=1)
        if type(seed) is not int:
            raise ValueError(f"seed must be an int, got {type(seed).__name__}")
        if reference_id is not None:
            _validate_nonempty_str(reference_id, "reference_id")

        self.axes: tuple[DesignAxis, ...] = axis_tuple
        self.where = where
        self.sampler: SamplerKind = sampler
        self.max_samples = max_samples
        self.seed = seed
        self.reference_id = reference_id

    def _make_id(self, params: Mapping[str, Any], used_ids: set[str]) -> str:
        base = "_".join(f"{ax.name}={_id_token(params[ax.name])}" for ax in self.axes)
        cid = base
        suffix = 2
        while cid in used_ids:
            cid = f"{base}__{suffix}"
            suffix += 1
        used_ids.add(cid)
        return cid

    def _target_sample_count(self) -> int:
        if self.max_samples is not None:
            return self.max_samples
        if all(bool(ax.values) for ax in self.axes):
            return math.prod(len(ax.values) for ax in self.axes)
        raise ValueError(f"max_samples is required for continuous axes with sampler={self.sampler!r}")

    def materialize(self) -> tuple[list[tuple[str, dict[str, Any]]], int]:
        """Materialize ``(candidates, static_pruned)`` deterministically.

        Each entry in ``candidates`` is ``(candidate_id, params_dict)``.
        ``static_pruned`` counts combinations rejected by ``where(params)``.
        """
        candidates: list[tuple[str, dict[str, Any]]] = []
        used_ids: set[str] = set()
        seen_params: set[str] = set()
        static_pruned = 0

        def _try_accept(params: dict[str, Any]) -> bool:
            nonlocal static_pruned
            if self.where is not None and not bool(self.where(dict(params))):
                static_pruned += 1
                return False
            pkey = _canonical_json_key(params)
            if pkey in seen_params:
                return False
            seen_params.add(pkey)
            cid = self._make_id(params, used_ids)
            candidates.append((cid, params))
            return True

        if self.sampler == "grid":
            for ax in self.axes:
                if not ax.values:
                    raise ValueError(
                        f"axis {ax.name!r} has no discrete values for sampler='grid'"
                    )
            for combo in itertools.product(*(ax.values for ax in self.axes)):
                params = {ax.name: val for ax, val in zip(self.axes, combo)}
                if _try_accept(params) and self.max_samples is not None and len(candidates) >= self.max_samples:
                    break
            return candidates, static_pruned

        rng = random.Random(self.seed)
        target_n = self._target_sample_count()

        if self.sampler == "lhs":
            perms: list[list[int]] = []
            for _ in self.axes:
                perm = list(range(target_n))
                rng.shuffle(perm)
                perms.append(perm)
            for i in range(target_n):
                params: dict[str, Any] = {}
                for j, ax in enumerate(self.axes):
                    u = (perms[j][i] + rng.random()) / float(target_n)
                    if ax.values:
                        idx = min(len(ax.values) - 1, int(u * len(ax.values)))
                        params[ax.name] = ax.values[idx]
                    else:
                        assert ax.continuous_bounds is not None
                        lo, hi = ax.continuous_bounds
                        params[ax.name] = lo + u * (hi - lo)
                _try_accept(params)
            return candidates, static_pruned

        # sampler == "seeded"
        all_discrete = all(bool(ax.values) for ax in self.axes)
        if all_discrete:
            total_grid = math.prod(len(ax.values) for ax in self.axes)
            if total_grid <= 10_000:
                pool = list(itertools.product(*(ax.values for ax in self.axes)))
                rng.shuffle(pool)
                for combo in pool:
                    params = {ax.name: val for ax, val in zip(self.axes, combo)}
                    if _try_accept(params) and len(candidates) >= target_n:
                        break
                return candidates, static_pruned

        max_trials = max(target_n * 10, 64)
        for _ in range(max_trials):
            params = {}
            for ax in self.axes:
                if ax.values:
                    params[ax.name] = ax.values[rng.randrange(len(ax.values))]
                else:
                    assert ax.continuous_bounds is not None
                    lo, hi = ax.continuous_bounds
                    params[ax.name] = rng.uniform(lo, hi)
            if _try_accept(params) and len(candidates) >= target_n:
                break
        return candidates, static_pruned

    def to_dict(self) -> dict[str, Any]:
        return {
            "axes": [ax.to_dict() for ax in self.axes],
            "sampler": self.sampler,
            "max_samples": self.max_samples,
            "seed": self.seed,
            "reference_id": self.reference_id,
            "has_where": self.where is not None,
        }


def _aggregate_stage_sum(value: Any) -> float:
    """Sum a scalar or per-stage mapping of durations into a finite float."""
    if isinstance(value, Mapping):
        return float(sum((_to_number_or_zero(v) for v in value.values()), 0.0))
    return _to_number_or_zero(value)


def _aggregate_stage_busy(
    value: Any,
    overlap_ns: Any = 0.0,
) -> tuple[float, str | None, dict[str, float]]:
    """Aggregate a scalar or per-stage busy-time mapping with overlap deduction."""
    if isinstance(value, Mapping):
        stage_busy: dict[str, float] = {
            str(stage): _to_number_or_zero(dur)
            for stage, dur in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
        if not stage_busy:
            return 0.0, None, {}
        total = float(sum(stage_busy.values(), 0.0))
        peak = max(stage_busy.values())
        overlap = max(0.0, _to_number_or_zero(overlap_ns))
        busy = max(peak, total - overlap)
        dominant_stage = (
            min(stage_busy.items(), key=lambda item: (-item[1], item[0]))[0]
            if peak > 0.0
            else None
        )
        return busy, dominant_stage, stage_busy
    return _to_number_or_zero(value), None, {}


def extract_bottleneck(artifacts: Mapping[str, Any]) -> dict[str, Any]:
    """Extract a JSON-safe dominant bottleneck summary from replay artifacts.

    Mathematical Model:
        For each scope entry ``stats`` in ``report["by_scope"]`` (and identically
        for ``report["global"]``):

        - If ``stats["sum_ns"]`` is a per-stage mapping ``{s: d_s}`` (as emitted
          by ``infrarig.analysis.intervals.summarize_by_scope``):

              sum_agg = sum_s d_s

          otherwise ``sum_agg`` falls back to the scalar value (or ``0.0``).
        - If ``stats["busy_ns"]`` is a per-stage mapping ``{s: b_s}`` with
          ``M = max_s b_s``, ``S = sum_s b_s``, and ``O = max(0, overlap_ns)``:

              busy_agg = max(M, S - O)
              dominant_stage = argmax_s b_s   (tie-broken lexicographically; None if M <= 0)

          otherwise ``busy_agg`` uses the scalar value (or ``0.0``),
          ``dominant_stage = None``, and ``stage_busy_ns = {}``.

        Scopes are ranked deterministically by ``(busy_agg, sum_agg, scope_name)``.
        When ``by_scope`` is absent (e.g. ``hybrid_replay`` timelines), the
        longest timeline item supplies ``primary_scope`` and duration fallbacks.
        Actor wait counters sum ``sync_wait_ns``, ``ring_backpressure_ns``, and
        ``exposed_host_ns`` across ``report["actor_reports"]`` and compute:

            wait_share = (sync_wait_ns + ring_backpressure_ns)
                         / max(simulation_end_ns, global_sum_ns, global_busy_ns, 1.0)

    Reference(s):
        ``docs/zh/ARCHITECTURE_V03B.md`` §4.1,
        ``docs/zh/ARCHITECTURE_V03A.md`` §4, and
        ``infrarig/analysis/intervals.py:summarize_by_scope()`` (Klee 1D interval
        union measure and two-group overlap).

    Applicability:
        Accepts replay artifacts produced by ``replay_with_artifacts()``,
        legacy scalar ``by_scope`` / ``global`` reports, and ``hybrid_replay``
        timeline artifacts lacking ``by_scope``. Pure Python stdlib.

    Simplifications & Omissions:
        - ``max(M, S - O)`` is exact for non-overlapping stages (``O = 0``) and
          two-group overlap; with three or more mutually overlapping stage groups,
          pairwise/two-group ``overlap_ns`` provides only a lower-bounded proxy
          for the true multi-stage union measure.
        - Per-stage ``dominant_stage`` and ``stage_busy_ns`` reflect the winning
          ``primary_scope`` rather than a cross-scope global merge.
        - Temporal union durations do not distinguish partial saturation from
          full hardware utilization within an active interval.
    """
    report = artifacts["report"] if isinstance(artifacts.get("report"), Mapping) else artifacts

    primary_scope: str | None = None
    primary_scope_busy_ns = 0.0
    primary_scope_sum_ns = 0.0
    dominant_stage: str | None = None
    stage_busy_ns: dict[str, float] = {}
    by_scope = report.get("by_scope")
    if isinstance(by_scope, Mapping) and by_scope:
        best_key: tuple[float, float, str] | None = None
        for scope_name, stats in by_scope.items():
            if not isinstance(stats, Mapping):
                continue
            busy, scope_dom_stage, scope_stage_busy = _aggregate_stage_busy(
                stats.get("busy_ns"),
                stats.get("overlap_ns"),
            )
            total = _aggregate_stage_sum(stats.get("sum_ns"))
            cand_key = (busy, total, str(scope_name))
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                primary_scope = str(scope_name)
                primary_scope_busy_ns = busy
                primary_scope_sum_ns = total
                dominant_stage = scope_dom_stage
                stage_busy_ns = scope_stage_busy

    global_info = report.get("global") if isinstance(report.get("global"), Mapping) else {}
    global_overlap_ns = _to_number_or_zero(global_info.get("overlap_ns"))
    global_busy_ns, _, _ = _aggregate_stage_busy(
        global_info.get("busy_ns"),
        global_overlap_ns,
    )
    global_sum_ns = _aggregate_stage_sum(global_info.get("sum_ns"))

    end_raw = report.get("simulation_end_ns")
    if end_raw is None:
        end_raw = artifacts.get("total_ns")
    sim_end_ns = _to_float_or_none(end_raw)

    # Fallback for hybrid_replay artifacts lacking by_scope.
    timelines = artifacts.get("timelines")
    if primary_scope is None and isinstance(timelines, Sequence) and not isinstance(timelines, (str, bytes)):
        best_dur = -1.0
        tl_sum = 0.0
        for item in timelines:
            if not isinstance(item, Mapping):
                continue
            dur = _to_number_or_zero(item.get("duration_ns"))
            tl_sum += dur
            scope_val = item.get("scope")
            if isinstance(scope_val, str) and dur > best_dur:
                best_dur = dur
                primary_scope = scope_val
                primary_scope_busy_ns = dur
                primary_scope_sum_ns = dur
        if global_sum_ns == 0.0 and tl_sum > 0.0:
            global_sum_ns = tl_sum

    sync_wait_ns = 0.0
    ring_backpressure_ns = 0.0
    exposed_host_ns = 0.0
    peak_residents: int | float | None = None
    peak_ring_occupancy: int | float | None = None
    top_wait_actor: str | None = None
    top_wait_val = 0.0

    actor_reports = report.get("actor_reports")
    if isinstance(actor_reports, Mapping):
        for actor_name, rep in actor_reports.items():
            if not isinstance(rep, Mapping):
                continue
            sw = _to_number_or_zero(rep.get("sync_wait_ns"))
            rb = _to_number_or_zero(rep.get("ring_backpressure_ns"))
            eh = _to_number_or_zero(rep.get("exposed_host_ns"))
            sync_wait_ns += sw
            ring_backpressure_ns += rb
            exposed_host_ns += eh
            actor_wait = sw + rb
            if actor_wait > top_wait_val:
                top_wait_val = actor_wait
                top_wait_actor = str(actor_name)
            pr = rep.get("peak_residents")
            if pr is not None and not isinstance(pr, bool) and isinstance(pr, (int, float, Fraction)):
                pr_val: int | float = int(pr) if isinstance(pr, int) else float(pr)
                if math.isfinite(float(pr_val)):
                    if peak_residents is None or pr_val > peak_residents:
                        peak_residents = pr_val
            pro = rep.get("peak_ring_occupancy")
            if pro is not None and not isinstance(pro, bool) and isinstance(pro, (int, float, Fraction)):
                pro_val: int | float = int(pro) if isinstance(pro, int) else float(pro)
                if math.isfinite(float(pro_val)):
                    if peak_ring_occupancy is None or pro_val > peak_ring_occupancy:
                        peak_ring_occupancy = pro_val

    if sync_wait_ns > 0.0 and sync_wait_ns >= ring_backpressure_ns:
        wait_mode = "host_sync_wait"
    elif ring_backpressure_ns > 0.0:
        wait_mode = "ring_backpressure"
    else:
        wait_mode = "none"

    if wait_mode != "none":
        bn_id = f"{primary_scope}:{wait_mode}" if primary_scope else wait_mode
    else:
        bn_id = primary_scope or "unknown"

    denom = max(sim_end_ns or 0.0, global_sum_ns, global_busy_ns, 1.0)
    wait_share = (sync_wait_ns + ring_backpressure_ns) / denom

    return {
        "id": bn_id,
        "scope": primary_scope,
        "primary_scope": primary_scope,
        "primary_scope_busy_ns": primary_scope_busy_ns,
        "primary_scope_sum_ns": primary_scope_sum_ns,
        "dominant_stage": dominant_stage,
        "stage_busy_ns": stage_busy_ns,
        "global_busy_ns": global_busy_ns,
        "global_sum_ns": global_sum_ns,
        "global_overlap_ns": global_overlap_ns,
        "simulation_end_ns": sim_end_ns,
        "sync_wait_ns": sync_wait_ns,
        "ring_backpressure_ns": ring_backpressure_ns,
        "exposed_host_ns": exposed_host_ns,
        "wait_mode": wait_mode,
        "wait_share": wait_share,
        "top_wait_actor": top_wait_actor,
        "peak_residents": peak_residents,
        "peak_ring_occupancy": peak_ring_occupancy,
    }


def detect_bottleneck_shifts(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    reference_id: str | None = None,
) -> list[dict[str, Any]]:
    """Detect dominant bottleneck shifts across candidates within each scenario."""
    by_scenario: dict[str, list[Mapping[str, Any]]] = {}
    for ev in evaluations:
        sid = str(ev.get("scenario_id", "default"))
        by_scenario.setdefault(sid, []).append(ev)

    shifts: list[dict[str, Any]] = []
    for sid in by_scenario:
        group = by_scenario[sid]
        if len(group) < 2:
            continue
        ref_ev: Mapping[str, Any] | None = None
        if reference_id is not None:
            for ev in group:
                if ev.get("candidate_id") == reference_id:
                    ref_ev = ev
                    break
        if ref_ev is None:
            for ev in group:
                if _bn_label(ev.get("bottleneck")):
                    ref_ev = ev
                    break
        if ref_ev is None:
            continue

        ref_bn = ref_ev.get("bottleneck") or {}
        ref_label = _bn_label(ref_bn)
        if not ref_label:
            continue
        ref_cid = str(ref_ev.get("candidate_id", ""))

        for ev in group:
            cid = str(ev.get("candidate_id", ""))
            if cid == ref_cid:
                continue
            ev_bn = ev.get("bottleneck") or {}
            ev_label = _bn_label(ev_bn)
            if not ev_label or ev_label == ref_label:
                continue
            shifts.append(
                {
                    "kind": "candidate_shift",
                    "scenario_id": sid,
                    "reference_id": ref_cid,
                    "candidate_id": cid,
                    "from": ref_label,
                    "to": ev_label,
                    "from_scope": ref_bn.get("primary_scope", ref_bn.get("scope")),
                    "to_scope": ev_bn.get("primary_scope", ev_bn.get("scope")),
                    "from_wait_mode": ref_bn.get("wait_mode"),
                    "to_wait_mode": ev_bn.get("wait_mode"),
                }
            )
    return shifts


def _compile_model(built: Model | Workspace) -> Model:
    if isinstance(built, Workspace):
        return built.compile()
    if isinstance(built, Model):
        return built
    raise TypeError(f"build_model must return Model or Workspace, got {type(built).__name__}")


def _unpack_coarse(
    raw: Any,
) -> tuple[dict[str, float | Fraction], dict[str, Any]]:
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], Mapping) and isinstance(raw[1], Mapping):
        return dict(raw[0]), dict(raw[1])
    if isinstance(raw, Mapping):
        return dict(raw), {}
    raise TypeError(
        "coarse_builder must return (objectives_dict, metrics_dict) or objectives_dict"
    )


def _conservatively_dominates(
    z_a: tuple[float, ...],
    z_b: tuple[float, ...],
    margin: float,
) -> bool:
    for a, b in zip(z_a, z_b):
        bound = a + margin * max(abs(a), _EPS_DENOM)
        if not (bound < b):
            return False
    return True


def _run_stage1_coarse_pruning(
    candidates: list[tuple[str, dict[str, Any]]],
    scenarios: Mapping[str, Mapping[str, Any]],
    objectives: tuple[ObjectiveSpec, ...],
    constraints: Sequence[ConstraintSpec],
    coarse_builder: Callable[[dict[str, Any], dict[str, Any]], Any],
    coarse_margin: float,
) -> tuple[list[tuple[str, dict[str, Any]]], list[str], float]:
    t0 = time.perf_counter()
    pruned_in_scenario: dict[str, set[str]] = {}
    all_cids = [cid for cid, _ in candidates]

    for sid, sparams in scenarios.items():
        z_by_cid: dict[str, tuple[float, ...]] = {}
        status_by_cid: dict[str, str] = {}
        feasible_cids: list[str] = []

        for cid, cparams in candidates:
            c_objs, c_metrics = _unpack_coarse(coarse_builder(dict(cparams), dict(sparams)))
            vec: list[float] = []
            for obj in objectives:
                if obj.name not in c_objs:
                    raise ValueError(
                        f"coarse_builder for {cid!r}/{sid!r} missing objective {obj.name!r}"
                    )
                val = _validate_finite_real(c_objs[obj.name], f"coarse[{obj.name!r}]")
                vec.append(float(_signed_value(val, obj.direction)))
            z_by_cid[cid] = tuple(vec)
            _, st = evaluate_constraints(c_metrics, constraints)
            status_by_cid[cid] = st
            if st == "feasible":
                feasible_cids.append(cid)

        pruned_s: set[str] = set()
        if feasible_cids:
            for cid in all_cids:
                # Never prune unknown-feasibility or unverified infeasible coarse points.
                if status_by_cid[cid] != "feasible":
                    continue
                z_b = z_by_cid[cid]
                for ref_cid in feasible_cids:
                    if ref_cid == cid:
                        continue
                    if _conservatively_dominates(z_by_cid[ref_cid], z_b, coarse_margin):
                        pruned_s.add(cid)
                        break
        pruned_in_scenario[sid] = pruned_s

    coarse_wall_s = max(0.0, time.perf_counter() - t0)
    if scenarios:
        pruned_global = sorted(set.intersection(*(pruned_in_scenario[s] for s in scenarios)))
    else:
        pruned_global = []
    pruned_set = set(pruned_global)
    surviving = [(cid, params) for cid, params in candidates if cid not in pruned_set]
    if not surviving:
        raise RuntimeError("Stage-1 coarse pruning unexpectedly eliminated all candidates")
    return surviving, pruned_global, coarse_wall_s


def _infer_fidelity(
    artifacts: Mapping[str, Any],
    evidence: str,
    has_replay_fn: bool,
) -> Literal["coarse", "exact", "hybrid"]:
    if evidence == "hybrid_replay":
        return "hybrid"
    if has_replay_fn:
        model_doc = artifacts.get("model")
        if isinstance(model_doc, Mapping):
            meta = model_doc.get("metadata")
            if isinstance(meta, Mapping) and meta.get("mode") == "hybrid_replay":
                return "hybrid"
    return "exact"


def run_workspace_dse(
    space: DesignSpace,
    build_model: Callable[[dict[str, Any], dict[str, Any]], Model | Workspace],
    extract_metrics: Callable[
        [dict[str, Any], dict[str, Any], dict[str, Any]],
        tuple[dict[str, float | Fraction], dict[str, Any]],
    ],
    *,
    scenarios: Mapping[str, Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
    coarse_builder: Callable[[dict[str, Any], dict[str, Any]], Any] | None = None,
    coarse_margin: float = 0.10,
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    evidence: str = "workspace_des",
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
    reversal_scans: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Run a native constrained DSE sweep over InfraRig Workspace/Model graphs."""
    if not scenarios:
        raise ValueError("scenarios must be non-empty")
    objs = _validate_objectives(objectives)
    primary_name = primary_objective if primary_objective is not None else objs[0].name
    if primary_name not in {o.name for o in objs}:
        raise ValueError(f"unknown primary_objective: {primary_name!r}")
    _validate_nonneg_int(budget_k, "budget_k", minimum=1)
    tf = float(_validate_finite_real(tie_fraction, "tie_fraction"))
    if tf < 0.0:
        raise ValueError(f"tie_fraction must be >= 0, got {tie_fraction!r}")
    margin = float(_validate_finite_real(coarse_margin, "coarse_margin"))
    if margin < 0.0:
        raise ValueError(f"coarse_margin must be >= 0, got {coarse_margin!r}")
    _validate_nonneg_int(verify_simpy_sample, "verify_simpy_sample", minimum=0)
    _validate_nonempty_str(evidence, "evidence")

    t_total_start = time.perf_counter()
    all_candidates, static_pruned = space.materialize()
    if not all_candidates:
        raise ValueError("design space produced zero candidates after static pruning")

    coarse_pruned_ids: list[str] = []
    coarse_wall_s = 0.0
    if coarse_builder is not None:
        surviving_candidates, coarse_pruned_ids, coarse_wall_s = _run_stage1_coarse_pruning(
            all_candidates, scenarios, objs, constraints, coarse_builder, margin
        )
    else:
        surviving_candidates = list(all_candidates)

    cand_params_by_id = {cid: dict(params) for cid, params in surviving_candidates}

    replay_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    model_cache: dict[str, tuple[Model, dict[str, Any], dict[str, Any]]] = {}
    cache_hits = 0
    exact_runs = 0
    exact_wall_s = 0.0

    def _eval_one(
        cid: str,
        cparams: dict[str, Any],
        sid: str,
        sparams: dict[str, Any],
    ) -> EvaluationRecord:
        nonlocal cache_hits, exact_runs, exact_wall_s
        model = _compile_model(build_model(dict(cparams), dict(sparams)))
        sha = model.sha256
        if sha in replay_cache:
            cache_hits += 1
            artifacts, bottleneck = replay_cache[sha]
            wall = 0.0
        else:
            exact_runs += 1
            t0 = time.perf_counter()
            if replay_fn is not None:
                artifacts = replay_fn(model)
            else:
                artifacts = replay_with_artifacts(model, scheduler=scheduler)
            wall = max(0.0, time.perf_counter() - t0)
            exact_wall_s += wall
            bottleneck = extract_bottleneck(artifacts)
            replay_cache[sha] = (artifacts, bottleneck)
            model_cache[sha] = (model, dict(cparams), dict(sparams))

        obj_map, metrics_map = extract_metrics(artifacts, dict(cparams), dict(sparams))
        c_map, status = evaluate_constraints(metrics_map, constraints)
        fidelity = _infer_fidelity(artifacts, evidence, replay_fn is not None)
        return EvaluationRecord(
            candidate_id=cid,
            scenario_id=sid,
            params=dict(cparams),
            objectives=dict(obj_map),
            constraints=c_map,
            status=status,
            model_sha256=sha,
            bottleneck=bottleneck,
            eval_wall_s=wall,
            fidelity=fidelity,
            evidence=evidence,
        )

    records_by_scenario: dict[str, list[EvaluationRecord]] = {sid: [] for sid in scenarios}
    evaluations: list[dict[str, Any]] = []
    sha_by_cand_scen: dict[tuple[str, str], str] = {}

    for sid, sparams in scenarios.items():
        s_dict = dict(sparams)
        for cid, cparams in surviving_candidates:
            rec = _eval_one(cid, dict(cparams), sid, s_dict)
            records_by_scenario[sid].append(rec)
            evaluations.append(_record_to_dict(rec))
            if rec.model_sha256 is not None:
                sha_by_cand_scen[(cid, sid)] = rec.model_sha256

    shortlist_raw = select_shortlist(
        records_by_scenario,
        objs,
        budget_k=budget_k,
        tie_fraction=tf,
        primary_objective=primary_name,
    )
    pareto_by_scenario = shortlist_raw["pareto_by_scenario"]
    shortlist_summary = {k: v for k, v in shortlist_raw.items() if k != "pareto_by_scenario"}
    unanimous_exclusions = shortlist_raw["unanimous_exclusions"]
    consensus_choice = shortlist_raw["consensus_choice"]
    abstention_reason = shortlist_raw["abstention_reason"]

    bottleneck_shifts = detect_bottleneck_shifts(evaluations, reference_id=space.reference_id)

    # Optional Stage-4 reversal & 2D phase diagram scans.
    reversal_results: list[dict[str, Any]] = []
    default_sid = next(iter(scenarios))
    default_cids = list(shortlist_raw["shortlist_ids"]) or [cid for cid, _ in surviving_candidates]
    evals_before_scans = exact_runs + cache_hits

    for spec in reversal_scans:
        scan_sid = str(spec.get("scenario_id", default_sid))
        if scan_sid not in scenarios:
            raise ValueError(f"reversal_scan references unknown scenario_id {scan_sid!r}")
        base_sparams = dict(scenarios[scan_sid])
        scan_cids = list(spec.get("candidate_ids", default_cids))
        scan_tf = float(spec.get("tie_fraction", tf))
        scan_primary = spec.get("primary_objective", primary_name)
        is_2d = spec.get("kind") in {"phase2d", "2d"} or "x_name" in spec

        if is_2d:
            x_name = str(spec["x_name"])
            y_name = str(spec["y_name"])
            x_vals = spec["x_values"]
            y_vals = spec["y_values"]
            custom_fn = spec.get("evaluate_at")

            if custom_fn is not None:
                eval_2d = custom_fn
            else:
                def eval_2d(
                    x: float,
                    y: float,
                    *,
                    _xn: str = x_name,
                    _yn: str = y_name,
                    _sid: str = scan_sid,
                    _bs: dict[str, Any] = base_sparams,
                    _cids: list[str] = scan_cids,
                ) -> list[EvaluationRecord]:
                    sp = dict(_bs)
                    sp[_xn] = x
                    sp[_yn] = y
                    return [_eval_one(cid, dict(cand_params_by_id[cid]), _sid, sp) for cid in _cids]

            phase = scan_2d_phase_diagram(
                eval_2d,
                x_name,
                x_vals,
                y_name,
                y_vals,
                objectives=objs,
                constraints=constraints,
                tie_fraction=scan_tf,
                primary_objective=scan_primary,
            )
            reversal_results.append(phase)
        else:
            param = str(spec["param"])
            lo = float(spec["lo"])
            hi = float(spec["hi"])
            nominal = spec.get("nominal")
            grid_points = int(spec.get("grid_points", 9))
            tol = float(spec.get("tol", 1e-3))
            max_iters = int(spec.get("max_iters", 16))
            mode = str(spec.get("mode", "scenario"))
            if mode not in {"scenario", "candidate"}:
                raise ValueError(f"reversal_scan mode must be 'scenario' or 'candidate', got {mode!r}")
            custom_fn = spec.get("evaluate_at")

            if custom_fn is not None:
                eval_1d = custom_fn
            else:
                def eval_1d(
                    x: float,
                    *,
                    _p: str = param,
                    _sid: str = scan_sid,
                    _bs: dict[str, Any] = base_sparams,
                    _cids: list[str] = scan_cids,
                    _mode: str = mode,
                ) -> list[EvaluationRecord]:
                    out: list[EvaluationRecord] = []
                    for cid in _cids:
                        cp = dict(cand_params_by_id[cid])
                        sp = dict(_bs)
                        if _mode == "candidate":
                            cp[_p] = x
                        else:
                            sp[_p] = x
                        out.append(_eval_one(cid, cp, _sid, sp))
                    return out

            scan_res = scan_reversal_boundaries(
                eval_1d,
                param,
                lo,
                hi,
                objectives=objs,
                constraints=constraints,
                nominal=nominal,
                grid_points=grid_points,
                tol=tol,
                max_iters=max_iters,
                tie_fraction=scan_tf,
                primary_objective=scan_primary,
            )
            reversal_results.append(scan_res)

            for rev in scan_res["ranking_reversals"]:
                left_label = _bn_label(rev.get("left_bottleneck"))
                right_label = _bn_label(rev.get("right_bottleneck"))
                if left_label and right_label and left_label != right_label:
                    bottleneck_shifts.append(
                        {
                            "kind": "reversal_shift",
                            "param": param,
                            "threshold": rev["threshold"],
                            "left_winner": rev.get("left_winner"),
                            "right_winner": rev.get("right_winner"),
                            "from": left_label,
                            "to": right_label,
                        }
                    )

    reversal_evals = (exact_runs + cache_hits) - evals_before_scans

    # Optional dual-backend SimPyScheduler parity check.
    if verify_simpy_sample == 0:
        simpy_parity: dict[str, Any] = {
            "status": "not_requested",
            "requested": 0,
            "checked": 0,
            "checked_models": [],
            "mismatches": [],
        }
    elif replay_fn is not None:
        simpy_parity = {
            "status": "skipped_custom_replay_fn",
            "requested": verify_simpy_sample,
            "checked": 0,
            "checked_models": [],
            "mismatches": [],
        }
    else:
        try:
            import simpy as _simpy  # noqa: F401
            from infrarig.core.schedulers import SimPyScheduler
        except ImportError:
            simpy_parity = {
                "status": "skipped_missing_simpy",
                "requested": verify_simpy_sample,
                "checked": 0,
                "checked_models": [],
                "mismatches": [],
            }
        else:
            priority_shas: list[str] = []
            seen_sha: set[str] = set()
            for cid in shortlist_raw["shortlist_ids"]:
                for sid in scenarios:
                    sha = sha_by_cand_scen.get((cid, sid))
                    if sha and sha not in seen_sha:
                        seen_sha.add(sha)
                        priority_shas.append(sha)
            for sid in scenarios:
                for cid in pareto_by_scenario[sid]["front_ids"]:
                    sha = sha_by_cand_scen.get((cid, sid))
                    if sha and sha not in seen_sha:
                        seen_sha.add(sha)
                        priority_shas.append(sha)
            for sha in sorted(model_cache):
                if sha not in seen_sha:
                    seen_sha.add(sha)
                    priority_shas.append(sha)

            sample_shas = priority_shas[:verify_simpy_sample]
            mismatches: list[dict[str, Any]] = []
            for sha in sample_shas:
                model, cparams, sparams = model_cache[sha]
                heap_art, _ = replay_cache[sha]
                simpy_art = replay_with_artifacts(model, scheduler=SimPyScheduler)
                heap_end = heap_art["report"].get("simulation_end_ns")
                simpy_end = simpy_art["report"].get("simulation_end_ns")
                if heap_end != simpy_end:
                    mismatches.append(
                        {
                            "model_sha256": sha,
                            "field": "simulation_end_ns",
                            "heap": _json_sanitize(heap_end),
                            "simpy": _json_sanitize(simpy_end),
                        }
                    )
                heap_objs, _ = extract_metrics(heap_art, dict(cparams), dict(sparams))
                simpy_objs, _ = extract_metrics(simpy_art, dict(cparams), dict(sparams))
                for obj in objs:
                    hv = heap_objs.get(obj.name)
                    sv = simpy_objs.get(obj.name)
                    if hv is None or sv is None or not _obj_numeric_equal(hv, sv):
                        mismatches.append(
                            {
                                "model_sha256": sha,
                                "field": f"objective:{obj.name}",
                                "heap": _json_sanitize(hv),
                                "simpy": _json_sanitize(sv),
                            }
                        )
            simpy_parity = {
                "status": "passed" if not mismatches else "failed",
                "requested": verify_simpy_sample,
                "checked": len(sample_shas),
                "checked_models": sample_shas,
                "mismatches": mismatches,
            }

    total_wall_s = max(0.0, time.perf_counter() - t_total_start)
    obj_dicts = [_objective_to_dict(o) for o in objs]
    con_dicts = [_constraint_to_dict(c) for c in constraints]
    cand_dicts = [
        {"candidate_id": cid, "params": _json_sanitize(dict(params))}
        for cid, params in surviving_candidates
    ]
    scen_dict = _json_sanitize({sid: dict(sp) for sid, sp in scenarios.items()})

    digest_payload = {
        "schema": 1,
        "space": space.to_dict(),
        "scenarios": scen_dict,
        "objectives": obj_dicts,
        "constraints": con_dicts,
        "budget_k": budget_k,
        "tie_fraction": _json_number(tf, "tie_fraction"),
        "primary_objective": primary_name,
        "model_sha256s": sorted(replay_cache.keys()),
    }
    space_digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()

    report: dict[str, Any] = {
        "schema": 1,
        "space_digest": space_digest,
        "evidence_mode": evidence,
        "objectives": obj_dicts,
        "constraints": con_dicts,
        "candidates": cand_dicts,
        "scenarios": scen_dict,
        "evaluations": evaluations,
        "pareto_by_scenario": pareto_by_scenario,
        "unanimous_exclusions": unanimous_exclusions,
        "consensus_choice": consensus_choice,
        "abstention_reason": abstention_reason,
        "shortlist": shortlist_summary,
        "reversal_boundaries": reversal_results,
        "bottleneck_shifts": bottleneck_shifts,
        "cost_accounting": {
            "total_materialized": len(all_candidates),
            "static_pruned": static_pruned,
            "coarse_pruned": len(coarse_pruned_ids),
            "coarse_pruned_evals": len(coarse_pruned_ids) * len(scenarios),
            "coarse_pruned_ids": coarse_pruned_ids,
            "surviving_candidates": len(surviving_candidates),
            "unique_models": len(replay_cache),
            "cache_hits": cache_hits,
            "exact_runs": exact_runs,
            "reversal_evals": reversal_evals,
            "coarse_wall_s": coarse_wall_s,
            "exact_wall_s": exact_wall_s,
            "total_wall_s": total_wall_s,
            "simpy_parity_status": simpy_parity["status"],
        },
        "simpy_parity": simpy_parity,
    }
    # Validate strict JSON compliance (no NaN, Inf, Fraction, or unserializable objects).
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report


__all__ = [
    "DesignAxis",
    "DesignSpace",
    "detect_bottleneck_shifts",
    "extract_bottleneck",
    "run_workspace_dse",
]
