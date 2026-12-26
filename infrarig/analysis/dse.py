"""Pure Layer 1 constrained DSE decision, boundary-scanning, and L1 export kernel.

Mathematical Model:
    Given objectives m with direction sign sigma_m in {+1 (lower), -1 (higher)},
    define signed objective values z_m(c) = sigma_m * y_m(c). Constraints follow
    strict three-valued aggregation over hard constraints (hard=True): any False
    yields "infeasible"; otherwise any None yields "unknown"; otherwise all True
    yields "feasible". Soft constraints (hard=False) are recorded without altering
    feasibility status. Exact int/Fraction comparisons are preserved throughout
    evaluation and converted to finite floats only at the JSON/SVG serialization
    boundary.

    Feasible candidate a strictly dominates b (a < b) iff:
        forall m: z_m(a) <= z_m(b)  and  exists m: z_m(a) < z_m(b).
    Pareto partitioning returns:
        - front: feasible records not strictly dominated by any feasible record;
        - epsilon_band: dominated feasible records satisfying
              forall m: z_m(b) <= z_m(a) + tie_fraction * |z_m(a)|
          for at least one a in front;
        - dominated: remaining strictly dominated records (with dominated_by);
        - unresolved: status == "unknown" records not strictly dominated by front;
        - infeasible: status == "infeasible" records (with violated_constraints).

    For a single primary objective z(c, s) across scenarios s in S, let F(s) be
    the feasible set and z*(s) = min_{c in F(s)} z(c, s). Relative regret is:
        Regret(c, s) = (z(c, s) - z*(s)) / max(|z*(s)|, 1e-12)  if c in F(s),
                     = +infinity                                otherwise.
    Strict K=1 consensus returns a candidate only when every scenario has a single
    feasible winner inside the tie band and zero unresolved candidates within that
    band; otherwise consensus_choice is None with an explicit abstention_reason.
    The budget-K shortlist minimizes minimax regret:
        T* = argmin_{|T| <= K} max_{s in S_active} min_{c in T} Regret(c, s),
    breaking ties in strict deterministic order by:
      1. subset mean regret across active scenarios,
      2. count of unanimously excluded (infeasible or strictly dominated in every
         scenario) candidates inside T (preventing redundant tie slots from being
         filled by dominated candidates),
      3. total member-scenario infeasibility count across T x S_active,
      4. mean individual candidate regret across T x S_active, and
      5. lexicographical sorted candidate ID tuple,
    using exact enumeration when |pool| <= 24 and C(|pool|, K) <= max_exact_combinations
    and deterministic greedy build + 1-swap local exchange otherwise.

    Continuous 1D boundary scanning evaluates grid_points anchors over [lo, hi],
    detects every adjacent ranking reversal (best feasible winner flip) and
    feasibility cliff (candidate status flip), and bisects each bracket until
    hi - lo <= tol or max_iters is reached. Nominal safety margins are
    margin_abs = threshold - nominal and margin_rel = margin_abs / max(|nominal|, 1e-12).

Reference(s):
    docs/zh/ARCHITECTURE_V03A.md (Sections 3 and 5),
    docs/zh/INFERENCE_SIMULATION_PRINCIPLES.md, and
    infrarig/analysis/first_trial.py (strict K=1 abstention semantics).

Applicability:
    Pure decision, boundary-scanning, and L1 Markdown/SVG reporting over finite
    evaluation records produced by InfraRig Workspace/Model DES runs, hybrid
    replays, or archived offline slices. Stdlib-only with zero infrarig.library
    dependencies.

Simplifications & Omissions:
    Scenario spread is a deterministic sensitivity envelope, not a statistical
    confidence interval. Unresolved (unknown-feasibility) candidates are never
    silently promoted to front or unanimously excluded. Multi-root 1D scans can
    miss narrow sign flips occurring strictly inside a single grid sub-interval
    without changing either endpoint. The greedy_exchange shortlist fallback is
    a deterministic upper bound and is not guaranteed globally optimal.
"""

from __future__ import annotations

import html
import itertools
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

Number = int | float | Fraction
Direction = Literal["lower", "higher"]
ConstraintOp = Literal["<=", "<", ">=", ">", "=="]
Status = Literal["feasible", "unknown", "infeasible"]
Fidelity = Literal["coarse", "exact", "hybrid"]
ExportMode = Literal["pareto", "boundary1d", "phase2d"]

_VALID_DIRECTIONS = ("lower", "higher")
_VALID_OPS = ("<=", "<", ">=", ">", "==")
_VALID_STATUSES = ("feasible", "unknown", "infeasible")
_VALID_FIDELITIES = ("coarse", "exact", "hybrid")
_VALID_MODES = ("pareto", "boundary1d", "phase2d")
_EPS_DENOM = 1e-12

_PALETTE = (
    "#2563eb",
    "#059669",
    "#d97706",
    "#dc2626",
    "#7c3aed",
    "#0891b2",
    "#db2777",
    "#475569",
)


def _validate_nonempty_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _validate_finite_real(value: Any, label: str) -> Number:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a real number, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must be finite, got {value!r}")
        return value
    raise ValueError(f"{label} must be int, float, or Fraction, got {type(value).__name__}")


def _validate_nonneg_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}, got {value!r}")
    return value


def _json_number(value: Number, label: str = "value") -> int | float:
    num = _validate_finite_real(value, label)
    if isinstance(num, Fraction):
        out = float(num)
        if not math.isfinite(out):
            raise ValueError(f"{label} Fraction overflows finite float")
        return 0.0 if out == 0.0 else out
    if isinstance(num, int):
        return num
    return 0.0 if num == 0.0 else num


def _json_sanitize(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, Fraction):
        return _json_number(obj)
    if isinstance(obj, (int, float)):
        return _json_number(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    raise ValueError(f"unsupported non-JSON value of type {type(obj).__name__}")


def _canonical_json_key(value: Any) -> str:
    return json.dumps(_json_sanitize(value), sort_keys=True, allow_nan=False)


def _signed_value(value: Number, direction: Direction) -> Number:
    return value if direction == "lower" else -value


def _tie_limit(best: Number, tie_fraction: float) -> Number:
    if isinstance(best, (int, Fraction)) and tie_fraction == 0:
        return best
    if isinstance(best, (int, Fraction)):
        tf = Fraction(str(tie_fraction))
        return best + abs(best) * tf
    return best + abs(best) * tie_fraction


def _relative_regret(z: Number, z_best: Number) -> float:
    if isinstance(z, (int, Fraction)) and isinstance(z_best, (int, Fraction)):
        diff = z - z_best
        denom = max(abs(float(z_best)), _EPS_DENOM)
        regret = float(diff) / denom
    else:
        diff_f = float(z) - float(z_best)
        denom = max(abs(float(z_best)), _EPS_DENOM)
        regret = diff_f / denom
    if not math.isfinite(regret):
        raise ValueError("computed relative regret is not finite")
    return 0.0 if regret == 0.0 else regret


@dataclass(frozen=True)
class ObjectiveSpec:
    """Declarative specification for a single optimization objective."""

    name: str
    direction: Direction
    unit: str
    boundary: str
    tie_fraction: float = 0.03

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, "ObjectiveSpec.name")
        if self.direction not in _VALID_DIRECTIONS:
            raise ValueError(
                f"ObjectiveSpec.direction must be one of {_VALID_DIRECTIONS}, got {self.direction!r}"
            )
        _validate_nonempty_str(self.unit, "ObjectiveSpec.unit")
        _validate_nonempty_str(self.boundary, "ObjectiveSpec.boundary")
        tf = float(_validate_finite_real(self.tie_fraction, "ObjectiveSpec.tie_fraction"))
        if tf < 0.0:
            raise ValueError(f"ObjectiveSpec.tie_fraction must be >= 0, got {self.tie_fraction!r}")
        object.__setattr__(self, "tie_fraction", tf)


@dataclass(frozen=True)
class ConstraintSpec:
    """Declarative specification for a hard or soft feasibility constraint."""

    name: str
    op: ConstraintOp
    limit: float | Fraction | bool
    unit: str = ""
    hard: bool = True

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, "ConstraintSpec.name")
        if self.op not in _VALID_OPS:
            raise ValueError(f"ConstraintSpec.op must be one of {_VALID_OPS}, got {self.op!r}")
        if not isinstance(self.unit, str):
            raise ValueError("ConstraintSpec.unit must be a string")
        if type(self.hard) is not bool:
            raise ValueError("ConstraintSpec.hard must be a bool")
        if isinstance(self.limit, bool):
            if self.op != "==":
                raise ValueError(
                    f"boolean ConstraintSpec.limit is only valid with op='==', got {self.op!r}"
                )
        else:
            _validate_finite_real(self.limit, "ConstraintSpec.limit")


@dataclass(frozen=True)
class EvaluationRecord:
    """Single immutable evaluation of one candidate under one scenario."""

    candidate_id: str
    scenario_id: str
    params: dict[str, Any]
    objectives: dict[str, float | Fraction]
    constraints: dict[str, bool | None]
    status: Status
    model_sha256: str | None = None
    bottleneck: dict[str, Any] | None = None
    eval_wall_s: float = 0.0
    fidelity: Fidelity = "exact"
    evidence: str = "workspace_des"

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.candidate_id, "EvaluationRecord.candidate_id")
        _validate_nonempty_str(self.scenario_id, "EvaluationRecord.scenario_id")
        if self.status not in _VALID_STATUSES:
            raise ValueError(
                f"EvaluationRecord.status must be one of {_VALID_STATUSES}, got {self.status!r}"
            )
        if self.fidelity not in _VALID_FIDELITIES:
            raise ValueError(
                f"EvaluationRecord.fidelity must be one of {_VALID_FIDELITIES}, got {self.fidelity!r}"
            )
        _validate_nonempty_str(self.evidence, "EvaluationRecord.evidence")
        wall = float(_validate_finite_real(self.eval_wall_s, "EvaluationRecord.eval_wall_s"))
        if wall < 0.0:
            raise ValueError(f"EvaluationRecord.eval_wall_s must be >= 0, got {self.eval_wall_s!r}")
        object.__setattr__(self, "eval_wall_s", wall)
        if not isinstance(self.params, Mapping):
            raise ValueError("EvaluationRecord.params must be a mapping")
        if not isinstance(self.objectives, Mapping):
            raise ValueError("EvaluationRecord.objectives must be a mapping")
        for key, val in self.objectives.items():
            _validate_nonempty_str(key, "objective key")
            _validate_finite_real(val, f"objective[{key!r}]")
        if not isinstance(self.constraints, Mapping):
            raise ValueError("EvaluationRecord.constraints must be a mapping")
        for key, val in self.constraints.items():
            _validate_nonempty_str(key, "constraint key")
            if val is not None and type(val) is not bool:
                raise ValueError(
                    f"constraint[{key!r}] must be bool or None, got {type(val).__name__}"
                )
        if self.model_sha256 is not None and not isinstance(self.model_sha256, str):
            raise ValueError("EvaluationRecord.model_sha256 must be str or None")
        if self.bottleneck is not None and not isinstance(self.bottleneck, Mapping):
            raise ValueError("EvaluationRecord.bottleneck must be a mapping or None")


def _objective_to_dict(spec: ObjectiveSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "direction": spec.direction,
        "unit": spec.unit,
        "boundary": spec.boundary,
        "tie_fraction": _json_number(spec.tie_fraction, "tie_fraction"),
    }


def _constraint_to_dict(spec: ConstraintSpec) -> dict[str, Any]:
    return {
        "name": spec.name,
        "op": spec.op,
        "limit": spec.limit if isinstance(spec.limit, bool) else _json_number(spec.limit, "limit"),
        "unit": spec.unit,
        "hard": spec.hard,
    }


def _record_to_dict(rec: EvaluationRecord) -> dict[str, Any]:
    return {
        "candidate_id": rec.candidate_id,
        "scenario_id": rec.scenario_id,
        "params": _json_sanitize(dict(rec.params)),
        "objectives": {k: _json_number(v, f"objective[{k!r}]") for k, v in rec.objectives.items()},
        "constraints": dict(rec.constraints),
        "status": rec.status,
        "model_sha256": rec.model_sha256,
        "bottleneck": None if rec.bottleneck is None else _json_sanitize(dict(rec.bottleneck)),
        "eval_wall_s": _json_number(rec.eval_wall_s, "eval_wall_s"),
        "fidelity": rec.fidelity,
        "evidence": rec.evidence,
    }


def _validate_objectives(objectives: Sequence[ObjectiveSpec]) -> tuple[ObjectiveSpec, ...]:
    objs = tuple(objectives)
    if not objs:
        raise ValueError("at least one ObjectiveSpec is required")
    seen: set[str] = set()
    for obj in objs:
        if obj.name in seen:
            raise ValueError(f"duplicate objective name: {obj.name!r}")
        seen.add(obj.name)
    return objs


def _resolve_primary(
    objectives: tuple[ObjectiveSpec, ...], primary_objective: str | None
) -> ObjectiveSpec:
    if primary_objective is None:
        return objectives[0]
    for obj in objectives:
        if obj.name == primary_objective:
            return obj
    raise ValueError(f"unknown primary_objective: {primary_objective!r}")


def _validate_tie_fraction(tie_fraction: float) -> float:
    tf = float(_validate_finite_real(tie_fraction, "tie_fraction"))
    if tf < 0.0:
        raise ValueError(f"tie_fraction must be >= 0, got {tie_fraction!r}")
    return tf


def evaluate_constraints(
    metrics: Mapping[str, Any],
    constraints: Sequence[ConstraintSpec],
) -> tuple[dict[str, bool | None], Status]:
    """Evaluate hard and soft constraints under strict three-valued logic.

    Returns ``(per_constraint_map, aggregate_status)`` where hard constraints
    determine ``aggregate_status``: any ``False`` yields ``"infeasible"``,
    otherwise any ``None`` yields ``"unknown"``, otherwise ``"feasible"``.
    Soft constraints (``hard=False``) are evaluated and recorded without
    affecting ``aggregate_status``.
    """
    results: dict[str, bool | None] = {}
    hard_has_false = False
    hard_has_none = False

    for spec in constraints:
        if spec.name in results:
            raise ValueError(f"duplicate constraint name: {spec.name!r}")
        if spec.name not in metrics or metrics[spec.name] is None:
            outcome: bool | None = None
        else:
            raw = metrics[spec.name]
            if spec.op == "==":
                if isinstance(spec.limit, bool):
                    if type(raw) is not bool:
                        raise ValueError(
                            f"constraint {spec.name!r} expects bool metric, got {type(raw).__name__}"
                        )
                    outcome = raw == spec.limit
                else:
                    val = _validate_finite_real(raw, f"metric[{spec.name!r}]")
                    outcome = val == spec.limit
            else:
                val = _validate_finite_real(raw, f"metric[{spec.name!r}]")
                limit = spec.limit  # validated non-bool numeric in ConstraintSpec
                if spec.op == "<=":
                    outcome = val <= limit  # type: ignore[operator]
                elif spec.op == "<":
                    outcome = val < limit  # type: ignore[operator]
                elif spec.op == ">=":
                    outcome = val >= limit  # type: ignore[operator]
                else:
                    outcome = val > limit  # type: ignore[operator]
        results[spec.name] = outcome
        if spec.hard:
            if outcome is False:
                hard_has_false = True
            elif outcome is None:
                hard_has_none = True

    if hard_has_false:
        status: Status = "infeasible"
    elif hard_has_none:
        status = "unknown"
    else:
        status = "feasible"
    return results, status


def _dominates(z_a: tuple[Number, ...], z_b: tuple[Number, ...]) -> bool:
    strictly_better = False
    for a, b in zip(z_a, z_b):
        if a > b:
            return False
        if a < b:
            strictly_better = True
    return strictly_better


def _within_epsilon(
    z_a: tuple[Number, ...], z_b: tuple[Number, ...], tie_fraction: float
) -> bool:
    return all(b <= _tie_limit(a, tie_fraction) for a, b in zip(z_a, z_b))


def pareto_frontier(
    records: Sequence[EvaluationRecord],
    objectives: Sequence[ObjectiveSpec],
    *,
    tie_fraction: float = 0.03,
) -> dict[str, Any]:
    """Compute strict and epsilon-band constrained Pareto partitions.

    Feasible records partition into ``front``, ``epsilon_band``, and
    ``dominated``. Records with ``status == "unknown"`` that are not strictly
    dominated by any ``front`` member appear in ``unresolved`` and are never
    silently promoted to ``front`` or dropped as ``infeasible``.
    """
    objs = _validate_objectives(objectives)
    tf = _validate_tie_fraction(tie_fraction)

    seen_ids: set[str] = set()
    signed_by_id: dict[str, tuple[Number, ...]] = {}
    feasible_recs: list[EvaluationRecord] = []
    unknown_recs: list[EvaluationRecord] = []
    infeasible_recs: list[EvaluationRecord] = []

    for rec in records:
        if rec.candidate_id in seen_ids:
            raise ValueError(f"duplicate candidate_id in pareto_frontier: {rec.candidate_id!r}")
        seen_ids.add(rec.candidate_id)
        vec: list[Number] = []
        for obj in objs:
            if obj.name not in rec.objectives:
                raise ValueError(
                    f"record {rec.candidate_id!r} missing required objective {obj.name!r}"
                )
            vec.append(_signed_value(rec.objectives[obj.name], obj.direction))
        signed_by_id[rec.candidate_id] = tuple(vec)
        if rec.status == "feasible":
            feasible_recs.append(rec)
        elif rec.status == "unknown":
            unknown_recs.append(rec)
        else:
            infeasible_recs.append(rec)

    front_recs: list[EvaluationRecord] = []
    for rec in feasible_recs:
        z_rec = signed_by_id[rec.candidate_id]
        if not any(
            other.candidate_id != rec.candidate_id
            and _dominates(signed_by_id[other.candidate_id], z_rec)
            for other in feasible_recs
        ):
            front_recs.append(rec)
    front_recs.sort(key=lambda r: (tuple(float(v) for v in signed_by_id[r.candidate_id]), r.candidate_id))
    front_id_set = {r.candidate_id for r in front_recs}

    epsilon_entries: list[dict[str, Any]] = []
    dominated_entries: list[dict[str, Any]] = []
    for rec in sorted(feasible_recs, key=lambda r: r.candidate_id):
        if rec.candidate_id in front_id_set:
            continue
        z_rec = signed_by_id[rec.candidate_id]
        dom_by = sorted(
            f.candidate_id for f in front_recs if _dominates(signed_by_id[f.candidate_id], z_rec)
        )
        eps_of = sorted(
            f.candidate_id
            for f in front_recs
            if _within_epsilon(signed_by_id[f.candidate_id], z_rec, tf)
        )
        entry = _record_to_dict(rec)
        entry["dominated_by"] = dom_by
        if eps_of:
            entry["within_epsilon_of"] = eps_of
            epsilon_entries.append(entry)
        else:
            dominated_entries.append(entry)

    unresolved_entries: list[dict[str, Any]] = []
    for rec in sorted(unknown_recs, key=lambda r: r.candidate_id):
        z_rec = signed_by_id[rec.candidate_id]
        dom_by = sorted(
            f.candidate_id for f in front_recs if _dominates(signed_by_id[f.candidate_id], z_rec)
        )
        entry = _record_to_dict(rec)
        if dom_by:
            entry["dominated_by"] = dom_by
            dominated_entries.append(entry)
        else:
            unresolved_entries.append(entry)
    dominated_entries.sort(key=lambda e: e["candidate_id"])

    infeasible_entries: list[dict[str, Any]] = []
    for rec in sorted(infeasible_recs, key=lambda r: r.candidate_id):
        entry = _record_to_dict(rec)
        entry["violated_constraints"] = sorted(
            name for name, val in rec.constraints.items() if val is False
        )
        infeasible_entries.append(entry)

    front_entries = [_record_to_dict(r) for r in front_recs]

    return {
        "objectives": [_objective_to_dict(o) for o in objs],
        "tie_fraction": _json_number(tf, "tie_fraction"),
        "front": front_entries,
        "epsilon_band": epsilon_entries,
        "dominated": dominated_entries,
        "unresolved": unresolved_entries,
        "infeasible": infeasible_entries,
        "front_ids": [e["candidate_id"] for e in front_entries],
        "epsilon_band_ids": [e["candidate_id"] for e in epsilon_entries],
        "dominated_ids": [e["candidate_id"] for e in dominated_entries],
        "unresolved_ids": [e["candidate_id"] for e in unresolved_entries],
        "infeasible_ids": [e["candidate_id"] for e in infeasible_entries],
    }


def _subset_score(
    subset: Sequence[str],
    active_scenarios: Sequence[str],
    regret_by_scenario: Mapping[str, Mapping[str, float]],
    unanimously_excluded_ids: frozenset[str] = frozenset(),
) -> tuple[int, float, float, int, int, float, tuple[str, ...]]:
    uncovered = 0
    finite_vals: list[float] = []
    worst = 0.0
    for s in active_scenarios:
        best_r = min(regret_by_scenario[s][c] for c in subset)
        if math.isinf(best_r):
            uncovered += 1
        else:
            finite_vals.append(best_r)
            if best_r > worst:
                worst = best_r
    excl_count = sum(1 for c in subset if c in unanimously_excluded_ids)
    member_uncovered = 0
    member_finite: list[float] = []
    for c in subset:
        for s in active_scenarios:
            r = regret_by_scenario[s][c]
            if math.isinf(r):
                member_uncovered += 1
            else:
                member_finite.append(r)
    member_mean = (
        sum(member_finite) / len(member_finite) if member_finite else math.inf
    )
    if uncovered > 0:
        mean_val = sum(finite_vals) / len(finite_vals) if finite_vals else math.inf
        return (
            uncovered,
            math.inf,
            mean_val,
            excl_count,
            member_uncovered,
            member_mean,
            tuple(sorted(subset)),
        )
    mean_val = sum(finite_vals) / len(finite_vals) if finite_vals else 0.0
    return (
        0,
        worst,
        mean_val,
        excl_count,
        member_uncovered,
        member_mean,
        tuple(sorted(subset)),
    )


def select_shortlist(
    records_by_scenario: Mapping[str, Sequence[EvaluationRecord]],
    objectives: Sequence[ObjectiveSpec],
    *,
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
    max_exact_combinations: int = 50_000,
) -> dict[str, Any]:
    """Select unanimous exclusions, strict K=1 consensus, and Minimax-Regret Top-K.

    Computes per-scenario feasible relative regret under ``primary_objective``
    (defaulting to ``objectives[0]``). Unknown-feasibility candidates within
    the scenario tie band block strict K=1 consensus with
    ``abstention_reason="unknown_feasibility"`` and are never unanimously
    excluded.
    """
    if not records_by_scenario:
        raise ValueError("records_by_scenario must be non-empty")
    objs = _validate_objectives(objectives)
    primary = _resolve_primary(objs, primary_objective)
    tf = _validate_tie_fraction(tie_fraction)
    _validate_nonneg_int(budget_k, "budget_k", minimum=1)
    _validate_nonneg_int(max_exact_combinations, "max_exact_combinations", minimum=1)

    scenario_ids = list(records_by_scenario.keys())
    all_candidates_ref: set[str] | None = None
    rec_map: dict[str, dict[str, EvaluationRecord]] = {}
    pareto_by_scenario: dict[str, dict[str, Any]] = {}

    for s in scenario_ids:
        recs = list(records_by_scenario[s])
        if not recs:
            raise ValueError(f"scenario {s!r} has no evaluation records")
        s_map: dict[str, EvaluationRecord] = {}
        for rec in recs:
            if rec.candidate_id in s_map:
                raise ValueError(
                    f"duplicate candidate_id {rec.candidate_id!r} in scenario {s!r}"
                )
            if primary.name not in rec.objectives:
                raise ValueError(
                    f"record {rec.candidate_id!r} in scenario {s!r} missing objective {primary.name!r}"
                )
            s_map[rec.candidate_id] = rec
        cset = set(s_map.keys())
        if all_candidates_ref is None:
            all_candidates_ref = cset
        elif cset != all_candidates_ref:
            raise ValueError(
                f"scenario {s!r} candidate set {sorted(cset)} does not match {sorted(all_candidates_ref)}"
            )
        rec_map[s] = s_map
        pareto_by_scenario[s] = pareto_frontier(recs, objs, tie_fraction=tf)

    all_candidates = sorted(all_candidates_ref or set())
    feasible_by_scenario: dict[str, list[str]] = {}
    regret_by_scenario: dict[str, dict[str, float]] = {}
    per_scenario_meta: dict[str, dict[str, Any]] = {}
    scenario_winners: list[str | None] = []
    any_empty_feasible = False
    any_unresolved_blocking = False
    any_tie_blocking = False
    all_unresolved: set[str] = set()

    for s in scenario_ids:
        s_map = rec_map[s]
        z_map = {cid: _signed_value(s_map[cid].objectives[primary.name], primary.direction) for cid in all_candidates}
        feas = sorted(cid for cid in all_candidates if s_map[cid].status == "feasible")
        unk = sorted(cid for cid in all_candidates if s_map[cid].status == "unknown")
        feasible_by_scenario[s] = feas

        if feas:
            z_best = min(z_map[cid] for cid in feas)
            limit = _tie_limit(z_best, tf)
            tied = sorted(cid for cid in feas if z_map[cid] <= limit)
            unresolved_s = sorted(cid for cid in unk if z_map[cid] <= limit)
            regret_s = {
                cid: _relative_regret(z_map[cid], z_best) if s_map[cid].status == "feasible" else math.inf
                for cid in all_candidates
            }
            best_json: int | float | None = _json_number(z_best, "z_best")
        else:
            any_empty_feasible = True
            tied = []
            unresolved_s = list(unk)
            regret_s = {cid: math.inf for cid in all_candidates}
            best_json = None

        all_unresolved.update(unresolved_s)
        regret_by_scenario[s] = regret_s
        if unresolved_s:
            any_unresolved_blocking = True
        if len(tied) > 1:
            any_tie_blocking = True
        winner = tied[0] if len(tied) == 1 and not unresolved_s else None
        scenario_winners.append(winner)

        per_scenario_meta[s] = {
            "winner": winner,
            "tied": tied,
            "unresolved": unresolved_s,
            "best_signed_objective": best_json,
            "feasible_count": len(feas),
            "unknown_count": len(unk),
            "infeasible_count": len(all_candidates) - len(feas) - len(unk),
            "regret_by_candidate": {
                cid: None if math.isinf(regret_s[cid]) else regret_s[cid] for cid in all_candidates
            },
        }

    # Strict K=1 consensus choice with honest abstention.
    if len(set(scenario_winners)) == 1 and scenario_winners[0] is not None:
        consensus_choice: str | None = scenario_winners[0]
        abstention_reason: str | None = None
    elif any_empty_feasible:
        consensus_choice = None
        abstention_reason = "no_feasible_candidate"
    elif any_unresolved_blocking:
        consensus_choice = None
        abstention_reason = "unknown_feasibility"
    elif any_tie_blocking:
        consensus_choice = None
        abstention_reason = "tie_in_scenario"
    else:
        consensus_choice = None
        abstention_reason = "scenario_disagreement"

    # Unanimous exclusions (never exclude any candidate with status == "unknown").
    dominated_feasible_by_scenario: dict[str, set[str]] = {
        s: {
            entry["candidate_id"]
            for entry in pareto_by_scenario[s]["dominated"]
            if entry["status"] == "feasible"
        }
        for s in scenario_ids
    }
    unanimous_exclusions: list[dict[str, Any]] = []
    for cid in all_candidates:
        statuses = {s: rec_map[s][cid].status for s in scenario_ids}
        if any(st == "unknown" for st in statuses.values()):
            continue
        is_infeas = {s: statuses[s] == "infeasible" for s in scenario_ids}
        is_dom = {s: cid in dominated_feasible_by_scenario[s] for s in scenario_ids}
        if all(is_infeas[s] or is_dom[s] for s in scenario_ids):
            if all(is_infeas.values()):
                reason = "infeasible"
            elif all(is_dom.values()):
                reason = "dominated"
            else:
                reason = "infeasible_or_dominated"
            unanimous_exclusions.append(
                {
                    "candidate_id": cid,
                    "reason": reason,
                    "per_scenario_status": {
                        s: "infeasible" if is_infeas[s] else "dominated" for s in scenario_ids
                    },
                }
            )

    # Minimax-Regret Top-K shortlist over scenarios that have at least one feasible candidate.
    excluded_ids = frozenset(row["candidate_id"] for row in unanimous_exclusions)
    active_scenarios = [s for s in scenario_ids if feasible_by_scenario[s]]
    infeasible_scenarios = [s for s in scenario_ids if not feasible_by_scenario[s]]
    pool = sorted(
        cid
        for cid in all_candidates
        if any(rec_map[s][cid].status == "feasible" for s in active_scenarios)
    )

    if not pool:
        shortlist_ids: list[str] = []
        solver = "no_feasible"
        worst_case_regret: float | None = None
        per_scenario_regret: dict[str, float | None] = {s: None for s in scenario_ids}
    else:
        effective_k = min(budget_k, len(pool))
        total_combos = math.comb(len(pool), effective_k)
        if len(pool) <= 24 and total_combos <= max_exact_combinations:
            solver = "exact_enum"
            best_combo: tuple[str, ...] | None = None
            best_key: tuple[int, float, float, int, int, float, tuple[str, ...]] | None = None
            for combo in itertools.combinations(pool, effective_k):
                key = _subset_score(combo, active_scenarios, regret_by_scenario, excluded_ids)
                if best_key is None or key < best_key:
                    best_key = key
                    best_combo = combo
            shortlist_ids = list(best_combo or ())
        else:
            solver = "greedy_exchange"
            selected: list[str] = []
            remaining = set(pool)
            for _ in range(effective_k):
                best_cand: str | None = None
                best_step_key: tuple[int, float, float, int, int, float, tuple[str, ...]] | None = (
                    None
                )
                for cand in sorted(remaining):
                    key = _subset_score(
                        (*selected, cand), active_scenarios, regret_by_scenario, excluded_ids
                    )
                    if best_step_key is None or key < best_step_key:
                        best_step_key = key
                        best_cand = cand
                assert best_cand is not None
                selected.append(best_cand)
                remaining.remove(best_cand)

            # Deterministic 1-swap local exchange improvement.
            cur_key = _subset_score(selected, active_scenarios, regret_by_scenario, excluded_ids)
            improved = True
            while improved:
                improved = False
                best_swap: tuple[int, str] | None = None
                best_swap_key = cur_key
                selected_set = set(selected)
                for idx in range(len(selected)):
                    for cand in sorted(pool):
                        if cand in selected_set:
                            continue
                        trial = list(selected)
                        trial[idx] = cand
                        tkey = _subset_score(
                            trial, active_scenarios, regret_by_scenario, excluded_ids
                        )
                        if tkey < best_swap_key:
                            best_swap_key = tkey
                            best_swap = (idx, cand)
                if best_swap is not None:
                    idx, cand = best_swap
                    selected[idx] = cand
                    cur_key = best_swap_key
                    improved = True
            shortlist_ids = sorted(selected)

        per_scenario_regret = {}
        for s in scenario_ids:
            if s in infeasible_scenarios:
                per_scenario_regret[s] = None
            else:
                r = min(regret_by_scenario[s][c] for c in shortlist_ids)
                per_scenario_regret[s] = None if math.isinf(r) else r
        if infeasible_scenarios or any(v is None for v in per_scenario_regret.values()):
            worst_case_regret = None
        else:
            worst_case_regret = max(float(v) for v in per_scenario_regret.values() if v is not None)

    # Discriminating parameters across shortlist candidates (and scenario winners if distinct).
    compare_ids = list(dict.fromkeys([*shortlist_ids, *(w for w in scenario_winners if w is not None)]))
    ref_scenario = scenario_ids[0]
    param_keys: set[str] = set()
    for cid in compare_ids:
        param_keys.update(rec_map[ref_scenario][cid].params.keys())
    discriminating_params: list[str] = []
    for pkey in sorted(param_keys):
        seen_vals = {
            _canonical_json_key(rec_map[ref_scenario][cid].params.get(pkey)) for cid in compare_ids
        }
        if len(seen_vals) > 1:
            discriminating_params.append(pkey)

    reduction_ratio = 1.0 - (len(shortlist_ids) / len(all_candidates)) if all_candidates else 0.0

    return {
        "primary_objective": primary.name,
        "budget_k": budget_k,
        "tie_fraction": _json_number(tf, "tie_fraction"),
        "candidate_count": len(all_candidates),
        "solver": solver,
        "consensus_choice": consensus_choice,
        "abstention_reason": abstention_reason,
        "shortlist_ids": shortlist_ids,
        "worst_case_regret": worst_case_regret,
        "per_scenario_regret": per_scenario_regret,
        "infeasible_scenarios": infeasible_scenarios,
        "reduction_ratio": reduction_ratio,
        "unanimous_exclusions": unanimous_exclusions,
        "unresolved_candidates": sorted(all_unresolved),
        "discriminating_params": discriminating_params,
        "per_scenario": per_scenario_meta,
        "pareto_by_scenario": pareto_by_scenario,
    }


def _margin_fields(threshold: float, nominal: float | None) -> tuple[float | None, float | None]:
    if nominal is None:
        return None, None
    nom = float(nominal)
    margin_abs = threshold - nom
    margin_rel = margin_abs / max(abs(nom), _EPS_DENOM)
    return (0.0 if margin_abs == 0.0 else margin_abs, 0.0 if margin_rel == 0.0 else margin_rel)


def scan_reversal_boundaries(
    evaluate_at: Callable[[float], Sequence[EvaluationRecord]],
    param_name: str,
    lo: float,
    hi: float,
    *,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    nominal: float | None = None,
    grid_points: int = 9,
    tol: float = 1e-3,
    max_iters: int = 16,
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
) -> dict[str, Any]:
    """Scan a 1D continuous parameter and bisect ranking reversals and feasibility cliffs."""
    _validate_nonempty_str(param_name, "param_name")
    lo_f = float(_validate_finite_real(lo, "lo"))
    hi_f = float(_validate_finite_real(hi, "hi"))
    if not (lo_f < hi_f):
        raise ValueError(f"lo must be strictly less than hi, got lo={lo_f}, hi={hi_f}")
    nom_f = None if nominal is None else float(_validate_finite_real(nominal, "nominal"))
    _validate_nonneg_int(grid_points, "grid_points", minimum=2)
    tol_f = float(_validate_finite_real(tol, "tol"))
    if tol_f <= 0.0:
        raise ValueError(f"tol must be > 0, got {tol!r}")
    _validate_nonneg_int(max_iters, "max_iters", minimum=1)
    tf = _validate_tie_fraction(tie_fraction)
    objs = _validate_objectives(objectives)
    primary = _resolve_primary(objs, primary_objective)

    cache: dict[float, dict[str, Any]] = {}

    def _eval_point(x: float) -> dict[str, Any]:
        xf = float(_validate_finite_real(x, param_name))
        if xf in cache:
            return cache[xf]
        recs = list(evaluate_at(xf))
        seen: set[str] = set()
        status_by_id: dict[str, Status] = {}
        constraints_by_id: dict[str, dict[str, bool | None]] = {}
        objectives_by_id: dict[str, float] = {}
        bottleneck_by_id: dict[str, dict[str, Any] | None] = {}
        feasible_ranked: list[tuple[float, str]] = []
        signed_feasible: list[tuple[Number, str]] = []

        for rec in recs:
            if rec.candidate_id in seen:
                raise ValueError(
                    f"duplicate candidate_id {rec.candidate_id!r} at {param_name}={xf}"
                )
            seen.add(rec.candidate_id)
            if primary.name not in rec.objectives:
                raise ValueError(
                    f"record {rec.candidate_id!r} missing primary objective {primary.name!r}"
                )
            status_by_id[rec.candidate_id] = rec.status
            constraints_by_id[rec.candidate_id] = dict(rec.constraints)
            objectives_by_id[rec.candidate_id] = float(
                _json_number(rec.objectives[primary.name], primary.name)
            )
            bottleneck_by_id[rec.candidate_id] = (
                None if rec.bottleneck is None else _json_sanitize(dict(rec.bottleneck))
            )
            if rec.status == "feasible":
                z = _signed_value(rec.objectives[primary.name], primary.direction)
                signed_feasible.append((z, rec.candidate_id))
                feasible_ranked.append((float(z), rec.candidate_id))

        if signed_feasible:
            signed_feasible.sort(key=lambda item: (float(item[0]), item[1]))
            best_z = signed_feasible[0][0]
            limit = _tie_limit(best_z, tf)
            winner: str | None = signed_feasible[0][1]
            tied = sorted(cid for z, cid in signed_feasible if z <= limit)
        else:
            winner = None
            tied = []

        snap = {
            "x": xf,
            "winner": winner,
            "tied": tied,
            "status_by_id": status_by_id,
            "constraints_by_id": constraints_by_id,
            "objectives_by_id": objectives_by_id,
            "bottleneck_by_id": bottleneck_by_id,
        }
        cache[xf] = snap
        return snap

    xs = [lo_f + (hi_f - lo_f) * i / (grid_points - 1) for i in range(grid_points)]
    samples = [_eval_point(x) for x in xs]

    ranking_reversals: list[dict[str, Any]] = []
    feasibility_cliffs: list[dict[str, Any]] = []

    for i in range(len(samples) - 1):
        s0, s1 = samples[i], samples[i + 1]

        # 1. Ranking reversal bisection.
        if s0["winner"] != s1["winner"]:
            a, sa = s0["x"], s0
            b, sb = s1["x"], s1
            iters = 0
            while (b - a) > tol_f and iters < max_iters:
                mid = 0.5 * (a + b)
                if mid == a or mid == b:
                    break
                sm = _eval_point(mid)
                iters += 1
                if sm["winner"] == sa["winner"]:
                    a, sa = mid, sm
                else:
                    b, sb = mid, sm
            threshold = 0.5 * (a + b)
            margin_abs, margin_rel = _margin_fields(threshold, nom_f)
            ranking_reversals.append(
                {
                    "kind": "ranking_reversal",
                    "param": param_name,
                    "lo": a,
                    "hi": b,
                    "threshold": threshold,
                    "left_winner": sa["winner"],
                    "right_winner": sb["winner"],
                    "left_bottleneck": (
                        None
                        if sa["winner"] is None
                        else sa["bottleneck_by_id"].get(sa["winner"])
                    ),
                    "right_bottleneck": (
                        None
                        if sb["winner"] is None
                        else sb["bottleneck_by_id"].get(sb["winner"])
                    ),
                    "iterations": iters,
                    "converged": (b - a) <= tol_f,
                    "margin_abs": margin_abs,
                    "margin_rel": margin_rel,
                }
            )

        # 2. Per-candidate feasibility cliff bisection.
        all_cids = sorted(set(s0["status_by_id"]) | set(s1["status_by_id"]))
        for cid in all_cids:
            st0 = s0["status_by_id"].get(cid)
            st1 = s1["status_by_id"].get(cid)
            if st0 == st1:
                continue
            a, sa = s0["x"], s0
            b, sb = s1["x"], s1
            iters = 0
            while (b - a) > tol_f and iters < max_iters:
                mid = 0.5 * (a + b)
                if mid == a or mid == b:
                    break
                sm = _eval_point(mid)
                iters += 1
                if sm["status_by_id"].get(cid) == sa["status_by_id"].get(cid):
                    a, sa = mid, sm
                else:
                    b, sb = mid, sm
            threshold = 0.5 * (a + b)
            margin_abs, margin_rel = _margin_fields(threshold, nom_f)
            c_left = sa["constraints_by_id"].get(cid, {})
            c_right = sb["constraints_by_id"].get(cid, {})
            changed = sorted(
                k for k in (set(c_left) | set(c_right)) if c_left.get(k) != c_right.get(k)
            )
            feasibility_cliffs.append(
                {
                    "kind": "feasibility_cliff",
                    "param": param_name,
                    "candidate_id": cid,
                    "lo": a,
                    "hi": b,
                    "threshold": threshold,
                    "left_status": sa["status_by_id"].get(cid),
                    "right_status": sb["status_by_id"].get(cid),
                    "changed_constraints": changed,
                    "iterations": iters,
                    "converged": (b - a) <= tol_f,
                    "margin_abs": margin_abs,
                    "margin_rel": margin_rel,
                }
            )

    return {
        "kind": "boundary1d",
        "param": param_name,
        "lo": lo_f,
        "hi": hi_f,
        "nominal": nom_f,
        "grid_points": grid_points,
        "tol": tol_f,
        "max_iters": max_iters,
        "primary_objective": primary.name,
        "tie_fraction": _json_number(tf, "tie_fraction"),
        "samples": samples,
        "ranking_reversals": ranking_reversals,
        "feasibility_cliffs": feasibility_cliffs,
        "eval_count": len(cache),
        "constraints": [_constraint_to_dict(c) for c in constraints],
    }


def _bottleneck_label(bn: Mapping[str, Any] | None) -> str | None:
    if not bn:
        return None
    for key in ("id", "scope", "primary_scope", "name", "kind"):
        val = bn.get(key)
        if isinstance(val, str) and val:
            return val
    return None


def scan_2d_phase_diagram(
    evaluate_at: Callable[[float, float], Sequence[EvaluationRecord]],
    x_name: str,
    x_values: Sequence[float],
    y_name: str,
    y_values: Sequence[float],
    *,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
) -> dict[str, Any]:
    """Evaluate a 2D parameter grid and record winners, fronts, and primary bottlenecks."""
    _validate_nonempty_str(x_name, "x_name")
    _validate_nonempty_str(y_name, "y_name")
    xs = [float(_validate_finite_real(x, x_name)) for x in x_values]
    ys = [float(_validate_finite_real(y, y_name)) for y in y_values]
    if not xs or not ys:
        raise ValueError("x_values and y_values must both be non-empty")
    tf = _validate_tie_fraction(tie_fraction)
    objs = _validate_objectives(objectives)
    primary = _resolve_primary(objs, primary_objective)

    cells: list[dict[str, Any]] = []
    winners_seen: set[str] = set()

    for y in ys:
        for x in xs:
            recs = list(evaluate_at(x, y))
            pf = pareto_frontier(recs, objs, tie_fraction=tf)
            feas = [r for r in recs if r.status == "feasible"]
            if feas:
                feas.sort(
                    key=lambda r: (
                        float(_signed_value(r.objectives[primary.name], primary.direction)),
                        r.candidate_id,
                    )
                )
                top = feas[0]
                winner: str | None = top.candidate_id
                winner_obj: float | int | None = _json_number(
                    top.objectives[primary.name], primary.name
                )
                winner_bn = _bottleneck_label(top.bottleneck)
                winners_seen.add(winner)
            else:
                winner = None
                winner_obj = None
                winner_bn = None

            cells.append(
                {
                    "x": x,
                    "y": y,
                    "winner": winner,
                    "winner_objective": winner_obj,
                    "winner_bottleneck": winner_bn,
                    "front_ids": pf["front_ids"],
                    "unresolved_ids": pf["unresolved_ids"],
                    "feasible_count": len(feas),
                    "unknown_count": sum(1 for r in recs if r.status == "unknown"),
                    "infeasible_count": len(pf["infeasible"]),
                }
            )

    return {
        "kind": "phase2d",
        "x_name": x_name,
        "y_name": y_name,
        "x_values": xs,
        "y_values": ys,
        "primary_objective": primary.name,
        "tie_fraction": _json_number(tf, "tie_fraction"),
        "cells": cells,
        "winners": sorted(winners_seen),
        "constraints": [_constraint_to_dict(c) for c in constraints],
    }


def _fmt_num(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, float):
        if abs(val) >= 1000 or (0 < abs(val) < 1e-3):
            return f"{val:.4g}"
        return f"{val:.4f}".rstrip("0").rstrip(".") or "0"
    return str(val)


def export_dse_markdown(report: Mapping[str, Any]) -> str:
    """Render a zero-dependency L1 Markdown report from a DSE result dictionary."""
    lines: list[str] = ["# InfraRig Constrained DSE Report", ""]

    meta_parts: list[str] = []
    if "schema" in report:
        meta_parts.append(f"schema=`{report['schema']}`")
    if report.get("evidence_mode"):
        meta_parts.append(f"evidence=`{report['evidence_mode']}`")
    if report.get("space_digest"):
        meta_parts.append(f"space_digest=`{report['space_digest']}`")
    if meta_parts:
        lines.append(" · ".join(meta_parts))
        lines.append("")

    # Objectives & Constraints.
    objs = report.get("objectives") or []
    if objs:
        lines.append("## Objectives & Constraints")
        lines.append("")
        lines.append("| Objective | Direction | Unit | Boundary | Tie Band |")
        lines.append("| --- | --- | --- | --- | --- |")
        for o in objs:
            lines.append(
                f"| `{o['name']}` | {o['direction']} | {o['unit']} | {o['boundary']} | "
                f"{_fmt_num(o.get('tie_fraction'))} |"
            )
        lines.append("")

    cons = report.get("constraints") or []
    if cons:
        lines.append("| Constraint | Op | Limit | Unit | Hard |")
        lines.append("| --- | --- | --- | --- | --- |")
        for c in cons:
            lines.append(
                f"| `{c['name']}` | `{c['op']}` | `{_fmt_num(c.get('limit'))}` | "
                f"{c.get('unit', '')} | {c.get('hard', True)} |"
            )
        lines.append("")

    # Pareto Frontier section (standalone or per-scenario).
    pareto_map: dict[str, Mapping[str, Any]] = {}
    if isinstance(report.get("pareto_by_scenario"), Mapping):
        pareto_map = dict(report["pareto_by_scenario"])
    elif "front" in report and "infeasible" in report:
        pareto_map = {"default": report}

    if pareto_map:
        lines.append("## Pareto Frontier")
        lines.append("")
        lines.append("| Scenario | Front | Epsilon Band | Dominated | Unresolved | Infeasible |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for sid, pf in pareto_map.items():
            lines.append(
                f"| `{sid}` | `{', '.join(pf.get('front_ids', [])) or '-'}` | "
                f"`{', '.join(pf.get('epsilon_band_ids', [])) or '-'}` | "
                f"`{', '.join(pf.get('dominated_ids', [])) or '-'}` | "
                f"`{', '.join(pf.get('unresolved_ids', [])) or '-'}` | "
                f"`{', '.join(pf.get('infeasible_ids', [])) or '-'}` |"
            )
        lines.append("")

    # Unanimous Exclusions.
    excl = report.get("unanimous_exclusions")
    if excl is not None:
        lines.append("## Unanimous Exclusions")
        lines.append("")
        if excl:
            lines.append("| Candidate | Reason |")
            lines.append("| --- | --- |")
            for row in excl:
                lines.append(f"| `{row['candidate_id']}` | `{row['reason']}` |")
        else:
            lines.append("_None_")
        lines.append("")

    # Shortlist & Consensus.
    sl = report.get("shortlist") if isinstance(report.get("shortlist"), Mapping) else (
        report if "shortlist_ids" in report else None
    )
    if sl is not None:
        lines.append("## Consensus & Shortlist")
        lines.append("")
        choice = report.get("consensus_choice", sl.get("consensus_choice"))
        abstain = report.get("abstention_reason", sl.get("abstention_reason"))
        if choice is None:
            lines.append(f"- **Consensus (K=1):** `null` (abstention: `{abstain}`)")
        else:
            lines.append(f"- **Consensus (K=1):** `{choice}`")
        lines.append(
            f"- **Shortlist (K={sl.get('budget_k')}, solver=`{sl.get('solver')}`):** "
            f"`{', '.join(sl.get('shortlist_ids', [])) or '-'}`"
        )
        lines.append(f"- **Worst-case Regret:** `{_fmt_num(sl.get('worst_case_regret'))}`")
        lines.append(f"- **Reduction Ratio:** `{_fmt_num(sl.get('reduction_ratio'))}`")
        if sl.get("unresolved_candidates"):
            lines.append(
                f"- **Unresolved Candidates:** `{', '.join(sl['unresolved_candidates'])}`"
            )
        lines.append("")

    # Reversal Boundaries & Feasibility Cliffs.
    boundaries: list[Mapping[str, Any]] = []
    if isinstance(report.get("reversal_boundaries"), Sequence) and not isinstance(
        report.get("reversal_boundaries"), (str, bytes)
    ):
        boundaries = list(report["reversal_boundaries"])
    elif "ranking_reversals" in report or "feasibility_cliffs" in report:
        boundaries = [report]
    elif "cells" in report and "x_name" in report:
        boundaries = [report]

    if boundaries:
        lines.append("## Reversal Boundaries & Phase Diagrams")
        lines.append("")
        for item in boundaries:
            if "cells" in item and "x_name" in item:
                lines.append(
                    f"- **2D Phase Diagram** (`{item['x_name']}` × `{item['y_name']}`): "
                    f"{len(item['cells'])} cells, winners=`{', '.join(item.get('winners', [])) or '-'}`"
                )
            else:
                param = item.get("param", "?")
                for rev in item.get("ranking_reversals", []):
                    lines.append(
                        f"- **Ranking reversal** on `{param}`: "
                        f"`{rev.get('left_winner')}` -> `{rev.get('right_winner')}` "
                        f"at `{_fmt_num(rev.get('threshold'))}` "
                        f"(bracket `[{_fmt_num(rev.get('lo'))}, {_fmt_num(rev.get('hi'))}]`)"
                    )
                for cliff in item.get("feasibility_cliffs", []):
                    lines.append(
                        f"- **Feasibility cliff** on `{param}` for `{cliff.get('candidate_id')}`: "
                        f"`{cliff.get('left_status')}` -> `{cliff.get('right_status')}` "
                        f"at `{_fmt_num(cliff.get('threshold'))}` "
                        f"(constraints: `{', '.join(cliff.get('changed_constraints', [])) or '-'}`)"
                    )
        lines.append("")

    # Bottleneck Shifts.
    shifts = report.get("bottleneck_shifts")
    if shifts:
        lines.append("## Bottleneck Shifts")
        lines.append("")
        for sh in shifts:
            src = sh.get("from", sh.get("from_bottleneck", "?"))
            dst = sh.get("to", sh.get("to_bottleneck", "?"))
            ctx = sh.get("param") or sh.get("candidate_id") or ""
            suffix = f" ({ctx})" if ctx else ""
            lines.append(f"- `{src}` -> `{dst}`{suffix}")
        lines.append("")

    # Cost Accounting.
    cost = report.get("cost_accounting")
    if isinstance(cost, Mapping) and cost:
        lines.append("## Cost Accounting")
        lines.append("")
        for key in sorted(cost):
            lines.append(f"- **{key}:** `{_fmt_num(cost[key])}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="system-ui, -apple-system, sans-serif">',
        f'  <rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'  <text x="20" y="28" font-size="15" font-weight="600" fill="#111827">'
        f"{html.escape(title, quote=True)}</text>",
    ]


def _export_pareto_svg(
    report: Mapping[str, Any],
    x_objective: str | None,
    y_objective: str | None,
) -> str:
    if isinstance(report.get("pareto_by_scenario"), Mapping) and report["pareto_by_scenario"]:
        first_sid = next(iter(report["pareto_by_scenario"]))
        pf = report["pareto_by_scenario"][first_sid]
        title = f"Constrained Pareto Frontier ({first_sid})"
    else:
        pf = report
        title = "Constrained Pareto Frontier"

    objs = pf.get("objectives") or report.get("objectives") or []
    obj_names = [o["name"] for o in objs]
    x_name = x_objective or (obj_names[0] if obj_names else "x")
    y_name = y_objective or (obj_names[1] if len(obj_names) > 1 else x_name)
    obj_units = {o["name"]: o.get("unit", "") for o in objs}

    groups = (
        ("front", "#059669", "circle"),
        ("epsilon_band", "#2563eb", "circle"),
        ("dominated", "#64748b", "circle"),
        ("unresolved", "#d97706", "diamond"),
        ("infeasible", "#dc2626", "cross"),
    )

    points: list[tuple[str, str, str, float, float, Mapping[str, Any]]] = []
    for key, color, shape in groups:
        for entry in pf.get(key, ()):
            o_map = entry.get("objectives", {})
            if x_name not in o_map or y_name not in o_map:
                continue
            xv = float(o_map[x_name])
            yv = float(o_map[y_name])
            if not (math.isfinite(xv) and math.isfinite(yv)):
                continue
            points.append((key, color, shape, xv, yv, entry))

    width, height = 760, 440
    left_pad, right_pad, top_pad, bottom_pad = 78, 165, 58, 60
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    out = _svg_header(width, height, title)

    # Frame.
    out.append(
        f'  <rect x="{left_pad}" y="{top_pad}" width="{plot_w}" height="{plot_h}" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>'
    )

    if not points:
        out.append(
            f'  <text x="{left_pad + plot_w / 2:.1f}" y="{top_pad + plot_h / 2:.1f}" '
            f'text-anchor="middle" font-size="13" fill="#64748b">No finite points to plot</text>'
        )
    else:
        xs = [p[3] for p in points]
        ys = [p[4] for p in points]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        x_span = x_max - x_min
        y_span = y_max - y_min
        if x_span == 0.0:
            x_min -= 0.5
            x_span = 1.0
        else:
            pad = 0.08 * x_span
            x_min -= pad
            x_span += 2.0 * pad
        if y_span == 0.0:
            y_min -= 0.5
            y_span = 1.0
        else:
            pad = 0.08 * y_span
            y_min -= pad
            y_span += 2.0 * pad

        for step in range(5):
            frac = step / 4.0
            px = left_pad + frac * plot_w
            py = top_pad + plot_h - frac * plot_h
            xv = x_min + frac * x_span
            yv = y_min + frac * y_span
            out.append(
                f'  <line x1="{px:.1f}" y1="{top_pad}" x2="{px:.1f}" '
                f'y2="{top_pad + plot_h}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            out.append(
                f'  <line x1="{left_pad}" y1="{py:.1f}" x2="{left_pad + plot_w}" '
                f'y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1"/>'
            )
            out.append(
                f'  <text x="{px:.1f}" y="{top_pad + plot_h + 18}" text-anchor="middle" '
                f'font-size="10" fill="#475569">{_fmt_num(xv)}</text>'
            )
            out.append(
                f'  <text x="{left_pad - 8}" y="{py + 3:.1f}" text-anchor="end" '
                f'font-size="10" fill="#475569">{_fmt_num(yv)}</text>'
            )

        for key, color, shape, xv, yv, entry in points:
            cx = left_pad + ((xv - x_min) / x_span) * plot_w
            cy = top_pad + plot_h - ((yv - y_min) / y_span) * plot_h
            cid = str(entry.get("candidate_id", "?"))
            tip = html.escape(
                f"{cid} [{key}]: {x_name}={_fmt_num(xv)}, {y_name}={_fmt_num(yv)}", quote=True
            )
            if shape == "circle":
                out.append(
                    f'  <circle cx="{cx:.2f}" cy="{cy:.2f}" r="5.5" fill="{color}" '
                    f'stroke="#ffffff" stroke-width="1.2"><title>{tip}</title></circle>'
                )
            elif shape == "diamond":
                pts = (
                    f"{cx:.2f},{cy - 6:.2f} {cx + 6:.2f},{cy:.2f} "
                    f"{cx:.2f},{cy + 6:.2f} {cx - 6:.2f},{cy:.2f}"
                )
                out.append(
                    f'  <polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.1">'
                    f"<title>{tip}</title></polygon>"
                )
            else:
                out.append(
                    f'  <g stroke="{color}" stroke-width="2"><title>{tip}</title>'
                    f'<line x1="{cx - 4.5:.2f}" y1="{cy - 4.5:.2f}" x2="{cx + 4.5:.2f}" y2="{cy + 4.5:.2f}"/>'
                    f'<line x1="{cx - 4.5:.2f}" y1="{cy + 4.5:.2f}" x2="{cx + 4.5:.2f}" y2="{cy - 4.5:.2f}"/>'
                    f"</g>"
                )
            out.append(
                f'  <text x="{cx + 8:.2f}" y="{cy + 3:.2f}" font-size="10" fill="#1e293b">'
                f"{html.escape(cid, quote=True)}</text>"
            )

    # Axis labels.
    x_label = f"{x_name} ({obj_units[x_name]})" if obj_units.get(x_name) else x_name
    y_label = f"{y_name} ({obj_units[y_name]})" if obj_units.get(y_name) else y_name
    out.append(
        f'  <text x="{left_pad + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'font-size="12" fill="#334155">{html.escape(x_label, quote=True)}</text>'
    )
    out.append(
        f'  <text x="20" y="{top_pad + plot_h / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#334155" transform="rotate(-90 20 {top_pad + plot_h / 2:.1f})">'
        f"{html.escape(y_label, quote=True)}</text>"
    )

    # Legend.
    lx = left_pad + plot_w + 18
    ly = top_pad + 14
    for key, color, _ in groups:
        out.append(f'  <rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color}"/>')
        out.append(
            f'  <text x="{lx + 16}" y="{ly}" font-size="11" fill="#334155">'
            f"{html.escape(key, quote=True)}</text>"
        )
        ly += 20

    out.append("</svg>")
    return "\n".join(out) + "\n"


def _extract_boundary1d(report: Mapping[str, Any]) -> Mapping[str, Any]:
    if "samples" in report:
        return report
    items = report.get("reversal_boundaries") or ()
    for item in items:
        if isinstance(item, Mapping) and "samples" in item:
            return item
    raise ValueError("report does not contain a 1D reversal boundary scan")


def _export_boundary1d_svg(report: Mapping[str, Any]) -> str:
    scan = _extract_boundary1d(report)
    param = str(scan.get("param", "param"))
    lo = float(scan.get("lo", 0.0))
    hi = float(scan.get("hi", 1.0))
    span = hi - lo if hi > lo else 1.0
    samples = list(scan.get("samples", ()))
    revs = list(scan.get("ranking_reversals", ()))
    cliffs = list(scan.get("feasibility_cliffs", ()))
    nominal = scan.get("nominal")

    width, height = 760, 260
    left_pad, right_pad, top_pad, bar_h = 54, 150, 72, 44
    plot_w = width - left_pad - right_pad
    out = _svg_header(width, height, f"1D Reversal & Cliff Scan ({param})")

    winners = sorted({s["winner"] for s in samples if s.get("winner") is not None})
    color_map = {w: _PALETTE[i % len(_PALETTE)] for i, w in enumerate(winners)}

    def _px(x: float) -> float:
        return left_pad + ((x - lo) / span) * plot_w

    out.append(
        f'  <rect x="{left_pad}" y="{top_pad}" width="{plot_w}" height="{bar_h}" '
        f'fill="#e2e8f0" stroke="#94a3b8" stroke-width="1"/>'
    )

    for i in range(max(0, len(samples) - 1)):
        x0 = _px(float(samples[i]["x"]))
        x1 = _px(float(samples[i + 1]["x"]))
        w_label = samples[i].get("winner")
        fill = color_map.get(w_label, "#cbd5e1") if w_label is not None else "#cbd5e1"
        tip = html.escape(
            f"{param} in [{_fmt_num(samples[i]['x'])}, {_fmt_num(samples[i + 1]['x'])}]: "
            f"winner={w_label or 'none'}",
            quote=True,
        )
        out.append(
            f'  <rect x="{x0:.2f}" y="{top_pad}" width="{max(1.0, x1 - x0):.2f}" '
            f'height="{bar_h}" fill="{fill}" opacity="0.85"><title>{tip}</title></rect>'
        )

    for rev in revs:
        tx = _px(float(rev["threshold"]))
        tip = html.escape(
            f"reversal {rev.get('left_winner')} -> {rev.get('right_winner')} "
            f"@ {_fmt_num(rev['threshold'])}",
            quote=True,
        )
        out.append(
            f'  <line x1="{tx:.2f}" y1="{top_pad - 12}" x2="{tx:.2f}" '
            f'y2="{top_pad + bar_h + 12}" stroke="#111827" stroke-width="2" '
            f'stroke-dasharray="4,3"><title>{tip}</title></line>'
        )

    for cliff in cliffs:
        tx = _px(float(cliff["threshold"]))
        tip = html.escape(
            f"cliff {cliff.get('candidate_id')}: {cliff.get('left_status')} -> "
            f"{cliff.get('right_status')} @ {_fmt_num(cliff['threshold'])}",
            quote=True,
        )
        out.append(
            f'  <line x1="{tx:.2f}" y1="{top_pad - 8}" x2="{tx:.2f}" '
            f'y2="{top_pad + bar_h + 8}" stroke="#dc2626" stroke-width="2"><title>{tip}</title></line>'
        )

    if nominal is not None:
        nx = _px(float(nominal))
        out.append(
            f'  <circle cx="{nx:.2f}" cy="{top_pad + bar_h / 2:.2f}" r="5" '
            f'fill="#ffffff" stroke="#111827" stroke-width="2">'
            f'<title>{html.escape(f"nominal={_fmt_num(nominal)}", quote=True)}</title></circle>'
        )

    for step in range(5):
        frac = step / 4.0
        tx = left_pad + frac * plot_w
        xv = lo + frac * span
        out.append(
            f'  <text x="{tx:.1f}" y="{top_pad + bar_h + 28}" text-anchor="middle" '
            f'font-size="10" fill="#475569">{_fmt_num(xv)}</text>'
        )

    out.append(
        f'  <text x="{left_pad + plot_w / 2:.1f}" y="{height - 20}" text-anchor="middle" '
        f'font-size="12" fill="#334155">{html.escape(param, quote=True)}</text>'
    )

    lx = left_pad + plot_w + 18
    ly = top_pad + 10
    for w in winners:
        out.append(
            f'  <rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color_map[w]}"/>'
        )
        out.append(
            f'  <text x="{lx + 16}" y="{ly}" font-size="11" fill="#334155">'
            f"{html.escape(w, quote=True)}</text>"
        )
        ly += 18
    out.append(
        f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 12}" y2="{ly - 4}" '
        f'stroke="#111827" stroke-width="2" stroke-dasharray="3,2"/>'
    )
    out.append(
        f'  <text x="{lx + 16}" y="{ly}" font-size="10" fill="#475569">reversal</text>'
    )
    ly += 16
    out.append(
        f'  <line x1="{lx}" y1="{ly - 4}" x2="{lx + 12}" y2="{ly - 4}" '
        f'stroke="#dc2626" stroke-width="2"/>'
    )
    out.append(
        f'  <text x="{lx + 16}" y="{ly}" font-size="10" fill="#475569">cliff</text>'
    )

    out.append("</svg>")
    return "\n".join(out) + "\n"


def _extract_phase2d(report: Mapping[str, Any]) -> Mapping[str, Any]:
    if "cells" in report and "x_name" in report:
        return report
    items = report.get("reversal_boundaries") or ()
    for item in items:
        if isinstance(item, Mapping) and "cells" in item and "x_name" in item:
            return item
    raise ValueError("report does not contain a 2D phase diagram")


def _export_phase2d_svg(report: Mapping[str, Any]) -> str:
    phase = _extract_phase2d(report)
    x_name = str(phase.get("x_name", "x"))
    y_name = str(phase.get("y_name", "y"))
    xs = list(phase.get("x_values", ()))
    ys = list(phase.get("y_values", ()))
    cells = list(phase.get("cells", ()))
    winners = list(phase.get("winners", ()))
    color_map = {w: _PALETTE[i % len(_PALETTE)] for i, w in enumerate(winners)}

    width, height = 760, 420
    left_pad, right_pad, top_pad, bottom_pad = 78, 165, 58, 60
    plot_w = width - left_pad - right_pad
    plot_h = height - top_pad - bottom_pad
    nx = max(1, len(xs))
    ny = max(1, len(ys))
    cw = plot_w / nx
    ch = plot_h / ny

    x_idx = {float(x): i for i, x in enumerate(xs)}
    y_idx = {float(y): j for j, y in enumerate(ys)}
    out = _svg_header(width, height, f"2D Phase Diagram ({x_name} x {y_name})")

    for cell in cells:
        i = x_idx.get(float(cell["x"]), 0)
        j = y_idx.get(float(cell["y"]), 0)
        px = left_pad + i * cw
        py = top_pad + (ny - 1 - j) * ch
        w_label = cell.get("winner")
        fill = color_map.get(w_label, "#cbd5e1") if w_label is not None else "#cbd5e1"
        tip = html.escape(
            f"{x_name}={_fmt_num(cell['x'])}, {y_name}={_fmt_num(cell['y'])}: "
            f"winner={w_label or 'none'}, bn={cell.get('winner_bottleneck') or '-'}",
            quote=True,
        )
        out.append(
            f'  <rect x="{px:.2f}" y="{py:.2f}" width="{cw:.2f}" height="{ch:.2f}" '
            f'fill="{fill}" stroke="#ffffff" stroke-width="1"><title>{tip}</title></rect>'
        )
        if w_label is not None:
            out.append(
                f'  <text x="{px + cw / 2:.2f}" y="{py + ch / 2 + 4:.2f}" '
                f'text-anchor="middle" font-size="10" fill="#ffffff">'
                f"{html.escape(str(w_label), quote=True)}</text>"
            )

    for i, x in enumerate(xs):
        out.append(
            f'  <text x="{left_pad + (i + 0.5) * cw:.1f}" y="{top_pad + plot_h + 18}" '
            f'text-anchor="middle" font-size="10" fill="#475569">{_fmt_num(x)}</text>'
        )
    for j, y in enumerate(ys):
        out.append(
            f'  <text x="{left_pad - 8}" y="{top_pad + (ny - 1 - j + 0.5) * ch + 4:.1f}" '
            f'text-anchor="end" font-size="10" fill="#475569">{_fmt_num(y)}</text>'
        )

    out.append(
        f'  <text x="{left_pad + plot_w / 2:.1f}" y="{height - 16}" text-anchor="middle" '
        f'font-size="12" fill="#334155">{html.escape(x_name, quote=True)}</text>'
    )
    out.append(
        f'  <text x="20" y="{top_pad + plot_h / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#334155" transform="rotate(-90 20 {top_pad + plot_h / 2:.1f})">'
        f"{html.escape(y_name, quote=True)}</text>"
    )

    lx = left_pad + plot_w + 18
    ly = top_pad + 14
    for w in winners:
        out.append(
            f'  <rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="{color_map[w]}"/>'
        )
        out.append(
            f'  <text x="{lx + 16}" y="{ly}" font-size="11" fill="#334155">'
            f"{html.escape(str(w), quote=True)}</text>"
        )
        ly += 20
    out.append(
        f'  <rect x="{lx}" y="{ly - 9}" width="10" height="10" rx="2" fill="#cbd5e1"/>'
    )
    out.append(f'  <text x="{lx + 16}" y="{ly}" font-size="11" fill="#64748b">infeasible</text>')

    out.append("</svg>")
    return "\n".join(out) + "\n"


def export_dse_svg(
    report: Mapping[str, Any],
    *,
    x_objective: str | None = None,
    y_objective: str | None = None,
    mode: ExportMode = "pareto",
) -> str:
    """Render a self-contained L1 SVG chart for Pareto, 1D boundary, or 2D phase results."""
    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if mode == "pareto":
        return _export_pareto_svg(report, x_objective, y_objective)
    if mode == "boundary1d":
        return _export_boundary1d_svg(report)
    return _export_phase2d_svg(report)


__all__ = [
    "ConstraintSpec",
    "EvaluationRecord",
    "ObjectiveSpec",
    "evaluate_constraints",
    "export_dse_markdown",
    "export_dse_svg",
    "pareto_frontier",
    "scan_2d_phase_diagram",
    "scan_reversal_boundaries",
    "select_shortlist",
]
