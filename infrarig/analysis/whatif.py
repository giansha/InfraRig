"""Pure Layer 1 What-If counterfactual headroom, causal delta, drift guardrail, and ledger kernel.

Mathematical Model:
    1. Overlap-Aware Critical-Path Headroom (``analyze_critical_path_headroom``):
       Given half-open spans ``I_k = [s_k, e_k)`` with ``e_k > s_k`` over ``[0, T_wall]``
       (``T_wall = sim_end_ns``), normalized to logical stage labels ``c in S`` via
       ``actor_stages`` (for ``:alpha`` startup spans), built-in sub-phase suffix stripping
       (``_fixed``, ``_alpha``, ``_sched``, ``_post``, ``_h<digits>``), and optional
       ``stage_aliases``:

       Partition ``[0, T_wall]`` at all distinct sorted interval endpoints
       ``0 = t_0 < t_1 < ... < t_m = T_wall`` using exact ``Fraction`` arithmetic. On each
       elementary slice ``Delta_j = [t_j, t_{j+1})`` of width ``w_j = t_{j+1} - t_j``, let
       ``A_j`` be active stages and ``G_j`` be active declared groups (stages outside declared
       ``groups`` belong to non-competing ``"_ungrouped"``):
           active_union_ns   = sum_{j : A_j != empty} w_j
           idle_gap_ns       = T_wall - active_union_ns
           busy_ns[c]        = sum_{j : c in A_j} w_j
           exclusive_ns[c]   = sum_{j : A_j == {c}} w_j
           overlapped_ns[c]  = busy_ns[c] - exclusive_ns[c]
           group_busy_ns[g]      = sum_{j : g in G_j} w_j
           group_exclusive_ns[g] = sum_{j : G_j == {g}} w_j
           group_exposed_ns[c]   = sum_{j : c in A_j and G_j == {g(c)}} w_j

       When ``>= 2`` declared groups are active, let the dominant stream be
       ``g* = argmax_g group_busy_ns[g]`` (tie-broken lexicographically). The parallel cliff
       slack before ``g*`` flips to a subordinate stream is:
           slack_to_flip_ns = group_exclusive_ns[g*]
       Order-invariant effective single-lever headroom is:
           effective_headroom_ns[c] = min(busy_ns[c], slack_to_flip_ns)   for c in g*
                                    = group_exposed_ns[c]                 for c in g != g*
                                    = exclusive_ns[c] (if overlapped) else busy_ns[c]  for _ungrouped
       When fewer than 2 declared groups are active, ``effective_headroom_ns[c] = busy_ns[c]``.
       Stages rank deterministically by ``(-effective_headroom_ns[c], -busy_ns[c], c)``.

    2. Concurrency-Safe Parent-Child Causal Delta (``compare_trial_delta``):
       For reference and candidate trials, computes direction-aligned ``improvement_pct`` per
       ``ObjectiveSpec``, constraint feasibility transitions, and overlap absorption:
           delta_wall = T_wall^ref - T_wall^cand
           delta_eff  = max_{g in decl} max(0, group_busy^ref[g] - group_busy^cand[g])
                        + delta_ungrouped_and_idle      (if >= 2 declared groups)
                      = sum_c (busy^ref[c] - busy^cand[c]) + delta_idle   (single stream)
           overlap_absorption_ns = max(0, delta_eff - delta_wall)
           wall_realization_ratio = delta_wall / delta_eff   (when delta_eff > 0)
       Flags ``overlap_absorbed = True`` iff ``>= 2`` declared groups, ``delta_eff > 0``,
       ``wall_realization_ratio < 0.60``, and ``overlap_absorption_ns > 0``.

    3. Calibration Extrapolation Drift Guardrail (``audit_extrapolation_drift``) & Static
       Model Invariant Audits (``audit_model_invariants``):
       ``audit_extrapolation_drift`` delegates structural diffing to
       ``model_diff(base_model, trial_model)`` and evaluates each changed component parameter,
       component type/add/remove, resource capacity, and workload change against optional
       ``CalibrationEnvelope`` anchors (explicit matching anchors override built-in defaults)
       and consistency checks (``stale_calib_points_after_mutation``,
       ``precision_bits_mismatch``, ``duplicated_shared_resource``,
       ``dropped_cost_obligation``), plus unconditional ``audit_model_invariants(trial_model)``
       checks (``state_pool_caps_concurrency``, ``spec_hybrid_state_slots_unverified``,
       ``disjoint_pcie_links``) deduplicated into ``consistency_warnings``.

    4. Iterative Trial Ledger & k-Way Synergy Detection (``WhatIfLedger``):
       Tracks branching trial trees storing both marginal ``levers`` (vs parent) and
       ``cumulative_levers`` (vs baseline), delegates Pareto selection to ``pareto_frontier``,
       detects single-lever traps without penalizing balanced dual-stream combinations, and
       detects exact disjoint k-way (``k >= 2``) super-additive compound synergies:
           synergy_pp = improvement_pct(combo) - sum_{i=1..k} improvement_pct(part_i).

Reference(s):
    docs/zh/ARCHITECTURE_V05C.md (Sections 3.1-3.4),
    docs/zh/ARCHITECTURE_V03A.md,
    docs/zh/ARCHITECTURE_V03B.md,
    infrarig/analysis/dse.py,
    infrarig/analysis/research.py.

Applicability:
    Pure Layer 1 analysis and zero-dependency L1 Markdown/SVG reporting over InfraRig DES runs
    and Schema v1 Model JSON documents. Python 3.11+ stdlib only with zero ``infrarig.library``
    or ``infrarig.components`` imports.

Simplifications & Omissions:
    - Sweep-line headroom uses observed span intervals rather than reconstructing dynamic
      re-queuing or host backpressure feedbacks; use sandbox ``probe_sensitivities`` for exact
      counterfactual DES elasticity under dynamic queuing.
    - Dominant-stream cliff slack assumes stages within the dominant declared group behave as
      a serial chain; internal intra-group parallelism is still visible via ``overlapped_ns``.
    - Extrapolation drift auditing classifies structural/calibration regime validity rather
      than computing statistical prediction intervals.
"""

from __future__ import annotations

import html
import itertools
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from infrarig.core.events import Span, time as exact_time

from .dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    pareto_frontier,
)
from .research import model_diff

Number = int | float | Fraction
DriftRegime = Literal["in_calibrated_domain", "structural_extrapolation", "kernel_regime_break"]
AnchorClass = Literal["in_domain", "structural_extrapolation", "kernel_regime_break"]
WhatIfSvgMode = Literal["headroom", "waterfall", "trajectory"]

_SUFFIX_RE = re.compile(r"(_fixed|_alpha|_sched|_post|_h\d+)$")
_KERNEL_BREAK_PARAMS = frozenset(
    {
        "weight_bits",
        "kv_bits",
        "act_bits",
        "precision_mult",
        "qk_precision_mult",
        "pv_precision_mult",
        "kv_budget",
        "kv_stride",
        "include_pv",
        "shared_kv_latent",
        "mfu_bps",
        "mbu_bps",
        "sparse_gather_mbu_bps",
        "fixed_ns",
    }
)
_STRUCTURAL_PARAMS = frozenset(
    {
        "num_experts",
        "top_k",
        "intra_ranks",
        "inter_ranks",
        "ranks",
        "straggler_factor",
        "inter_traffic_scale",
        "num_p",
        "num_d",
        "chunks",
        "layers",
        "hidden_size",
        "in_features",
        "out_features",
        "head_dim",
        "v_head_dim",
        "num_q_heads",
        "num_kv_heads",
    }
)
_CALIB_SHAPE_PARAMS = frozenset(
    {
        "weight_bits",
        "kv_bits",
        "act_bits",
        "precision_mult",
        "qk_precision_mult",
        "pv_precision_mult",
        "head_dim",
        "v_head_dim",
        "num_q_heads",
        "num_kv_heads",
        "in_features",
        "out_features",
        "hidden_size",
        "moe_intermediate_size",
        "num_experts",
        "top_k",
        "kv_budget",
        "shared_kv_latent",
    }
)
_DRIFT_RANK = {
    "in_calibrated_domain": 0,
    "structural_extrapolation": 1,
    "kernel_regime_break": 2,
}
_ANCHOR_TO_REGIME: dict[str, DriftRegime] = {
    "in_domain": "in_calibrated_domain",
    "structural_extrapolation": "structural_extrapolation",
    "kernel_regime_break": "kernel_regime_break",
}


def _finite_float(val: Number) -> float:
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"non-finite numeric value: {val!r}")
    return out


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        return _finite_float(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float: {obj!r}")
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _normalize_stage(raw_stage: str, stage_aliases: Mapping[str, str] | None) -> str:
    stripped = _SUFFIX_RE.sub("", raw_stage)
    base = stripped if stripped else raw_stage
    if stage_aliases and base in stage_aliases:
        return str(stage_aliases[base])
    if stage_aliases and raw_stage in stage_aliases:
        return str(stage_aliases[raw_stage])
    return base


def _extract_raw_actor_and_stage(activity_id: str) -> tuple[str, str] | None:
    parts = activity_id.split(":")
    if len(parts) < 3 or not parts[0]:
        return None
    actor = parts[0]
    if len(parts) == 6 and parts[2].startswith("c") and parts[3].startswith("p"):
        raw = parts[5]
    elif len(parts) in (3, 4):
        raw = parts[2]
    else:
        raw = parts[-1]
    if not raw:
        return None
    return actor, raw


def _validate_groups(
    groups: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, str]]:
    if groups is None:
        return {}, {}
    if not isinstance(groups, Mapping):
        raise ValueError("groups must be a mapping from group name to stage sequence")
    clean_groups: dict[str, tuple[str, ...]] = {}
    stage_to_group: dict[str, str] = {}
    for gname, stages in groups.items():
        if not isinstance(gname, str) or not gname.strip() or gname == "_ungrouped":
            raise ValueError(f"invalid group name: {gname!r}")
        if isinstance(stages, str) or not isinstance(stages, Sequence):
            raise ValueError(f"group {gname!r} must map to a sequence of stage names")
        seen_local: list[str] = []
        for s in stages:
            if not isinstance(s, str) or not s.strip():
                raise ValueError(f"invalid stage name {s!r} in group {gname!r}")
            if s in stage_to_group and stage_to_group[s] != gname:
                raise ValueError(
                    f"groups must be disjoint: stage {s!r} appears in both "
                    f"{stage_to_group[s]!r} and {gname!r}"
                )
            stage_to_group[s] = gname
            if s not in seen_local:
                seen_local.append(s)
        clean_groups[gname] = tuple(seen_local)
    return clean_groups, stage_to_group


def _sweep_headroom(
    rows: list[tuple[str, Fraction, Fraction]],
    *,
    sim_end: Fraction,
    clean_groups: dict[str, tuple[str, ...]],
    stage_to_group: dict[str, str],
    skipped_non_completed: int,
) -> dict[str, Any]:
    sum_ns: dict[str, Fraction] = defaultdict(Fraction)
    endpoints: set[Fraction] = {Fraction(0), sim_end}
    # Events: sweep over exact rational endpoints
    events: dict[Fraction, list[tuple[str, int]]] = defaultdict(list)

    for stage, start, end in rows:
        if end <= start:
            continue
        s_clamped = max(Fraction(0), start)
        e_clamped = min(sim_end, end)
        if e_clamped <= s_clamped:
            continue
        sum_ns[stage] += e_clamped - s_clamped
        endpoints.add(s_clamped)
        endpoints.add(e_clamped)
        events[s_clamped].append((stage, 1))
        events[e_clamped].append((stage, -1))

    sorted_pts = sorted(endpoints)
    active_counts: dict[str, int] = defaultdict(int)
    active_union = Fraction(0)
    busy_ns: dict[str, Fraction] = defaultdict(Fraction)
    exclusive_ns: dict[str, Fraction] = defaultdict(Fraction)
    group_busy_ns: dict[str, Fraction] = defaultdict(Fraction)
    group_exclusive_ns: dict[str, Fraction] = defaultdict(Fraction)
    group_exposed_ns: dict[str, Fraction] = defaultdict(Fraction)

    for i in range(len(sorted_pts) - 1):
        t0 = sorted_pts[i]
        t1 = sorted_pts[i + 1]
        for st, delta in events.get(t0, ()):
            active_counts[st] += delta
            if active_counts[st] == 0:
                del active_counts[st]
        width = t1 - t0
        if width <= 0 or not active_counts:
            continue
        active_stages = tuple(active_counts.keys())
        active_union += width
        for st in active_stages:
            busy_ns[st] += width
        if len(active_stages) == 1:
            exclusive_ns[active_stages[0]] += width

        if clean_groups:
            active_decl_groups = {
                stage_to_group[st] for st in active_stages if st in stage_to_group
            }
            for g in active_decl_groups:
                group_busy_ns[g] += width
            if len(active_decl_groups) == 1:
                sole_g = next(iter(active_decl_groups))
                group_exclusive_ns[sole_g] += width
                for st in active_stages:
                    if stage_to_group.get(st) == sole_g:
                        group_exposed_ns[st] += width

    idle_gap = max(Fraction(0), sim_end - active_union)
    active_decl_names = [g for g in clean_groups if group_busy_ns.get(g, Fraction(0)) > 0]
    multi_group = len(active_decl_names) >= 2

    dominant_group: str | None = None
    secondary_group: str | None = None
    slack_to_flip = Fraction(0)
    if active_decl_names:
        ordered_groups = sorted(
            active_decl_names,
            key=lambda g: (-group_busy_ns[g], g),
        )
        dominant_group = ordered_groups[0]
        if multi_group:
            secondary_group = ordered_groups[1]
            slack_to_flip = group_exclusive_ns[dominant_group]

    groups_out: dict[str, dict[str, Any]] = {}
    for g in sorted(clean_groups):
        gb = group_busy_ns.get(g, Fraction(0))
        ge = group_exclusive_ns.get(g, Fraction(0))
        go = gb - ge
        groups_out[g] = {
            "group_busy_ns": _finite_float(gb),
            "group_exclusive_ns": _finite_float(ge),
            "group_overlap_ns": _finite_float(go),
            "overlap_ratio": _finite_float(go / gb) if gb > 0 else 0.0,
            "is_dominant": g == dominant_group,
        }

    stages_out: dict[str, dict[str, Any]] = {}
    overlap_traps: list[str] = []
    for st in sorted(busy_ns):
        b = busy_ns[st]
        ex = exclusive_ns.get(st, Fraction(0))
        ov = b - ex
        hratio = ov / b if b > 0 else Fraction(0)
        g = stage_to_group.get(st, "_ungrouped") if clean_groups else "_single"
        g_exp = group_exposed_ns.get(st, Fraction(0)) if g in clean_groups else ex

        if multi_group:
            if g == dominant_group:
                eff_hr = min(b, slack_to_flip)
            elif g in clean_groups:
                eff_hr = g_exp
            else:
                eff_hr = ex if ov > 0 else b
        else:
            eff_hr = b

        wall_share = b / sim_end if sim_end > 0 else Fraction(0)
        eff_share = eff_hr / sim_end if sim_end > 0 else Fraction(0)

        # Deterministic role classification
        if multi_group and g in clean_groups and g != dominant_group:
            g_hidden_ratio = (b - g_exp) / b if b > 0 else Fraction(0)
            if g_hidden_ratio >= Fraction(7, 10) and eff_share < Fraction(10, 100):
                role = "hidden_subordinate"
                overlap_traps.append(st)
            elif eff_share >= Fraction(10, 100):
                role = "critical_exposed"
            else:
                role = "minor"
        elif multi_group and g == dominant_group:
            dom_busy = group_busy_ns[dominant_group]
            dom_share = b / dom_busy if dom_busy > 0 else Fraction(0)
            if b > eff_hr and dom_share >= Fraction(12, 100):
                role = "critical_cliff_capped"
            elif eff_share >= Fraction(10, 100):
                role = "critical_exposed"
            else:
                role = "minor"
        else:
            role = "critical_exposed" if eff_share >= Fraction(10, 100) else "minor"

        stages_out[st] = {
            "stage": st,
            "group": g,
            "sum_ns": _finite_float(sum_ns[st]),
            "busy_ns": _finite_float(b),
            "exclusive_ns": _finite_float(ex),
            "overlapped_ns": _finite_float(ov),
            "hidden_ratio": _finite_float(hratio),
            "group_exposed_ns": _finite_float(g_exp),
            "solo_lower_bound_ns": _finite_float(ex),
            "effective_headroom_ns": _finite_float(eff_hr),
            "wall_share": _finite_float(wall_share),
            "effective_headroom_share": _finite_float(eff_share),
            "role": role,
        }

    ranked_names = sorted(
        stages_out.keys(),
        key=lambda s: (-stages_out[s]["effective_headroom_ns"], -stages_out[s]["busy_ns"], s),
    )
    ranked_levers = [
        {
            "stage": s,
            "group": stages_out[s]["group"],
            "effective_headroom_ns": stages_out[s]["effective_headroom_ns"],
            "effective_headroom_share": stages_out[s]["effective_headroom_share"],
            "busy_ns": stages_out[s]["busy_ns"],
            "role": stages_out[s]["role"],
        }
        for s in ranked_names
    ]

    return {
        "sim_end_ns": _finite_float(sim_end),
        "active_union_ns": _finite_float(active_union),
        "idle_gap_ns": _finite_float(idle_gap),
        "idle_gap_share": _finite_float(idle_gap / sim_end) if sim_end > 0 else 0.0,
        "skipped_non_completed_spans": skipped_non_completed,
        "dominant_group": dominant_group,
        "secondary_group": secondary_group,
        "slack_to_flip_ns": _finite_float(slack_to_flip),
        "groups": groups_out,
        "stages": stages_out,
        "ranked_levers": ranked_levers,
        "top_bottleneck_stage": ranked_names[0] if ranked_names else None,
        "top_bottleneck_group": dominant_group,
        "overlap_traps": sorted(overlap_traps),
    }


def analyze_critical_path_headroom(
    spans: Iterable[Span],
    *,
    sim_end_ns: int | Fraction,
    scopes: Mapping[str, str] | None = None,
    groups: Mapping[str, Sequence[str]] | None = None,
    actor_stages: Mapping[str, str] | None = None,
    stage_aliases: Mapping[str, str] | None = None,
    physical: bool = False,
) -> dict[str, Any]:
    """Compute overlap-aware critical-path headroom and stream-flip cliffs over execution spans.

    Mathematical Model:
        Executes an exact rational 1D sweep-line over completed (or physical ``STOPPED``/``DRAINED``)
        half-open spans ``[start, end)`` within ``[0, sim_end_ns]``. Normalizes 3/4-part standard
        span IDs, 6-part ``hier_collective@1`` IDs, ``:alpha`` startup spans (via ``actor_stages``
        or unique sibling-stage inference), and component sub-phase suffixes (``_fixed``,
        ``_alpha``, ``_sched``, ``_post``, ``_h<digits>``). For ``>= 2`` declared stream groups,
        defines ``slack_to_flip_ns = group_exclusive_ns[g*]`` and order-invariant
        ``effective_headroom_ns[c] = min(busy_ns[c], slack_to_flip_ns)`` for stages in dominant
        group ``g*``, ``group_exposed_ns[c]`` for subordinate groups, and ``exclusive_ns[c]`` /
        ``busy_ns[c]`` for non-competing ``"_ungrouped"`` stages.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.1; Klee's 1D sweep-line measure; Amdahl's Law
        generalized to overlapped parallel execution streams.

    Applicability:
        Single-device and multi-node DES runs across all 62 InfraRig standard catalog blocks.
        Pass ``scopes`` to additionally compute per-device ``by_scope`` headroom summaries.

    Simplifications & Omissions:
        - Operates on recorded ``Span`` intervals without dynamic DAG re-simulation; queuing
          feedback changes under perturbation require running counterfactual trials.
        - Assumes stages inside a declared dominant stream execute sequentially along that stream.
    """
    sim_end = exact_time(sim_end_ns)
    clean_groups, stage_to_group = _validate_groups(groups)
    allowed_outcomes = {"COMPLETED", "STOPPED", "DRAINED"} if physical else {"COMPLETED"}

    raw_records: list[tuple[str, str, Fraction, Fraction]] = []
    skipped_non_completed = 0
    sibling_stages: dict[str, set[str]] = defaultdict(set)

    for sp in spans:
        if sp.outcome not in allowed_outcomes:
            skipped_non_completed += 1
            continue
        if sp.end <= sp.start:
            continue
        parsed = _extract_raw_actor_and_stage(sp.activity_id)
        if parsed is None:
            continue
        actor, raw_stage = parsed
        if raw_stage != "alpha":
            sibling_stages[actor].add(_normalize_stage(raw_stage, stage_aliases))
        raw_records.append((actor, raw_stage, Fraction(sp.start), Fraction(sp.end)))

    resolved_rows: list[tuple[str, str, Fraction, Fraction]] = []
    for actor, raw_stage, start, end in raw_records:
        if raw_stage == "alpha":
            if actor_stages and actor in actor_stages and actor_stages[actor]:
                stage = _normalize_stage(str(actor_stages[actor]), stage_aliases)
            elif len(sibling_stages.get(actor, ())) == 1:
                stage = next(iter(sibling_stages[actor]))
            else:
                stage = _normalize_stage("alpha", stage_aliases)
        else:
            stage = _normalize_stage(raw_stage, stage_aliases)
        resolved_rows.append((actor, stage, start, end))

    global_res = _sweep_headroom(
        [(st, s, e) for _, st, s, e in resolved_rows],
        sim_end=sim_end,
        clean_groups=clean_groups,
        stage_to_group=stage_to_group,
        skipped_non_completed=skipped_non_completed,
    )

    if scopes is not None:
        if not isinstance(scopes, Mapping):
            raise ValueError("scopes must be a mapping from actor name to scope name")
        by_scope_rows: dict[str, list[tuple[str, Fraction, Fraction]]] = defaultdict(list)
        for actor, st, s, e in resolved_rows:
            sc = scopes.get(actor, "_unknown")
            by_scope_rows[sc].append((st, s, e))
        global_res["by_scope"] = {
            sc: _sweep_headroom(
                sc_rows,
                sim_end=sim_end,
                clean_groups=clean_groups,
                stage_to_group=stage_to_group,
                skipped_non_completed=0,
            )
            for sc, sc_rows in sorted(by_scope_rows.items())
        }
    return global_res


def _eval_constraints_detailed(
    metrics: Mapping[str, Any],
    constraints: Sequence[ConstraintSpec],
) -> dict[str, Any]:
    """Wrap ``dse.evaluate_constraints`` with per-constraint numeric slack and violated list."""
    per_map, status = evaluate_constraints(metrics, constraints)
    checks: dict[str, dict[str, Any]] = {}
    violated: list[str] = []
    for spec in constraints:
        passed = per_map.get(spec.name)
        if passed is False and spec.hard:
            violated.append(spec.name)
        raw = metrics.get(spec.name)
        slack: float | None = None
        if raw is not None and not isinstance(spec.limit, bool) and not isinstance(raw, bool):
            v = _finite_float(raw)
            lim = _finite_float(spec.limit)
            if spec.op in ("<=", "<"):
                slack = round(lim - v, 6)
            elif spec.op in (">=", ">"):
                slack = round(v - lim, 6)
            elif spec.op == "==":
                slack = round(-abs(v - lim), 6)
        checks[spec.name] = {
            "passed": passed,
            "value": _sanitize_json(raw),
            "op": spec.op,
            "limit": _sanitize_json(spec.limit),
            "hard": spec.hard,
            "slack": slack,
        }
    return {
        "status": status,
        "results": dict(per_map),
        "checks": checks,
        "violated": violated,
    }


def compare_trial_delta(
    reference_trial: Mapping[str, Any],
    candidate_trial: Mapping[str, Any],
    *,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
) -> dict[str, Any]:
    """Compute parent-child causal metric deltas, concurrency-safe overlap absorption, and bottleneck shifts.

    Mathematical Model:
        For each ``ObjectiveSpec(name, direction)``, computes ``abs_delta = cand - ref``,
        ``rel_delta_pct = 100 * abs_delta / max(|ref|, 1e-12)``, and direction-aligned
        ``improvement_pct`` (``-rel_delta_pct`` for ``lower``, ``+rel_delta_pct`` for ``higher``).
        Overlap absorption compares actual wall reduction ``delta_wall = T^ref - T^cand`` against
        concurrency-safe ideal saving ``delta_eff``:
            delta_eff = max_{g in decl} max(0, G^ref[g] - G^cand[g]) + delta_ungrouped_and_idle
        when ``>= 2`` declared stream groups exist (preventing false traps on balanced dual-stream
        wins), or ``sum_c (B^ref[c] - B^cand[c]) + delta_idle`` on single-stream runs.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.2; ``infrarig/analysis/dse.py``.

    Applicability:
        Pairwise causal comparison between any two trials (baseline-vs-trial or parent-vs-child)
        sharing comparable objectives and headroom structures.

    Simplifications & Omissions:
        - Treats ``wall_realization_ratio < 0.60`` on multi-group trials with positive
          ``overlap_absorption_ns`` as the deterministic threshold for ``overlap_absorbed``.
        - Bottleneck-shift detection compares aggregate run headroom rather than per-step windows.
    """
    ref_metrics = reference_trial.get("metrics", {})
    cand_metrics = candidate_trial.get("metrics", {})
    obj_deltas: dict[str, dict[str, Any]] = {}
    for obj in objectives:
        if obj.name not in ref_metrics or obj.name not in cand_metrics:
            continue
        rv = _finite_float(ref_metrics[obj.name])
        cv = _finite_float(cand_metrics[obj.name])
        abs_d = cv - rv
        rel_pct = 100.0 * abs_d / max(abs(rv), 1e-12)
        imp_pct = -rel_pct if obj.direction == "lower" else rel_pct
        obj_deltas[obj.name] = {
            "direction": obj.direction,
            "ref_value": rv,
            "cand_value": cv,
            "abs_delta": abs_d,
            "rel_delta_pct": round(rel_pct, 4),
            "improvement_pct": round(imp_pct, 4),
            "improved": imp_pct > 1e-9,
        }

    ref_ce = reference_trial.get("constraint_eval") or _eval_constraints_detailed(
        ref_metrics, constraints
    )
    cand_ce = candidate_trial.get("constraint_eval") or _eval_constraints_detailed(
        cand_metrics, constraints
    )
    ref_status = str(ref_ce.get("status", "feasible"))
    cand_status = str(cand_ce.get("status", "feasible"))
    slack_deltas: dict[str, float | None] = {}
    ref_checks = ref_ce.get("checks") or {}
    cand_checks = cand_ce.get("checks") or {}
    for cname in sorted(set(ref_checks) | set(cand_checks)):
        rs = (ref_checks.get(cname) or {}).get("slack")
        cs = (cand_checks.get(cname) or {}).get("slack")
        slack_deltas[cname] = (
            round(_finite_float(cs) - _finite_float(rs), 6)
            if (rs is not None and cs is not None)
            else None
        )

    ref_hr = reference_trial.get("headroom") or {}
    cand_hr = candidate_trial.get("headroom") or {}
    ref_wall = _finite_float(ref_hr.get("sim_end_ns", 0.0))
    cand_wall = _finite_float(cand_hr.get("sim_end_ns", 0.0))
    delta_wall = ref_wall - cand_wall

    ref_stages = ref_hr.get("stages") or {}
    cand_stages = cand_hr.get("stages") or {}
    all_stages = sorted(set(ref_stages) | set(cand_stages))
    stage_deltas: dict[str, dict[str, float]] = {}
    sum_stage_saving = 0.0
    ungrouped_saving = 0.0
    for st in all_stages:
        rb = _finite_float((ref_stages.get(st) or {}).get("busy_ns", 0.0))
        cb = _finite_float((cand_stages.get(st) or {}).get("busy_ns", 0.0))
        re_ = _finite_float((ref_stages.get(st) or {}).get("exclusive_ns", 0.0))
        ce_ = _finite_float((cand_stages.get(st) or {}).get("exclusive_ns", 0.0))
        sb = rb - cb
        sum_stage_saving += sb
        g_ref = (ref_stages.get(st) or {}).get("group")
        g_cand = (cand_stages.get(st) or {}).get("group")
        if g_ref == "_ungrouped" or g_cand == "_ungrouped":
            ungrouped_saving += sb
        stage_deltas[st] = {
            "ref_busy_ns": rb,
            "cand_busy_ns": cb,
            "busy_saving_ns": round(sb, 4),
            "exclusive_saving_ns": round(re_ - ce_, 4),
        }

    idle_saving = _finite_float(ref_hr.get("idle_gap_ns", 0.0)) - _finite_float(
        cand_hr.get("idle_gap_ns", 0.0)
    )
    ref_groups = ref_hr.get("groups") or {}
    cand_groups = cand_hr.get("groups") or {}
    decl_groups = sorted(set(ref_groups) | set(cand_groups))
    multi_group = len(decl_groups) >= 2

    group_deltas: dict[str, dict[str, float]] = {}
    newly_exposed_groups: list[str] = []
    max_group_pos_saving = 0.0
    for g in decl_groups:
        rgb = _finite_float((ref_groups.get(g) or {}).get("group_busy_ns", 0.0))
        cgb = _finite_float((cand_groups.get(g) or {}).get("group_busy_ns", 0.0))
        rge = _finite_float((ref_groups.get(g) or {}).get("group_exclusive_ns", 0.0))
        cge = _finite_float((cand_groups.get(g) or {}).get("group_exclusive_ns", 0.0))
        gsav = rgb - cgb
        exp_delta = cge - rge
        if gsav > max_group_pos_saving:
            max_group_pos_saving = gsav
        if exp_delta > 1e-6:
            newly_exposed_groups.append(g)
        group_deltas[g] = {
            "busy_saving_ns": round(gsav, 4),
            "exposed_delta_ns": round(exp_delta, 4),
        }

    if multi_group:
        expected_saving = max_group_pos_saving + ungrouped_saving + idle_saving
    else:
        expected_saving = sum_stage_saving + idle_saving

    overlap_absorption = max(0.0, expected_saving - delta_wall) if expected_saving > 0 else 0.0
    if expected_saving > 1e-9:
        realization_ratio: float | None = delta_wall / expected_saving
    else:
        realization_ratio = None

    overlap_absorbed = bool(
        multi_group
        and expected_saving > 1e-9
        and realization_ratio is not None
        and realization_ratio < 0.60
        and overlap_absorption > 1e-6
    )

    stage_before = ref_hr.get("top_bottleneck_stage")
    stage_after = cand_hr.get("top_bottleneck_stage")
    group_before = ref_hr.get("top_bottleneck_group")
    group_after = cand_hr.get("top_bottleneck_group")
    share_drop = 0.0
    if stage_before and stage_before in ref_stages and stage_before in cand_stages:
        share_drop = _finite_float(
            ref_stages[stage_before].get("effective_headroom_share", 0.0)
        ) - _finite_float(cand_stages[stage_before].get("effective_headroom_share", 0.0))

    bottleneck_shifted = bool(
        (stage_before != stage_after) or (group_before != group_after) or (share_drop >= 0.10)
    )

    return {
        "reference_id": str(reference_trial.get("trial_id", "reference")),
        "candidate_id": str(candidate_trial.get("trial_id", "candidate")),
        "objectives": obj_deltas,
        "feasibility_transition": f"{ref_status}->{cand_status}",
        "broke_feasibility": ref_status == "feasible" and cand_status == "infeasible",
        "restored_feasibility": ref_status == "infeasible" and cand_status == "feasible",
        "constraint_slack_deltas": slack_deltas,
        "wall_saving_ns": round(delta_wall, 4),
        "expected_ideal_saving_ns": round(expected_saving, 4),
        "overlap_absorption_ns": round(overlap_absorption, 4),
        "wall_realization_ratio": round(realization_ratio, 6)
        if realization_ratio is not None
        else None,
        "overlap_absorbed": overlap_absorbed,
        "newly_exposed_groups": sorted(newly_exposed_groups),
        "stage_deltas": stage_deltas,
        "group_deltas": group_deltas,
        "stage_before": stage_before,
        "stage_after": stage_after,
        "group_before": group_before,
        "group_after": group_after,
        "bottleneck_shifted": bottleneck_shifted,
        "next_top_levers": list((cand_hr.get("ranked_levers") or [])[:3]),
    }


@dataclass(frozen=True)
class CalibrationAnchorSpec:
    """Explicit empirical calibration boundary for one component parameter, type, or resource.

    Mathematical Model:
        Declares that ``(target_id, param)`` (with optional ``component_type`` filter or wildcard
        ``target_id="*"``) was empirically anchored at ``calibrated_value``, across
        ``[valid_min, valid_max]``, or within ``allowed_values``. Values inside the declared
        region classify as ``in_calibrated_domain`` (when ``sensitivity_class == "in_domain"``
        or inside explicit bounds); values outside escalate to ``sensitivity_class``.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.3.

    Applicability:
        Passed inside ``CalibrationEnvelope.anchors`` to override built-in drift defaults for
        known calibrated holdout components or tighten bounds on calibrated operator parameters.

    Simplifications & Omissions:
        - Bounds are axis-aligned per parameter rather than joint multi-parameter convex hulls.
    """

    target_id: str
    param: str
    calibrated_value: Any = None
    allowed_values: tuple[Any, ...] = ()
    valid_min: Number | None = None
    valid_max: Number | None = None
    component_type: str | None = None
    sensitivity_class: AnchorClass = "structural_extrapolation"
    note: str = ""

    def matches(self, target_id: str, param: str, component_type: str | None = None) -> bool:
        if self.param != param:
            return False
        if self.target_id != "*" and self.target_id != target_id:
            return False
        if self.component_type is not None and self.component_type != component_type:
            return False
        return True

    @staticmethod
    def _exact_match(a: Any, b: Any) -> bool:
        if isinstance(a, bool) != isinstance(b, bool):
            return False
        if isinstance(a, float) and not math.isfinite(a):
            return False
        if isinstance(b, float) and not math.isfinite(b):
            return False
        return bool(a == b)

    def value_in_bounds(self, value: Any) -> bool:
        if isinstance(value, float) and not math.isfinite(value):
            return False
        if self.allowed_values and any(
            self._exact_match(value, cand) for cand in self.allowed_values
        ):
            return True
        if self.calibrated_value is not None and self._exact_match(value, self.calibrated_value):
            return True
        if self.valid_min is not None or self.valid_max is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
                return False
            v = Fraction(value) if not isinstance(value, float) else value
            if self.valid_min is not None and v < self.valid_min:
                return False
            if self.valid_max is not None and v > self.valid_max:
                return False
            return True
        return False


@dataclass(frozen=True)
class CalibrationEnvelope:
    """Empirical calibration provenance and valid extrapolation bounds for a baseline model.

    Mathematical Model:
        Collects ``CalibrationAnchorSpec`` rules over components/resources plus
        ``calibrated_workload_ranges`` mapping workload metadata keys (e.g. ``kv_len``,
        ``batch_size``) to closed intervals ``(lo, hi)`` verified during baseline calibration.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.3; ``docs/zh/MODEL_LIBRARY.md#prediction-evidence``.

    Applicability:
        Attached to ``WhatIfSandbox`` or passed directly into ``audit_extrapolation_drift()``.

    Simplifications & Omissions:
        - Assumes independent range checks per anchor and workload dimension.
    """

    baseline_id: str
    evidence_tier: str
    anchors: tuple[CalibrationAnchorSpec, ...] = ()
    calibrated_workload_ranges: Mapping[str, tuple[Number, Number]] = field(default_factory=dict)


def _find_matching_anchor(
    envelope: CalibrationEnvelope | None,
    target_id: str,
    param: str,
    component_type: str | None = None,
) -> CalibrationAnchorSpec | None:
    if envelope is None:
        return None
    # Prefer exact target_id matches over wildcard "*" matches
    exact = [
        a
        for a in envelope.anchors
        if a.target_id == target_id and a.matches(target_id, param, component_type)
    ]
    if exact:
        return exact[0]
    wild = [
        a
        for a in envelope.anchors
        if a.target_id == "*" and a.matches(target_id, param, component_type)
    ]
    return wild[0] if wild else None


def _dedup_warnings(warnings: Iterable[Mapping[str, Any]]) -> list[dict[str, str]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, str]] = []
    for raw in warnings:
        item = {
            "code": str(raw.get("code", "")),
            "severity": str(raw.get("severity", "info")),
            "message": str(raw.get("message", "")),
        }
        key = (item["code"], item["severity"], item["message"])
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def _exact_nonneg_int(val: Any) -> int | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, Fraction):
        return int(val) if val.denominator == 1 and val >= 0 else None
    if isinstance(val, str):
        try:
            frac = Fraction(val.strip())
        except (ValueError, ZeroDivisionError):
            return None
        return int(frac) if frac.denominator == 1 and frac >= 0 else None
    return None


def _is_positive_number(val: Any) -> bool:
    if isinstance(val, bool) or val is None:
        return False
    if isinstance(val, (int, Fraction)):
        return val > 0
    if isinstance(val, float):
        return math.isfinite(val) and val > 0.0
    if isinstance(val, str):
        try:
            return Fraction(val.strip()) > 0
        except (ValueError, ZeroDivisionError):
            return False
    return False


def _split_link_endpoint(endpoint: Any) -> tuple[str, str]:
    text = str(endpoint)
    if "." in text:
        actor, port = text.split(".", 1)
        return actor, port
    return text, ""


def audit_model_invariants(model_doc: Mapping[str, Any]) -> list[dict[str, str]]:
    """Audit a Schema v1 Model document for silent concurrency and bus-isolation invariants.

    Mathematical Model:
        Evaluates two static structural invariants over ``model_doc["components"]``,
        ``model_doc["resources"]``, and directed ``model_doc["links"]``:

        1. Directed Recurrent State-Pool Gate Pairing:
           Starting from each ``state_pool_gate@1`` component ``g`` on port ``admitted``,
           traverses directed link edges across non-gate, non-batcher intermediate nodes
           to find every downstream ``*batcher@1`` component ``b`` reached at port ``arrive``
           (avoiding Cartesian false positives in multi-instance and PD-disaggregated
           topologies, and stopping traversal at batchers or nested gates).
           For each reachable pair ``(g, b)`` with ``slots_per_req >= 1``:
           - Let ``eff_cap = pool_cap // slots_per_req`` when ``pool_cap`` and
             ``max_num_seqs`` are known exact non-negative integers. If
             ``eff_cap < max_num_seqs``, emits ``state_pool_caps_concurrency``
             (``severity="high"``).
           - If ``spec_draft_tokens > 0``, ``slots_per_req == 1``, and
             ``allow_prefix_cache is True``, emits ``spec_hybrid_state_slots_unverified``
             (``severity="medium"``).

        2. Write-Through Shared-Bus Contention Check:
           Collects the set ``L_xfer`` of ``link`` bindings from active non-zero
           ``batch_transfer_op@1`` components satisfying
           ``fixed_bytes > 0 or bytes_per_token > 0 or bytes_per_seq > 0``.
           If ``L_xfer`` is non-empty, for each ``radix_prefix_cache@1`` component with
           ``write_policy == "write_through"`` whose ``evict_link`` (falling back to
           ``restore_link`` when omitted) is not in ``L_xfer``, emits
           ``disjoint_pcie_links`` (``severity="low"``).

    Reference(s):
        ``docs/superpowers/specs/2026-12-30-longctx-concurrency-invariants-design.md``
        (Sections 4.1 & 4.5); SGLang ``kv_cache_configurator.py`` (``mamba_cap``).

    Applicability:
        Pure Layer 1 static check over any Schema v1 InfraRig Model JSON mapping.
        Invoked unconditionally by ``audit_extrapolation_drift()`` and
        ``WhatIfSandbox.run_baseline()`` so unchanged baseline traps remain visible.

    Simplifications & Omissions:
        - Reachability inspects static Schema v1 ``links`` rather than runtime routing
          predicates inside custom ``Workspace(extra=...)`` components.
        - Does not inspect hardware-specific ratios or assume a required
          ``slots_per_req`` value beyond warning when speculative prefix-cached gating
          remains at ``slots_per_req == 1``.
    """
    if not isinstance(model_doc, Mapping):
        raise ValueError("model_doc must be a mapping")
    comps = model_doc.get("components")
    if not isinstance(comps, Mapping) or not comps:
        return []
    resources = (
        model_doc.get("resources") if isinstance(model_doc.get("resources"), Mapping) else {}
    )
    links = model_doc.get("links") or ()

    # Build directed adjacency list: src_actor -> list[(src_port, dst_actor, dst_port)]
    outgoing: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    if isinstance(links, Sequence) and not isinstance(links, (str, bytes)):
        for link in links:
            if not isinstance(link, (list, tuple)) or len(link) not in (2, 3):
                continue
            src, src_port = _split_link_endpoint(link[0])
            dst, dst_port = _split_link_endpoint(link[1])
            if src and dst:
                outgoing[src].append((src_port, dst, dst_port))

    warnings: list[dict[str, str]] = []

    # 1. State-pool gate -> reachable batcher pairing (no Cartesian false positives)
    gate_ids = sorted(
        str(cid)
        for cid, spec in comps.items()
        if isinstance(spec, Mapping) and spec.get("type") == "state_pool_gate@1"
    )
    for gid in gate_ids:
        g_spec = comps[gid]
        g_params = g_spec.get("params") if isinstance(g_spec.get("params"), Mapping) else {}
        g_bind = g_spec.get("bind") if isinstance(g_spec.get("bind"), Mapping) else {}

        slots_per_req = _exact_nonneg_int(g_params.get("slots_per_req", 1))
        if slots_per_req is None or slots_per_req < 1:
            continue
        allow_prefix_cache = g_params.get("allow_prefix_cache", True)

        pool_name = g_bind.get("state_pool")
        pool_spec = resources.get(pool_name) if isinstance(pool_name, str) else None
        pool_cap = (
            _exact_nonneg_int(pool_spec.get("capacity")) if isinstance(pool_spec, Mapping) else None
        )

        # BFS strictly from gid.admitted; do not traverse through batchers or other gates.
        reachable_batchers: set[str] = set()
        visited_relays: set[str] = set()
        queue: deque[tuple[str, str]] = deque()
        for src_port, dst, dst_port in outgoing.get(gid, ()):
            if src_port == "admitted":
                queue.append((dst, dst_port))

        while queue:
            node, in_port = queue.popleft()
            n_spec = comps.get(node)
            if not isinstance(n_spec, Mapping):
                continue
            n_type = str(n_spec.get("type") or "")
            if n_type.endswith("batcher@1"):
                if in_port == "arrive":
                    reachable_batchers.add(node)
                continue
            if n_type == "state_pool_gate@1":
                continue
            if node in visited_relays:
                continue
            visited_relays.add(node)
            for _sp, nxt, nxt_port in outgoing.get(node, ()):
                queue.append((nxt, nxt_port))

        for bid in sorted(reachable_batchers):
            b_spec = comps[bid]
            b_params = b_spec.get("params") if isinstance(b_spec.get("params"), Mapping) else {}
            max_num_seqs = _exact_nonneg_int(b_params.get("max_num_seqs"))
            if pool_cap is not None and max_num_seqs is not None and max_num_seqs >= 1:
                eff_cap = pool_cap // slots_per_req
                if eff_cap < max_num_seqs:
                    warnings.append(
                        {
                            "code": "state_pool_caps_concurrency",
                            "severity": "high",
                            "message": (
                                f"{gid} on state pool {pool_name!r} (capacity={pool_cap}, "
                                f"slots_per_req={slots_per_req}) caps {bid} effective concurrency "
                                f"to eff_cap={eff_cap} < max_num_seqs={max_num_seqs}"
                            ),
                        }
                    )

            spec_draft_tokens = _exact_nonneg_int(b_params.get("spec_draft_tokens", 0))
            if (
                spec_draft_tokens is not None
                and spec_draft_tokens > 0
                and slots_per_req == 1
                and allow_prefix_cache is True
            ):
                warnings.append(
                    {
                        "code": "spec_hybrid_state_slots_unverified",
                        "severity": "medium",
                        "message": (
                            f"{gid} (slots_per_req=1, allow_prefix_cache=True) feeds speculative "
                            f"batcher {bid} (spec_draft_tokens={spec_draft_tokens}); verify whether "
                            "speculative rollback or prefix checkpoints require slots_per_req > 1"
                        ),
                    }
                )

    # 2. Disjoint PCIe links for write-through radix_prefix_cache@1 vs active batch_transfer_op@1
    active_xfer_links: set[str] = set()
    for _cid, spec in comps.items():
        if not isinstance(spec, Mapping) or spec.get("type") != "batch_transfer_op@1":
            continue
        params = spec.get("params") if isinstance(spec.get("params"), Mapping) else {}
        if not (
            _is_positive_number(params.get("fixed_bytes", 0))
            or _is_positive_number(params.get("bytes_per_token", 0))
            or _is_positive_number(params.get("bytes_per_seq", 0))
        ):
            continue
        bind = spec.get("bind") if isinstance(spec.get("bind"), Mapping) else {}
        link_res = bind.get("link")
        if isinstance(link_res, str) and link_res:
            active_xfer_links.add(link_res)

    if active_xfer_links:
        cache_ids = sorted(
            str(cid)
            for cid, spec in comps.items()
            if isinstance(spec, Mapping) and spec.get("type") == "radix_prefix_cache@1"
        )
        for cid in cache_ids:
            c_spec = comps[cid]
            c_params = c_spec.get("params") if isinstance(c_spec.get("params"), Mapping) else {}
            if c_params.get("write_policy", "write_back") != "write_through":
                continue
            c_bind = c_spec.get("bind") if isinstance(c_spec.get("bind"), Mapping) else {}
            evict_link = c_bind.get("evict_link") or c_bind.get("restore_link")
            if isinstance(evict_link, str) and evict_link and evict_link not in active_xfer_links:
                warnings.append(
                    {
                        "code": "disjoint_pcie_links",
                        "severity": "low",
                        "message": (
                            f"{cid} uses write_policy='write_through' on evict_link={evict_link!r}, "
                            f"which is disjoint from active batch_transfer_op@1 link(s) "
                            f"{sorted(active_xfer_links)}; background write-through D2H will not "
                            "contend with foreground transfers unless bound to a shared bus resource"
                        ),
                    }
                )

    return _dedup_warnings(warnings)


def audit_extrapolation_drift(
    base_model: Mapping[str, Any],
    trial_model: Mapping[str, Any],
    *,
    calibration_envelope: CalibrationEnvelope | None = None,
    workload_meta: Mapping[str, Number] | None = None,
) -> dict[str, Any]:
    """Audit calibration validity, extrapolation drift tier, and silent consistency traps.

    Mathematical Model:
        Runs ``model_diff(base_model, trial_model)`` and classifies every mutated component
        parameter, added/removed component or type swap, mutated resource capacity, and workload
        change into ``{in_calibrated_domain, structural_extrapolation, kernel_regime_break}``.
        Matching ``CalibrationAnchorSpec`` rules take precedence over built-in defaults (allowing
        whitelisted calibrated holdouts while escalating out-of-range values). The overall regime
        is the maximum severity across all drift items. Additionally checks four consistency traps:
        ``stale_calib_points_after_mutation``, ``precision_bits_mismatch``,
        ``duplicated_shared_resource``, and ``dropped_cost_obligation``.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.3; ``infrarig/analysis/research.py`` (``model_diff``).

    Applicability:
        Comparing any baseline Schema v1 Model JSON against a counterfactual trial Model JSON.

    Simplifications & Omissions:
        - Checks direct parameter changes in Model JSON; does not inspect opaque custom Python
          behavior injected via ``Workspace(extra=...)``.
    """
    diff = model_diff(base_model, trial_model, base_label="baseline", target_label="trial")
    base_comps = base_model.get("components") or {}
    trial_comps = trial_model.get("components") or {}
    base_res = base_model.get("resources") or {}
    trial_res = trial_model.get("resources") or {}

    drift_items: list[dict[str, Any]] = []
    consistency_warnings: list[dict[str, str]] = []
    probes: list[str] = []

    def add_drift(
        target: str, param: str, old_v: Any, new_v: Any, regime: DriftRegime, reason: str
    ) -> None:
        drift_items.append(
            {
                "target": target,
                "param": param,
                "old_value": _sanitize_json(old_v),
                "new_value": _sanitize_json(new_v),
                "regime": regime,
                "reason": reason,
            }
        )

    # 1. Added & removed components
    comp_diff = diff.get("components") or {}
    for cid in sorted(comp_diff.get("added") or []):
        ctype = (trial_comps.get(cid) or {}).get("type")
        anchor = _find_matching_anchor(calibration_envelope, cid, "__type__", ctype)
        if anchor is not None and anchor.value_in_bounds(ctype):
            regime: DriftRegime = "in_calibrated_domain"
            reason = anchor.note or "whitelisted by calibration envelope"
        else:
            regime = "structural_extrapolation"
            reason = f"added component of type {ctype!r}"
            probes.append(
                f"verify standalone microbenchmark/behavior of added component {cid} ({ctype})"
            )
        add_drift(cid, "__added__", None, ctype, regime, reason)

    removed_costs: set[str] = set()
    added_costs: set[str] = set()
    # Real Schema v1 top-level ``costs: dict[scope, list[str]]``
    base_top_costs = base_model.get("costs") or {}
    trial_top_costs = trial_model.get("costs") or {}
    if isinstance(base_top_costs, Mapping) and isinstance(trial_top_costs, Mapping):
        for scope in set(base_top_costs) | set(trial_top_costs):
            b_roles = set(base_top_costs.get(scope) or ())
            t_roles = set(trial_top_costs.get(scope) or ())
            removed_costs.update(b_roles - t_roles)
            added_costs.update(t_roles - b_roles)
    # Fallback for any custom/legacy dict attaching ``costs`` directly on components
    for cid in sorted(comp_diff.get("added") or []):
        added_costs.update((trial_comps.get(cid) or {}).get("costs") or ())
    for cid in sorted(comp_diff.get("removed") or []):
        ctype = (base_comps.get(cid) or {}).get("type")
        rcosts = set((base_comps.get(cid) or {}).get("costs") or ())
        removed_costs.update(rcosts)
        anchor = _find_matching_anchor(calibration_envelope, cid, "__type__", ctype)
        if anchor is not None and anchor.value_in_bounds(ctype):
            regime = "in_calibrated_domain"
            reason = anchor.note or "whitelisted component removal"
        else:
            regime = "structural_extrapolation"
            reason = f"removed component of type {ctype!r}"
        add_drift(cid, "__removed__", ctype, None, regime, reason)

    dropped_costs = sorted(removed_costs - added_costs)
    if dropped_costs:
        consistency_warnings.append(
            {
                "code": "dropped_cost_obligation",
                "severity": "high",
                "message": f"removed component(s) dropped cost roles {dropped_costs} without replacement",
            }
        )

    # 2. Changed components (type swaps & param edits)
    for cid, cdelta in sorted((comp_diff.get("changed") or {}).items()):
        b_norm = cdelta.get("base") or {}
        t_norm = cdelta.get("target") or {}
        changed_fields = set(cdelta.get("fields") or ())
        ctype = t_norm.get("type")
        if "type" in changed_fields:
            old_t, new_t = b_norm.get("type"), t_norm.get("type")
            anchor = _find_matching_anchor(calibration_envelope, cid, "__type__", new_t)
            if anchor is not None and anchor.value_in_bounds(new_t):
                regime = "in_calibrated_domain"
                reason = anchor.note or "component type swap whitelisted by calibration envelope"
            elif anchor is not None:
                esc = (
                    "structural_extrapolation"
                    if anchor.sensitivity_class == "in_domain"
                    else anchor.sensitivity_class
                )
                regime = _ANCHOR_TO_REGIME[esc]
                reason = anchor.note or f"component type {new_t!r} outside calibrated anchor bounds"
            else:
                regime = "structural_extrapolation"
                reason = f"component type changed {old_t!r} -> {new_t!r}"
            add_drift(cid, "__type__", old_t, new_t, regime, reason)

        b_params = b_norm.get("params") or {}
        t_params = t_norm.get("params") or {}
        changed_param_keys: set[str] = set()
        if "params" in changed_fields:
            for pk in sorted(set(b_params) | set(t_params)):
                old_v = b_params.get(pk)
                new_v = t_params.get(pk)
                if json.dumps(_sanitize_json(old_v), sort_keys=True) == json.dumps(
                    _sanitize_json(new_v), sort_keys=True
                ):
                    continue
                changed_param_keys.add(pk)
                anchor = _find_matching_anchor(calibration_envelope, cid, pk, ctype)
                if anchor is not None:
                    if anchor.value_in_bounds(new_v):
                        regime = "in_calibrated_domain"
                        reason = anchor.note or f"within calibration anchor for {cid}.{pk}"
                    else:
                        esc = (
                            "structural_extrapolation"
                            if anchor.sensitivity_class == "in_domain"
                            else anchor.sensitivity_class
                        )
                        regime = _ANCHOR_TO_REGIME[esc]
                        reason = (
                            anchor.note or f"{cid}.{pk}={new_v!r} outside calibrated anchor bounds"
                        )
                        if regime == "kernel_regime_break":
                            probes.append(
                                f"single-GPU microbenchmark {cid} ({ctype}) at {pk}={new_v!r}"
                            )
                elif pk in _KERNEL_BREAK_PARAMS:
                    regime = "kernel_regime_break"
                    reason = f"mutating {pk} invalidates baseline kernel MFU/MBU calibration"
                    probes.append(f"single-GPU microbenchmark {cid} ({ctype}) at {pk}={new_v!r}")
                elif pk in _STRUCTURAL_PARAMS:
                    regime = "structural_extrapolation"
                    reason = f"structural/parallel scale mutation on {pk}"
                else:
                    regime = "in_calibrated_domain"
                    reason = f"policy/scheduling parameter update on {pk}"
                add_drift(cid, pk, old_v, new_v, regime, reason)

        # Consistency checks on mutated operators
        if (changed_param_keys & _CALIB_SHAPE_PARAMS) and t_params.get("calib_points"):
            if t_params.get("calib_points") == b_params.get("calib_points"):
                consistency_warnings.append(
                    {
                        "code": "stale_calib_points_after_mutation",
                        "severity": "high",
                        "message": f"{cid} mutated {sorted(changed_param_keys & _CALIB_SHAPE_PARAMS)} while retaining unchanged baseline calib_points",
                    }
                )
        if "weight_bits" in changed_param_keys and "precision_mult" not in changed_param_keys:
            if "precision_mult" in t_params:
                consistency_warnings.append(
                    {
                        "code": "precision_bits_mismatch",
                        "severity": "medium",
                        "message": f"{cid} changed weight_bits ({b_params.get('weight_bits')}->{t_params.get('weight_bits')}) without updating precision_mult ({t_params.get('precision_mult')})",
                    }
                )

    # 3. Resource capacity/rate changes
    res_diff = diff.get("resources") or {}
    for rid, rdelta in sorted((res_diff.get("changed") or {}).items()):
        rfields = set(rdelta.get("fields") or ())
        if "capacity" in rfields:
            old_c = (rdelta.get("base") or {}).get("capacity")
            new_c = (rdelta.get("target") or {}).get("capacity")
            anchor = _find_matching_anchor(calibration_envelope, rid, "capacity")
            if anchor is not None and anchor.value_in_bounds(new_c):
                regime = "in_calibrated_domain"
                reason = anchor.note or f"resource {rid} within calibration envelope"
            elif anchor is not None:
                esc = (
                    "structural_extrapolation"
                    if anchor.sensitivity_class == "in_domain"
                    else anchor.sensitivity_class
                )
                regime = _ANCHOR_TO_REGIME[esc]
                reason = anchor.note or f"resource {rid}={new_c} outside calibration envelope"
                probes.append(
                    f"verify effective utilization/overhead scaling on upgraded resource {rid} ({old_c}->{new_c})"
                )
            else:
                regime = "structural_extrapolation"
                reason = f"hardware resource rate/capacity changed {old_c} -> {new_c}"
                probes.append(
                    f"verify effective utilization/overhead scaling on upgraded resource {rid} ({old_c}->{new_c})"
                )
            add_drift(rid, "capacity", old_c, new_c, regime, reason)
    for rid in sorted(res_diff.get("added") or []):
        add_drift(
            rid,
            "__resource_added__",
            None,
            (trial_res.get(rid) or {}).get("capacity"),
            "structural_extrapolation",
            "added physical resource",
        )
    for rid in sorted(res_diff.get("removed") or []):
        add_drift(
            rid,
            "__resource_removed__",
            (base_res.get(rid) or {}).get("capacity"),
            None,
            "structural_extrapolation",
            "removed physical resource",
        )

    # 4. Workload scale / inputs changes (logged in drift_items, NOT as broken consistency errors)
    wm_out_of_bounds = False
    if workload_meta and calibration_envelope and calibration_envelope.calibrated_workload_ranges:
        for k, val in sorted(workload_meta.items()):
            if k in calibration_envelope.calibrated_workload_ranges:
                lo, hi = calibration_envelope.calibrated_workload_ranges[k]
                bad_val = (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float, Fraction))
                    or (isinstance(val, float) and not math.isfinite(val))
                )
                if bad_val or val < lo or val > hi:
                    wm_out_of_bounds = True
                    safe_val = str(val) if bad_val else val
                    add_drift(
                        "workload",
                        k,
                        [lo, hi],
                        safe_val,
                        "structural_extrapolation",
                        f"workload {k}={val} outside calibrated range [{lo}, {hi}]",
                    )
                    probes.append(
                        f"verify operator MBU/KV scaling at extrapolated workload {k}={val}"
                    )
    if diff.get("inputs_changed") and not wm_out_of_bounds:
        inputs_anchor = _find_matching_anchor(calibration_envelope, "inputs", "inputs")
        if not (inputs_anchor is not None and inputs_anchor.sensitivity_class == "in_domain"):
            add_drift(
                "workload",
                "inputs",
                "baseline_inputs",
                "trial_inputs",
                "structural_extrapolation",
                "input workload schedule/payload changed relative to baseline",
            )

    # 5. Propagate genuine structural high-risk flags from model_diff (excluding intentional input_workload_changed)
    for flag in diff.get("risk_flags") or []:
        if flag.get("code") == "duplicated_shared_resource":
            consistency_warnings.append(
                {
                    "code": "duplicated_shared_resource",
                    "severity": str(flag.get("severity", "high")),
                    "message": str(flag.get("message", "")),
                }
            )

    # 6. Unconditionally audit static model invariants on trial_model (deduplicated)
    consistency_warnings = _dedup_warnings(
        [*consistency_warnings, *audit_model_invariants(trial_model)]
    )

    overall: DriftRegime = "in_calibrated_domain"
    for item in drift_items:
        if _DRIFT_RANK[item["regime"]] > _DRIFT_RANK[overall]:
            overall = item["regime"]

    # Deduplicate probes deterministically
    unique_probes: list[str] = []
    for pr in probes:
        if pr not in unique_probes:
            unique_probes.append(pr)

    return {
        "overall_regime": overall,
        "recommend_uncertainty_sweep": overall == "kernel_regime_break",
        "drift_items": drift_items,
        "consistency_warnings": consistency_warnings,
        "suggested_verification_probes": unique_probes,
        "model_diff_summary": diff.get("summary_counts", {}),
    }


@dataclass(frozen=True)
class TrialRecord:
    """Immutable record of one baseline or counterfactual trial in a ``WhatIfLedger``."""

    trial_id: str
    parent_id: str | None
    label: str
    hypothesis: str
    levers: dict[str, Any]
    cumulative_levers: dict[str, Any]
    metrics: dict[str, float]
    constraint_eval: dict[str, Any]
    headroom: dict[str, Any]
    delta_vs_baseline: dict[str, Any] | None
    delta_vs_parent: dict[str, Any] | None
    drift_audit: dict[str, Any] | None
    uncertainty_band: dict[str, dict[str, Any]] | None
    model_sha256: str
    simpy_verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "trial_id": self.trial_id,
                "parent_id": self.parent_id,
                "label": self.label,
                "hypothesis": self.hypothesis,
                "levers": dict(self.levers),
                "cumulative_levers": dict(self.cumulative_levers),
                "metrics": dict(self.metrics),
                "constraint_eval": self.constraint_eval,
                "headroom": self.headroom,
                "delta_vs_baseline": self.delta_vs_baseline,
                "delta_vs_parent": self.delta_vs_parent,
                "drift_audit": self.drift_audit,
                "uncertainty_band": self.uncertainty_band,
                "model_sha256": self.model_sha256,
                "simpy_verified": self.simpy_verified,
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialRecord:
        return cls(
            trial_id=str(data["trial_id"]),
            parent_id=data.get("parent_id"),
            label=str(data.get("label", data["trial_id"])),
            hypothesis=str(data.get("hypothesis", "")),
            levers=dict(data.get("levers") or {}),
            cumulative_levers=dict(data.get("cumulative_levers") or {}),
            metrics={str(k): _finite_float(v) for k, v in (data.get("metrics") or {}).items()},
            constraint_eval=dict(data.get("constraint_eval") or {}),
            headroom=dict(data.get("headroom") or {}),
            delta_vs_baseline=data.get("delta_vs_baseline"),
            delta_vs_parent=data.get("delta_vs_parent"),
            drift_audit=data.get("drift_audit"),
            uncertainty_band=data.get("uncertainty_band"),
            model_sha256=str(data.get("model_sha256", "")),
            simpy_verified=bool(data.get("simpy_verified", False)),
        )


def _lever_items_signature(levers: Mapping[str, Any]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (str(k), json.dumps(_sanitize_json(v), sort_keys=True, allow_nan=False))
        for k, v in sorted(levers.items())
    )


class WhatIfLedger:
    """Schema v1 branching trial ledger with Pareto frontier, trap detection, and k-way synergies.

    Mathematical Model:
        Maintains a rooted tree of ``TrialRecord`` nodes starting at ``baseline_id``. Each trial
        stores both marginal ``levers`` (vs parent) and ``cumulative_levers`` (vs baseline).
        - ``frontier()`` delegates directly to ``infrarig.analysis.dse.pareto_frontier``.
        - ``detect_single_lever_traps()`` inspects single-lever trials (``|cumulative_levers| == 1``
          or single-lever step vs parent) hitting overlap absorption, broken feasibility, or
          non-positive improvement despite positive stage savings.
        - ``detect_compound_synergies()`` finds exact disjoint k-way partitions (``k >= 2``)
          matching both lever keys and exact canonical values, computing
          ``synergy_pp = improvement_pct(combo) - sum_i improvement_pct(part_i)``.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.4; ``infrarig/analysis/dse.py``.

    Applicability:
        Used directly in Layer 1 offline analysis or managed automatically by ``WhatIfSandbox``.

    Simplifications & Omissions:
        - Compound synergy search enumerates exact disjoint partitions over recorded trials with
          ``<= 4`` parts per combo (covering 2-way, 3-way, and 4-way combinations deterministically).
    """

    def __init__(
        self,
        study_id: str,
        *,
        objectives: Sequence[ObjectiveSpec],
        constraints: Sequence[ConstraintSpec] = (),
        evidence_tier: str = "single_node_calibrated_cluster_extrapolation",
    ) -> None:
        if not isinstance(study_id, str) or not study_id.strip():
            raise ValueError("study_id must be a nonempty string")
        if not objectives:
            raise ValueError("at least one ObjectiveSpec is required")
        self.study_id = study_id
        self.objectives = tuple(objectives)
        self.constraints = tuple(constraints)
        self.evidence_tier = evidence_tier
        self.baseline_id: str | None = None
        self.trials: dict[str, TrialRecord] = {}
        self.edges: list[tuple[str, str]] = []

    def record_baseline(
        self,
        *,
        trial_id: str = "baseline",
        metrics: Mapping[str, Number],
        headroom: Mapping[str, Any],
        model_sha256: str = "",
        label: str | None = None,
        hypothesis: str = "Calibrated baseline",
        consistency_warnings: Sequence[Mapping[str, str]] = (),
        simpy_verified: bool = False,
    ) -> TrialRecord:
        if self.baseline_id is not None:
            raise ValueError(f"baseline already recorded as {self.baseline_id!r}")
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a nonempty string")
        clean_metrics = {str(k): _finite_float(v) for k, v in metrics.items()}
        ce = _eval_constraints_detailed(clean_metrics, self.constraints)
        rec = TrialRecord(
            trial_id=trial_id,
            parent_id=None,
            label=label or trial_id,
            hypothesis=hypothesis,
            levers={},
            cumulative_levers={},
            metrics=clean_metrics,
            constraint_eval=ce,
            headroom=dict(headroom),
            delta_vs_baseline=None,
            delta_vs_parent=None,
            drift_audit={
                "overall_regime": "in_calibrated_domain",
                "recommend_uncertainty_sweep": False,
                "drift_items": [],
                "consistency_warnings": _dedup_warnings(consistency_warnings),
                "suggested_verification_probes": [],
            },
            uncertainty_band=None,
            model_sha256=model_sha256,
            simpy_verified=simpy_verified,
        )
        self.baseline_id = trial_id
        self.trials[trial_id] = rec
        return rec

    def record_trial(
        self,
        trial_id: str,
        *,
        parent_id: str | None = None,
        levers: Mapping[str, Any],
        cumulative_levers: Mapping[str, Any],
        metrics: Mapping[str, Number],
        headroom: Mapping[str, Any],
        model_sha256: str = "",
        label: str | None = None,
        hypothesis: str = "",
        drift_audit: Mapping[str, Any] | None = None,
        uncertainty_band: Mapping[str, Mapping[str, Any]] | None = None,
        simpy_verified: bool = False,
    ) -> TrialRecord:
        if self.baseline_id is None:
            raise ValueError("record_baseline() must be called before record_trial()")
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a nonempty string")
        if trial_id in self.trials:
            raise ValueError(f"duplicate trial_id: {trial_id!r}")
        pid = self.baseline_id if parent_id is None else parent_id
        if pid not in self.trials:
            raise ValueError(f"unknown parent trial_id: {pid!r}")

        clean_metrics = {str(k): _finite_float(v) for k, v in metrics.items()}
        ce = _eval_constraints_detailed(clean_metrics, self.constraints)
        cand_stub = {
            "trial_id": trial_id,
            "metrics": clean_metrics,
            "constraint_eval": ce,
            "headroom": dict(headroom),
        }
        base_rec = self.trials[self.baseline_id].to_dict()
        parent_rec = self.trials[pid].to_dict()
        delta_base = compare_trial_delta(
            base_rec, cand_stub, objectives=self.objectives, constraints=self.constraints
        )
        delta_parent = (
            delta_base
            if pid == self.baseline_id
            else compare_trial_delta(
                parent_rec, cand_stub, objectives=self.objectives, constraints=self.constraints
            )
        )
        rec = TrialRecord(
            trial_id=trial_id,
            parent_id=pid,
            label=label or trial_id,
            hypothesis=hypothesis,
            levers=_sanitize_json(dict(levers)),
            cumulative_levers=_sanitize_json(dict(cumulative_levers)),
            metrics=clean_metrics,
            constraint_eval=ce,
            headroom=dict(headroom),
            delta_vs_baseline=delta_base,
            delta_vs_parent=delta_parent,
            drift_audit=dict(drift_audit) if drift_audit is not None else None,
            uncertainty_band=(
                _sanitize_json({str(k): dict(v) for k, v in uncertainty_band.items()})
                if uncertainty_band is not None
                else None
            ),
            model_sha256=model_sha256,
            simpy_verified=simpy_verified,
        )
        self.trials[trial_id] = rec
        self.edges.append((pid, trial_id))
        return rec

    def frontier(self) -> dict[str, Any]:
        """Compute Pareto frontier across all recorded trials via ``dse.pareto_frontier``."""
        eval_records = []
        for tid, rec in self.trials.items():
            obj_vals = {
                o.name: rec.metrics[o.name] for o in self.objectives if o.name in rec.metrics
            }
            c_results = rec.constraint_eval.get("results") or {
                c.name: (rec.constraint_eval.get("checks") or {}).get(c.name, {}).get("passed")
                for c in self.constraints
            }
            eval_records.append(
                EvaluationRecord(
                    candidate_id=tid,
                    scenario_id=self.study_id,
                    params=dict(rec.cumulative_levers),
                    objectives=obj_vals,
                    constraints=c_results,
                    status=rec.constraint_eval.get("status", "feasible"),
                    model_sha256=rec.model_sha256 or None,
                    evidence=self.evidence_tier,
                )
            )
        tf = self.objectives[0].tie_fraction if self.objectives else 0.0
        return pareto_frontier(eval_records, self.objectives, tie_fraction=tf)

    def lineage(self, trial_id: str) -> list[dict[str, Any]]:
        """Return ordered root-to-trial lineage ``[baseline, ..., trial_id]``."""
        if trial_id not in self.trials:
            raise ValueError(f"unknown trial_id: {trial_id!r}")
        chain: list[TrialRecord] = []
        cur: str | None = trial_id
        seen: set[str] = set()
        while cur is not None:
            if cur in seen:
                raise ValueError(f"cycle detected in trial lineage at {cur!r}")
            seen.add(cur)
            rec = self.trials[cur]
            chain.append(rec)
            cur = rec.parent_id
        chain.reverse()
        primary = self.objectives[0].name
        out: list[dict[str, Any]] = []
        for rec in chain:
            cum_imp = (
                (rec.delta_vs_baseline or {})
                .get("objectives", {})
                .get(primary, {})
                .get("improvement_pct", 0.0)
                if rec.delta_vs_baseline
                else 0.0
            )
            step_imp = (
                (rec.delta_vs_parent or {})
                .get("objectives", {})
                .get(primary, {})
                .get("improvement_pct", 0.0)
                if rec.delta_vs_parent
                else 0.0
            )
            out.append(
                {
                    "trial_id": rec.trial_id,
                    "parent_id": rec.parent_id,
                    "label": rec.label,
                    "levers": dict(rec.levers),
                    "cumulative_levers": dict(rec.cumulative_levers),
                    "primary_metric": rec.metrics.get(primary),
                    "step_improvement_pct": step_imp,
                    "cumulative_improvement_pct": cum_imp,
                    "top_bottleneck_stage": rec.headroom.get("top_bottleneck_stage"),
                    "top_bottleneck_group": rec.headroom.get("top_bottleneck_group"),
                    "drift_regime": (rec.drift_audit or {}).get(
                        "overall_regime", "in_calibrated_domain"
                    ),
                }
            )
        return out

    def detect_single_lever_traps(self, *, objective: str | None = None) -> list[dict[str, Any]]:
        """Identify single-lever trials hitting overlap absorption, feasibility cliffs, or zero gain."""
        obj_name = objective or self.objectives[0].name
        traps: list[dict[str, Any]] = []
        for tid, rec in self.trials.items():
            if tid == self.baseline_id:
                continue
            is_single_cum = len(rec.cumulative_levers) == 1
            is_single_step = len(rec.levers) == 1 and rec.parent_id != self.baseline_id
            if not (is_single_cum or is_single_step):
                continue
            delta = rec.delta_vs_baseline if is_single_cum else rec.delta_vs_parent
            if not delta:
                continue
            reasons: list[str] = []
            if is_single_cum and delta.get("overlap_absorbed"):
                reasons.append("overlap_absorbed")
            g_before = delta.get("group_before")
            g_after = delta.get("group_after")
            w_ratio = delta.get("wall_realization_ratio")
            ov_abs_ns = float(delta.get("overlap_absorption_ns", 0.0))
            if (
                is_single_cum
                and g_before is not None
                and g_after is not None
                and g_before != g_after
                and ov_abs_ns > 1e-6
                and w_ratio is not None
                and w_ratio < 0.75
            ):
                reasons.append("stream_flip_cliff")
            if delta.get("broke_feasibility"):
                reasons.append("broke_feasibility")
            imp = (delta.get("objectives") or {}).get(obj_name, {}).get("improvement_pct", 0.0)
            exp_sav = float(delta.get("expected_ideal_saving_ns", 0.0))
            if exp_sav > 1e-6 and imp <= 0.0:
                reasons.append("non_positive_gain_despite_stage_saving")
            if reasons:
                traps.append(
                    {
                        "trial_id": tid,
                        "levers": dict(rec.cumulative_levers if is_single_cum else rec.levers),
                        "reasons": reasons,
                        "improvement_pct": imp,
                        "wall_realization_ratio": delta.get("wall_realization_ratio"),
                        "overlap_absorption_ns": delta.get("overlap_absorption_ns"),
                        "newly_exposed_groups": delta.get("newly_exposed_groups", []),
                    }
                )
        return traps

    def detect_compound_synergies(
        self,
        *,
        objective: str | None = None,
        min_synergy_pp: float = 2.0,
        max_parts: int = 4,
    ) -> list[dict[str, Any]]:
        """Detect exact disjoint k-way (``k >= 2``) super-additive compound synergies."""
        obj_name = objective or self.objectives[0].name
        # Map canonical lever signature -> list of recorded trials (skip baseline)
        by_sig: dict[tuple[tuple[str, str], ...], list[TrialRecord]] = defaultdict(list)
        all_nonbase: list[TrialRecord] = []
        for tid, rec in self.trials.items():
            if tid == self.baseline_id or not rec.cumulative_levers:
                continue
            sig = _lever_items_signature(rec.cumulative_levers)
            by_sig[sig].append(rec)
            all_nonbase.append(rec)

        def imp_of(rec: TrialRecord) -> float:
            return float(
                ((rec.delta_vs_baseline or {}).get("objectives") or {})
                .get(obj_name, {})
                .get("improvement_pct", 0.0)
            )

        # Build pool of candidate component trials (non-empty cumulative levers)
        comp_pool = [
            (
                rec,
                frozenset(_lever_items_signature(rec.cumulative_levers)),
                frozenset(rec.cumulative_levers.keys()),
            )
            for rec in all_nonbase
        ]
        synergies: list[dict[str, Any]] = []
        seen_decomps: set[tuple[str, tuple[str, ...]]] = set()

        for combo in all_nonbase:
            if len(combo.cumulative_levers) < 2:
                continue
            target_items = frozenset(_lever_items_signature(combo.cumulative_levers))
            # Eligible strict-subset trials matching BOTH keys and exact canonical values
            eligible = [
                (rec, items, keys)
                for rec, items, keys in comp_pool
                if rec.trial_id != combo.trial_id and items < target_items
            ]
            if len(eligible) < 2:
                continue
            combo_imp = imp_of(combo)
            # Search exact disjoint partitions of size k = 2..min(max_parts, len(target_items))
            found_for_combo: list[tuple[tuple[str, ...], float, float]] = []
            max_k = min(max_parts, len(target_items), len(eligible))
            for k in range(2, max_k + 1):
                for subset in itertools.combinations(eligible, k):
                    union_items: set[tuple[str, str]] = set()
                    union_keys: set[str] = set()
                    disjoint = True
                    for _, items, keys in subset:
                        if union_keys & keys:
                            disjoint = False
                            break
                        union_keys |= keys
                        union_items |= items
                    if not disjoint or union_items != target_items:
                        continue
                    part_ids = tuple(sorted(r.trial_id for r, _, _ in subset))
                    sum_imp = sum(imp_of(r) for r, _, _ in subset)
                    syn = round(combo_imp - sum_imp, 4)
                    if syn >= min_synergy_pp:
                        found_for_combo.append((part_ids, round(sum_imp, 4), syn))

            # Prefer atomic decompositions (all 1-lever parts) and highest synergy; emit each unique partition once
            for part_ids, sum_imp, syn in sorted(
                found_for_combo,
                key=lambda x: (-x[2], len(x[0]), x[0]),
            ):
                key = (combo.trial_id, part_ids)
                if key in seen_decomps:
                    continue
                seen_decomps.add(key)
                synergies.append(
                    {
                        "combo_trial_id": combo.trial_id,
                        "component_trial_ids": list(part_ids),
                        "objective": obj_name,
                        "combo_improvement_pct": round(combo_imp, 4),
                        "additive_sum_pct": sum_imp,
                        "synergy_pp": syn,
                        "k_parts": len(part_ids),
                    }
                )
        synergies.sort(
            key=lambda s: (-s["synergy_pp"], s["combo_trial_id"], s["component_trial_ids"])
        )
        return synergies

    def strategy_summary(self, *, objective: str | None = None) -> dict[str, Any]:
        """Aggregate observed evidence across all executed trials (zero fabricated advice)."""
        obj_name = objective or self.objectives[0].name
        obj_spec = next((o for o in self.objectives if o.name == obj_name), self.objectives[0])
        feasible = [
            rec
            for rec in self.trials.values()
            if rec.constraint_eval.get("status") == "feasible" and obj_name in rec.metrics
        ]
        feasible.sort(
            key=lambda r: (
                r.metrics[obj_name] if obj_spec.direction == "lower" else -r.metrics[obj_name],
                r.trial_id,
            )
        )
        best = feasible[0] if feasible else None
        high_drift_trials = [
            tid
            for tid, rec in self.trials.items()
            if (rec.drift_audit or {}).get("overall_regime") == "kernel_regime_break"
        ]
        all_probes: list[str] = []
        for rec in self.trials.values():
            for pr in (rec.drift_audit or {}).get("suggested_verification_probes") or ():
                if pr not in all_probes:
                    all_probes.append(pr)

        return {
            "study_id": self.study_id,
            "evidence_tier": self.evidence_tier,
            "primary_objective": obj_name,
            "total_trials": len(self.trials),
            "feasible_trials": len(feasible),
            "best_feasible_trial_id": best.trial_id if best else None,
            "best_feasible_value": best.metrics[obj_name] if best else None,
            "best_improvement_pct": (
                ((best.delta_vs_baseline or {}).get("objectives") or {})
                .get(obj_name, {})
                .get("improvement_pct", 0.0)
                if best and best.delta_vs_baseline
                else 0.0
            ),
            "pareto_front_ids": [r["candidate_id"] for r in self.frontier().get("front", [])],
            "single_lever_traps": self.detect_single_lever_traps(objective=obj_name),
            "compound_synergies": self.detect_compound_synergies(objective=obj_name),
            "high_drift_trial_ids": high_drift_trials,
            "suggested_verification_probes": all_probes,
        }

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "schema": 1,
                "study_id": self.study_id,
                "evidence_tier": self.evidence_tier,
                "baseline_id": self.baseline_id,
                "objectives": [
                    {
                        "name": o.name,
                        "direction": o.direction,
                        "unit": o.unit,
                        "boundary": o.boundary,
                        "tie_fraction": o.tie_fraction,
                    }
                    for o in self.objectives
                ],
                "constraints": [
                    {
                        "name": c.name,
                        "op": c.op,
                        "limit": c.limit,
                        "unit": c.unit,
                        "hard": c.hard,
                    }
                    for c in self.constraints
                ],
                "edges": [list(e) for e in self.edges],
                "trials": {tid: rec.to_dict() for tid, rec in self.trials.items()},
                "frontier": self.frontier() if self.trials else {},
                "summary": self.strategy_summary() if self.trials else {},
            }
        )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WhatIfLedger:
        if int(data.get("schema", 0)) != 1:
            raise ValueError(f"unsupported WhatIfLedger schema: {data.get('schema')!r}")
        objs = [
            ObjectiveSpec(
                name=str(o["name"]),
                direction=o["direction"],
                unit=str(o.get("unit", "unit")),
                boundary=str(o.get("boundary", "system")),
                tie_fraction=float(o.get("tie_fraction", 0.0)),
            )
            for o in data.get("objectives") or ()
        ]
        cons = [
            ConstraintSpec(
                name=str(c.get("name", c.get("metric", ""))),
                op=c["op"],
                limit=c["limit"],
                unit=str(c.get("unit", "")),
                hard=bool(c.get("hard", True)),
            )
            for c in data.get("constraints") or ()
        ]
        ledger = cls(
            str(data["study_id"]),
            objectives=objs,
            constraints=cons,
            evidence_tier=str(data.get("evidence_tier", "unknown")),
        )
        ledger.baseline_id = data.get("baseline_id")
        for tid, raw in (data.get("trials") or {}).items():
            ledger.trials[str(tid)] = TrialRecord.from_dict(raw)
        ledger.edges = [(str(a), str(b)) for a, b in (data.get("edges") or ())]
        return ledger


def export_whatif_markdown(ledger_dict: Mapping[str, Any]) -> str:
    """Render a Schema v1 ``WhatIfLedger`` JSON dict into a structured Markdown review report."""
    study_id = ledger_dict.get("study_id", "whatif_study")
    tier = ledger_dict.get("evidence_tier", "-")
    objs = ledger_dict.get("objectives") or []
    primary = objs[0]["name"] if objs else "primary"
    trials = ledger_dict.get("trials") or {}
    base_id = ledger_dict.get("baseline_id")
    summary = ledger_dict.get("summary") or {}

    lines = [
        f"# What-If Sandbox Report: `{study_id}`",
        "",
        f"- **Evidence Tier:** `{tier}`",
        f"- **Primary Objective:** `{primary}` (`{objs[0]['direction'] if objs else '-'}`)",
        f"- **Trials:** `{len(trials)}` (Feasible: `{summary.get('feasible_trials', '-')}`)",
        f"- **Best Feasible:** `{summary.get('best_feasible_trial_id', '-')}` "
        f"(`{summary.get('best_feasible_value', '-')}`, `{summary.get('best_improvement_pct', 0.0):+.2f}%`)",
        "",
    ]

    if base_id and base_id in trials:
        hr = trials[base_id].get("headroom") or {}
        lines.extend(
            [
                "## Baseline Critical-Path Headroom",
                "",
                f"- **Wall:** `{hr.get('sim_end_ns', 0.0):.2f} ns` | **Dominant Group:** `{hr.get('dominant_group')}` | **Slack to Flip:** `{hr.get('slack_to_flip_ns', 0.0):.2f} ns`",
                "",
                "| Stage | Group | Busy (ns) | Eff Headroom (ns) | Hidden Ratio | Role |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for lev in hr.get("ranked_levers") or ():
            st = (hr.get("stages") or {}).get(lev["stage"]) or {}
            lines.append(
                f"| `{lev['stage']}` | `{lev['group']}` | {lev['busy_ns']:.1f} | "
                f"{lev['effective_headroom_ns']:.1f} | {st.get('hidden_ratio', 0.0):.2%} | `{lev['role']}` |"
            )
        lines.append("")

    lines.extend(
        [
            "## Trial Ledger",
            "",
            f"| Trial | Parent | `{primary}` | vs Base (%) | Status | Top Bottleneck | Drift Regime |",
            "|---|---|---:|---:|---|---|---|",
        ]
    )
    for tid, rec in trials.items():
        val = (rec.get("metrics") or {}).get(primary)
        imp = (
            ((rec.get("delta_vs_baseline") or {}).get("objectives") or {})
            .get(primary, {})
            .get("improvement_pct", 0.0)
            if rec.get("delta_vs_baseline")
            else 0.0
        )
        status = (rec.get("constraint_eval") or {}).get("status", "feasible")
        bn = (rec.get("headroom") or {}).get("top_bottleneck_stage", "-")
        drift = (rec.get("drift_audit") or {}).get("overall_regime", "in_calibrated_domain")
        val_s = f"{val:.4g}" if isinstance(val, (int, float)) else "-"
        lines.append(
            f"| `{tid}` | `{rec.get('parent_id') or '-'}` | {val_s} | {imp:+.2f}% | `{status}` | `{bn}` | `{drift}` |"
        )
    lines.append("")

    traps = summary.get("single_lever_traps") or []
    if traps:
        lines.extend(["## Single-Lever Traps Detected", ""])
        for t in traps:
            lines.append(
                f"- **`{t['trial_id']}`** (`{t['levers']}`): reasons=`{t['reasons']}`, "
                f"gain=`{t['improvement_pct']:+.2f}%`, realization=`{t.get('wall_realization_ratio')}`"
            )
        lines.append("")

    syns = summary.get("compound_synergies") or []
    if syns:
        lines.extend(["## Super-Additive Compound Synergies", ""])
        for s in syns:
            lines.append(
                f"- **`{s['combo_trial_id']}`** = `{' + '.join(s['component_trial_ids'])}`: "
                f"combo=`{s['combo_improvement_pct']:+.2f}%` vs additive=`{s['additive_sum_pct']:+.2f}%` "
                f"(**synergy `{s['synergy_pp']:+.2f} pp`**)"
            )
        lines.append("")

    probes = summary.get("suggested_verification_probes") or []
    if probes:
        lines.extend(["## Suggested Hardware Verification Probes", ""])
        for pr in probes:
            lines.append(f"- {pr}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _fmt_ns_compact(ns: float) -> str:
    if abs(ns) >= 1_000_000.0:
        return f"{ns / 1_000_000.0:.2f}ms"
    if abs(ns) >= 1_000.0:
        return f"{ns / 1_000.0:.1f}us"
    return f"{ns:.0f}ns"


def export_whatif_svg(
    ledger_dict: Mapping[str, Any],
    *,
    mode: WhatIfSvgMode = "headroom",
    objective: str | None = None,
    trial_id: str | None = None,
) -> str:
    """Render a zero-dependency standalone SVG chart (``headroom`` | ``waterfall`` | ``trajectory``)."""
    if mode not in ("headroom", "waterfall", "trajectory"):
        raise ValueError(f"unsupported SVG mode: {mode!r}")
    trials = ledger_dict.get("trials") or {}
    objs = ledger_dict.get("objectives") or []
    obj_name = objective or (objs[0]["name"] if objs else "primary")
    base_id = ledger_dict.get("baseline_id")
    target_id = trial_id or base_id or (next(iter(trials)) if trials else None)

    width = 1040
    esc = html.escape

    if mode == "headroom":
        rec = trials.get(target_id) if target_id else {}
        hr = (rec or {}).get("headroom") or {}
        levers = list(hr.get("ranked_levers") or ())[:10]
        height = max(180, 95 + 32 * len(levers))
        max_busy = max((float(x["busy_ns"]) for x in levers), default=1.0) or 1.0
        slack_v = float(hr.get("slack_to_flip_ns") or 0.0)
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="20" y="30" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Critical-Path Headroom: {esc(str(target_id or "-")[:48])}</text>',
            f'<text x="20" y="50" font-family="sans-serif" font-size="12" fill="#475569">Dark = effective headroom | Light = overlapped/cliff-capped busy | Slack to flip = {_fmt_ns_compact(slack_v)}</text>',
        ]
        bar_x, bar_w = 220, 420
        for idx, lev in enumerate(levers):
            y = 70 + idx * 32
            busy = float(lev["busy_ns"])
            eff = float(lev["effective_headroom_ns"])
            w_busy = max(2.0, bar_w * busy / max_busy)
            w_eff = max(0.0, bar_w * min(eff, busy) / max_busy)
            color = (
                "#dc2626"
                if lev["role"] == "hidden_subordinate"
                else ("#d97706" if lev["role"] == "critical_cliff_capped" else "#2563eb")
            )
            rlabel = f"{_fmt_ns_compact(eff)}/{_fmt_ns_compact(busy)} ({lev['role']})"
            parts.append(
                f'<text x="20" y="{y + 15}" font-family="monospace" font-size="12" fill="#1e293b">{esc(lev["stage"][:24])}</text>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{y}" width="{w_busy:.1f}" height="20" rx="3" fill="#cbd5e1"/>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{y}" width="{w_eff:.1f}" height="20" rx="3" fill="{color}"/>'
            )
            parts.append(
                f'<text x="{bar_x + bar_w + 12}" y="{y + 15}" font-family="monospace" font-size="11" fill="#334155">{esc(rlabel[:52])}</text>'
            )
        parts.append("</svg>")
        return "\n".join(parts)

    if mode == "waterfall":
        # Show lineage from baseline -> target_id
        chain_ids: list[str] = []
        cur = target_id
        seen: set[str] = set()
        while cur and cur in trials and cur not in seen:
            seen.add(cur)
            chain_ids.append(cur)
            cur = trials[cur].get("parent_id")
        chain_ids.reverse()
        height = max(180, 95 + 36 * len(chain_ids))
        vals = [float((trials[t].get("headroom") or {}).get("sim_end_ns", 0.0)) for t in chain_ids]
        max_v = max(vals, default=1.0) or 1.0
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            f'<text x="20" y="30" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">Trial Lineage Wall Waterfall ({esc(str(target_id or "-")[:42])})</text>',
        ]
        bar_x, bar_w = 220, 420
        for idx, tid in enumerate(chain_ids):
            y = 65 + idx * 36
            wall = vals[idx]
            w_bar = max(2.0, bar_w * wall / max_v)
            bn = str((trials[tid].get("headroom") or {}).get("top_bottleneck_stage", "-"))[:26]
            rlabel = f"{_fmt_ns_compact(wall)} | bn={bn}"
            parts.append(
                f'<text x="20" y="{y + 16}" font-family="monospace" font-size="12" fill="#1e293b">{esc(tid[:24])}</text>'
            )
            parts.append(
                f'<rect x="{bar_x}" y="{y}" width="{w_bar:.1f}" height="22" rx="3" fill="#0ea5e9"/>'
            )
            parts.append(
                f'<text x="{bar_x + bar_w + 12}" y="{y + 16}" font-family="monospace" font-size="11" fill="#334155">{esc(rlabel[:52])}</text>'
            )
        parts.append("</svg>")
        return "\n".join(parts)

    # trajectory mode
    tids = list(trials.keys())
    height = max(200, 95 + 32 * len(tids))
    mvals = [float((trials[t].get("metrics") or {}).get(obj_name, 0.0)) for t in tids]
    max_m = max((abs(v) for v in mvals), default=1.0) or 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="20" y="30" font-family="sans-serif" font-size="16" font-weight="bold" fill="#0f172a">What-If Trajectory: {esc(obj_name[:48])}</text>',
    ]
    bar_x, bar_w = 220, 420
    for idx, tid in enumerate(tids):
        y = 65 + idx * 32
        v = mvals[idx]
        w_bar = max(2.0, bar_w * abs(v) / max_m)
        status = (trials[tid].get("constraint_eval") or {}).get("status", "feasible")
        drift = str(
            (trials[tid].get("drift_audit") or {}).get("overall_regime", "in_calibrated_domain")
        )
        color = (
            "#94a3b8"
            if status == "infeasible"
            else ("#f59e0b" if drift == "kernel_regime_break" else "#10b981")
        )
        rlabel = f"{v:.4g} ({drift})"
        parts.append(
            f'<text x="20" y="{y + 15}" font-family="monospace" font-size="12" fill="#1e293b">{esc(tid[:24])}</text>'
        )
        parts.append(
            f'<rect x="{bar_x}" y="{y}" width="{w_bar:.1f}" height="20" rx="3" fill="{color}"/>'
        )
        parts.append(
            f'<text x="{bar_x + bar_w + 12}" y="{y + 15}" font-family="monospace" font-size="11" fill="#334155">{esc(rlabel[:52])}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)
