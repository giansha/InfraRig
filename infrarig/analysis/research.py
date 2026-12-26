"""Pure Layer 1 structural diff, hypothesis/probe VoI planner, and research reporting kernel.

Mathematical Model:
    1. Structural Model Diff (``model_diff``):
       Two Schema v1 models are strictly identical iff their canonical JSON SHA-256
       digests match (``base_sha256 == target_sha256``). Links are compared as an
       order-independent multiset of tuples ``(src, src_port, dst, dst_port, delay)``.
       For each ``@subsystem`` ``s``, its external boundary is characterized by the
       top-level key set of ``metadata.hierarchy[s]["exposed"]`` and the set of
       cross-boundary peer edges ``(external_peer, peer_port, direction)``, so
       internal actor renaming during legitimate ``refine()`` leaves the external
       boundary invariant.

    2. Hypothesis Evaluation (``evaluate_hypotheses``):
       For each hypothesis ``h`` in ``H`` and observation anchor ``a`` in ``O`` with
       prediction ``y_hat(h, a)`` and observed value ``y_obs(a)``, the tolerance band
       is ``eps(a) = max(abs_tol(a), rel_tol(a) * |y_obs(a)|)``, the residual is
       ``r(h, a) = |y_hat(h, a) - y_obs(a)|``, and the normalized error is
       ``r_tilde(h, a) = r(h, a) / max(|y_obs(a)|, 1e-12)``. A hypothesis is marked
       ``"falsified"`` if any anchor satisfies ``r(h, a) > eps(a)``, ``"consistent"``
       if all observed anchors pass (with ``|O| >= 1``), and ``"untested"`` when
       ``|O| == 0``. Posterior weights renormalize ``prior_weight`` over live
       hypotheses ``H_live = {h : status(h) != "falsified"}``; when ``H_live`` is
       empty, ``all_falsified`` is ``True`` and all normalized weights are ``0.0``.

    3. Value-of-Information Probe Planning (``plan_discriminating_probes``):
       For each probe ``p`` and metric ``m`` over ``H_live`` (``|H_live| >= 2``),
       let ``S_m(p) = (1 / |H_live|) * sum_{h in H_live} |y_hat_m(h, p)|``. When
       ``S_m(p) == 0``, all pairwise normalized separations on ``(p, m)`` are ``0.0``;
       otherwise ``Delta_m(h1, h2, p) = |y_hat_m(h1, p) - y_hat_m(h2, p)| / max(S_m(p), 1e-12)``.
       The probe separation is ``Delta(p) = max_m max_{h1 < h2} Delta_m(h1, h2, p)``.
       A pair ``(h1, h2)`` is resolved on ``p`` iff ``max_m Delta_m(h1, h2, p) > noise_floor``.
       Let ``I_flip(p) = 1`` iff ``p`` resolves at least one live pair whose non-null
       ``predicted_decision`` labels differ. The VoI priority score is:
           Score(p) = Delta(p) * (1 + decision_weight * I_flip(p) * (1 + R_span))
                      / max(cost(p), 1e-12).
       Probes sort deterministically by ``(-score, -decision_flip_pairs, -separation, cost, probe_id)``.
       Any live pair with ``max_p max_m Delta_m(h1, h2, p) <= noise_floor`` is reported
       in ``indistinguishable_pairs``.

    4. Review Report & Relative Trade-Off Chart:
       ``build_research_report`` aggregates DSE Pareto/shortlist decisions, structural
       diffs, optional migration audit and hypothesis/probe outputs, and evaluates six
       deterministic review checklist gates. ``export_research_svg(..., mode="tradeoff")``
       renders each variant's percentage delta relative to ``baseline_id``:
           delta_pct(v, m) = 100 * (y_m(v) - y_m(base)) / max(|y_m(base)|, 1e-12).

Reference(s):
    docs/zh/ARCHITECTURE_V03B.md (Sections 1-3, 7),
    docs/zh/ARCHITECTURE_V03A.md, and
    infrarig/analysis/dse.py.

Applicability:
    Pure Layer 1 analysis, structural auditing, hypothesis falsification, VoI probe
    ranking, and self-contained L1 Markdown/SVG reporting. Python standard library
    only with zero ``infrarig.library`` imports.

Simplifications & Omissions:
    Tolerance-based hypothesis falsification is deterministic rather than Bayesian
    likelihood weighting with correlated measurement noise. Probe VoI uses max
    pairwise normalized separation as a conservative surrogate for expected entropy
    reduction, assuming probes execute sequentially without shared setup discounts.
    ``duplicated_shared_resource`` compares exact canonical ``(kind, unit, capacity)``
    signatures and does not infer semantically equivalent unit rescaling.
"""

from __future__ import annotations

import hashlib
import html
import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Literal

from .dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    _constraint_to_dict,
    _fmt_num,
    _json_number,
    _json_sanitize,
    _objective_to_dict,
    _svg_header,
    _validate_finite_real,
    _validate_nonempty_str,
    export_dse_svg,
    pareto_frontier,
    select_shortlist,
)

StudyKind = Literal["migration", "optimization_comparison", "hybrid_diagnosis"]
ResearchExportMode = Literal["pareto", "boundary1d", "phase2d", "tradeoff"]

_EPS_DENOM = 1e-12
_VALID_STUDY_KINDS = ("migration", "optimization_comparison", "hybrid_diagnosis")
_VALID_RESEARCH_EXPORT_MODES = ("pareto", "boundary1d", "phase2d", "tradeoff")
_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2, "info": 3}
_WALL_CLOCK_KEYS = frozenset(
    {
        "eval_wall_s",
        "exact_wall_s",
        "coarse_wall_s",
        "total_wall_s",
        "simpy_wall_s",
    }
)


def _strip_wall_clock(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            k: _strip_wall_clock(v)
            for k, v in value.items()
            if k not in _WALL_CLOCK_KEYS
        }
    if isinstance(value, list):
        return [_strip_wall_clock(item) for item in value]
    if isinstance(value, tuple):
        return [_strip_wall_clock(item) for item in value]
    return value


def _clean_zero(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"computed non-finite float: {value!r}")
    return 0.0 if value == 0.0 else value


def _canonical_json_text(value: Any) -> str:
    return json.dumps(
        _json_sanitize(value),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _extract_doc_and_sha(
    model_or_doc: Mapping[str, Any] | Any,
    label: str,
) -> tuple[dict[str, Any], str]:
    if isinstance(model_or_doc, Mapping):
        doc = _json_sanitize(dict(model_or_doc))
        return doc, _sha256_text(_canonical_json_text(doc))
    if hasattr(model_or_doc, "document") and hasattr(model_or_doc, "sha256"):
        raw_doc = getattr(model_or_doc, "document")
        sha = getattr(model_or_doc, "sha256")
        if not isinstance(raw_doc, Mapping) or not isinstance(sha, str) or not sha:
            raise ValueError(f"{label} must expose mapping .document and non-empty str .sha256")
        doc = _json_sanitize(dict(raw_doc))
        return doc, sha
    raise ValueError(
        f"{label} must be a Schema v1 mapping or Model-like object with .document and .sha256"
    )


def _split_endpoint(endpoint: str) -> tuple[str, str]:
    if "." in endpoint:
        actor, port = endpoint.split(".", 1)
        return actor, port
    return endpoint, ""


def _parse_link(link: Any) -> dict[str, Any]:
    if not isinstance(link, (list, tuple)) or len(link) not in (2, 3):
        raise ValueError(f"invalid Schema v1 link entry: {link!r}")
    src, src_port = _split_endpoint(str(link[0]))
    dst, dst_port = _split_endpoint(str(link[1]))
    delay = _json_sanitize(link[2]) if len(link) == 3 else 0
    return {
        "src": src,
        "src_port": src_port,
        "dst": dst,
        "dst_port": dst_port,
        "delay": delay,
    }


def _link_key(parsed: Mapping[str, Any]) -> str:
    return _canonical_json_text(
        [
            parsed["src"],
            parsed["src_port"],
            parsed["dst"],
            parsed["dst_port"],
            parsed["delay"],
        ]
    )


def _multiset_diff(
    base_items: Sequence[Mapping[str, Any]],
    target_items: Sequence[Mapping[str, Any]],
    key_fn,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    base_counts: Counter[str] = Counter()
    target_counts: Counter[str] = Counter()
    sample_by_key: dict[str, dict[str, Any]] = {}
    for item in base_items:
        k = key_fn(item)
        base_counts[k] += 1
        sample_by_key[k] = dict(item)
    for item in target_items:
        k = key_fn(item)
        target_counts[k] += 1
        sample_by_key[k] = dict(item)

    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    for k in sorted(set(base_counts) | set(target_counts)):
        delta = target_counts[k] - base_counts[k]
        if delta > 0:
            added.extend(dict(sample_by_key[k]) for _ in range(delta))
        elif delta < 0:
            removed.extend(dict(sample_by_key[k]) for _ in range(-delta))
    return added, removed


def _canonical_capacity(value: Any) -> str:
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _canonical_json_text(value)
    if isinstance(value, str):
        try:
            return str(Fraction(value))
        except (ValueError, ZeroDivisionError):
            return value
    return _canonical_json_text(value)


def _resource_signature(spec: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(spec.get("kind", "")),
        str(spec.get("unit", "")),
        _canonical_capacity(spec.get("capacity")),
    )


def _normalize_resource_policy(spec: Mapping[str, Any]) -> dict[str, Any]:
    kind = spec.get("kind")
    default_sharing = "shared" if kind == "flow" else None
    return {
        "capacity": _canonical_capacity(spec.get("capacity")),
        "sharing": spec.get("sharing", default_sharing),
        "concurrency_curve": _json_sanitize(spec.get("concurrency_curve", [])),
    }


def _normalize_component(spec: Mapping[str, Any]) -> dict[str, Any]:
    out = {
        "type": spec.get("type"),
        "scope": spec.get("scope"),
        "params": _json_sanitize(spec.get("params", {})),
        "bind": _json_sanitize(spec.get("bind", {})),
        "controls": _json_sanitize(spec.get("controls", [])),
        "sources": _json_sanitize(spec.get("sources", [])),
    }
    for k, v in spec.items():
        if k not in out:
            out[k] = _json_sanitize(v)
    return out


def _subsystem_subtree(
    hierarchy: Mapping[str, Any],
    sub: str,
    all_components: Mapping[str, Any],
    all_resources: Mapping[str, Any],
) -> tuple[set[str], set[str]]:
    comps: set[str] = set()
    res: set[str] = set()
    stack = [sub]
    visited: set[str] = set()
    while stack:
        cur = stack.pop()
        if cur in visited or cur not in hierarchy:
            continue
        visited.add(cur)
        entry = hierarchy[cur]
        if isinstance(entry, Mapping):
            for c in entry.get("components", ()) or ():
                comps.add(str(c))
            for r in entry.get("resources", ()) or ():
                res.add(str(r))
            for child in entry.get("subsystems", ()) or ():
                stack.append(str(child))
    prefix = f"{sub}/"
    for c in all_components:
        if c.startswith(prefix):
            comps.add(c)
    for r in all_resources:
        if r.startswith(prefix):
            res.add(r)
    return comps, res


def _exposed_keys(entry: Mapping[str, Any] | None) -> set[str]:
    if not isinstance(entry, Mapping):
        return set()
    exposed = entry.get("exposed")
    if isinstance(exposed, Mapping):
        return {str(k) for k in exposed.keys()}
    return set()


def _external_peer_edges(
    parsed_links: Sequence[Mapping[str, Any]],
    sub_comps: set[str],
) -> set[tuple[str, str, str]]:
    edges: set[tuple[str, str, str]] = set()
    for link in parsed_links:
        src = link["src"]
        dst = link["dst"]
        src_in = src in sub_comps
        dst_in = dst in sub_comps
        if src_in and not dst_in:
            edges.add((dst, link["dst_port"], "out"))
        elif dst_in and not src_in:
            edges.add((src, link["src_port"], "in"))
    return edges


def model_diff(
    base: Mapping[str, Any] | Any,
    target: Mapping[str, Any] | Any,
    *,
    base_label: str = "baseline",
    target_label: str = "candidate",
) -> dict[str, Any]:
    """Compute a deterministic structural diff and 6-class risk audit for two Schema v1 models.

    Mathematical Model:
        Given canonical Schema v1 documents ``B`` and ``T`` with SHA-256 digests
        ``h(B)`` and ``h(T)``, ``identical`` holds iff ``h(B) == h(T)``. Links are
        differenced as order-independent multisets of ``(src, src_port, dst, dst_port, delay)``.
        Six deterministic risk checks evaluate:
        1. ``duplicated_shared_resource`` (high): a resource ``r`` shared by ``|C_r| >= 2``
           components in ``B`` splits across distinct target resources ``r1 != r2`` with at
           least one newly added resource matching ``r``'s ``(kind, unit, capacity)``.
        2. ``input_workload_changed`` (high): canonical ``inputs`` sequences differ.
        3. ``dropped_control_edge`` (medium): a surviving component's ``controls`` set strictly
           shrinks (``controls_T < controls_B``).
        4. ``changed_resource_policy`` (medium): a shared-name resource modifies ``capacity``,
           ``sharing``, or ``concurrency_curve``.
        5. ``boundary_port_mismatch`` (medium): a ``@subsystem`` present in both hierarchies
           changes its top-level ``exposed`` key set or cross-boundary peer connection set
           ``(external_peer, peer_port, direction)`` (ignoring internal actor renames).
        6. ``unlinked_component`` (low): a newly added component has zero incident links and
           receives no ``inputs`` events.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.1) and infrarig/assembly/model.py.

    Applicability:
        Accepts ``infrarig.assembly.Model`` instances (via ``.document`` and ``.sha256``) or
        plain Schema v1 ``Mapping`` objects with zero ``infrarig.library`` dependencies.

    Simplifications & Omissions:
        Resource duplication matching uses exact canonical ``(kind, unit, capacity)`` equality
        without unit conversion. Boundary comparison inspects top-level ``exposed`` keys and
        external peer port tuples without checking message payload schemas.
    """
    _validate_nonempty_str(base_label, "base_label")
    _validate_nonempty_str(target_label, "target_label")

    base_doc, base_sha = _extract_doc_and_sha(base, "base")
    target_doc, target_sha = _extract_doc_and_sha(target, "target")
    identical = base_sha == target_sha

    base_res = base_doc.get("resources") or {}
    target_res = target_doc.get("resources") or {}
    res_added = {k: target_res[k] for k in sorted(set(target_res) - set(base_res))}
    res_removed = {k: base_res[k] for k in sorted(set(base_res) - set(target_res))}
    res_changed: dict[str, dict[str, Any]] = {}
    for k in sorted(set(base_res) & set(target_res)):
        b_spec, t_spec = base_res[k], target_res[k]
        if _canonical_json_text(b_spec) != _canonical_json_text(t_spec):
            all_fields = sorted(set(b_spec) | set(t_spec))
            fields = [
                f
                for f in all_fields
                if _canonical_json_text(b_spec.get(f)) != _canonical_json_text(t_spec.get(f))
            ]
            res_changed[k] = {"base": b_spec, "target": t_spec, "fields": fields}

    base_comps = base_doc.get("components") or {}
    target_comps = target_doc.get("components") or {}
    comp_added = {k: target_comps[k] for k in sorted(set(target_comps) - set(base_comps))}
    comp_removed = {k: base_comps[k] for k in sorted(set(base_comps) - set(target_comps))}
    comp_changed: dict[str, dict[str, Any]] = {}
    for k in sorted(set(base_comps) & set(target_comps)):
        b_norm = _normalize_component(base_comps[k])
        t_norm = _normalize_component(target_comps[k])
        if _canonical_json_text(b_norm) != _canonical_json_text(t_norm):
            all_fields = sorted(set(b_norm) | set(t_norm))
            fields = [
                f
                for f in all_fields
                if _canonical_json_text(b_norm.get(f)) != _canonical_json_text(t_norm.get(f))
            ]
            comp_changed[k] = {"base": b_norm, "target": t_norm, "fields": fields}

    base_links_parsed = [_parse_link(lk) for lk in (base_doc.get("links") or ())]
    target_links_parsed = [_parse_link(lk) for lk in (target_doc.get("links") or ())]
    links_added, links_removed = _multiset_diff(base_links_parsed, target_links_parsed, _link_key)

    base_inputs = base_doc.get("inputs") or []
    target_inputs = target_doc.get("inputs") or []
    inputs_changed = _canonical_json_text(base_inputs) != _canonical_json_text(target_inputs)

    base_costs = base_doc.get("costs") or {}
    target_costs = target_doc.get("costs") or {}
    costs_added = {k: target_costs[k] for k in sorted(set(target_costs) - set(base_costs))}
    costs_removed = {k: base_costs[k] for k in sorted(set(base_costs) - set(target_costs))}
    costs_changed = {
        k: {"base": base_costs[k], "target": target_costs[k]}
        for k in sorted(set(base_costs) & set(target_costs))
        if _canonical_json_text(base_costs[k]) != _canonical_json_text(target_costs[k])
    }
    costs_diff = {
        "changed": bool(costs_added or costs_removed or costs_changed),
        "added": costs_added,
        "removed": costs_removed,
        "modified": costs_changed,
    }

    base_snaps = base_doc.get("snapshots") or []
    target_snaps = target_doc.get("snapshots") or []
    snaps_added, snaps_removed = _multiset_diff(base_snaps, target_snaps, _canonical_json_text)
    snapshots_diff = {
        "changed": _canonical_json_text(base_snaps) != _canonical_json_text(target_snaps),
        "base_count": len(base_snaps),
        "target_count": len(target_snaps),
        "added": snaps_added,
        "removed": snaps_removed,
    }

    base_meta = base_doc.get("metadata") or {}
    target_meta = target_doc.get("metadata") or {}
    base_analysis = base_meta.get("analysis") or {}
    target_analysis = target_meta.get("analysis") or {}
    analysis_changed = _canonical_json_text(base_analysis) != _canonical_json_text(target_analysis)

    base_hier = base_meta.get("hierarchy") or {}
    target_hier = target_meta.get("hierarchy") or {}
    subsystem_summary: dict[str, dict[str, Any]] = {}
    risk_flags: list[dict[str, Any]] = []

    for sub in sorted(set(base_hier) | set(target_hier)):
        in_base = sub in base_hier
        in_target = sub in target_hier
        b_comps, b_res = _subsystem_subtree(base_hier, sub, base_comps, base_res) if in_base else (set(), set())
        t_comps, t_res = _subsystem_subtree(target_hier, sub, target_comps, target_res) if in_target else (set(), set())
        sub_added_c = sorted(t_comps - b_comps)
        sub_removed_c = sorted(b_comps - t_comps)
        sub_changed_c = sorted(c for c in (b_comps & t_comps) if c in comp_changed)
        sub_added_r = sorted(t_res - b_res)
        sub_removed_r = sorted(b_res - t_res)
        sub_changed_r = sorted(r for r in (b_res & t_res) if r in res_changed)
        b_exp = _exposed_keys(base_hier.get(sub))
        t_exp = _exposed_keys(target_hier.get(sub))
        exposed_changed = in_base and in_target and b_exp != t_exp
        b_ext = _external_peer_edges(base_links_parsed, b_comps) if in_base else set()
        t_ext = _external_peer_edges(target_links_parsed, t_comps) if in_target else set()
        ext_changed = in_base and in_target and b_ext != t_ext

        if not in_base:
            status = "added"
        elif not in_target:
            status = "removed"
        elif (
            sub_added_c
            or sub_removed_c
            or sub_changed_c
            or sub_added_r
            or sub_removed_r
            or sub_changed_r
            or exposed_changed
            or ext_changed
        ):
            status = "modified"
        else:
            status = "unchanged"

        subsystem_summary[sub] = {
            "status": status,
            "added_components": sub_added_c,
            "removed_components": sub_removed_c,
            "changed_components": sub_changed_c,
            "added_resources": sub_added_r,
            "removed_resources": sub_removed_r,
            "changed_resources": sub_changed_r,
            "exposed_changed": exposed_changed,
            "exposed_base_keys": sorted(b_exp),
            "exposed_target_keys": sorted(t_exp),
            "external_boundary_changed": ext_changed,
        }

        if in_base and in_target and (exposed_changed or ext_changed):
            risk_flags.append(
                {
                    "code": "boundary_port_mismatch",
                    "severity": "medium",
                    "message": (
                        f"Subsystem '{sub}' external boundary changed "
                        f"(exposed_changed={exposed_changed}, external_edges_changed={ext_changed})."
                    ),
                    "details": {
                        "subsystem": sub,
                        "exposed_added": sorted(t_exp - b_exp),
                        "exposed_removed": sorted(b_exp - t_exp),
                        "external_edges_added": [list(e) for e in sorted(t_ext - b_ext)],
                        "external_edges_removed": [list(e) for e in sorted(b_ext - t_ext)],
                    },
                }
            )

    # Risk 1: duplicated_shared_resource (high)
    base_res_users: dict[str, list[tuple[str, str]]] = {}
    for cid, spec in base_comps.items():
        for role, rname in (spec.get("bind") or {}).items():
            base_res_users.setdefault(str(rname), []).append((cid, str(role)))
    for rname in sorted(base_res_users):
        users = base_res_users[rname]
        unique_comps = {cid for cid, _ in users}
        if len(unique_comps) < 2 or rname not in base_res:
            continue
        b_sig = _resource_signature(base_res[rname])
        mapped_targets: dict[str, list[str]] = {}
        for cid, role in sorted(users):
            if cid not in target_comps:
                continue
            t_rname = (target_comps[cid].get("bind") or {}).get(role)
            if t_rname is not None:
                mapped_targets.setdefault(str(t_rname), []).append(f"{cid}.{role}")
        if len(mapped_targets) < 2:
            continue
        matching_added = sorted(
            tr
            for tr in mapped_targets
            if tr in res_added and _resource_signature(target_res[tr]) == b_sig
        )
        if matching_added:
            risk_flags.append(
                {
                    "code": "duplicated_shared_resource",
                    "severity": "high",
                    "message": (
                        f"Shared resource '{rname}' was split across distinct target resources "
                        f"{sorted(mapped_targets)} with matching added resource(s) {matching_added}."
                    ),
                    "details": {
                        "base_resource": rname,
                        "signature": {"kind": b_sig[0], "unit": b_sig[1], "capacity": b_sig[2]},
                        "target_mapping": {k: sorted(v) for k, v in sorted(mapped_targets.items())},
                        "matching_added_resources": matching_added,
                    },
                }
            )

    # Risk 2: input_workload_changed (high)
    if inputs_changed:
        risk_flags.append(
            {
                "code": "input_workload_changed",
                "severity": "high",
                "message": (
                    f"Canonical input event sequence changed between '{base_label}' "
                    f"({len(base_inputs)} events) and '{target_label}' ({len(target_inputs)} events)."
                ),
                "details": {
                    "base_input_count": len(base_inputs),
                    "target_input_count": len(target_inputs),
                },
            }
        )

    # Risk 3: dropped_control_edge (medium)
    for cid in sorted(set(base_comps) & set(target_comps)):
        b_ctrl = {str(x) for x in (base_comps[cid].get("controls") or ())}
        t_ctrl = {str(x) for x in (target_comps[cid].get("controls") or ())}
        if t_ctrl < b_ctrl:
            dropped = sorted(b_ctrl - t_ctrl)
            risk_flags.append(
                {
                    "code": "dropped_control_edge",
                    "severity": "medium",
                    "message": f"Component '{cid}' dropped control edge(s): {dropped}.",
                    "details": {
                        "component": cid,
                        "dropped_controls": dropped,
                        "base_controls": sorted(b_ctrl),
                        "target_controls": sorted(t_ctrl),
                    },
                }
            )

    # Risk 4: changed_resource_policy (medium)
    for rname in sorted(set(base_res) & set(target_res)):
        b_pol = _normalize_resource_policy(base_res[rname])
        t_pol = _normalize_resource_policy(target_res[rname])
        if _canonical_json_text(b_pol) != _canonical_json_text(t_pol):
            changed_fields = [
                f
                for f in ("capacity", "sharing", "concurrency_curve")
                if _canonical_json_text(b_pol[f]) != _canonical_json_text(t_pol[f])
            ]
            risk_flags.append(
                {
                    "code": "changed_resource_policy",
                    "severity": "medium",
                    "message": (
                        f"Resource '{rname}' modified policy field(s): {changed_fields}."
                    ),
                    "details": {
                        "resource": rname,
                        "fields": changed_fields,
                        "base_policy": b_pol,
                        "target_policy": t_pol,
                    },
                }
            )

    # Risk 6: unlinked_component (low)
    linked_actors: set[str] = set()
    for link in target_links_parsed:
        linked_actors.add(link["src"])
        linked_actors.add(link["dst"])
    for event in target_inputs:
        if isinstance(event, Mapping) and "to" in event:
            actor, _ = _split_endpoint(str(event["to"]))
            linked_actors.add(actor)
    for cid in sorted(comp_added):
        if cid not in linked_actors:
            risk_flags.append(
                {
                    "code": "unlinked_component",
                    "severity": "low",
                    "message": (
                        f"Added component '{cid}' has no incident links and receives no inputs."
                    ),
                    "details": {
                        "component": cid,
                        "type": target_comps[cid].get("type"),
                    },
                }
            )

    risk_flags.sort(
        key=lambda f: (
            _SEVERITY_RANK.get(f["severity"], 99),
            f["code"],
            _canonical_json_text(f["details"]),
        )
    )

    summary_counts = {
        "resources_added": len(res_added),
        "resources_removed": len(res_removed),
        "resources_changed": len(res_changed),
        "components_added": len(comp_added),
        "components_removed": len(comp_removed),
        "components_changed": len(comp_changed),
        "links_added": len(links_added),
        "links_removed": len(links_removed),
        "risk_flags_total": len(risk_flags),
        "risk_flags_high": sum(1 for f in risk_flags if f["severity"] == "high"),
        "risk_flags_medium": sum(1 for f in risk_flags if f["severity"] == "medium"),
        "risk_flags_low": sum(1 for f in risk_flags if f["severity"] == "low"),
    }

    return {
        "schema": 1,
        "base_label": base_label,
        "target_label": target_label,
        "base_sha256": base_sha,
        "target_sha256": target_sha,
        "identical": identical,
        "resources": {
            "added": res_added,
            "removed": res_removed,
            "changed": res_changed,
        },
        "components": {
            "added": comp_added,
            "removed": comp_removed,
            "changed": comp_changed,
        },
        "links": {
            "added": links_added,
            "removed": links_removed,
            "base_count": len(base_links_parsed),
            "target_count": len(target_links_parsed),
        },
        "inputs_changed": inputs_changed,
        "inputs": {
            "changed": inputs_changed,
            "base_count": len(base_inputs),
            "target_count": len(target_inputs),
        },
        "costs": costs_diff,
        "snapshots": snapshots_diff,
        "metadata_analysis": {
            "changed": analysis_changed,
            "base": base_analysis,
            "target": target_analysis,
        },
        "subsystem_summary": subsystem_summary,
        "risk_flags": risk_flags,
        "summary_counts": summary_counts,
    }


@dataclass(frozen=True)
class HypothesisSpec:
    """Declarative specification for one competing modeling hypothesis.

    Mathematical Model:
        Represents an element ``h`` of the discrete hypothesis space ``H`` with
        strictly positive prior weight ``w_0(h) > 0`` and an optional discrete
        decision label ``d(h)`` used to detect decision-flipping pairs during
        Value-of-Information probe planning.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.2).

    Applicability:
        Inputs to ``evaluate_hypotheses`` and ``plan_discriminating_probes``.

    Simplifications & Omissions:
        Models a finite discrete set of competing hypotheses rather than a
        continuous parameter posterior.
    """

    hypothesis_id: str
    description: str
    prior_weight: float = 1.0
    assumptions: tuple[str, ...] = ()
    predicted_decision: str | None = None

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.hypothesis_id, "HypothesisSpec.hypothesis_id")
        if not isinstance(self.description, str):
            raise ValueError("HypothesisSpec.description must be a string")
        pw = float(_validate_finite_real(self.prior_weight, "HypothesisSpec.prior_weight"))
        if pw <= 0.0:
            raise ValueError(f"HypothesisSpec.prior_weight must be > 0, got {self.prior_weight!r}")
        object.__setattr__(self, "prior_weight", pw)
        if not isinstance(self.assumptions, tuple):
            object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))
        elif not all(isinstance(a, str) for a in self.assumptions):
            raise ValueError("HypothesisSpec.assumptions must contain strings")
        if self.predicted_decision is not None:
            _validate_nonempty_str(self.predicted_decision, "HypothesisSpec.predicted_decision")


@dataclass(frozen=True)
class ObservationAnchor:
    """Immutable observed measurement anchor used for hypothesis falsification.

    Mathematical Model:
        Defines an acceptance tolerance band around observed value ``y_obs``:
            ``tol = max(abs_tol, rel_tol * |y_obs|)``.
        A prediction ``y_hat`` passes iff ``|y_hat - y_obs| <= tol``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.2).

    Applicability:
        Deterministic residual checks against real hardware or archived trace anchors.

    Simplifications & Omissions:
        Uses a symmetric box tolerance rather than full covariance-weighted likelihoods.
    """

    anchor_id: str
    metric: str
    observed_value: float
    rel_tol: float = 0.10
    abs_tol: float = 0.0
    unit: str = ""

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.anchor_id, "ObservationAnchor.anchor_id")
        _validate_nonempty_str(self.metric, "ObservationAnchor.metric")
        ov = float(_validate_finite_real(self.observed_value, "ObservationAnchor.observed_value"))
        rt = float(_validate_finite_real(self.rel_tol, "ObservationAnchor.rel_tol"))
        at = float(_validate_finite_real(self.abs_tol, "ObservationAnchor.abs_tol"))
        if rt < 0.0:
            raise ValueError(f"ObservationAnchor.rel_tol must be >= 0, got {self.rel_tol!r}")
        if at < 0.0:
            raise ValueError(f"ObservationAnchor.abs_tol must be >= 0, got {self.abs_tol!r}")
        if not isinstance(self.unit, str):
            raise ValueError("ObservationAnchor.unit must be a string")
        object.__setattr__(self, "observed_value", _clean_zero(ov))
        object.__setattr__(self, "rel_tol", _clean_zero(rt))
        object.__setattr__(self, "abs_tol", _clean_zero(at))


@dataclass(frozen=True)
class ProbeCandidate:
    """Declarative specification for one candidate discriminating measurement probe.

    Mathematical Model:
        Represents an experiment ``p`` with strictly positive relative cost ``C(p) > 0``
        (e.g., GPU-minutes or trial count) that observes metrics ``m in metrics(p)``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.2).

    Applicability:
        Input to ``plan_discriminating_probes`` for cost-normalized VoI ranking.

    Simplifications & Omissions:
        Cost is additive and scalar; amortized setup costs across batches of probes
        are not modeled.
    """

    probe_id: str
    description: str
    cost: float = 1.0
    metrics: tuple[str, ...] = ("primary",)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.probe_id, "ProbeCandidate.probe_id")
        if not isinstance(self.description, str):
            raise ValueError("ProbeCandidate.description must be a string")
        cost_f = float(_validate_finite_real(self.cost, "ProbeCandidate.cost"))
        if cost_f <= 0.0:
            raise ValueError(f"ProbeCandidate.cost must be > 0, got {self.cost!r}")
        object.__setattr__(self, "cost", cost_f)
        metrics_t = tuple(self.metrics)
        if not metrics_t:
            raise ValueError("ProbeCandidate.metrics must be non-empty")
        seen_m: set[str] = set()
        for m in metrics_t:
            _validate_nonempty_str(m, "ProbeCandidate.metrics entry")
            if m in seen_m:
                raise ValueError(f"duplicate metric {m!r} in ProbeCandidate {self.probe_id!r}")
            seen_m.add(m)
        object.__setattr__(self, "metrics", metrics_t)
        if not isinstance(self.params, Mapping):
            raise ValueError("ProbeCandidate.params must be a mapping")
        object.__setattr__(self, "params", _json_sanitize(dict(self.params)))


def _validate_unique_hypotheses(hypotheses: Sequence[HypothesisSpec]) -> list[HypothesisSpec]:
    h_list = list(hypotheses)
    if not h_list:
        raise ValueError("at least one HypothesisSpec is required")
    seen: set[str] = set()
    for h in h_list:
        if not isinstance(h, HypothesisSpec):
            raise ValueError(f"expected HypothesisSpec, got {type(h).__name__}")
        if h.hypothesis_id in seen:
            raise ValueError(f"duplicate hypothesis_id: {h.hypothesis_id!r}")
        seen.add(h.hypothesis_id)
    return h_list


def evaluate_hypotheses(
    hypotheses: Sequence[HypothesisSpec],
    anchor_predictions: Mapping[str, Mapping[str, float]],
    observations: Sequence[ObservationAnchor],
    *,
    divergence_reports: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate competing hypotheses against observed anchors with explicit falsification.

    Mathematical Model:
        For each hypothesis ``h`` and observation anchor ``a`` with prediction
        ``y_hat = anchor_predictions[h][a]`` and observation ``y_obs = a.observed_value``:
            ``tol_a = max(a.abs_tol, a.rel_tol * |y_obs|)``,
            ``residual = |y_hat - y_obs|``,
            ``rel_error = residual / max(|y_obs|, 1e-12)``.
        Status is ``"falsified"`` if any anchor violates ``residual > tol_a``,
        ``"consistent"`` if all anchors pass (with at least one anchor), and
        ``"untested"`` when ``observations`` is empty. Normalized weights satisfy:
            ``w(h) = w_0(h) / sum_{k in H_live} w_0(k)`` for ``h in H_live``,
            ``w(h) = 0.0`` otherwise (including when ``all_falsified`` is ``True``).

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.2) and
        infrarig/analysis/hybrid_replay.py (``locate_earliest_divergence``).

    Applicability:
        Deterministic residual auditing and falsification over real or archived
        observation anchors. Optional ``v0.2B`` ``divergence_reports`` pass through
        ``structural_delta_ns``, ``step_service_delta_ns``, and ``exposed_wait_delta_ns``.

    Simplifications & Omissions:
        Does not rank falsified hypotheses as pseudo-winners; ``all_falsified=True``
        always signals that the hypothesis set is misspecified and requires revision.
    """
    h_list = _validate_unique_hypotheses(hypotheses)
    obs_list = list(observations)
    seen_anchors: set[str] = set()
    for a in obs_list:
        if not isinstance(a, ObservationAnchor):
            raise ValueError(f"expected ObservationAnchor, got {type(a).__name__}")
        if a.anchor_id in seen_anchors:
            raise ValueError(f"duplicate anchor_id: {a.anchor_id!r}")
        seen_anchors.add(a.anchor_id)

    div_out: dict[str, Any] = {}
    if divergence_reports is not None:
        if not isinstance(divergence_reports, Mapping):
            raise ValueError("divergence_reports must be a mapping or None")
        for key, report in divergence_reports.items():
            if not isinstance(report, Mapping):
                raise ValueError(f"divergence_reports[{key!r}] must be a mapping")
            div_out[str(key)] = _json_sanitize(dict(report))

    results: dict[str, dict[str, Any]] = {}
    live_ids: list[str] = []
    consistent_ids: list[str] = []
    falsified_ids: list[str] = []
    untested_ids: list[str] = []

    for h in h_list:
        hid = h.hypothesis_id
        anchor_results: dict[str, dict[str, Any]] = {}
        violated: list[str] = []
        rel_errors: list[float] = []
        residuals: list[float] = []

        if obs_list:
            if hid not in anchor_predictions or not isinstance(anchor_predictions[hid], Mapping):
                raise ValueError(f"missing anchor_predictions for hypothesis {hid!r}")
            preds_h = anchor_predictions[hid]
            for a in obs_list:
                if a.anchor_id not in preds_h:
                    raise ValueError(
                        f"missing anchor prediction anchor_predictions[{hid!r}][{a.anchor_id!r}]"
                    )
                pred = float(
                    _validate_finite_real(
                        preds_h[a.anchor_id],
                        f"anchor_predictions[{hid!r}][{a.anchor_id!r}]",
                    )
                )
                tol = max(a.abs_tol, a.rel_tol * abs(a.observed_value))
                residual = _clean_zero(abs(pred - a.observed_value))
                rel_error = _clean_zero(residual / max(abs(a.observed_value), _EPS_DENOM))
                passed = residual <= tol
                if not passed:
                    violated.append(a.anchor_id)
                rel_errors.append(rel_error)
                residuals.append(residual)
                anchor_results[a.anchor_id] = {
                    "metric": a.metric,
                    "predicted": _clean_zero(pred),
                    "observed": a.observed_value,
                    "tolerance": _clean_zero(tol),
                    "residual": residual,
                    "rel_error": rel_error,
                    "passed": passed,
                    "unit": a.unit,
                }
            status = "falsified" if violated else "consistent"
        else:
            status = "untested"

        if status == "falsified":
            falsified_ids.append(hid)
        else:
            live_ids.append(hid)
            if status == "consistent":
                consistent_ids.append(hid)
            else:
                untested_ids.append(hid)

        div_summary: dict[str, Any] | None = None
        if hid in div_out:
            raw_div = div_out[hid]
            div_summary = {
                k: raw_div[k]
                for k in (
                    "structural_delta_ns",
                    "step_service_delta_ns",
                    "exposed_wait_delta_ns",
                )
                if k in raw_div
            }

        results[hid] = {
            "hypothesis_id": hid,
            "description": h.description,
            "prior_weight": h.prior_weight,
            "posterior_weight": 0.0,
            "assumptions": list(h.assumptions),
            "predicted_decision": h.predicted_decision,
            "status": status,
            "violated_anchors": violated,
            "max_residual": max(residuals) if residuals else None,
            "max_rel_error": max(rel_errors) if rel_errors else None,
            "anchor_results": anchor_results,
            "divergence_summary": div_summary,
        }

    all_falsified = len(live_ids) == 0
    normalized_weights: dict[str, float] = {h.hypothesis_id: 0.0 for h in h_list}
    if not all_falsified:
        weight_sum = sum(results[hid]["prior_weight"] for hid in live_ids)
        for hid in live_ids:
            w = _clean_zero(results[hid]["prior_weight"] / weight_sum)
            normalized_weights[hid] = w
            results[hid]["posterior_weight"] = w

    best_consistent_id: str | None = None
    if consistent_ids:
        best_consistent_id = min(
            consistent_ids,
            key=lambda hid: (
                results[hid]["max_rel_error"] or 0.0,
                -normalized_weights[hid],
                hid,
            ),
        )

    return {
        "schema": 1,
        "hypotheses": results,
        "observations": [
            {
                "anchor_id": a.anchor_id,
                "metric": a.metric,
                "observed_value": a.observed_value,
                "rel_tol": a.rel_tol,
                "abs_tol": a.abs_tol,
                "unit": a.unit,
            }
            for a in obs_list
        ],
        "live_hypothesis_ids": live_ids,
        "consistent_hypothesis_ids": consistent_ids,
        "falsified_hypothesis_ids": falsified_ids,
        "untested_hypothesis_ids": untested_ids,
        "normalized_weights": normalized_weights,
        "all_falsified": all_falsified,
        "best_consistent_id": best_consistent_id,
        "divergence_reports": div_out,
    }


def plan_discriminating_probes(
    hypotheses: Sequence[HypothesisSpec],
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]],
    probes: Sequence[ProbeCandidate],
    *,
    evaluation: Mapping[str, Any] | None = None,
    decision_regret_span: float | None = None,
    decision_weight: float = 1.0,
    noise_floor: float = 0.03,
) -> dict[str, Any]:
    """Rank candidate measurement probes by cost-normalized Value-of-Information (VoI).

    Mathematical Model:
        Uses hypothesis-first nesting ``probe_predictions[hypothesis_id][probe_id][metric]``.
        Over surviving hypotheses ``H_live`` (excluding any falsified in ``evaluation``),
        for each probe ``p`` and metric ``m`` define:
            ``S_m(p) = (1 / |H_live|) * sum_{h in H_live} |y_hat_m(h, p)|``.
        If ``S_m(p) == 0``, every pair has ``Delta_m(h1, h2, p) = 0.0``; otherwise:
            ``Delta_m(h1, h2, p) = |y_hat_m(h1, p) - y_hat_m(h2, p)| / max(S_m(p), 1e-12)``.
        Probe separation is ``Delta(p) = max_m max_{h1 < h2} Delta_m(h1, h2, p)``.
        A pair is resolved on ``p`` when ``max_m Delta_m(h1, h2, p) > noise_floor``.
        Let ``I_flip(p) = 1`` iff ``p`` resolves at least one live pair whose non-null
        ``predicted_decision`` labels differ. The VoI score is:
            ``Score(p) = Delta(p) * (1 + alpha * I_flip(p) * (1 + R_span)) / max(cost(p), 1e-12)``
        where ``alpha = decision_weight`` and ``R_span = decision_regret_span or 0.0``.
        Deterministic tie-break order: ``(-score, -decision_flip_pairs, -separation, cost, probe_id)``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.2).

    Applicability:
        Single-step probe prioritization over a discrete set of surviving hypotheses.
        Raises ``ValueError`` if any surviving-hypothesis prediction is missing/non-finite
        or if any probe has ``cost <= 0``.

    Simplifications & Omissions:
        Uses worst-case pairwise relative separation instead of full Bayesian mutual
        information and ignores multi-probe joint synergies or shared setup costs.
    """
    h_list = _validate_unique_hypotheses(hypotheses)
    dw = float(_validate_finite_real(decision_weight, "decision_weight"))
    if dw < 0.0:
        raise ValueError(f"decision_weight must be >= 0, got {decision_weight!r}")
    nf = float(_validate_finite_real(noise_floor, "noise_floor"))
    if nf < 0.0:
        raise ValueError(f"noise_floor must be >= 0, got {noise_floor!r}")
    if decision_regret_span is None:
        r_span = 0.0
    else:
        r_span = float(_validate_finite_real(decision_regret_span, "decision_regret_span"))
        if r_span < 0.0:
            raise ValueError(f"decision_regret_span must be >= 0, got {decision_regret_span!r}")

    p_list = list(probes)
    seen_probes: set[str] = set()
    for p in p_list:
        if not isinstance(p, ProbeCandidate):
            raise ValueError(f"expected ProbeCandidate, got {type(p).__name__}")
        if p.probe_id in seen_probes:
            raise ValueError(f"duplicate probe_id: {p.probe_id!r}")
        seen_probes.add(p.probe_id)

    if evaluation is not None:
        if not isinstance(evaluation, Mapping):
            raise ValueError("evaluation must be a mapping or None")
        if evaluation.get("all_falsified") is True:
            live_h: list[HypothesisSpec] = []
        elif "live_hypothesis_ids" in evaluation:
            live_set = {str(x) for x in evaluation["live_hypothesis_ids"]}
            live_h = [h for h in h_list if h.hypothesis_id in live_set]
        else:
            h_eval = evaluation.get("hypotheses") or {}
            live_h = [
                h
                for h in h_list
                if h_eval.get(h.hypothesis_id, {}).get("status") != "falsified"
            ]
    else:
        live_h = list(h_list)

    live_ids = [h.hypothesis_id for h in live_h]
    if len(live_h) <= 1:
        reason = "all_falsified" if len(live_h) == 0 else "single_live_hypothesis"
        return {
            "schema": 1,
            "already_resolved": True,
            "resolved_reason": reason,
            "live_hypothesis_ids": live_ids,
            "decision_already_invariant": True,
            "decision_weight": _clean_zero(dw),
            "decision_regret_span": _clean_zero(r_span),
            "noise_floor": _clean_zero(nf),
            "ranked_probes": [],
            "top_probe_id": None,
            "indistinguishable_pairs": [],
        }

    # Validate predictions for all surviving hypotheses across all probes/metrics.
    for h in live_h:
        hid = h.hypothesis_id
        if hid not in probe_predictions or not isinstance(probe_predictions[hid], Mapping):
            raise ValueError(f"missing probe_predictions for surviving hypothesis {hid!r}")
        preds_h = probe_predictions[hid]
        for p in p_list:
            if p.probe_id not in preds_h or not isinstance(preds_h[p.probe_id], Mapping):
                raise ValueError(
                    f"missing probe predictions probe_predictions[{hid!r}][{p.probe_id!r}]"
                )
            preds_hp = preds_h[p.probe_id]
            for m in p.metrics:
                if m not in preds_hp:
                    raise ValueError(
                        f"missing metric prediction probe_predictions[{hid!r}][{p.probe_id!r}][{m!r}]"
                    )
                _validate_finite_real(
                    preds_hp[m],
                    f"probe_predictions[{hid!r}][{p.probe_id!r}][{m!r}]",
                )

    non_null_decisions = {h.predicted_decision for h in live_h if h.predicted_decision is not None}
    decision_already_invariant = len(non_null_decisions) < 2

    pairs = list(itertools.combinations(sorted(live_h, key=lambda h: h.hypothesis_id), 2))
    total_pairs = len(pairs)
    global_pair_max: dict[tuple[str, str], float] = {
        (h1.hypothesis_id, h2.hypothesis_id): 0.0 for h1, h2 in pairs
    }

    ranked: list[dict[str, Any]] = []
    for p in p_list:
        pair_max_delta: dict[tuple[str, str], float] = {
            (h1.hypothesis_id, h2.hypothesis_id): 0.0 for h1, h2 in pairs
        }
        for m in p.metrics:
            vals = {h.hypothesis_id: float(probe_predictions[h.hypothesis_id][p.probe_id][m]) for h in live_h}
            mean_abs = sum(abs(v) for v in vals.values()) / float(len(live_h))
            if mean_abs == 0.0:
                continue
            scale = max(mean_abs, _EPS_DENOM)
            for h1, h2 in pairs:
                key = (h1.hypothesis_id, h2.hypothesis_id)
                delta = _clean_zero(abs(vals[key[0]] - vals[key[1]]) / scale)
                if delta > pair_max_delta[key]:
                    pair_max_delta[key] = delta

        for key, val in pair_max_delta.items():
            if val > global_pair_max[key]:
                global_pair_max[key] = val

        separation = _clean_zero(max(pair_max_delta.values()) if pair_max_delta else 0.0)
        resolved_pairs = sum(1 for val in pair_max_delta.values() if val > nf)
        pair_resolution_ratio = _clean_zero(resolved_pairs / float(total_pairs))
        decision_flip_pairs = sum(
            1
            for h1, h2 in pairs
            if pair_max_delta[(h1.hypothesis_id, h2.hypothesis_id)] > nf
            and h1.predicted_decision is not None
            and h2.predicted_decision is not None
            and h1.predicted_decision != h2.predicted_decision
        )
        flip_indicator = 1.0 if decision_flip_pairs > 0 else 0.0
        score = _clean_zero(
            separation * (1.0 + dw * flip_indicator * (1.0 + r_span)) / max(p.cost, _EPS_DENOM)
        )

        ranked.append(
            {
                "probe_id": p.probe_id,
                "description": p.description,
                "cost": p.cost,
                "metrics": list(p.metrics),
                "params": dict(p.params),
                "score": score,
                "separation": separation,
                "resolved_pairs": resolved_pairs,
                "total_pairs": total_pairs,
                "pair_resolution_ratio": pair_resolution_ratio,
                "decision_flip_pairs": decision_flip_pairs,
                "resolves_decision_flip": bool(decision_flip_pairs > 0),
                "pair_deltas": {
                    f"{k[0]}|{k[1]}": _clean_zero(v) for k, v in sorted(pair_max_delta.items())
                },
            }
        )

    ranked.sort(
        key=lambda item: (
            -item["score"],
            -item["decision_flip_pairs"],
            -item["separation"],
            item["cost"],
            item["probe_id"],
        )
    )

    indistinguishable_pairs = [
        {
            "pair": [h1.hypothesis_id, h2.hypothesis_id],
            "max_separation": _clean_zero(global_pair_max[(h1.hypothesis_id, h2.hypothesis_id)]),
            "decision_differs": (
                h1.predicted_decision is not None
                and h2.predicted_decision is not None
                and h1.predicted_decision != h2.predicted_decision
            ),
        }
        for h1, h2 in pairs
        if global_pair_max[(h1.hypothesis_id, h2.hypothesis_id)] <= nf
    ]

    return {
        "schema": 1,
        "already_resolved": False,
        "resolved_reason": None,
        "live_hypothesis_ids": live_ids,
        "decision_already_invariant": decision_already_invariant,
        "decision_weight": _clean_zero(dw),
        "decision_regret_span": _clean_zero(r_span),
        "noise_floor": _clean_zero(nf),
        "ranked_probes": ranked,
        "top_probe_id": ranked[0]["probe_id"] if ranked else None,
        "indistinguishable_pairs": indistinguishable_pairs,
    }


def _evaluate_review_checklist(
    *,
    study_kind: StudyKind,
    model_diffs: Mapping[str, Mapping[str, Any]],
    pareto_by_scenario: Mapping[str, Mapping[str, Any]],
    migration_audit: Mapping[str, Any] | None,
    acknowledged_risks: Mapping[str, str],
    hypothesis_evaluation: Mapping[str, Any] | None,
    probe_plan: Mapping[str, Any] | None,
    simpy_parity: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    # 1. workload_parity
    workload_changed_variants = sorted(
        vid
        for vid, diff in model_diffs.items()
        if diff.get("inputs_changed")
        or any(f.get("code") == "input_workload_changed" for f in diff.get("risk_flags", ()))
    )
    if not workload_changed_variants:
        workload_gate = {
            "status": "passed",
            "passed": True,
            "summary": "All compared variants share identical input arrival sequences.",
            "variants": [],
        }
    elif study_kind == "migration":
        workload_gate = {
            "status": "waived_by_study_kind",
            "passed": True,
            "summary": (
                f"Input workload differs on {workload_changed_variants}; waived for study_kind='migration'."
            ),
            "variants": workload_changed_variants,
        }
    else:
        workload_gate = {
            "status": "failed",
            "passed": False,
            "summary": f"Input workload mismatch detected on {workload_changed_variants}.",
            "variants": workload_changed_variants,
        }

    # 2. resource_integrity
    dup_variants = sorted(
        vid
        for vid, diff in model_diffs.items()
        if any(f.get("code") == "duplicated_shared_resource" for f in diff.get("risk_flags", ()))
    )
    if dup_variants:
        resource_gate = {
            "status": "failed",
            "passed": False,
            "summary": f"Duplicated shared resource detected on {dup_variants}.",
            "variants": dup_variants,
        }
    else:
        resource_gate = {
            "status": "passed",
            "passed": True,
            "summary": "No duplicated shared resources detected in structural diffs.",
            "variants": [],
        }

    # 3. feasibility_resolved
    unresolved_by_scenario: dict[str, list[str]] = {}
    for sid, pf in pareto_by_scenario.items():
        uids = list(pf.get("unresolved_ids", ()))
        if uids:
            unresolved_by_scenario[str(sid)] = uids
    if unresolved_by_scenario:
        feasibility_gate = {
            "status": "failed",
            "passed": False,
            "summary": f"Unresolved unknown-feasibility candidates remain: {unresolved_by_scenario}.",
            "unresolved_by_scenario": unresolved_by_scenario,
        }
    else:
        feasibility_gate = {
            "status": "passed",
            "passed": True,
            "summary": "No unresolved unknown-feasibility candidates threaten the Pareto frontier.",
            "unresolved_by_scenario": {},
        }

    # 4. migration_negative_transfer
    if migration_audit is None:
        migration_gate = {
            "status": "not_applicable",
            "passed": None,
            "summary": "No migration audit attached.",
            "covered_by_bench": [],
            "acknowledged": [],
            "unaddressed": [],
        }
    else:
        bench_tasks = list(migration_audit.get("prioritized_bench_plan", ()) or ())
        bench_roles = {str(t.get("role")) for t in bench_tasks if t.get("role")}
        bench_risk_ids: set[str] = set()
        for t in bench_tasks:
            if t.get("risk_id"):
                bench_risk_ids.add(str(t["risk_id"]))
            for rid in t.get("addresses_risk_ids", ()) or ():
                bench_risk_ids.add(str(rid))

        covered: list[dict[str, Any]] = []
        acknowledged: list[dict[str, Any]] = []
        unaddressed: list[dict[str, Any]] = []
        for risk in migration_audit.get("negative_transfer_risks", ()) or ():
            if risk.get("severity") != "high":
                continue
            rid = str(risk.get("risk_id") or risk.get("code") or "unknown_high_risk")
            role = risk.get("role")
            has_bench = (rid in bench_risk_ids) or (role is not None and str(role) in bench_roles)
            ack_text = acknowledged_risks.get(rid)
            has_ack = isinstance(ack_text, str) and bool(ack_text.strip())
            entry = {
                "risk_id": rid,
                "message": str(risk.get("message", "")),
                "role": None if role is None else str(role),
            }
            if has_bench:
                covered.append(entry)
            if has_ack:
                acknowledged.append({**entry, "rationale": ack_text.strip()})
            if not has_bench and not has_ack:
                unaddressed.append(entry)

        if unaddressed:
            migration_gate = {
                "status": "failed",
                "passed": False,
                "summary": (
                    f"{len(unaddressed)} high-severity negative-transfer risk(s) lack both a "
                    f"target microbench task and human acknowledgement."
                ),
                "covered_by_bench": covered,
                "acknowledged": acknowledged,
                "unaddressed": unaddressed,
            }
        else:
            migration_gate = {
                "status": "passed",
                "passed": True,
                "summary": (
                    f"All high-severity migration risks are covered by bench tasks "
                    f"({len(covered)}) or acknowledged ({len(acknowledged)})."
                ),
                "covered_by_bench": covered,
                "acknowledged": acknowledged,
                "unaddressed": [],
            }

    # 5. hypothesis_convergence
    if hypothesis_evaluation is None and probe_plan is None:
        hyp_gate = {
            "status": "not_applicable",
            "passed": None,
            "summary": "No competing hypothesis evaluation or probe plan attached.",
            "next_probe_id": None,
        }
    elif hypothesis_evaluation is not None and hypothesis_evaluation.get("all_falsified") is True:
        hyp_gate = {
            "status": "failed",
            "passed": False,
            "summary": "All hypotheses were falsified by observation anchors; revise hypotheses.",
            "next_probe_id": None,
        }
    elif probe_plan is not None:
        if probe_plan.get("already_resolved") or probe_plan.get("decision_already_invariant"):
            hyp_gate = {
                "status": "passed",
                "passed": True,
                "summary": "Surviving hypotheses are resolved or agree on the decision.",
                "next_probe_id": None,
            }
        else:
            ranked = probe_plan.get("ranked_probes") or ()
            next_probe = probe_plan.get("top_probe_id") or (ranked[0]["probe_id"] if ranked else None)
            hyp_gate = {
                "status": "failed",
                "passed": False,
                "summary": (
                    f"Decision-flipping hypotheses remain live; run top probe '{next_probe}'."
                ),
                "next_probe_id": next_probe,
            }
    else:
        live_ids = list((hypothesis_evaluation or {}).get("live_hypothesis_ids", ()))
        if len(live_ids) <= 1:
            hyp_gate = {
                "status": "passed",
                "passed": True,
                "summary": f"Hypothesis evaluation narrowed live set to {live_ids}.",
                "next_probe_id": None,
            }
        else:
            hyp_gate = {
                "status": "failed",
                "passed": False,
                "summary": f"Multiple hypotheses remain live without a probe plan: {live_ids}.",
                "next_probe_id": None,
            }

    # 6. simpy_parity
    if simpy_parity is None:
        simpy_gate = {
            "status": "not_run",
            "passed": None,
            "summary": "Dual-backend SimPy parity verification was not requested.",
            "checked": 0,
        }
    else:
        sp_status = str(simpy_parity.get("status", "not_run"))
        if sp_status == "passed":
            passed_val: bool | None = True
        elif sp_status == "failed":
            passed_val = False
        else:
            passed_val = None
        simpy_gate = {
            "status": sp_status,
            "passed": passed_val,
            "summary": str(simpy_parity.get("summary", f"SimPy parity status: {sp_status}.")),
            "checked": int(simpy_parity.get("checked", 0)),
        }

    return {
        "workload_parity": workload_gate,
        "resource_integrity": resource_gate,
        "feasibility_resolved": feasibility_gate,
        "migration_negative_transfer": migration_gate,
        "hypothesis_convergence": hyp_gate,
        "simpy_parity": simpy_gate,
    }


def build_research_report(
    *,
    study_kind: StudyKind = "optimization_comparison",
    baseline_id: str,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    records_by_scenario: Mapping[str, Sequence[EvaluationRecord]] | None = None,
    pareto_by_scenario: Mapping[str, Mapping[str, Any]] | None = None,
    shortlist: Mapping[str, Any] | None = None,
    model_diffs: Mapping[str, Mapping[str, Any]] | None = None,
    variants: Sequence[Mapping[str, Any]] = (),
    migration_audit: Mapping[str, Any] | None = None,
    acknowledged_risks: Mapping[str, str] | None = None,
    hypothesis_evaluation: Mapping[str, Any] | None = None,
    probe_plan: Mapping[str, Any] | None = None,
    reversal_boundaries: Sequence[Mapping[str, Any]] = (),
    bottleneck_shifts: Sequence[Mapping[str, Any]] = (),
    simpy_parity: Mapping[str, Any] | None = None,
    cost_accounting: Mapping[str, Any] | None = None,
    artifacts_sha256: Mapping[str, str] | None = None,
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble a canonical ``schema: 1`` research review report with six automated gates.

    Mathematical Model:
        Combines constrained Pareto partitioning and Minimax-Regret Top-K selection
        (reusing ``infrarig.analysis.dse``) with structural ``model_diff`` audits,
        optional migration coverage audits, competing hypothesis/VoI probe diagnostics,
        and a six-gate checklist. Computes a deterministic SHA-256 ``study_digest``
        over the canonical JSON serialization of the report payload (excluding
        ``study_digest`` itself and non-deterministic wall-clock timing keys
        ``eval_wall_s``, ``exact_wall_s``, ``coarse_wall_s``, ``total_wall_s``,
        and ``simpy_wall_s`` inside ``cost_accounting`` and evaluation entries).

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.3) and docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        Used both directly in pure Layer 1 workflows and as the final assembly stage
        of Layer 2 ``run_research_study``. Guaranteed ``allow_nan=False`` JSON safe.

    Simplifications & Omissions:
        Checklist waivers in ``acknowledged_risks`` require non-empty human rationale
        strings and remain transparently listed in the final report; waivers do not
        erase underlying risk entries.
    """
    if study_kind not in _VALID_STUDY_KINDS:
        raise ValueError(f"study_kind must be one of {_VALID_STUDY_KINDS}, got {study_kind!r}")
    _validate_nonempty_str(baseline_id, "baseline_id")
    objs = tuple(objectives)
    if not objs:
        raise ValueError("at least one ObjectiveSpec is required")
    cons = tuple(constraints)

    sl_out: dict[str, Any] | None = None
    pareto_out: dict[str, dict[str, Any]] = {}

    if records_by_scenario is not None:
        sl_raw = select_shortlist(
            records_by_scenario,
            objs,
            budget_k=budget_k,
            tie_fraction=tie_fraction,
            primary_objective=primary_objective,
        )
        pareto_out = _json_sanitize(dict(sl_raw["pareto_by_scenario"]))
        sl_out = _json_sanitize({k: v for k, v in sl_raw.items() if k != "pareto_by_scenario"})
    else:
        if pareto_by_scenario is not None:
            pareto_out = _json_sanitize(dict(pareto_by_scenario))
        if shortlist is not None:
            sl_out = _json_sanitize(dict(shortlist))

    diffs_out = _json_sanitize(dict(model_diffs)) if model_diffs else {}
    variants_out = _json_sanitize(list(variants))
    mig_out = None if migration_audit is None else _json_sanitize(dict(migration_audit))
    ack_map: dict[str, str] = {}
    if acknowledged_risks is not None:
        if not isinstance(acknowledged_risks, Mapping):
            raise ValueError("acknowledged_risks must be a mapping")
        ack_map = {str(k): str(v) for k, v in acknowledged_risks.items()}
    hyp_out = None if hypothesis_evaluation is None else _json_sanitize(dict(hypothesis_evaluation))
    probe_out = None if probe_plan is None else _json_sanitize(dict(probe_plan))
    revs_out = _json_sanitize(list(reversal_boundaries))
    shifts_out = _json_sanitize(list(bottleneck_shifts))
    sp_out = None if simpy_parity is None else _json_sanitize(dict(simpy_parity))
    cost_out = _json_sanitize(dict(cost_accounting)) if cost_accounting else {}
    sha_out = {str(k): str(v) for k, v in sorted((artifacts_sha256 or {}).items())}
    meta_out = _json_sanitize(dict(metadata)) if metadata else {}

    checklist = _evaluate_review_checklist(
        study_kind=study_kind,
        model_diffs=diffs_out,
        pareto_by_scenario=pareto_out,
        migration_audit=mig_out,
        acknowledged_risks=ack_map,
        hypothesis_evaluation=hyp_out,
        probe_plan=probe_out,
        simpy_parity=sp_out,
    )
    checklist_passed = all(g["status"] != "failed" for g in checklist.values())

    report_body: dict[str, Any] = {
        "schema": 1,
        "study_kind": study_kind,
        "baseline_id": baseline_id,
        "objectives": [_objective_to_dict(o) for o in objs],
        "constraints": [_constraint_to_dict(c) for c in cons],
        "variants": variants_out,
        "pareto_by_scenario": pareto_out,
        "shortlist": sl_out,
        "model_diffs": diffs_out,
        "migration_audit": mig_out,
        "acknowledged_risks": dict(sorted(ack_map.items())),
        "hypothesis_evaluation": hyp_out,
        "probe_plan": probe_out,
        "reversal_boundaries": revs_out,
        "bottleneck_shifts": shifts_out,
        "simpy_parity": sp_out,
        "cost_accounting": cost_out,
        "artifacts_sha256": sha_out,
        "review_checklist": checklist,
        "checklist_passed": checklist_passed,
        "metadata": meta_out,
    }
    digest_body = dict(report_body)
    digest_body["cost_accounting"] = _strip_wall_clock(cost_out)
    digest_body["pareto_by_scenario"] = _strip_wall_clock(pareto_out)
    digest_body["shortlist"] = _strip_wall_clock(sl_out)
    digest = _sha256_text(_canonical_json_text(digest_body))
    report_body["study_digest"] = digest
    return report_body


def _collect_scenario_entries(pf: Mapping[str, Any]) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for bucket in ("front", "epsilon_band", "dominated", "unresolved", "infeasible"):
        for item in pf.get(bucket, ()) or ():
            row = dict(item)
            row.setdefault("_bucket", bucket)
            entries.append(row)
    entries.sort(key=lambda r: str(r.get("candidate_id", "")))
    return entries


def export_research_markdown(report: Mapping[str, Any]) -> str:
    """Render a self-contained 7-section L1 Markdown review report.

    Mathematical Model:
        Deterministic presentation mapping from a ``schema: 1`` research report
        dictionary to GitHub-Flavored Markdown covering: (1) summary and review
        gates, (2) multi-metric trade-offs and shortlist, (3) structural diffs and
        risk checks, (4) migration coverage and negative-transfer audit, (5) competing
        hypotheses and VoI probe plan, (6) reversal boundaries and bottleneck shifts,
        and (7) reproducibility SHA-256 manifest and cost accounting.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.3).

    Applicability:
        Zero-dependency human-review export suitable for PRs, archives, and CLI output.

    Simplifications & Omissions:
        Numeric values are formatted with compact precision for readability; exact
        values remain in the source JSON report.
    """
    lines: list[str] = ["# InfraRig Research Review Report", ""]

    # Section 1: Summary & Review Gates
    lines.append("## 1. Summary & Review Gates")
    lines.append("")
    lines.append(
        f"- **Schema:** `{report.get('schema', 1)}`  "
        f"**Study Kind:** `{report.get('study_kind', 'unknown')}`  "
        f"**Baseline:** `{report.get('baseline_id', '-')}`"
    )
    if report.get("study_digest"):
        lines.append(f"- **Study Digest:** `{report['study_digest']}`")
    lines.append(f"- **Checklist Passed:** `{report.get('checklist_passed', False)}`")
    lines.append("")
    checklist = report.get("review_checklist") or {}
    if checklist:
        lines.append("| Gate | Status | Passed | Summary |")
        lines.append("| --- | --- | --- | --- |")
        for name, gate in checklist.items():
            lines.append(
                f"| `{name}` | `{gate.get('status')}` | `{gate.get('passed')}` | "
                f"{gate.get('summary', '')} |"
            )
        lines.append("")

    # Section 2: Multi-Metric Trade-Offs & Shortlist
    lines.append("## 2. Multi-Metric Trade-Offs & Shortlist")
    lines.append("")
    objs = list(report.get("objectives") or ())
    if objs:
        lines.append("| Objective | Direction | Unit | Boundary | Tie Band |")
        lines.append("| --- | --- | --- | --- | --- |")
        for o in objs:
            lines.append(
                f"| `{o['name']}` | {o['direction']} | {o.get('unit', '')} | "
                f"{o.get('boundary', '')} | {_fmt_num(o.get('tie_fraction'))} |"
            )
        lines.append("")
    cons = list(report.get("constraints") or ())
    if cons:
        lines.append("| Constraint | Op | Limit | Unit | Hard |")
        lines.append("| --- | --- | --- | --- | --- |")
        for c in cons:
            lines.append(
                f"| `{c['name']}` | `{c['op']}` | `{_fmt_num(c.get('limit'))}` | "
                f"{c.get('unit', '')} | {c.get('hard', True)} |"
            )
        lines.append("")
    sl = report.get("shortlist")
    if isinstance(sl, Mapping):
        choice = sl.get("consensus_choice")
        if choice is None:
            lines.append(
                f"- **Consensus (K=1):** `null` (abstention: `{sl.get('abstention_reason')}`)"
            )
        else:
            lines.append(f"- **Consensus (K=1):** `{choice}`")
        lines.append(
            f"- **Shortlist (K={sl.get('budget_k')}, solver=`{sl.get('solver')}`):** "
            f"`{', '.join(sl.get('shortlist_ids', ()) ) or '-'}`"
        )
        lines.append(f"- **Worst-case Regret:** `{_fmt_num(sl.get('worst_case_regret'))}`")
        excl = sl.get("unanimous_exclusions") or []
        if excl:
            excl_str = ", ".join(f"{e['candidate_id']} ({e['reason']})" for e in excl)
            lines.append(f"- **Unanimous Exclusions:** {excl_str}")
        lines.append("")
    pareto_map = report.get("pareto_by_scenario") or {}
    if pareto_map:
        lines.append("| Scenario | Front | Epsilon Band | Dominated | Unresolved | Infeasible |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for sid, pf in pareto_map.items():
            lines.append(
                f"| `{sid}` | `{', '.join(pf.get('front_ids', ())) or '-'}` | "
                f"`{', '.join(pf.get('epsilon_band_ids', ())) or '-'}` | "
                f"`{', '.join(pf.get('dominated_ids', ())) or '-'}` | "
                f"`{', '.join(pf.get('unresolved_ids', ())) or '-'}` | "
                f"`{', '.join(pf.get('infeasible_ids', ())) or '-'}` |"
            )
        lines.append("")
    elif not objs and not sl:
        lines.append("_None_")
        lines.append("")

    # Section 3: Structural Diff & Risk Checks
    lines.append("## 3. Structural Diff & Risk Checks")
    lines.append("")
    diffs = report.get("model_diffs") or {}
    if diffs:
        lines.append("| Variant | Identical | Comp +/-/~ | Res +/-/~ | Links +/- | Flags (H/M/L) |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for vid, diff in sorted(diffs.items()):
            sc = diff.get("summary_counts") or {}
            lines.append(
                f"| `{vid}` | `{diff.get('identical')}` | "
                f"{sc.get('components_added', 0)}/{sc.get('components_removed', 0)}/{sc.get('components_changed', 0)} | "
                f"{sc.get('resources_added', 0)}/{sc.get('resources_removed', 0)}/{sc.get('resources_changed', 0)} | "
                f"{sc.get('links_added', 0)}/{sc.get('links_removed', 0)} | "
                f"{sc.get('risk_flags_high', 0)}/{sc.get('risk_flags_medium', 0)}/{sc.get('risk_flags_low', 0)} |"
            )
        lines.append("")
        all_flags = [
            (vid, f)
            for vid, diff in sorted(diffs.items())
            for f in (diff.get("risk_flags") or ())
        ]
        if all_flags:
            lines.append("| Variant | Severity | Code | Message |")
            lines.append("| --- | --- | --- | --- |")
            for vid, f in all_flags:
                lines.append(
                    f"| `{vid}` | `{f.get('severity')}` | `{f.get('code')}` | {f.get('message', '')} |"
                )
            lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    # Section 4: Migration Coverage & Negative-Transfer Audit
    lines.append("## 4. Migration Coverage & Negative-Transfer Audit")
    lines.append("")
    mig = report.get("migration_audit")
    if isinstance(mig, Mapping):
        mem = mig.get("memory_comparison") or {}
        if mem:
            lines.append(
                f"- **Memory Regime Transition:** `{mem.get('regime_transition', '-')}`"
            )
        cov = mig.get("operator_coverage") or []
        if cov:
            tier_counts = Counter(str(item.get("tier", "unknown")) for item in cov)
            lines.append(
                "- **Operator Coverage Tiers:** "
                + ", ".join(f"`{k}={tier_counts[k]}`" for k in sorted(tier_counts))
            )
            lines.append("")
        risks = mig.get("negative_transfer_risks") or []
        ack_map = report.get("acknowledged_risks") or {}
        if risks:
            lines.append("| Risk ID | Severity | Message | Acknowledgement |")
            lines.append("| --- | --- | --- | --- |")
            for r in risks:
                rid = str(r.get("risk_id", "-"))
                ack = ack_map.get(rid, "-")
                lines.append(
                    f"| `{rid}` | `{r.get('severity')}` | {r.get('message', '')} | {ack} |"
                )
            lines.append("")
        plan = mig.get("prioritized_bench_plan") or []
        if plan:
            lines.append("| Role | Op Kind | Max Roofline Share |")
            lines.append("| --- | --- | --- |")
            for task in plan:
                lines.append(
                    f"| `{task.get('role', '-')}` | `{task.get('op_kind', '-')}` | "
                    f"{_fmt_num(task.get('max_roofline_share'))} |"
                )
            lines.append("")
    else:
        lines.append("_Not applicable_")
        lines.append("")

    # Section 5: Competing Hypotheses & Probe Plan
    lines.append("## 5. Competing Hypotheses & Probe Plan")
    lines.append("")
    heval = report.get("hypothesis_evaluation")
    pplan = report.get("probe_plan")
    if isinstance(heval, Mapping):
        lines.append(f"- **All Falsified:** `{heval.get('all_falsified', False)}`")
        hmap = heval.get("hypotheses") or {}
        if hmap:
            lines.append("")
            lines.append("| Hypothesis | Status | Posterior Weight | Decision | Max Rel Error |")
            lines.append("| --- | --- | --- | --- | --- |")
            for hid, item in sorted(hmap.items()):
                lines.append(
                    f"| `{hid}` | `{item.get('status')}` | "
                    f"{_fmt_num(item.get('posterior_weight'))} | "
                    f"`{item.get('predicted_decision') or '-'}` | "
                    f"{_fmt_num(item.get('max_rel_error'))} |"
                )
            lines.append("")
    if isinstance(pplan, Mapping):
        lines.append(
            f"- **Decision Already Invariant:** `{pplan.get('decision_already_invariant', False)}`"
        )
        ranked = pplan.get("ranked_probes") or []
        if ranked:
            lines.append("")
            lines.append("| Probe ID | VoI Score | Separation | Decision Flip | Cost |")
            lines.append("| --- | --- | --- | --- | --- |")
            for p in ranked:
                lines.append(
                    f"| `{p['probe_id']}` | {_fmt_num(p.get('score'))} | "
                    f"{_fmt_num(p.get('separation'))} | `{p.get('resolves_decision_flip')}` | "
                    f"{_fmt_num(p.get('cost'))} |"
                )
            lines.append("")
        indist = pplan.get("indistinguishable_pairs") or []
        if indist:
            lines.append(
                "- **Indistinguishable Pairs:** "
                + ", ".join(f"`{x['pair'][0]} vs {x['pair'][1]}`" for x in indist)
            )
            lines.append("")
    if not isinstance(heval, Mapping) and not isinstance(pplan, Mapping):
        lines.append("_None_")
        lines.append("")

    # Section 6: Reversal Boundaries & Bottleneck Shifts
    lines.append("## 6. Reversal Boundaries & Bottleneck Shifts")
    lines.append("")
    boundaries = report.get("reversal_boundaries") or []
    shifts = report.get("bottleneck_shifts") or []
    if boundaries:
        for item in boundaries:
            if "cells" in item and "x_name" in item:
                lines.append(
                    f"- **2D Phase Diagram** (`{item['x_name']}` × `{item['y_name']}`): "
                    f"{len(item['cells'])} cells"
                )
            else:
                param = item.get("param", "?")
                for rev in item.get("ranking_reversals", ()):
                    lines.append(
                        f"- **Ranking reversal** on `{param}`: "
                        f"`{rev.get('left_winner')}` -> `{rev.get('right_winner')}` "
                        f"at `{_fmt_num(rev.get('threshold'))}`"
                    )
                for cliff in item.get("feasibility_cliffs", ()):
                    lines.append(
                        f"- **Feasibility cliff** on `{param}` for `{cliff.get('candidate_id')}`: "
                        f"`{cliff.get('left_status')}` -> `{cliff.get('right_status')}` "
                        f"at `{_fmt_num(cliff.get('threshold'))}`"
                    )
    if shifts:
        for sh in shifts:
            src = sh.get("from", sh.get("from_bottleneck", "?"))
            dst = sh.get("to", sh.get("to_bottleneck", "?"))
            ctx = sh.get("candidate_id") or sh.get("param") or ""
            suffix = f" ({ctx})" if ctx else ""
            lines.append(f"- **Bottleneck shift:** `{src}` -> `{dst}`{suffix}")
    if not boundaries and not shifts:
        lines.append("_None_")
    lines.append("")

    # Section 7: Reproducibility Manifest & Cost Accounting
    lines.append("## 7. Reproducibility Manifest & Cost Accounting")
    lines.append("")
    if report.get("study_digest"):
        lines.append(f"- **study_digest:** `{report['study_digest']}`")
    sha_map = report.get("artifacts_sha256") or {}
    for k in sorted(sha_map):
        lines.append(f"- **sha256[{k}]:** `{sha_map[k]}`")
    sp = report.get("simpy_parity")
    if isinstance(sp, Mapping):
        lines.append(
            f"- **simpy_parity:** `{sp.get('status')}` (checked={sp.get('checked', 0)})"
        )
    cost = report.get("cost_accounting") or {}
    for k in sorted(cost):
        lines.append(f"- **cost[{k}]:** `{_fmt_num(cost[k])}`")
    if not report.get("study_digest") and not sha_map and not cost and not sp:
        lines.append("_None_")
    lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _export_tradeoff_svg(report: Mapping[str, Any]) -> str:
    objs = list(report.get("objectives") or ())
    baseline_id = str(report.get("baseline_id", ""))
    pareto_map = report.get("pareto_by_scenario") or {}

    if pareto_map:
        first_sid = next(iter(pareto_map))
        entries = _collect_scenario_entries(pareto_map[first_sid])
        title = f"Multi-Metric Relative Trade-Off vs Baseline ({first_sid})"
    else:
        entries = _collect_scenario_entries(report)
        title = "Multi-Metric Relative Trade-Off vs Baseline"

    if not objs and entries:
        first_obj_keys = sorted((entries[0].get("objectives") or {}).keys())
        objs = [{"name": k, "direction": "lower", "unit": ""} for k in first_obj_keys]

    base_entry = next((e for e in entries if str(e.get("candidate_id")) == baseline_id), None)
    if base_entry is None and entries:
        base_entry = entries[0]
        baseline_id = str(base_entry.get("candidate_id", ""))

    # Compute relative % delta vs baseline for every (variant, objective).
    rows: list[tuple[str, str, list[tuple[str, float | None, float | None, bool, str]]]] = []
    max_abs_pct = 10.0
    for entry in entries:
        cid = str(entry.get("candidate_id", "?"))
        status = str(entry.get("status", "unknown"))
        o_map = entry.get("objectives") or {}
        base_o = (base_entry.get("objectives") or {}) if base_entry else {}
        cells: list[tuple[str, float | None, float | None, bool, str]] = []
        for obj in objs:
            name = str(obj["name"])
            direction = str(obj.get("direction", "lower"))
            unit = str(obj.get("unit", ""))
            raw = o_map.get(name)
            braw = base_o.get(name)
            if raw is None or braw is None:
                cells.append((name, None, None, True, unit))
                continue
            val = float(raw)
            bval = float(braw)
            pct = _clean_zero(100.0 * (val - bval) / max(abs(bval), _EPS_DENOM))
            improved = (pct <= 0.0) if direction == "lower" else (pct >= 0.0)
            if abs(pct) > max_abs_pct:
                max_abs_pct = abs(pct)
            cells.append((name, val, pct, improved, unit))
        rows.append((cid, status, cells))

    n_metrics = max(1, len(objs))
    row_h = max(32, 18 * n_metrics + 16)
    label_w = 195
    badge_w = 78
    chart_w = 340
    right_pad = 152
    width = label_w + badge_w + chart_w + right_pad
    top_pad = 62
    bottom_pad = 42
    height = top_pad + max(1, len(rows)) * row_h + bottom_pad

    out = _svg_header(width, height, title)
    if not rows:
        out.append(
            f'  <text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'font-size="13" fill="#64748b">No variant evaluations to plot</text>'
        )
        out.append("</svg>")
        return "\n".join(out) + "\n"

    zero_x = label_w + badge_w + chart_w / 2.0
    half_w = chart_w / 2.0 - 8.0

    # Header labels.
    out.append(
        f'  <text x="20" y="{top_pad - 14}" font-size="11" font-weight="600" fill="#475569">'
        f"Variant (baseline: {html.escape(baseline_id, quote=True)})</text>"
    )
    out.append(
        f'  <text x="{label_w + 4}" y="{top_pad - 14}" font-size="11" font-weight="600" fill="#475569">'
        f"Status</text>"
    )
    out.append(
        f'  <text x="{zero_x:.1f}" y="{top_pad - 14}" text-anchor="middle" '
        f'font-size="11" font-weight="600" fill="#475569">Delta vs Baseline (%)</text>'
    )

    # Zero axis line.
    out.append(
        f'  <line x1="{zero_x:.1f}" y1="{top_pad - 4}" x2="{zero_x:.1f}" '
        f'y2="{height - bottom_pad}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,2"/>'
    )

    status_colors = {
        "feasible": ("#dcfce7", "#166534"),
        "unknown": ("#fef3c7", "#92400e"),
        "infeasible": ("#fee2e2", "#991b1b"),
    }

    y_cur = top_pad
    for r_idx, (cid, status, cells) in enumerate(rows):
        if r_idx % 2 == 0:
            out.append(
                f'  <rect x="12" y="{y_cur}" width="{width - 24}" height="{row_h}" '
                f'rx="4" fill="#f8fafc"/>'
            )
        cy_mid = y_cur + row_h / 2.0
        cid_disp = cid if len(cid) <= 24 else cid[:21] + "..."
        out.append(
            f'  <text x="20" y="{cy_mid + 4:.1f}" font-size="11" font-weight="600" fill="#0f172a">'
            f"{html.escape(cid_disp, quote=True)}</text>"
        )

        bg, fg = status_colors.get(status, ("#e2e8f0", "#334155"))
        out.append(
            f'  <rect x="{label_w}" y="{cy_mid - 10:.1f}" width="68" height="20" rx="10" fill="{bg}"/>'
        )
        out.append(
            f'  <text x="{label_w + 34}" y="{cy_mid + 4:.1f}" text-anchor="middle" '
            f'font-size="10" font-weight="600" fill="{fg}">{html.escape(status, quote=True)}</text>'
        )

        bar_y = y_cur + 8
        for name, val, pct, improved, unit in cells:
            if pct is None:
                out.append(
                    f'  <text x="{zero_x:.1f}" y="{bar_y + 10:.1f}" text-anchor="middle" '
                    f'font-size="9" fill="#94a3b8">{html.escape(name, quote=True)}: n/a</text>'
                )
            else:
                norm = max(-1.0, min(1.0, pct / max_abs_pct))
                bar_len = abs(norm) * half_w
                bx = zero_x if norm >= 0.0 else zero_x - bar_len
                if abs(pct) < 1e-6:
                    color = "#64748b"
                elif improved:
                    color = "#059669"
                else:
                    color = "#dc2626"
                tip = html.escape(
                    f"{cid} | {name}: {_fmt_num(val)} {unit} ({pct:+.1f}% vs {baseline_id})",
                    quote=True,
                )
                out.append(
                    f'  <rect x="{bx:.2f}" y="{bar_y + 1:.1f}" width="{max(2.0, bar_len):.2f}" '
                    f'height="12" rx="2" fill="{color}" opacity="0.88"><title>{tip}</title></rect>'
                )
                lbl_x = label_w + badge_w + chart_w + 10
                short_name = name if len(name) <= 10 else name[:9] + "."
                out.append(
                    f'  <text x="{lbl_x:.1f}" y="{bar_y + 10:.1f}" text-anchor="start" '
                    f'font-size="9" fill="#334155">{html.escape(short_name, quote=True)} '
                    f"{pct:+.1f}%</text>"
                )
            bar_y += 18
        y_cur += row_h

    # Footer legend.
    ly = height - 18
    out.append(
        f'  <text x="20" y="{ly}" font-size="10" fill="#475569">'
        f"Green = improved vs baseline · Red = regressed vs baseline · "
        f"Scale: ±{max_abs_pct:.1f}%</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def export_research_svg(
    report: Mapping[str, Any],
    *,
    x_objective: str | None = None,
    y_objective: str | None = None,
    mode: ResearchExportMode = "pareto",
) -> str:
    """Render a self-contained L1 SVG chart from a research report.

    Mathematical Model:
        Delegates ``mode in {"pareto", "boundary1d", "phase2d"}`` directly to
        ``infrarig.analysis.dse.export_dse_svg``. For ``mode="tradeoff"``, plots each
        variant's signed relative change against ``baseline_id``:
            ``delta_pct = 100 * (y(v, m) - y(base, m)) / max(|y(base, m)|, 1e-12)``,
        colored green when improving along ``objective.direction`` and red when regressing.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 3.3) and infrarig/analysis/dse.py.

    Applicability:
        Pure SVG string export with zero external plotting or browser dependencies.

    Simplifications & Omissions:
        Uses symmetric linear scaling across all objectives in ``tradeoff`` mode;
        extreme percentage outliers dominate the shared horizontal axis scale.
    """
    if mode not in _VALID_RESEARCH_EXPORT_MODES:
        raise ValueError(
            f"mode must be one of {_VALID_RESEARCH_EXPORT_MODES}, got {mode!r}"
        )
    if mode == "tradeoff":
        return _export_tradeoff_svg(report)
    return export_dse_svg(
        report,
        x_objective=x_objective,
        y_objective=y_objective,
        mode=mode,
    )


__all__ = [
    "HypothesisSpec",
    "ObservationAnchor",
    "ProbeCandidate",
    "build_research_report",
    "evaluate_hypotheses",
    "export_research_markdown",
    "export_research_svg",
    "model_diff",
    "plan_discriminating_probes",
]
