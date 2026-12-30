"""Layer 2 Workspace-connected What-If iterative counterfactual sandbox runner.

Mathematical Model:
    Wraps a user- or agent-supplied baseline model builder ``build_fn(config) -> Model`` (or
    ``(Model, extra_components)``) and metric extractor ``extract_metrics(artifacts, config)``
    with deterministic DES execution (optional ``Heap == SimPy`` parity verification), automatic
    ``actor_stages`` extraction from Schema v1 ``Model.document``, and Layer 1 causal attribution:
    - ``try_changes`` inherits from ``parent`` config, computes exact marginal ``levers`` (the
      passed ``changes``) and cumulative ``cumulative_levers`` (keys whose values differ from
      ``base_config``, automatically dropping reverted keys).
    - ``try_model`` accepts arbitrary structural topology swaps while running full ``model_diff``
      and ``audit_extrapolation_drift``.
    - ``try_with_uncertainty`` evaluates sensitivity boundary overrides alongside the nominal
      trial and attaches ``uncertainty_band[metric] = {min, nominal, max, spread_pct, all_feasible}``
      without polluting the main trial tree.
    - ``probe_sensitivities`` executes read-only single-lever counterfactual perturbations and
      ranks them by realized DES ``improvement_pct`` without mutating the ledger.

Reference(s):
    ``docs/zh/ARCHITECTURE_V05C.md`` §4; ``infrarig/analysis/whatif.py``;
    ``infrarig/library/runner.py``.

Applicability:
    Interactive Python workflows and external Coding Agent multi-round trial-and-error over any
    calibrated single-device or multi-node InfraRig ``Workspace`` or ``Model``.

Simplifications & Omissions:
    - ``try_changes`` performs shallow key-level merge over ``copy.deepcopy(parent_config)``;
      nested dict partial overrides should pass the updated sub-dict or use ``try_model``.
    - ``SimPyScheduler`` verification requires the optional ``simpy`` package when
      ``verify_simpy=True``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec, evaluate_constraints
from infrarig.analysis.whatif import (
    CalibrationEnvelope,
    WhatIfLedger,
    WhatIfSvgMode,
    analyze_critical_path_headroom,
    audit_extrapolation_drift,
    audit_model_invariants,
    compare_trial_delta,
    export_whatif_markdown,
    export_whatif_svg,
)
from infrarig.assembly import ComponentType, Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler
from infrarig.library.catalog import components as builtin_components
from infrarig.library.runner import _run_detailed

Number = int | float
BuildReturn = Model | tuple[Model, Mapping[str, ComponentType] | None]


def extract_actor_stages(model_doc: Mapping[str, Any]) -> dict[str, str]:
    """Extract ``{actor_id: stage}`` from a Schema v1 Model document safely.

    Mathematical Model:
        Maps every component ``a`` in ``model_doc["components"]`` whose ``params["stage"]`` is a
        non-empty string to ``actor_stages[a] = params["stage"]``. Components without a ``stage``
        parameter (e.g. drivers, routers, batchers) are skipped without error.

    Reference(s):
        ``docs/zh/ARCHITECTURE_V05C.md`` §3.1 & §4.

    Applicability:
        Used automatically by ``WhatIfSandbox`` and ``python -m infrarig.research headroom`` to
        attribute ``:alpha`` startup spans (``hier_collective@1``, ``all_reduce@1``, etc.) to
        their owning stage.

    Simplifications & Omissions:
        - Assumes each actor owns at most one declared ``stage`` string in ``params``.
    """
    out: dict[str, str] = {}
    comps = model_doc.get("components")
    if not isinstance(comps, Mapping):
        return out
    for actor, spec in comps.items():
        if not isinstance(spec, Mapping):
            continue
        params = spec.get("params")
        if not isinstance(params, Mapping):
            continue
        stage = params.get("stage")
        if isinstance(stage, str) and stage.strip():
            out[str(actor)] = stage.strip()
    return out


def _normalize_build_output(
    built: BuildReturn,
) -> tuple[Model, dict[str, ComponentType]]:
    if isinstance(built, tuple):
        if len(built) != 2:
            raise ValueError("build_fn tuple return must be (Model, extra_components)")
        model, extra = built
        return model, dict(extra or {})
    return built, {}


def _diff_configs(
    base_cfg: Mapping[str, Any],
    trial_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in sorted(set(base_cfg) | set(trial_cfg)):
        if k not in base_cfg:
            out[k] = trial_cfg[k]
        elif k not in trial_cfg:
            out[k] = None
        elif base_cfg[k] != trial_cfg[k]:
            out[k] = trial_cfg[k]
    return out


class WhatIfSandbox:
    """Iterative counterfactual sandbox connecting DES execution with Layer 1 causal attribution."""

    def __init__(
        self,
        *,
        study_id: str,
        build_fn: Callable[[dict[str, Any]], BuildReturn],
        base_config: Mapping[str, Any],
        extract_metrics: Callable[[dict[str, Any], Mapping[str, Any]], Mapping[str, Any]],
        objectives: Sequence[ObjectiveSpec],
        constraints: Sequence[ConstraintSpec] = (),
        groups: Mapping[str, Sequence[str]] | None = None,
        stage_aliases: Mapping[str, str] | None = None,
        calibration_envelope: CalibrationEnvelope | None = None,
        evidence_tier: str = "single_node_calibrated_cluster_extrapolation",
        workload_meta_fn: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        physical_headroom: bool = False,
        verify_simpy: bool = False,
    ) -> None:
        self.study_id = study_id
        self.build_fn = build_fn
        self.base_config = copy.deepcopy(dict(base_config))
        self.extract_metrics = extract_metrics
        self.objectives = tuple(objectives)
        self.constraints = tuple(constraints)
        self.groups = dict(groups) if groups is not None else None
        self.stage_aliases = dict(stage_aliases) if stage_aliases is not None else None
        self.calibration_envelope = calibration_envelope
        self.evidence_tier = evidence_tier
        self.workload_meta_fn = workload_meta_fn
        self.physical_headroom = physical_headroom
        self.verify_simpy = verify_simpy

        self.ledger = WhatIfLedger(
            study_id,
            objectives=self.objectives,
            constraints=self.constraints,
            evidence_tier=self.evidence_tier,
        )
        self._configs: dict[str, dict[str, Any]] = {}
        self._base_model_doc: dict[str, Any] | None = None

    def _execute_model(
        self,
        model: Model,
        extra: Mapping[str, ComponentType],
        *,
        verify_simpy: bool,
    ) -> tuple[dict[str, Any], bool]:
        registry = {**builtin_components(), **dict(extra)}
        heap_res = _run_detailed(model, registry, scheduler=HeapScheduler)
        simpy_ok = False
        if verify_simpy:
            sp_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
            if sp_res["result"].now != heap_res["result"].now:
                raise AssertionError(
                    f"Heap/SimPy now mismatch: {heap_res['result'].now} vs {sp_res['result'].now}"
                )
            if sp_res["report"]["actor_reports"] != heap_res["report"]["actor_reports"]:
                raise AssertionError("Heap/SimPy actor_reports mismatch")
            simpy_ok = True
        return heap_res, simpy_ok

    def _compute_headroom(
        self, artifacts: dict[str, Any], model_doc: Mapping[str, Any]
    ) -> dict[str, Any]:
        return analyze_critical_path_headroom(
            artifacts["result"].spans,
            sim_end_ns=artifacts["result"].now,
            groups=self.groups,
            actor_stages=extract_actor_stages(model_doc),
            stage_aliases=self.stage_aliases,
            physical=self.physical_headroom,
        )

    def run_baseline(
        self,
        *,
        trial_id: str = "baseline",
        label: str | None = None,
        hypothesis: str = "Calibrated baseline",
        verify_simpy: bool | None = None,
    ) -> dict[str, Any]:
        """Compile, run, and record the baseline trial."""
        use_simpy = self.verify_simpy if verify_simpy is None else verify_simpy
        cfg = copy.deepcopy(self.base_config)
        model, extra = _normalize_build_output(self.build_fn(copy.deepcopy(cfg)))
        artifacts, simpy_ok = self._execute_model(model, extra, verify_simpy=use_simpy)
        metrics = dict(self.extract_metrics(artifacts, cfg))
        headroom = self._compute_headroom(artifacts, model.document)
        baseline_warnings = audit_model_invariants(model.document)
        rec = self.ledger.record_baseline(
            trial_id=trial_id,
            metrics=metrics,
            headroom=headroom,
            model_sha256=model.sha256,
            label=label or trial_id,
            hypothesis=hypothesis,
            consistency_warnings=baseline_warnings,
            simpy_verified=simpy_ok,
        )
        self._configs[trial_id] = cfg
        self._base_model_doc = copy.deepcopy(model.document)
        return rec.to_dict()

    def diagnose_headroom(self, trial_id: str | None = None) -> dict[str, Any]:
        """Return the critical-path headroom report for any recorded trial (default baseline)."""
        tid = trial_id or self.ledger.baseline_id
        if tid is None or tid not in self.ledger.trials:
            raise ValueError(f"unknown trial_id: {tid!r}")
        return copy.deepcopy(self.ledger.trials[tid].headroom)

    def _validate_new_trial(self, trial_id: str, parent: str | None) -> str:
        if self.ledger.baseline_id is None or self._base_model_doc is None:
            raise ValueError("run_baseline() must be called before running trials")
        if not isinstance(trial_id, str) or not trial_id.strip():
            raise ValueError("trial_id must be a nonempty string")
        if trial_id in self.ledger.trials:
            raise ValueError(f"duplicate trial_id: {trial_id!r}")
        pid = self.ledger.baseline_id if parent is None else parent
        if pid not in self.ledger.trials:
            raise ValueError(f"unknown parent trial_id: {pid!r}")
        return pid

    def try_changes(
        self,
        trial_id: str,
        *,
        changes: Mapping[str, Any],
        parent: str | None = None,
        label: str | None = None,
        hypothesis: str = "",
        verify_simpy: bool | None = None,
    ) -> dict[str, Any]:
        """Inherit config from ``parent``, apply ``changes``, run DES, and record causal feedback."""
        pid = self._validate_new_trial(trial_id, parent)
        if pid not in self._configs:
            raise ValueError(f"parent {pid!r} has no config snapshot; use try_model() instead")
        merged_cfg = copy.deepcopy(self._configs[pid])
        merged_cfg.update(copy.deepcopy(dict(changes)))
        cum_levers = _diff_configs(self.base_config, merged_cfg)

        use_simpy = self.verify_simpy if verify_simpy is None else verify_simpy
        model, extra = _normalize_build_output(self.build_fn(copy.deepcopy(merged_cfg)))
        artifacts, simpy_ok = self._execute_model(model, extra, verify_simpy=use_simpy)
        metrics = dict(self.extract_metrics(artifacts, merged_cfg))
        headroom = self._compute_headroom(artifacts, model.document)
        wm = self.workload_meta_fn(merged_cfg) if self.workload_meta_fn is not None else None
        drift = audit_extrapolation_drift(
            self._base_model_doc,
            model.document,
            calibration_envelope=self.calibration_envelope,
            workload_meta=wm,
        )
        rec = self.ledger.record_trial(
            trial_id,
            parent_id=pid,
            levers=dict(changes),
            cumulative_levers=cum_levers,
            metrics=metrics,
            headroom=headroom,
            model_sha256=model.sha256,
            label=label or trial_id,
            hypothesis=hypothesis,
            drift_audit=drift,
            simpy_verified=simpy_ok,
        )
        self._configs[trial_id] = merged_cfg
        return rec.to_dict()

    def try_model(
        self,
        trial_id: str,
        *,
        model: Model,
        extra: Mapping[str, ComponentType] | None = None,
        config_snapshot: Mapping[str, Any] | None = None,
        parent: str | None = None,
        label: str | None = None,
        hypothesis: str = "",
        levers: Mapping[str, Any] | None = None,
        cumulative_levers: Mapping[str, Any] | None = None,
        workload_meta: Mapping[str, Any] | None = None,
        verify_simpy: bool | None = None,
    ) -> dict[str, Any]:
        """Run and record an arbitrary structural/topological ``Model`` counterfactual trial."""
        pid = self._validate_new_trial(trial_id, parent)
        use_simpy = self.verify_simpy if verify_simpy is None else verify_simpy
        cfg_snap = (
            copy.deepcopy(dict(config_snapshot))
            if config_snapshot is not None
            else copy.deepcopy(self._configs.get(pid, self.base_config))
        )
        artifacts, simpy_ok = self._execute_model(model, extra or {}, verify_simpy=use_simpy)
        metrics = dict(self.extract_metrics(artifacts, cfg_snap))
        headroom = self._compute_headroom(artifacts, model.document)
        wm = (
            workload_meta
            if workload_meta is not None
            else (self.workload_meta_fn(cfg_snap) if self.workload_meta_fn is not None else None)
        )
        drift = audit_extrapolation_drift(
            self._base_model_doc,
            model.document,
            calibration_envelope=self.calibration_envelope,
            workload_meta=wm,
        )
        eff_levers = dict(levers) if levers is not None else {"model_sha256": model.sha256[:12]}
        if cumulative_levers is not None:
            eff_cum = dict(cumulative_levers)
        elif config_snapshot is not None:
            eff_cum = _diff_configs(self.base_config, cfg_snap) or dict(eff_levers)
        else:
            parent_cum = dict(self.ledger.trials[pid].cumulative_levers)
            parent_cum.update(eff_levers)
            eff_cum = parent_cum

        rec = self.ledger.record_trial(
            trial_id,
            parent_id=pid,
            levers=eff_levers,
            cumulative_levers=eff_cum,
            metrics=metrics,
            headroom=headroom,
            model_sha256=model.sha256,
            label=label or trial_id,
            hypothesis=hypothesis,
            drift_audit=drift,
            simpy_verified=simpy_ok,
        )
        self._configs[trial_id] = cfg_snap
        return rec.to_dict()

    def try_with_uncertainty(
        self,
        trial_id: str,
        *,
        changes: Mapping[str, Any],
        uncertain_overrides: Sequence[tuple[str, Mapping[str, Any]]],
        parent: str | None = None,
        label: str | None = None,
        hypothesis: str = "",
        verify_simpy: bool | None = None,
    ) -> dict[str, Any]:
        """Run a nominal trial plus boundary uncertainty overrides and attach ``uncertainty_band``."""
        if not uncertain_overrides:
            raise ValueError("uncertain_overrides must be non-empty")
        pid = self._validate_new_trial(trial_id, parent)
        if pid not in self._configs:
            raise ValueError(f"parent {pid!r} has no config snapshot")

        merged_cfg = copy.deepcopy(self._configs[pid])
        merged_cfg.update(copy.deepcopy(dict(changes)))
        cum_levers = _diff_configs(self.base_config, merged_cfg)

        use_simpy = self.verify_simpy if verify_simpy is None else verify_simpy
        model, extra = _normalize_build_output(self.build_fn(copy.deepcopy(merged_cfg)))
        artifacts, simpy_ok = self._execute_model(model, extra, verify_simpy=use_simpy)
        nom_metrics = dict(self.extract_metrics(artifacts, merged_cfg))
        headroom = self._compute_headroom(artifacts, model.document)
        wm = self.workload_meta_fn(merged_cfg) if self.workload_meta_fn is not None else None
        drift = audit_extrapolation_drift(
            self._base_model_doc,
            model.document,
            calibration_envelope=self.calibration_envelope,
            workload_meta=wm,
        )

        # Evaluate boundary uncertainty scenarios without polluting main ledger
        scen_rows: list[tuple[str, dict[str, float], str]] = []
        for s_label, ov in uncertain_overrides:
            s_cfg = copy.deepcopy(merged_cfg)
            s_cfg.update(copy.deepcopy(dict(ov)))
            s_mod, s_extra = _normalize_build_output(self.build_fn(copy.deepcopy(s_cfg)))
            s_art, _ = self._execute_model(s_mod, s_extra, verify_simpy=False)
            s_met = {str(k): float(v) for k, v in self.extract_metrics(s_art, s_cfg).items()}
            _, s_status = evaluate_constraints(s_met, self.constraints)
            scen_rows.append((str(s_label), s_met, s_status))

        band: dict[str, dict[str, Any]] = {}
        _, nom_status = evaluate_constraints(nom_metrics, self.constraints)
        all_feas = (nom_status == "feasible") and all(st == "feasible" for _, _, st in scen_rows)
        for obj in self.objectives:
            name = obj.name
            if name not in nom_metrics:
                continue
            nom_v = float(nom_metrics[name])
            vals = [m[name] for _, m, _ in scen_rows if name in m] + [nom_v]
            lo, hi = min(vals), max(vals)
            spread = 100.0 * (hi - lo) / max(abs(nom_v), 1e-12)
            band[name] = {
                "min": round(lo, 6),
                "nominal": round(nom_v, 6),
                "max": round(hi, 6),
                "spread_pct": round(spread, 4),
                "all_feasible": all_feas,
                "scenarios": {sl: round(m[name], 6) for sl, m, _ in scen_rows if name in m},
            }

        rec = self.ledger.record_trial(
            trial_id,
            parent_id=pid,
            levers=dict(changes),
            cumulative_levers=cum_levers,
            metrics=nom_metrics,
            headroom=headroom,
            model_sha256=model.sha256,
            label=label or trial_id,
            hypothesis=hypothesis,
            drift_audit=drift,
            uncertainty_band=band,
            simpy_verified=simpy_ok,
        )
        self._configs[trial_id] = merged_cfg
        return rec.to_dict()

    def probe_sensitivities(
        self,
        trial_id: str | None = None,
        *,
        probes: Mapping[str, Mapping[str, Any]],
        objective: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run read-only single-lever counterfactual perturbations without mutating the ledger."""
        tid = trial_id or self.ledger.baseline_id
        if tid is None or tid not in self.ledger.trials:
            raise ValueError(f"unknown trial_id: {tid!r}")
        if tid not in self._configs:
            raise ValueError(f"trial {tid!r} has no config snapshot for probing")
        obj_name = objective or self.objectives[0].name
        ref_dict = self.ledger.trials[tid].to_dict()
        results: list[dict[str, Any]] = []
        for pname, changes in sorted(probes.items()):
            p_cfg = copy.deepcopy(self._configs[tid])
            p_cfg.update(copy.deepcopy(dict(changes)))
            p_mod, p_extra = _normalize_build_output(self.build_fn(copy.deepcopy(p_cfg)))
            p_art, _ = self._execute_model(p_mod, p_extra, verify_simpy=False)
            p_met = {str(k): float(v) for k, v in self.extract_metrics(p_art, p_cfg).items()}
            p_hr = self._compute_headroom(p_art, p_mod.document)
            cand_stub = {"trial_id": pname, "metrics": p_met, "headroom": p_hr}
            delta = compare_trial_delta(
                ref_dict, cand_stub, objectives=self.objectives, constraints=self.constraints
            )
            imp = ((delta.get("objectives") or {}).get(obj_name) or {}).get("improvement_pct", 0.0)
            results.append(
                {
                    "probe_id": pname,
                    "changes": dict(changes),
                    "objective": obj_name,
                    "improvement_pct": imp,
                    "wall_saving_ns": delta["wall_saving_ns"],
                    "wall_realization_ratio": delta["wall_realization_ratio"],
                    "overlap_absorbed": delta["overlap_absorbed"],
                    "bottleneck_shifted": delta["bottleneck_shifted"],
                    "stage_after": delta["stage_after"],
                    "group_after": delta["group_after"],
                }
            )
        results.sort(key=lambda r: (-float(r["improvement_pct"]), r["probe_id"]))
        return results

    def compare(self, ref_id: str, cand_id: str) -> dict[str, Any]:
        """Compute causal delta between any two recorded trials."""
        if ref_id not in self.ledger.trials:
            raise ValueError(f"unknown ref_id: {ref_id!r}")
        if cand_id not in self.ledger.trials:
            raise ValueError(f"unknown cand_id: {cand_id!r}")
        return compare_trial_delta(
            self.ledger.trials[ref_id].to_dict(),
            self.ledger.trials[cand_id].to_dict(),
            objectives=self.objectives,
            constraints=self.constraints,
        )

    def ledger_dict(self) -> dict[str, Any]:
        return self.ledger.to_dict()

    def save_ledger(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.ledger_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        return out

    def export_markdown(self) -> str:
        return export_whatif_markdown(self.ledger_dict())

    def export_svg(
        self,
        *,
        mode: WhatIfSvgMode = "headroom",
        objective: str | None = None,
        trial_id: str | None = None,
    ) -> str:
        return export_whatif_svg(
            self.ledger_dict(),
            mode=mode,
            objective=objective,
            trial_id=trial_id,
        )
