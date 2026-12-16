"""Replay registered models without assuming a particular workload or scoring policy."""

from infragym.analysis import summarize, summarize_by_scope
from infragym.assembly import Model
from infragym.core.schedulers import HeapScheduler
from infragym.pipeline import components as pipeline_components
from infragym.pipeline.runner import run_staging

from .catalog import components


def _selection(nodes, metadata):
    analysis = metadata.get("analysis", {})
    if not isinstance(analysis, dict) or analysis.keys() - {"scopes", "stages", "overlap"}:
        raise ValueError("metadata.analysis accepts only scopes, stages and overlap")
    scopes = {actor: spec["scope"] for actor, spec in nodes.items()}
    overrides = analysis.get("scopes", {})
    if not isinstance(overrides, dict) or overrides.keys() - nodes.keys():
        raise ValueError("analysis.scopes must map declared actors to scopes")
    scopes.update(overrides)
    options = {k: analysis[k] for k in ("stages", "overlap") if k in analysis}
    # Check scope names and stage selection before starting potentially long runs.
    summarize_by_scope((), scopes, **options)
    return scopes, options


def _totals(summary):
    # Keep command output bounded by scopes and stages, independent of the
    # number of contiguous intervals. Python analysis retains the raw segments.
    return {key: summary[key] for key in ("busy_ns", "sum_ns", "overlap_ns")}


def replay(model: Model, *, scheduler=HeapScheduler) -> dict:
    """Run one graph, honoring each block's completion contract.

    Preserve the original single-scope staging report. Other graphs distinguish
    whole-run overlap from local measurements. Analysis scopes default to the
    declared cost scopes and can be overridden per actor in metadata.analysis.
    """
    return _run(model, components(), scheduler=scheduler)


def replay_with_artifacts(model: Model, *, scheduler=HeapScheduler, trace: bool = False) -> dict:
    """Run one graph and return report, raw spans, scopes and optional kernel trace."""
    return _run_detailed(model, components(), scheduler=scheduler, trace=trace)


def _run(model, registry, *, scheduler=HeapScheduler):
    return _run_detailed(model, registry, scheduler=scheduler, trace=False)["report"]


def _run_detailed(model, registry, *, scheduler=HeapScheduler, trace: bool = False):
    sim = model.build(registry, scheduler=scheduler, trace=trace)
    doc = model.document
    nodes, metadata = doc["components"], doc["metadata"]
    scopes, options = _selection(nodes, metadata)
    types = {spec["type"] for spec in nodes.values()}
    if types <= pipeline_components().keys():
        report, result = run_staging(model, sim)
        if "analysis" not in metadata and len(set(scopes.values())) == 1:
            return {
                "report": report,
                "result": result,
                "scopes": scopes,
                "trace": tuple(sim.trace),
                "progress": dict(sim.progress),
            }
    else:
        result = sim.run()
        if result.reason != "Completed":
            raise RuntimeError(f"{result.reason}: {result.waiting}")
        report = {
            "sha256": model.sha256,
            "metadata": metadata,
            "simulation_end_ns": result.now,
        }

    actor_reports = {}
    for actor, spec in nodes.items():
        state = result.states[actor]
        finish = registry[spec["type"]].finish
        if finish is not None:
            actor_reports[actor] = finish(state, spec.get("params", {}))
        elif state:
            raise RuntimeError(f"{actor} has unfinished work")

    report["actor_reports"] = actor_reports
    report["global"] = _totals(summarize(result.spans, **options))
    report["by_scope"] = {
        name: _totals(summary)
        for name, summary in summarize_by_scope(result.spans, scopes, **options).items()
    }
    return {
        "report": report,
        "result": result,
        "scopes": scopes,
        "trace": tuple(sim.trace),
        "progress": dict(sim.progress),
    }
