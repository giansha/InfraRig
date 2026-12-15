"""Policy substitution and scoring for the built-in staging graph."""

from fractions import Fraction

from infragym.analysis import summarize
from infragym.assembly import Model
from infragym.components import AdmissionState
from infragym.core.events import Message, Result
from infragym.core.kernel import Simulation
from infragym.core.schedulers import HeapScheduler

from .registry import components


def with_policy(model: Model, policy: str) -> Model:
    """Return a snapshot with the chosen selector on every built-in queue."""
    data = model.document
    if not isinstance(data, dict) or not isinstance(data.get("components"), dict):
        raise ValueError("expected a graph with components")
    for spec in data["components"].values():
        if not isinstance(spec, dict) or not isinstance(spec.get("params", {}), dict):
            raise ValueError("invalid component declaration")
        if spec.get("type") == "admission@1":
            spec.setdefault("params", {})["policy"] = policy
    return Model(data)


def replay(model: Model, *, scheduler=HeapScheduler, policies=None) -> dict:
    """Run the bundled graph vocabulary and check that every admission was returned."""
    sim = model.build(components(policies=policies), scheduler=scheduler)
    report, _ = run_staging(model, sim)
    return report


def run_staging(model: Model, sim: Simulation) -> tuple[dict, Result]:
    """Preserve the staging report and expose its trace for optional scoped analysis."""
    doc = model.document
    arrivals = {}
    for item in doc["inputs"]:
        name = item["payload"][0]
        if name in arrivals or name in doc["components"]:
            raise ValueError(f"job needs a distinct identity: {name!r}")
        arrivals[name] = Fraction(item["at_ns"])
    if not arrivals:
        raise ValueError("expected at least one arrival")

    result = sim.run()
    if result.reason != "Completed":
        raise RuntimeError(f"{result.reason}: {result.waiting}")
    completed = {}
    for state in result.states.values():
        if isinstance(state, AdmissionState):
            if state.active or state.pending:
                raise RuntimeError("queue did not drain")
            completed.update(state.completed)
        elif state:
            raise RuntimeError("component has unfinished work")
    if completed.keys() != arrivals.keys() or any(result.capacity[1:]):
        raise RuntimeError("missing credit or unreleased resource")
    dispatch = [
        event.payload[0]
        for _, _, _, event in result.deliveries
        if isinstance(event, Message) and event.port == "dispatch"
    ]
    latency = {name: end - arrivals[name] for name, end in completed.items()}
    report = {
        "sha256": model.sha256,
        "metadata": doc["metadata"],
        "dispatch": dispatch,
        "completed_ns": completed,
        "latency_ns": latency,
        "mean_latency_ns": sum(latency.values()) / len(latency),
        "finish_ns": max(completed.values()),
        "simulation_end_ns": result.now,
        **summarize(result.spans),
    }
    return report, result
