"""Replace the staging subgraph by an isolated-job estimate. No kernel changes."""

from fractions import Fraction
from pathlib import Path

from infrarig import Emit, Finished, Fixed, Message, Start
from infrarig.assembly import ComponentType, Model
from infrarig.pipeline import BUILTINS, components, replay, with_policy

EXAMPLE = Path(__file__).with_name("staging.json")


def isolated_worker(ctx):
    """Assume every admitted job gets a private link and compute engine."""
    rate = Fraction(ctx.params["bytes_per_ns"])
    visibility = ctx.params["visibility_ns"]

    def react(state, event, view):
        if isinstance(event, Message):
            job, prep, size, compute = event.payload
            duration = prep + Fraction(size, rate) + visibility + compute
            name = f"{view.actor}:{job}:isolated"
            return state, (Start(name, Fixed(duration), correlation_ids=(job,)),)
        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            return state, (Emit("credit", event.activity_id.split(":")[1]),)
        raise RuntimeError(event)

    return react


def expand_registry():
    registry = components()
    queue = registry["admission@1"]
    registry["isolated@1"] = ComponentType(
        isolated_worker,
        inputs={"dispatch": queue.outputs["dispatch"]},
        outputs={"credit": queue.inputs["credit"]},
        costs=("prepare", "transfer", "compute"),
    )
    return registry


def isolated_model(model):
    """Fold the specific stage + gpu pair from staging.json, retaining queue and inputs."""
    doc = model.document
    nodes = doc["components"]
    stage = nodes.pop("stage")
    nodes.pop("gpu")
    link = doc["resources"][stage["bind"]["link"]]
    nodes["worker"] = {
        "type": "isolated@1",
        "scope": stage["scope"],
        "params": {
            "bytes_per_ns": link["capacity"],
            "visibility_ns": stage.get("params", {}).get("visibility_ns", 0),
        },
    }
    doc["resources"] = {}
    doc["links"] = [["queue.dispatch", "worker.dispatch"], ["worker.credit", "queue.credit"]]
    doc["metadata"]["assumptions"] = ["Each admitted job runs in isolation"]
    return Model(doc)


def compare(model):
    rows = {}
    for policy in BUILTINS:
        detailed = with_policy(model, policy)
        result = isolated_model(detailed).build(expand_registry()).run()
        queue = result.states["queue"]
        if result.reason != "Completed" or queue.active or queue.pending:
            raise RuntimeError("coarse model failed to drain")
        rows[policy] = {
            "isolated": dict(queue.completed),
            "shared": replay(detailed)["completed_ns"],
        }
    return rows


if __name__ == "__main__":
    rows = compare(Model.load(EXAMPLE))
    for variant in ("isolated", "shared"):
        times = {policy: max(row[variant].values()) / 1_000_000 for policy, row in rows.items()}
        print(
            variant,
            *(f"{p}={ms} ms" for p, ms in times.items()),
            "winner=",
            min(times, key=times.get),
        )
