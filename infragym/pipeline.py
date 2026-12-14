"""Built-in graph types and metrics for bounded staging pipelines."""

from dataclasses import replace
from fractions import Fraction

from .admission import AdmissionState, admission, validate_job
from .analysis import summarize
from .assembly import Binding, ComponentType, Model, Port
from .events import Message
from .schedulers import HeapScheduler
from .stages import compute, staging

_JOB = Port("job@1", "id,ns,B,ns", validate=validate_job)
_CREDIT = Port("credit@1", "id")
_HANDOFF = Port("handoff@1", "id,ref,version,ns", ref="slots")
_CONSUMED = Port("consumed@1", "id,ref", ref="slots")
_SLOT = ("pool", "slot")
BUILTINS = ("fifo", "shortest_compute")


def _params(ctx, allowed):
    extra = ctx.params.keys() - set(allowed)
    if extra:
        raise ValueError(f"{ctx.actor}: unexpected parameters {sorted(extra)}")


def _stage(ctx: Binding):
    _params(ctx, ("visibility_ns",))
    (consumer,) = ctx.targets["handoff"]
    if (consumer,) != ctx.sources["consumed"]:
        raise ValueError(f"{ctx.actor}: slot acknowledgements must come from the consumer")
    if ctx.targets["credit"] != ctx.sources["dispatch"]:
        raise ValueError(f"{ctx.actor}: return the credit to the dispatching queue")
    return staging(**ctx.resources, consumer=consumer, **ctx.params)


def _compute(ctx: Binding):
    _params(ctx, ())
    return compute(engines=ctx.resources["engines"])


def components(*, policies=None) -> dict[str, ComponentType]:
    """A fresh, explicit registry. No code is loaded from the model document."""
    selectors = dict(policies or {})
    if any(name in BUILTINS or not callable(fn) for name, fn in selectors.items()):
        raise ValueError("custom selectors must be callables with distinct policy names")

    def gate(ctx: Binding):
        _params(ctx, ("window", "policy"))
        policy = ctx.params.get("policy", "fifo")
        if not isinstance(policy, str):
            raise ValueError(f"{ctx.actor}: expected a policy name")
        return admission(window=ctx.params.get("window"), policy=selectors.get(policy, policy))

    return {
        "admission@1": ComponentType(
            gate,
            inputs={"arrive": replace(_JOB, external=True), "credit": _CREDIT},
            outputs={"dispatch": _JOB},
        ),
        "staging@1": ComponentType(
            _stage,
            inputs={"dispatch": _JOB, "consumed": _CONSUMED},
            outputs={"handoff": _HANDOFF, "credit": _CREDIT},
            requires={"slots": _SLOT, "link": ("flow", "B/ns")},
            costs=("prepare", "transfer"),
        ),
        "compute@1": ComponentType(
            _compute,
            inputs={"handoff": _HANDOFF},
            outputs={"consumed": _CONSUMED},
            requires={"slots": _SLOT, "engines": ("pool", "engine")},
            costs=("compute",),
        ),
    }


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
    return {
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
