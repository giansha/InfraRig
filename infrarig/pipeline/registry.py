"""Built-in graph types for bounded staging pipelines."""

from dataclasses import replace

from infrarig.assembly import Binding, ComponentType, Port
from infrarig.components.device.admission import admission, validate_job
from infrarig.components.device.stages import compute, staging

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
