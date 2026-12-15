"""A subgraph may expose more contention without changing its external wiring."""

from dataclasses import replace
from fractions import Fraction

import pytest

import infragym as g


def _send(port):
    return lambda ctx: lambda state, event, view: (state, (g.Emit(port, event.payload),))


def _execute(ctx):
    def react(state, event, view):
        if isinstance(event, g.Finished):
            return None, (g.Emit("done", state),)
        if event.port == "limit":
            sample = view.read("monitor", "rate")
            return state, (g.SetCapacity(ctx.resources["sm"], sample.value),)
        demands = tuple((name, 1) for name in ctx.resources.values())
        return event.payload, (g.Start("execute", g.Flow(event.payload, demands)),)

    return react


@pytest.fixture
def scenario():
    work = g.Port("work@1", "B")
    # Separate validators on the same wire schema need not share Python identity.
    limit = g.Port("limit@1", "signal", external=True, validate=lambda payload: None)
    rate = ("flow", "B/ns")
    registry = {
        "source": g.ComponentType(
            _send("out"), {"go": replace(work, external=True)}, {"out": work}
        ),
        "card": g.ComponentType(
            _execute,
            {"run": work, "limit": limit},
            {"done": work},
            {"sm": rate},
            ("issue", "compute"),
        ),
        "issue": g.ComponentType(_send("send"), {"accept": work}, {"send": work}, costs=("issue",)),
        "op": g.ComponentType(
            _execute,
            {"work": work, "limit": replace(limit, validate=lambda p: None)},
            {"done": work},
            {"sm": rate, "memory": rate},
            ("compute",),
        ),
        "sink": g.ComponentType(
            lambda ctx: lambda s, e, v: ((v.now, e.payload), ()), {"receive": work}, {}
        ),
    }
    graph = {
        "version": 1,
        "metadata": {"analysis": {"scopes": {"card": "gpu0"}, "stages": ["compute"]}},
        "resources": {
            name: {"kind": "flow", "unit": "B/ns", "capacity": cap}
            for name, cap in (("core", 4), ("memory", 1), ("other", 1))
        },
        "components": {
            "source": {"type": "source", "scope": "step"},
            "card": {
                "type": "card",
                "scope": "step",
                "bind": {"sm": "core"},
                "controls": ["core"],
                "sources": ["monitor"],
            },
            "sink": {"type": "sink", "scope": "step"},
        },
        "costs": {"step": ["issue", "compute"]},
        "links": [["source.out", "card.run", 1], ["card.done", "sink.receive", 2]],
        "inputs": [
            {"at_ns": 0, "to": "source.go", "payload": 8},
            {"at_ns": 0, "to": "card.limit", "payload": None},
        ],
        "snapshots": [
            dict(
                source_id="monitor",
                source_epoch=1,
                key="rate",
                version=1,
                sampled_at=0,
                delivered_at=0,
                value=2,
            )
        ],
    }
    child = dict(
        components={
            "thread": {"type": "issue"},
            "stream": {
                "type": "op",
                "bind": {"sm": "core", "memory": "memory"},
                "sources": ["monitor"],
                "controls": ["core"],
            },
        },
        links=[["thread.send", "stream.work", "1/2"]],
        inputs={"run": "thread.accept", "limit": "stream.limit"},
        outputs={"done": "stream.done"},
        registry=registry,
    )
    return graph, child


@pytest.mark.parametrize("scheduler", [g.HeapScheduler, g.SimPyScheduler])
def test_expand_and_reexpand_preserve_permissions_delays_and_scope(scenario, tmp_path, scheduler):
    from infragym.assembly.subsystem import expand

    if scheduler is g.SimPyScheduler:
        pytest.importorskip("simpy")
    graph, child = scenario
    registry = child["registry"]
    parent = g.Model(graph)
    # The measured rate is 2 B/ns on the old resource. The refined model
    # adds 1/2 ns launch latency, then a tighter memory ceiling of 1 B/ns.
    assert parent.build(registry).run().states["sink"] == (7, 8)
    model = expand(parent, "card", **child)
    assert parent.document == graph and "scope" not in child["components"]["thread"]
    assert model.document["resources"] == graph["resources"]
    assert model.build(registry).run().states["sink"] == (Fraction(23, 2), 8)
    nested = expand(
        model,
        "card/stream",
        components={"op": child["components"]["stream"]},
        links=[],
        inputs={"work": "op.work", "limit": "op.limit"},
        outputs={"done": "op.done"},
        registry=registry,
    )
    assert nested.document["metadata"]["analysis"] == {
        "stages": ["compute"],
        "scopes": {"card/thread": "gpu0", "card/stream/op": "gpu0"},
    }
    path = tmp_path / "expanded.json"
    nested.save(path)
    replay = g.Model.load(path).build(registry, scheduler=scheduler, trace=True).run()
    assert replay.states["sink"] == (Fraction(23, 2), 8)
    assert replay == nested.build(registry).run()


def test_object_port_can_rename_the_role_but_not_switch_physical_pools(scenario):
    from infragym.assembly.subsystem import expand

    graph, child = scenario
    registry = child["registry"]
    for pool in ("local", "remote"):
        graph["resources"][pool] = {"kind": "pool", "unit": "slot", "capacity": 1}
    for node, role, spare in (("card", "src", "dst"), ("op", "read", "write")):
        kind = registry[node]
        registry[node] = replace(
            kind,
            inputs={**kind.inputs, "slot": g.Port("block", "id", ref=role, external=True)},
            requires={**kind.requires, role: ("pool", "slot"), spare: ("pool", "slot")},
        )
    graph["components"]["card"]["bind"].update(src="local", dst="remote")
    child["inputs"]["slot"] = "stream.slot"
    bindings = child["components"]["stream"]["bind"]
    bindings.update(read="local", write="remote")
    parent = g.Model(graph)
    expand(parent, "card", **child)
    # Both resources are still present. A set-of-bindings check alone would miss this.
    bindings.update(read="remote", write="local")
    with pytest.raises(ValueError, match="boundary"):
        expand(parent, "card", **child)


@pytest.mark.parametrize(
    "case",
    [
        "missing-input",
        "wrong-endpoint",
        "schema",
        "unit",
        "external",
        "fanin",
        "fanout",
        "cost-lost",
        "cost-doubled",
        "wrong-scope",
        "lost-resource",
        "undeclared-resource",
        "extra-control",
        "lost-control",
        "extra-source",
        "lost-source",
        "scope-collision",
        "name-collision",
        "hidden-input",
        "malformed-scopes",
        "escape",
    ],
)
def test_reject_boundary_changes(scenario, case):
    from infragym.assembly.subsystem import expand

    graph, child = scenario
    stream = child["components"]["stream"]
    registry = child["registry"]
    op = registry["op"]
    if case == "missing-input":
        del child["inputs"]["limit"]
    elif case == "wrong-endpoint":
        child["outputs"]["done"] = "thread.missing"
    elif case in {"schema", "unit", "external"}:
        change = {case: False if case == "external" else "incompatible"}
        port = replace(op.inputs["limit"], **change)
        registry["op"] = replace(op, inputs={**op.inputs, "limit": port})
    elif case == "fanin":
        issue = registry["issue"]
        registry["issue"] = replace(
            issue, inputs={"accept": replace(issue.inputs["accept"], fanin=True)}
        )
    elif case == "fanout":
        registry["op"] = replace(op, outputs={"done": replace(op.outputs["done"], fanout=True)})
    elif case.startswith("cost-"):
        registry["op"] = replace(op, costs=() if case == "cost-lost" else ("compute", "issue"))
    elif case == "wrong-scope":
        stream["scope"] = "other"
    elif case in {"lost-resource", "undeclared-resource"}:
        # Eliminate all control dependencies on the old ID to isolate resource identity.
        del stream["controls"], graph["components"]["card"]["controls"]
        stream["bind"]["sm"] = "other" if case == "lost-resource" else "missing"
    elif case == "scope-collision":
        graph["metadata"]["analysis"]["scopes"]["card/stream"] = "gpu1"
    elif case == "malformed-scopes":
        graph["metadata"]["analysis"]["scopes"] = []
    elif case == "hidden-input":
        registry["op"] = replace(op, inputs={**op.inputs, "extra": op.inputs["limit"]})
    elif case == "name-collision":
        graph["components"]["card/stream"] = dict(graph["components"]["source"], type="empty")
        registry["empty"] = g.ComponentType(_send("unused"), {}, {})
    elif case == "escape":
        child["links"][0][0] = "source.out"
    elif case == "extra-control":
        stream["controls"].append("memory")
    elif case == "lost-control":
        del stream["controls"]
    elif case == "extra-source":
        stream["sources"].append("spare")
    elif case == "lost-source":
        graph["snapshots"] = []
        del stream["sources"]
    with pytest.raises(ValueError):
        expand(g.Model(graph), "card", **child)
