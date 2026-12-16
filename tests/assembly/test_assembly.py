"""A two-node user-defined graph exercises the generic front end without the pipeline."""

from dataclasses import replace

import pytest

import infrarig as g


@pytest.fixture
def graph():
    return {
        "version": 1,
        "metadata": {"name": "example", "evidence": "synthetic"},
        "resources": {"mem": {"kind": "pool", "unit": "slot", "capacity": 2}},
        "costs": {"step": ["copy", "work"]},
        "components": {
            "one": {"type": "send@1", "scope": "step", "bind": {"buf": "mem"}},
            "two": {"type": "read@1", "scope": "step", "bind": {"cache": "mem"}},
        },
        "links": [["one.out", "two.inbox"]],
        "inputs": [{"at_ns": 1, "to": "one.start", "payload": [10]}],
    }


def kinds():
    from infrarig.assembly import ComponentType, Port

    def sender(bind):
        def react(state, event, view):
            if isinstance(event, g.Message):
                return event.payload, (
                    g.Acquire(("demo", 1), (g.Allocate(bind.resources["buf"]),)),
                )
            (ref,) = event.allocations
            return None, (g.Emit("out", (ref, *state), 2),)

        return react

    def reader(bind):
        def react(s, event, view):
            ref, value = event.payload
            return (event.port, event.source, value, view.object(ref).owner), ()

        return react

    return {
        "send@1": ComponentType(
            sender,
            inputs={"start": Port("start", "B", external=True)},
            outputs={"out": Port("data", "B", ref="buf")},
            requires={"buf": ("pool", "slot")},
            costs=("copy",),
        ),
        "read@1": ComponentType(
            reader,
            inputs={"inbox": Port("data", "B", ref="cache")},
            outputs={},
            requires={"cache": ("pool", "slot")},
            costs=("work",),
        ),
    }


def test_save_reload_preserves_identity_and_renamed_ports(graph, tmp_path):
    from infrarig.assembly import Model

    path = tmp_path / "model.json"
    model = Model(graph)
    model.save(path)
    first = model.build(kinds()).run()
    assert first.states["two"] == ("inbox", "one", 10, "one")
    assert first.now == 3
    other = Model.load(path)
    assert other.sha256 == model.sha256
    assert other.build(kinds()).run() == first
    graph["inputs"][0]["payload"][0] = 12
    assert Model(graph).sha256 != model.sha256


@pytest.mark.parametrize(
    "problem",
    [
        "schema",
        "unit",
        "identity",
        "pool",
        "output",
        "input",
        "unbound",
        "duplicate",
        "missing",
        "unknown",
        "orphan",
        "external",
        "time",
        "keyword",
        "version",
        "direction",
    ],
)
def test_reject_bad_graphs_before_running(graph, problem):
    from infrarig.assembly import Model, Port

    registry = kinds()
    if problem in ("schema", "unit"):
        port = Port(
            "wrong" if problem == "schema" else "data",
            "wrong" if problem == "unit" else "B",
            ref="cache",
        )
        registry["read@1"] = replace(registry["read@1"], inputs={"inbox": port})
    elif problem == "identity":
        graph["resources"]["other"] = dict(graph["resources"]["mem"])
        graph["components"]["two"]["bind"]["cache"] = "other"
    elif problem == "pool":
        graph["resources"]["mem"]["unit"] = "bytes"
    elif problem == "output":
        graph["links"][0][0] = "one.start"
    elif problem == "input":
        graph["links"][0][1] = "two.bad"
    elif problem == "unbound":
        graph["components"]["one"]["bind"] = {}
    elif problem == "duplicate":
        registry["send@1"] = replace(registry["send@1"], costs=("copy", "work"))
    elif problem == "missing":
        graph["costs"]["step"].append("hidden")
    elif problem == "unknown":
        graph["components"]["one"]["type"] = "not.installed@9"
    elif problem == "orphan":
        graph["links"] = []
    elif problem == "external":
        graph["inputs"][0]["to"] = "two.inbox"
    elif problem == "time":
        graph["inputs"][0]["at_ns"] = -1
    elif problem == "keyword":
        graph["components"]["one"]["param"] = {}
    elif problem == "version":
        graph["version"] = 2
    elif problem == "direction":
        graph["links"].append(graph["links"][0])
    with pytest.raises(ValueError):
        Model(graph).build(registry)


def test_duplicate_physical_resource_names_do_not_silently_replace_each_other(tmp_path):
    from infrarig.assembly import Model

    path = tmp_path / "bad.json"
    path.write_text('{"resources":{"shared":3,"shared":8}}', encoding="utf8")
    with pytest.raises(ValueError, match="shared"):
        Model.load(path)


def test_invalid_assembled_graph_never_calls_component_factories(graph):
    from infrarig.assembly import Model

    registry = kinds()

    def must_not_run(_):
        raise AssertionError("factory called before static validation")

    registry["send@1"] = replace(registry["send@1"], factory=must_not_run)
    graph["links"][0][1] = "two.typo"
    with pytest.raises(ValueError, match="two.typo"):
        Model(graph).build(registry)


def test_references_are_checked_at_delivery_even_when_static_contract_matches(graph):
    from infrarig.assembly import Model

    registry = kinds()

    def mismatch(ctx):
        return lambda state, event, view: (state, (g.Emit("out", (g.ObjectRef("wrong", 0, 1), 2)),))

    registry["send@1"] = replace(registry["send@1"], factory=mismatch)
    with pytest.raises(ValueError, match="mem"):
        Model(graph).build(registry).run()


def test_explicit_fanout_delivers_the_same_object_to_two_readers(graph):
    from infrarig.assembly import Model, Port

    registry = kinds()
    graph["components"]["three"] = dict(graph["components"]["two"], type="observe@1")
    graph["links"].append(["one.out", "three.inbox"])
    registry["observe@1"] = replace(registry["read@1"], costs=())
    with pytest.raises(ValueError):
        Model(graph).build(registry)
    registry["send@1"] = replace(
        registry["send@1"], outputs={"out": Port("data", "B", ref="buf", fanout=True)}
    )
    result = Model(graph).build(registry).run()
    assert result.states["two"] == result.states["three"] == ("inbox", "one", 10, "one")
    assert len(result.capacity[1]) == 1


def test_opt_in_fanin_identifies_workers_and_preserves_same_time_order(graph):
    from infrarig.assembly import ComponentType, Model, Port

    def worker(ctx):
        return lambda s, e, v: (s, (g.Emit("out", e.payload),))

    def sink(ctx):
        assert ctx.sources == {"done": ("z", "a")}

        def receive(state, event, view):
            entry = event.port, event.source, event.payload
            return (*state, entry) if state else (entry,), ()

        return receive

    port = Port("result", "ns")
    registry = {
        "worker": ComponentType(
            worker, {"go": replace(port, external=True)}, {"out": replace(port, fanout=True)}
        ),
        "sink": ComponentType(sink, {"done": port}, {}),
    }
    graph.update(
        costs={"step": []},
        components={
            name: {"type": "sink" if name == "sink" else "worker", "scope": "step"}
            for name in ("z", "a", "sink")
        },
        links=[["z.out", "sink.done"], ["a.out", "sink.done"]],
        inputs=[
            {"at_ns": 1, "to": f"{name}.go", "payload": n} for n, name in enumerate(("z", "a"))
        ],
    )
    with pytest.raises(ValueError):
        Model(graph).build(registry)
    registry["sink"] = replace(registry["sink"], inputs={"done": replace(port, fanin=True)})
    result = Model(graph).build(registry).run()
    assert result.states["sink"] == (("done", "a", 1), ("done", "z", 0))
    graph["inputs"].reverse()
    assert Model(graph).build(registry).run() == result
    graph["links"].append(["z.out", "sink.done", 7])  # Duplicate even with fanin and fanout.
    with pytest.raises(ValueError):
        Model(graph).build(registry)


def test_fanout_link_delays_add_to_emit_delay_per_destination(graph):
    from fractions import Fraction

    from infrarig.assembly import Model

    registry = kinds()
    sender = registry["send@1"]
    registry["send@1"] = replace(
        sender, outputs={"out": replace(sender.outputs["out"], fanout=True)}
    )
    graph["components"]["three"] = dict(graph["components"]["two"], type="observe@1")
    registry["observe@1"] = replace(registry["read@1"], costs=())
    graph["inputs"][0]["at_ns"] = "1/3"
    graph["links"] = [["one.out", "two.inbox", 2], ["one.out", "three.inbox", "1/6"]]
    result = Model(graph).build(registry).run()
    assert [(actor, t) for t, _, actor, e in result.deliveries if actor != "one"] == [
        ("three", Fraction(5, 2)),
        ("two", Fraction(13, 3)),
    ]


@pytest.fixture
def telemetry(graph):
    graph["components"]["one"]["sources"] = ["node"]
    graph["snapshots"] = [
        {
            "source_id": "node",
            "source_epoch": 0,
            "key": "load",
            "version": 1,
            "sampled_at": "1/3",
            "delivered_at": "2/3",
            "value": [7, [2, 3]],
        }
    ]
    return graph


def test_snapshot_replay_and_explicit_rate_control(telemetry, tmp_path):
    from fractions import Fraction

    from infrarig.assembly import ComponentType, Model, Port

    def react(state, event, view):
        if isinstance(event, g.Finished):
            return (*state, view.now), ()
        sample = view.read("node", "load")
        if sample is None:
            return (None,), ()
        return (*state, sample.value), (
            g.SetCapacity("uplink", sample.value[0]),
            g.Start("tx", g.Flow(7, (("uplink", 1),))),
        )

    telemetry.update(
        costs={"step": []},
        components={
            "one": dict(
                telemetry["components"]["one"],
                type="probe",
                controls=["uplink"],
                bind={"link": "uplink"},
            )
        },
        resources={"uplink": {"kind": "flow", "unit": "B/ns", "capacity": 0}},
        links=[],
        inputs=[{"at_ns": t, "to": "one.poll", "payload": None} for t in ("1/2", "2/3")],
    )
    registry = {
        "probe": ComponentType(
            lambda ctx: react,
            {"poll": Port("poll", "id", external=True)},
            {},
            requires={"link": ("flow", "B/ns")},
        )
    }
    model = Model(telemetry)
    path = tmp_path / "telemetry.json"
    model.save(path)
    result = Model.load(path).build(registry).run()
    assert result.states["one"] == (None, (7, (2, 3)), Fraction(5, 3))
    assert result == model.build(registry).run()
    del telemetry["components"]["one"]["controls"]
    with pytest.raises(ValueError):
        Model(telemetry).build(registry).run()


@pytest.mark.parametrize(
    "field, bad",
    [
        ("sources", "node"),
        ("sources", ["node", "node"]),
        ("sources", ["node", 3]),
        ("sources", ["node", " "]),
        ("controls", "uplink"),
        ("controls", ["uplink"]),
        ("controls", ["mem"]),
        ("source_id", "undeclared"),
        ("source_epoch", True),
        ("key", ""),
        ("version", -1),
        ("sampled_at", 1),
        ("delivered_at", 0.5),
        ("sampled_at", "1/0"),
        ("value", {"nested": 1}),
    ],
)
def test_graph_rejects_invalid_access_or_snapshot_before_factories(telemetry, field, bad):
    from infrarig.assembly import Model

    registry = kinds()
    registry["send@1"] = replace(registry["send@1"], factory=lambda _: pytest.fail("late check"))
    telemetry["resources"]["uplink"] = {"kind": "flow", "unit": "B/ns", "capacity": 1}
    target = (
        telemetry["components"]["one"]
        if field in ("sources", "controls")
        else telemetry["snapshots"][0]
    )
    target[field] = bad
    with pytest.raises(ValueError):
        Model(telemetry).build(registry)


@pytest.mark.parametrize("bad", [True, -1, 0.5, "-1/2", "1/0", "bad"])
def test_invalid_link_delay_and_input_time(graph, bad):
    from infrarig.assembly import Model

    graph["links"][0].append(bad)
    with pytest.raises(ValueError):
        Model(graph).build(kinds())
    graph["links"][0].pop()
    graph["inputs"][0]["at_ns"] = bad
    with pytest.raises(ValueError):
        Model(graph).build(kinds())
