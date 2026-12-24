"""Immutable configuration snapshots and construction of validated simulations."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from infrarig.core.events import Message
from infrarig.core.kernel import Simulation

from .contracts import Binding, ComponentType
from .validation import check_value, validate


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _receiver(callback, kind, resources, routes):
    def react(state, event, view):
        if isinstance(event, Message) and event.source is not None:
            name = routes[event.source, event.port]
            check_value(kind.inputs[name], event.payload, resources)
            if name != event.port:
                event = replace(event, port=name)
        return callback(state, event, view)

    return react


class Model:
    """Immutable JSON snapshot. Edit a document copy and construct a new model."""

    def __init__(self, document):
        self._text = json.dumps(
            document, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        self.sha256 = hashlib.sha256(self._text.encode()).hexdigest()

    @property
    def document(self):
        return json.loads(self._text, object_pairs_hook=_unique)

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8-sig") as stream:
            return cls(json.load(stream, object_pairs_hook=_unique))

    def save(self, path):
        text = json.dumps(self.document, indent=2, ensure_ascii=False)
        Path(path).write_text(text + "\n", encoding="utf8")

    def build(self, registry: Mapping[str, ComponentType], **options) -> Simulation:
        """Check the entire graph before constructing any callbacks."""
        data = self.document

        plan = validate(data, registry)
        sim = Simulation(
            pools=plan.pools,
            flows=plan.flows,
            flow_policies=plan.flow_policies,
            **options,
        )
        for actor, kind in plan.kinds.items():
            spec = data["components"][actor]
            bound = spec.get("bind", {})
            ctx = Binding(
                actor,
                spec.get("params", {}),
                bound,
                {k: tuple(v) for k, v in plan.sources[actor].items()},
                {k: tuple(v) for k, v in plan.targets[actor].items()},
            )
            callback = kind.factory(ctx)
            if not callable(callback):
                raise ValueError(f"{actor}: factory must return a reaction function")
            ids = set(bound.values())
            sim.component(
                actor,
                _receiver(callback, kind, bound, plan.routes[actor]),
                pools=ids & plan.pools.keys(),
                flows=ids & plan.flows.keys(),
                sources=spec.get("sources", ()),
                controls=spec.get("controls", ()),
            )
        for actor, ports in plan.targets.items():
            for port, delays in ports.items():
                sim.connect(actor, port, *delays, delays=delays)
        for snapshot in plan.snapshots:
            sim.observe(snapshot)
        for at, actor, port, payload in plan.inputs:
            sim.send(at, actor, payload, port)
        return sim
