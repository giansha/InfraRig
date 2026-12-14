"""Versioned JSON graphs compiled to the existing simulation API.

Components are explicitly registered Python factories. A manifest contains only
values, never an executable object, import path, or serialized Python state.
"""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from pathlib import Path

from .capacity import ObjectRef
from .events import Message, Snapshot
from .kernel import Simulation


@dataclass(frozen=True)
class Port:
    schema: str
    unit: str
    ref: str | None = None  # Local role of the pool backing an object reference
    external: bool = False
    fanout: bool = False
    validate: Callable | None = None
    fanin: bool = False


@dataclass(frozen=True)
class Binding:
    actor: str
    params: dict
    resources: dict[str, str]
    sources: dict[str, tuple[str, ...]]
    targets: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class ComponentType:
    factory: Callable[[Binding], Callable]
    inputs: Mapping[str, Port]
    outputs: Mapping[str, Port]
    requires: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    costs: tuple[str, ...] = ()


def _unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"duplicate JSON key {key!r}")
        data[key] = value
    return data


def _fields(obj, required, optional=(), *, where):
    if not isinstance(obj, dict):
        raise ValueError(f"{where}: expected an object")
    missing = set(required) - obj.keys()
    extra = obj.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"{where}: missing {sorted(missing)}, unexpected {sorted(extra)}")


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _time_ns(value):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]+/[0-9]+", value):
        try:
            return Fraction(value)
        except ZeroDivisionError as exc:
            raise ValueError("zero denominator in time") from exc
    raise ValueError(f"expected nonnegative ns as integer or p/q, got {value!r}")


def _payload(value):
    if isinstance(value, list):
        return tuple(_payload(item) for item in value)
    if isinstance(value, dict):
        raise ValueError("input payloads must be scalars or arrays")
    return value


def _check_value(port, payload, resources):
    if port.validate:
        port.validate(payload)
    if port.ref:
        parts = payload if isinstance(payload, tuple) else (payload,)
        refs = [item for item in parts if isinstance(item, ObjectRef)]
        if not refs or any(ref.pool != resources[port.ref] for ref in refs):
            raise ValueError(f"{port.schema} must carry a reference to {resources[port.ref]}")


def _receiver(callback, kind, resources, routes):
    def react(state, event, view):
        if isinstance(event, Message) and event.source is not None:
            name = routes[event.source, event.port]
            _check_value(kind.inputs[name], event.payload, resources)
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
        _fields(
            data,
            ("version", "metadata", "resources", "costs", "components", "links", "inputs"),
            ("snapshots",),
            where="model",
        )
        if type(data["version"]) is not int or data["version"] != 1:
            raise ValueError("unsupported graph version")
        for key in ("metadata", "resources", "costs", "components"):
            if not isinstance(data[key], dict):
                raise ValueError(f"{key} must be an object")
        if (
            not data["components"]
            or not isinstance(data["inputs"], list)
            or not isinstance(data["links"], list)
        ):
            raise ValueError("expected components and ordered input and link arrays")

        pools, flows = {}, {}
        for name, spec in data["resources"].items():
            _fields(spec, ("kind", "unit", "capacity"), where=name)
            n = spec["capacity"]
            if not _name(name) or not _name(spec["unit"]) or spec["kind"] not in ("pool", "flow"):
                raise ValueError(f"invalid resource {name!r}")
            if spec["kind"] == "flow" and isinstance(n, str):
                try:
                    n = Fraction(n)
                except (ValueError, ZeroDivisionError) as exc:
                    raise ValueError(f"{name}: invalid exact flow rate") from exc
            if type(n) not in (int, Fraction) or n < 0:
                raise ValueError(
                    f"{name}: expected nonnegative integer capacity or exact flow rate"
                )
            (pools if spec["kind"] == "pool" else flows)[name] = n

        kinds = _components(data, registry)
        routes, sources, targets = _links(data, kinds)
        inputs = _inputs(data, kinds)
        snapshots = _snapshots(data)
        sim = Simulation(pools=pools, flows=flows, **options)
        for actor, kind in kinds.items():
            spec = data["components"][actor]
            bound = spec.get("bind", {})
            ctx = Binding(
                actor,
                spec.get("params", {}),
                bound,
                {k: tuple(v) for k, v in sources[actor].items()},
                {k: tuple(v) for k, v in targets[actor].items()},
            )
            callback = kind.factory(ctx)
            if not callable(callback):
                raise ValueError(f"{actor}: factory must return a reaction function")
            ids = set(bound.values())
            sim.component(
                actor,
                _receiver(callback, kind, bound, routes[actor]),
                pools=ids & pools.keys(),
                flows=ids & flows.keys(),
                sources=spec.get("sources", ()),
                controls=spec.get("controls", ()),
            )
        for actor, ports in targets.items():
            for port, delays in ports.items():
                sim.connect(actor, port, *delays, delays=delays)
        for snapshot in snapshots:
            sim.observe(snapshot)
        for at, actor, port, payload in inputs:
            sim.send(at, actor, payload, port)
        return sim


def _components(data, registry):
    kinds, charged = {}, {}
    expected = set()
    for scope, items in data["costs"].items():
        if (
            not _name(scope)
            or not isinstance(items, list)
            or not all(map(_name, items))
            or len(items) != len(set(items))
        ):
            raise ValueError(f"invalid cost scope {scope!r}")
        expected.update((scope, item) for item in items)

    for actor, spec in data["components"].items():
        _fields(spec, ("type", "scope"), ("bind", "params", "sources", "controls"), where=actor)
        if (
            not _name(actor)
            or "." in actor
            or ":" in actor
            or not _name(spec["type"])
            or spec["type"] not in registry
        ):
            raise ValueError(f"invalid actor or unregistered component {actor!r}: {spec['type']!r}")
        kind = kinds[actor] = registry[spec["type"]]
        scope = spec["scope"]
        if (
            not _name(scope)
            or scope not in data["costs"]
            or not isinstance(spec.get("params", {}), dict)
        ):
            raise ValueError(f"{actor}: invalid scope or parameters")
        for cost in kind.costs:
            key = scope, cost
            if key in charged:
                raise ValueError(f"duplicate cost {key}: {charged[key]} and {actor}")
            charged[key] = actor
        bindings = spec.get("bind", {})
        _fields(bindings, kind.requires, where=f"{actor}.bind")
        for role, name in bindings.items():
            resource = data["resources"].get(name) if _name(name) else None
            if not resource or (resource["kind"], resource["unit"]) != kind.requires[role]:
                raise ValueError(f"{actor}.{role}: expected {kind.requires[role]}, got {name!r}")
        for field_name in ("sources", "controls"):
            names = spec.get(field_name, [])
            if (
                not isinstance(names, list)
                or not all(map(_name, names))
                or len(names) != len(set(names))
            ):
                raise ValueError(f"{actor}.{field_name}: expected an array of unique names")
        for name in spec.get("controls", ()):
            if name not in bindings.values() or data["resources"][name]["kind"] != "flow":
                raise ValueError(f"{actor}: control requires a bound flow resource {name!r}")
        for port in (*kind.inputs.values(), *kind.outputs.values()):
            if port.ref and kind.requires.get(port.ref, (None,))[0] != "pool":
                raise ValueError(f"{actor}: unknown object role {port.ref}")
        if any(p.fanout or (p.fanin and p.external) for p in kind.inputs.values()) or any(
            p.external or p.fanin for p in kind.outputs.values()
        ):
            raise ValueError(f"{actor}: invalid input or output port direction")
    if charged.keys() != expected:
        raise ValueError(
            f"cost coverage: missing {sorted(expected - charged.keys())}, "
            f"unexpected {sorted(charged.keys() - expected)}"
        )
    return kinds


def _endpoint(value, kinds, direction):
    if isinstance(value, str) and value.count(".") == 1:
        actor, name = value.split(".")
        if actor in kinds and name in getattr(kinds[actor], direction):
            return actor, name, getattr(kinds[actor], direction)[name]
    raise ValueError(f"unknown {direction} endpoint {value!r}")


def _links(data, kinds):
    routes = defaultdict(dict)
    sources = defaultdict(lambda: defaultdict(list))
    targets = defaultdict(lambda: defaultdict(dict))
    for link in data["links"]:
        if not isinstance(link, list) or len(link) not in (2, 3):
            raise ValueError("expected [source.output, target.input, optional_delay_ns]")
        delay = _time_ns(link[2]) if len(link) == 3 else 0
        a, out, src = _endpoint(link[0], kinds, "outputs")
        b, inp, dst = _endpoint(link[1], kinds, "inputs")
        if (
            dst.external
            or (inp in sources[b] and not dst.fanin)
            or (a, out) in routes[b]
            or (targets[a][out] and not src.fanout)
        ):
            raise ValueError(f"duplicate or forbidden connection {link}")
        if (src.schema, src.unit) != (dst.schema, dst.unit):
            raise ValueError(f"incompatible schema or units at {link}")
        left = data["components"][a].get("bind", {}).get(src.ref)
        right = data["components"][b].get("bind", {}).get(dst.ref)
        if left != right:
            raise ValueError(f"object identity mismatch at {link}: {left} vs {right}")
        targets[a][out][b] = delay
        routes[b][a, out] = inp
        sources[b][inp].append(a)
    for actor, kind in kinds.items():
        for name, port in kind.inputs.items():
            if not port.external and name not in sources[actor]:
                raise ValueError(f"unbound input {actor}.{name}")
        for name in kind.outputs:
            if name not in targets[actor]:
                raise ValueError(f"unbound output {actor}.{name}")
    return routes, sources, targets


def _inputs(data, kinds):
    inputs = []
    for index, item in enumerate(data["inputs"]):
        _fields(item, ("at_ns", "to", "payload"), where=f"input {index}")
        actor, name, port = _endpoint(item["to"], kinds, "inputs")
        at = _time_ns(item["at_ns"])
        if not port.external:
            raise ValueError(f"invalid external input {index}: {item['to']}")
        payload = _payload(item["payload"])
        _check_value(port, payload, data["components"][actor].get("bind", {}))
        inputs.append((at, actor, name, payload))
    return inputs


def _snapshots(data):
    items = data.get("snapshots", [])
    if not isinstance(items, list):
        raise ValueError("snapshots must be an array")
    sources = {src for spec in data["components"].values() for src in spec.get("sources", ())}
    snapshots = []
    for index, item in enumerate(items):
        _fields(
            item,
            ("source_id", "source_epoch", "key", "version", "sampled_at", "delivered_at", "value"),
            where=f"snapshot {index}",
        )
        sampled, delivered = _time_ns(item["sampled_at"]), _time_ns(item["delivered_at"])
        if (
            not _name(item["source_id"])
            or item["source_id"] not in sources
            or not _name(item["key"])
            or any(type(item[k]) is not int or item[k] < 0 for k in ("source_epoch", "version"))
            or sampled > delivered
        ):
            raise ValueError(f"invalid snapshot {index}")
        snapshots.append(
            Snapshot(
                item["source_id"],
                item["source_epoch"],
                item["key"],
                item["version"],
                sampled,
                delivered,
                _payload(item["value"]),
            )
        )
    return snapshots
