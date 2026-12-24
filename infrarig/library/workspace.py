"""Python construction only. Compilation produces the ordinary assembly document."""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from functools import wraps
from typing import Callable

from infrarig.assembly import Model

from .catalog import components
from .runner import _run


@dataclass(frozen=True)
class Resource:
    owner: object
    name: str


@dataclass(frozen=True)
class Endpoint:
    owner: object
    name: str


@dataclass(frozen=True)
class Actor:
    owner: object
    name: str

    def __getitem__(self, port: str) -> Endpoint:
        return Endpoint(self.owner, f"{self.name}.{port}")


@dataclass(frozen=True)
class Block:
    """An unmounted component declaration. Use the same value in several instances."""

    kind: str
    params: dict = field(default_factory=dict)
    bind: dict[str, Resource] = field(default_factory=dict)
    controls: tuple[Resource, ...] = ()
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Group:
    build: Callable
    name: str = ""


def _exposed(value):
    """Extract JSON-safe boundary handle names returned by a @subsystem function."""
    if isinstance(value, (Endpoint, Resource, Actor)):
        return value.name
    if isinstance(value, dict):
        items = {str(k): v for k, raw in value.items() if (v := _exposed(raw)) is not None}
        return items or None
    if isinstance(value, (list, tuple)):
        items = [v for raw in value if (v := _exposed(raw)) is not None]
        return items or None
    if is_dataclass(value) and not isinstance(value, type):
        items = {
            f.name: v for f in fields(value) if (v := _exposed(getattr(value, f.name))) is not None
        }
        return items or None
    return None


def subsystem(fn):
    """Package a local wiring function. No global registration or import-time execution."""

    @wraps(fn)
    def make(*args, **kwargs):
        return _Group(lambda child: fn(child, *args, **kwargs), fn.__name__)

    return make


class Workspace:
    """An explicit composition context. Names are local, resources can cross scopes."""

    def __init__(self, *, metadata=None, stages=None, overlap=None, extra=None):
        self._owner = object()
        self._prefix = ""
        self._types = components()
        if extra:
            if self._types.keys() & extra.keys():
                raise ValueError("cannot override a standard block")
            self._types.update(extra)
        self._names = set()
        meta = deepcopy(metadata or {})
        if "analysis" in meta:
            raise ValueError("set stages, overlap and scopes through the workspace")
        if "hierarchy" in meta:
            raise ValueError("hierarchy is populated by mounted subsystems")
        analysis = {"scopes": {}}
        if stages is not None:
            analysis["stages"] = stages
        if overlap is not None:
            analysis["overlap"] = overlap
        meta["analysis"] = analysis
        self._doc = dict(
            version=1, metadata=meta, resources={}, costs={}, components={}, links=[], inputs=[]
        )

    def _name(self, local):
        if not isinstance(local, str) or not local.strip() or any(c in local for c in ".:/"):
            raise ValueError(f"invalid local name {local!r}")
        full = self._prefix + local
        if full in self._names:
            raise ValueError(f"duplicate name {full!r}")
        return full

    def _use(self, handle, expected):
        if not isinstance(handle, expected) or handle.owner is not self._owner:
            raise ValueError(f"expected {expected.__name__} in this workspace")
        return handle.name

    def _resource(self, name, kind, unit, capacity):
        key = self._name(name)
        self._names.add(key)
        self._doc["resources"][key] = dict(kind=kind, unit=unit, capacity=capacity)
        return Resource(self._owner, key)

    def flow(self, name, unit, capacity, *, sharing="shared", concurrency_curve=()):
        handle = self._resource(name, "flow", unit, capacity)
        if sharing != "shared" or concurrency_curve:
            entry = self._doc["resources"][handle.name]
            entry["sharing"] = sharing
            if concurrency_curve:
                entry["concurrency_curve"] = [
                    [int(k), eff if isinstance(eff, (int, str)) else str(eff)]
                    for k, eff in concurrency_curve
                ]
        return handle

    def pool(self, name, unit, capacity):
        return self._resource(name, "pool", unit, capacity)

    def add(self, name, template, *, scope=None, cost_scope=None):
        """Instantiate a block or a local subsystem and return its exposed handles."""
        key = self._name(name)
        if isinstance(template, _Group):
            if scope is not None or cost_scope is not None:
                raise ValueError("set analysis and cost scopes on the enclosed blocks")
            return self._mount(key, template)
        if not isinstance(template, Block) or template.kind not in self._types:
            raise ValueError(f"unregistered component for {key}")
        charged = cost_scope or key
        item = dict(
            type=template.kind,
            scope=charged,
            params=deepcopy(template.params),
            bind={k: self._use(v, Resource) for k, v in template.bind.items()},
        )
        if template.controls:
            item["controls"] = [self._use(v, Resource) for v in template.controls]
        if template.sources:
            item["sources"] = list(template.sources)
        self._names.add(key)
        self._doc["components"][key] = item
        self._doc["costs"].setdefault(charged, []).extend(self._types[template.kind].costs)
        self._doc["metadata"]["analysis"]["scopes"][key] = scope or key
        return Actor(self._owner, key)

    def _mount(self, key, template):
        # Build only the local delta. A failed template must not consume names
        # or append edges to its parent, even with nested instances.
        child = copy(self)
        child._prefix = key + "/"
        child._names = set()
        child._doc = dict(
            resources={},
            costs={},
            components={},
            links=[],
            inputs=[],
            metadata={"analysis": {"scopes": {}}, "hierarchy": {}},
        )
        result = template.build(child)
        parent = self._prefix[:-1] if self._prefix else None
        child_hier = child._doc["metadata"]["hierarchy"]
        prefix_len = len(key) + 1
        direct_components = sorted(
            name for name in child._doc["components"] if "/" not in name[prefix_len:]
        )
        direct_resources = sorted(
            name for name in child._doc["resources"] if "/" not in name[prefix_len:]
        )
        direct_subsystems = sorted(
            name for name, info in child_hier.items() if info["parent"] == key
        )
        entry = {
            "template": template.name,
            "parent": parent,
            "components": direct_components,
            "resources": direct_resources,
            "subsystems": direct_subsystems,
        }
        exposed = _exposed(result)
        if exposed is not None:
            entry["exposed"] = exposed

        self._names.add(key)
        self._names.update(child._names)
        for section in ("components", "resources"):
            self._doc[section].update(child._doc[section])
        for section in ("links", "inputs"):
            self._doc[section].extend(child._doc[section])
        for scope, costs in child._doc["costs"].items():
            self._doc["costs"].setdefault(scope, []).extend(costs)
        self._doc["metadata"]["analysis"]["scopes"].update(
            child._doc["metadata"]["analysis"]["scopes"]
        )
        hierarchy = self._doc["metadata"].setdefault("hierarchy", {})
        hierarchy[key] = entry
        hierarchy.update(child_hier)
        return result

    def connect(self, source, destination, *, delay_ns=0):
        pair = [self._use(source, Endpoint), self._use(destination, Endpoint)]
        if delay_ns != 0:
            pair.append(delay_ns)
        self._doc["links"].append(pair)

    def send(self, at_ns, destination, payload):
        self._doc["inputs"].append(
            dict(at_ns=at_ns, to=self._use(destination, Endpoint), payload=deepcopy(payload))
        )

    def observe(
        self,
        source_id,
        key,
        value,
        *,
        sampled_at,
        delivered_at,
        version=1,
        source_epoch=1,
    ):
        """Attach a delayed telemetry Snapshot to the compiled Schema v1 model."""
        self._doc.setdefault("snapshots", []).append(
            dict(
                source_id=source_id,
                source_epoch=source_epoch,
                key=key,
                version=version,
                sampled_at=sampled_at,
                delivered_at=delivered_at,
                value=deepcopy(value),
            )
        )

    def compile(self) -> Model:
        model = Model(self._doc)
        model.build(self._types)
        return model

    def run(self, **options):
        """Run with this workspace's trusted local types. JSON never imports user code."""
        return _run(Model(self._doc), self._types, **options)
