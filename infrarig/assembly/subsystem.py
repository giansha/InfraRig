"""Compile a named subsystem into an ordinary, independently replayable graph."""

from collections.abc import Mapping

from .model import Model
from .validation import _components, _endpoint, validate


def _contract(port, spec):
    # Local pool role names can change. The physical pool of a reference cannot.
    pool = spec["bind"][port.ref] if port.ref else None
    return port.schema, port.unit, pool, port.external, port.fanin, port.fanout


def _boundary(parent, ports, mapping, direction, children, kinds):
    if not isinstance(mapping, Mapping) or mapping.keys() != ports.keys():
        raise ValueError(f"expected exactly the parent {direction}")
    seen = set()
    for name, endpoint in mapping.items():
        child, _, port = _endpoint(endpoint, kinds, direction)
        if endpoint in seen or _contract(ports[name], parent) != _contract(port, children[child]):
            raise ValueError(f"incompatible or aliased {direction} boundary at {name}")
        seen.add(endpoint)
    if direction == "inputs":
        for child, kind in kinds.items():
            for name, port in kind.inputs.items():
                if port.external and f"{child}.{name}" not in seen:
                    raise ValueError(f"undeclared external input {child}.{name}")


def expand(model: Model, actor: str, *, components, links, inputs, outputs, registry) -> Model:
    """Replace one actor with a local graph, preserving its public contracts.

    Map every old port name to a local 'child.port'. Child bindings name existing
    physical resources. Distribute the parent's sources and controls explicitly
    and let every child inherit its cost scope. Prefixes are retained on nested
    expansion. Components observe the new physical actor names on delivery.
    """
    data = model.document
    original = validate(data, registry).kinds
    if actor not in original or not isinstance(components, Mapping) or not components:
        raise ValueError("expected an existing actor and a nonempty subsystem")
    nodes = data["components"]
    parent = nodes.pop(actor)
    children = {}
    for name, spec in components.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or "/" in name
            or not isinstance(spec, Mapping)
            or f"{actor}/{name}" in nodes
        ):
            raise ValueError(f"invalid or conflicting subsystem actor {name!r}")
        if spec.get("scope", parent["scope"]) != parent["scope"]:
            raise ValueError("a subsystem must inherit its parent's cost scope")
        children[name] = nodes[f"{actor}/{name}"] = dict(spec, scope=parent["scope"])

    # Reuse the flat graph's checks on resource types, permissions and exact
    # cost coverage before instantiating any factories.
    expanded = _components(data, registry)
    kinds = {name: expanded[f"{actor}/{name}"] for name in children}
    used = {bound for child in children.values() for bound in child.get("bind", {}).values()}
    if not used.issuperset(parent.get("bind", {}).values()):
        raise ValueError("subsystem dropped a parent's physical resource")
    for field in ("sources", "controls"):
        granted = {key for child in children.values() for key in child.get(field, ())}
        if granted != set(parent.get(field, ())):
            raise ValueError(f"subsystem changed {field} permissions")
    _boundary(parent, original[actor].inputs, inputs, "inputs", children, kinds)
    _boundary(parent, original[actor].outputs, outputs, "outputs", children, kinds)

    def redirect(endpoint, mapping):
        owner, port = endpoint.split(".")
        return f"{actor}/{mapping[port]}" if owner == actor else endpoint

    for edge in data["links"]:
        edge[0] = redirect(edge[0], outputs)
        edge[1] = redirect(edge[1], inputs)
    for item in data["inputs"]:
        item["to"] = redirect(item["to"], inputs)
    for link in links:
        if not isinstance(link, (list, tuple)) or len(link) not in (2, 3):
            raise ValueError("expected a local link with an optional delay")
        source, target, *delay = link
        _endpoint(source, kinds, "outputs")
        _endpoint(target, kinds, "inputs")
        data["links"].append([f"{actor}/{source}", f"{actor}/{target}", *delay])

    analysis = data["metadata"].get("analysis", {})
    if not isinstance(analysis, dict) or not isinstance(analysis.get("scopes", {}), dict):
        raise ValueError("metadata.analysis.scopes must map actors to scopes")
    scopes = analysis.get("scopes", {})
    if any(f"{actor}/{name}" in scopes for name in children):
        raise ValueError("conflicting subsystem analysis scope")
    if actor in scopes:
        scope = scopes.pop(actor)
        scopes.update({f"{actor}/{name}": scope for name in children})
    result = Model(data)
    result.build(registry)
    return result
