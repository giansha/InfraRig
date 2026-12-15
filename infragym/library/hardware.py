"""Reusable resource groups with explicit handles and no imposed topology."""

from dataclasses import dataclass

from .workspace import Resource, subsystem


@dataclass(frozen=True)
class GPU:
    sm: int  # effective FLOP/ns
    hbm: int  # B/ns


@dataclass(frozen=True)
class GPUNode:
    cards: tuple[GPU, ...]
    local: int  # aggregate intra-node B/ns
    tx: int
    rx: int
    host: int  # aggregate CPU cycles/ns for optional submission threads


@dataclass(frozen=True)
class CardPorts:
    sm: Resource
    hbm: Resource


@dataclass(frozen=True)
class NodePorts:
    cards: tuple[CardPorts, ...]
    local: Resource
    tx: Resource
    rx: Resource
    host: Resource


@subsystem
def gpu(w, spec: GPU):
    """Expose compute and memory bandwidth as separate resources."""
    return CardPorts(w.flow("sm", "FLOP/ns", spec.sm), w.flow("hbm", "B/ns", spec.hbm))


@subsystem
def gpu_node(w, spec: GPUNode):
    """A node with a shared local link and independent NIC directions. No routing policy."""
    if not spec.cards:
        raise ValueError("a node needs at least one GPU")
    return NodePorts(
        tuple(w.add(f"gpu{i}", gpu(card)) for i, card in enumerate(spec.cards)),
        w.flow("local", "B/ns", spec.local),
        w.flow("tx", "B/ns", spec.tx),
        w.flow("rx", "B/ns", spec.rx),
        w.flow("host", "cycle/ns", spec.host),
    )
