"""Discovery records for blocks and their optional expansions."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

from infrarig.assembly import ComponentType

LAYERS = ("operator", "execution", "device", "comm", "cluster", "workload")


@dataclass(frozen=True)
class Expansion:
    provides: str
    needs: tuple[str, ...]
    children: tuple[str, ...]
    build: Callable


@dataclass(frozen=True)
class Card:
    block: ComponentType
    family: str
    provides: tuple[str, ...]
    assumptions: str
    needs: tuple[str, ...] = ()
    expansion: Expansion | None = None
    param_specs: Mapping[str, str] = field(default_factory=dict)
    layer: str = "operator"

    def __post_init__(self):
        if self.layer not in LAYERS:
            raise ValueError(f"Card.layer must be one of {LAYERS}, got {self.layer!r}")
