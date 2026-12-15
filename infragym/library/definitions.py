"""Discovery records for blocks and their optional expansions."""

from collections.abc import Callable
from dataclasses import dataclass

from infragym.assembly import ComponentType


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
