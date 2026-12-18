"""Component contracts shared by validators, factories and builders."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field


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
    # Optional private drain check and report for standalone library replay.
    finish: Callable[[object, dict], dict] | None = None
    # A trusted factory may derive a finite resource layout from static parameters.
    # Values are (kind, unit, exact capacity). The manifest still binds every role.
    resource_layout: Callable[[dict], Mapping[str, tuple]] | None = None
    # Cross-input checks for actors consuming a finite external schedule.
    validate_schedule: Callable[[dict, tuple], None] | None = None
