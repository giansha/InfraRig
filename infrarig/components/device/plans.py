"""Data contract for pre-priced device work.

Mathematical Model:
    Each phase of one independently progressing group has duration T ns in
    isolation, demand D_r in resource units and relative weight w. Submit
    (T, D_r/T, w, 1) or (1, D_r, w/T, 1/T). Synchronous equal shards divide
    demand by k, leaving relative speed unchanged. Launch overhead occurs once.
    Version 2 adds ordered costs for groups 1..G-1 under one placement rule.
Reference(s):
    ARCHITECTURE_V02A.md sections 2, 4 and 6. Flow's weighted max-min invariant.
Applicability:
    Exact, nonnegative costs for fixed placements and predeclared sequential phases.
Simplifications & Omissions:
    No change of in-flight mapping. A time-only phase cannot predict contention.
    A latency multiplier is a scenario input, never inferred from utilization.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from math import isfinite

from infrarig.core.events import Fixed
from infrarig.core.rates import Flow


def name(value):
    if not isinstance(value, str) or not value or not value.replace("-", "_").isidentifier():
        raise ValueError(f"invalid identifier {value!r}")
    return value


def quantity(value, *, positive=False):
    if type(value) not in (int, Fraction, str):
        raise ValueError("expected exact integer or rational")
    try:
        n = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid rational") from exc
    if n < 0 or (positive and n == 0):
        raise ValueError("invalid quantity")
    return n


def integer(value):
    if type(value) is not int or value < 1:
        raise ValueError("expected positive integer")
    return value


def number(n):
    return int(n) if n.denominator == 1 else str(n)


def seconds_to_ns(seconds: float) -> Fraction:
    """Round backend seconds once to nearest ps, ties to even, minimum 1 ps if positive."""
    if type(seconds) not in (float, int) or not isfinite(seconds) or seconds < 0:
        raise ValueError("expected finite nonnegative seconds")
    if not seconds:
        return Fraction()
    return Fraction(max(1, round(Fraction(str(seconds)) * 10**12)), 1000)


@dataclass(frozen=True)
class ComputeSignature:
    """Exact throughput lookup identity. Storage precision alone cannot select a peak."""

    engine: str
    op: str
    operand_a: str
    operand_b: str
    accumulator: str
    output: str
    scaling: str = "none"
    sparsity: str = "dense"
    instruction: str = "default"

    def __post_init__(self):
        name(self.engine)
        if not all(isinstance(x, str) and x.strip() for x in vars(self).values()):
            raise ValueError("invalid compute signature")


@dataclass(frozen=True)
class KernelCost:
    """One isolated phase. Service totals refer to one group, not its whole wave."""

    stage: str
    solo_ns: Fraction
    service: dict[str, Fraction] = field(default_factory=dict)
    weight: Fraction = 1
    signature: ComputeSignature | None = None
    latency_sensitive: bool = False

    def __post_init__(self):
        name(self.stage)
        object.__setattr__(self, "solo_ns", quantity(self.solo_ns, positive=bool(self.service)))
        object.__setattr__(self, "weight", quantity(self.weight, positive=True))
        object.__setattr__(
            self, "service", {name(k): quantity(v, positive=True) for k, v in self.service.items()}
        )
        if self.signature is not None and not isinstance(self.signature, ComputeSignature):
            raise ValueError("expected ComputeSignature")
        if type(self.latency_sensitive) is not bool:
            raise ValueError("invalid latency flag")

    def flow(self, bindings, *, parts=1, normalized=False, latency_multiplier=1):
        """Apply an explicit fixed-outstanding latency scenario and convert to DES work."""
        integer(parts)
        factor = quantity(latency_multiplier, positive=True)
        if not self.latency_sensitive and factor != 1:
            raise ValueError("phase is not latency sensitive")
        t = self.solo_ns * factor
        if not self.service:
            return Fixed(t)
        scale = 1 / t if normalized else Fraction(1)
        demands = tuple(
            (bindings[k], v / (t * scale * parts)) for k, v in sorted(self.service.items())
        )
        return Flow(t * scale, demands, self.weight * scale, scale)

    def record(self):
        return dict(
            stage=self.stage,
            solo_ns=number(self.solo_ns),
            weight=number(self.weight),
            service={k: number(v) for k, v in self.service.items()},
            signature=asdict(self.signature) if self.signature else None,
            latency_sensitive=self.latency_sensitive,
        )


@dataclass(frozen=True)
class ExecutionPlan:
    """Finite launch. Non-DMA groups acquire one block and their rounded footprint each."""

    key: str
    phases: tuple[KernelCost, ...]
    groups: int = 1
    space: dict[str, int] = field(default_factory=dict)
    domains: tuple[int, ...] = ()
    after: tuple[str, ...] = ()
    launch_ns: Fraction = 0
    dma: bool = False
    interruptible: bool = False
    evidence: str = "analytical"
    details: dict = field(default_factory=dict)
    other_groups: tuple[tuple[KernelCost, ...], ...] = ()

    def __post_init__(self):
        name(self.key)
        integer(self.groups)
        for key in ("phases", "domains", "after"):
            val = getattr(self, key)
            if not isinstance(val, (tuple, list)):
                raise ValueError(f"invalid {key}")
            object.__setattr__(self, key, tuple(val))
        object.__setattr__(self, "launch_ns", quantity(self.launch_ns))
        if not self.phases or not all(isinstance(c, KernelCost) for c in self.phases):
            raise ValueError("missing phases")
        if not isinstance(self.other_groups, (tuple, list)) or (
            self.other_groups and len(self.other_groups) != self.groups - 1
        ):
            raise ValueError("expected one phase list per additional group")
        for row in self.other_groups:
            if (
                not isinstance(row, (list, tuple))
                or not row
                or not all(isinstance(c, KernelCost) for c in row)
            ):
                raise ValueError("invalid group phases")
        object.__setattr__(self, "other_groups", tuple(map(tuple, self.other_groups)))
        if any(type(x) is not int or x < 0 for x in self.domains) or len(set(self.domains)) != len(
            self.domains
        ):
            raise ValueError("bad placement domains")
        for k, v in self.space.items():
            name(k)
            integer(v)
        for dep in self.after:
            name(dep)
        if type(self.dma) is not bool or type(self.interruptible) is not bool:
            raise ValueError("invalid execution flags")
        if self.dma and (self.space or self.domains):
            raise ValueError("DMA has no placement")
        if self.evidence not in ("analytical", "transfer", "calibrated") or not isinstance(
            self.details, dict
        ):
            raise ValueError("invalid evidence or details")

    def costs(self, index):
        return self.other_groups[index - 1] if index and self.other_groups else self.phases

    def record(self):
        data = vars(self).copy()
        data.pop("other_groups")
        if self.other_groups:
            data["other_groups"] = [[c.record() for c in row] for row in self.other_groups]
        return dict(
            data,
            version=2 if self.other_groups else 1,
            phases=[c.record() for c in self.phases],
            after=list(self.after),
            domains=list(self.domains),
            launch_ns=number(self.launch_ns),
        )

    @classmethod
    def load(cls, record):
        data = dict(record)
        version = data.pop("version", None)
        if version not in (1, 2) or (version == 2) != ("other_groups" in data):
            raise ValueError("unsupported execution plan version")

        def parse(row):
            row = dict(row)
            if row.get("signature") is not None:
                row["signature"] = ComputeSignature(**row["signature"])
            return KernelCost(**row)

        if version == 2:
            if not data["other_groups"]:
                raise ValueError("missing additional groups")
            data["other_groups"] = tuple(tuple(map(parse, r)) for r in data["other_groups"])
        return cls(phases=tuple(map(parse, data.pop("phases"))), **data)
