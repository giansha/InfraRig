"""Shared validation and roofline flow helpers for operator components."""

from __future__ import annotations

import re
from fractions import Fraction

from infragym.core.rates import Flow

_RATIONAL_RE = re.compile(r"^[0-9]+/[0-9]+$")
BPS_SCALE = 10_000


def pos_int(value) -> bool:
    return type(value) is int and value >= 1


def nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def pos_rational(value) -> Fraction:
    if type(value) is int and value >= 1:
        return Fraction(value)
    if isinstance(value, str) and _RATIONAL_RE.fullmatch(value):
        num, den = value.split("/")
        n, d = int(num), int(den)
        if n >= 1 and d >= 1:
            return Fraction(n, d)
    raise ValueError(f"expected positive integer or 'p/q' rational string, got {value!r}")


def bps(value, *, allow_zero: bool = False) -> Fraction:
    lo = 0 if allow_zero else 1
    if type(value) is not int or not (lo <= value <= BPS_SCALE):
        raise ValueError(f"expected integer basis points in [{lo}, {BPS_SCALE}], got {value!r}")
    return Fraction(value, BPS_SCALE)


def roofline_flow(
    compute: str, memory: str, eff_compute_work: Fraction, eff_memory_work: Fraction
) -> Flow | None:
    if eff_compute_work > 0 and eff_memory_work > 0:
        return Flow(eff_compute_work, ((compute, 1), (memory, eff_memory_work / eff_compute_work)))
    if eff_compute_work > 0:
        return Flow(eff_compute_work, ((compute, 1),))
    if eff_memory_work > 0:
        return Flow(eff_memory_work, ((memory, 1),))
    return None
