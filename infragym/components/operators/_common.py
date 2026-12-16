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


def roofline_solo_ns(
    raw_compute: Fraction,
    raw_memory: Fraction,
    ref_compute_rate: int,
    ref_memory_rate: int,
) -> Fraction:
    """Exact theoretical solo roofline latency (ns) at reference device rates."""
    t_c = (
        raw_compute / ref_compute_rate if raw_compute > 0 and ref_compute_rate > 0 else Fraction(0)
    )
    t_m = raw_memory / ref_memory_rate if raw_memory > 0 and ref_memory_rate > 0 else Fraction(0)
    return max(t_c, t_m)


def calibrate_work(
    raw_compute: Fraction,
    raw_memory: Fraction,
    anchor_compute: Fraction,
    anchor_memory: Fraction,
    target_anchor_ns: Fraction,
    ref_compute_rate: int,
    ref_memory_rate: int,
) -> tuple[Fraction, Fraction]:
    """Scale raw roofline work to match calibrated solo latency while preserving contention ratio.

    Inside the calibrated range (anchor == current), solo duration equals target_anchor_ns exactly.
    Outside the calibrated range, holds the boundary efficiency ratio (target_anchor_ns / T_roof(anchor))
    constant and extrapolates along the analytical roofline formula.
    """
    t_roof_anchor = roofline_solo_ns(
        anchor_compute, anchor_memory, ref_compute_rate, ref_memory_rate
    )
    if t_roof_anchor <= 0:
        return raw_compute, raw_memory
    scale = target_anchor_ns / t_roof_anchor
    return raw_compute * scale, raw_memory * scale


def parse_calib_rates(params: dict, *, require_compute: bool, has_points: bool) -> tuple[int, int]:
    """Validate optional calibration reference rates (FLOP/ns, B/ns)."""
    ref_c = params.get("calib_ref_compute_rate", 0)
    ref_m = params.get("calib_ref_memory_rate", 0)
    if not nonneg_int(ref_c) or not nonneg_int(ref_m):
        raise ValueError("calib_ref_compute_rate and calib_ref_memory_rate must be nonneg ints")
    if has_points:
        if require_compute and not pos_int(ref_c):
            raise ValueError("calib_ref_compute_rate must be >= 1 when calib_points is provided")
        if not pos_int(ref_m):
            raise ValueError("calib_ref_memory_rate must be >= 1 when calib_points is provided")
    return ref_c, ref_m


def parse_calib_1d(points) -> tuple[tuple[int, int], ...]:
    """Validate 1D per-layer calibration points: [[tokens>=1, latency_ns>=1], ...]."""
    if points is None:
        return ()
    if not isinstance(points, list):
        raise ValueError("calib_points must be a list of [tokens, latency_ns] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in points:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not pos_int(pair[0])
            or not pos_int(pair[1])
        ):
            raise ValueError("calib_points entries must be [pos_int tokens, pos_int latency_ns]")
        if parsed and pair[0] <= parsed[-1][0]:
            raise ValueError("calib_points must have strictly increasing tokens")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def parse_calib_phase_1d(points) -> dict[str, tuple[tuple[int, int], ...]]:
    """Validate phase-tagged 1D calibration points: [[phase, tokens>=1, latency_ns>=1], ...]."""
    if points is None:
        return {}
    if not isinstance(points, list):
        raise ValueError("calib_points must be a list of [phase, tokens, latency_ns] triples")
    grouped: dict[str, list[tuple[int, int]]] = {}
    for row in points:
        if (
            not isinstance(row, list)
            or len(row) != 3
            or row[0] not in ("prefill", "decode", "any")
            or not pos_int(row[1])
            or not pos_int(row[2])
        ):
            raise ValueError(
                "calib_points entries must be ['prefill'|'decode'|'any', pos_int, pos_int]"
            )
        bucket = grouped.setdefault(row[0], [])
        if bucket and row[1] <= bucket[-1][0]:
            raise ValueError(
                f"calib_points for phase {row[0]!r} must have strictly increasing tokens"
            )
        bucket.append((row[1], row[2]))
    return {k: tuple(v) for k, v in grouped.items()}


def parse_calib_phase_2d(
    points,
) -> dict[str, tuple[tuple[int, tuple[tuple[int, int], ...]], ...]]:
    """Validate phase-tagged 2D calibration points: [[phase, tokens>=1, kv_len>=1, latency_ns>=1]]."""
    if points is None:
        return {}
    if not isinstance(points, list):
        raise ValueError("calib_points must be a list of [phase, tokens, kv_len, latency_ns] rows")
    grouped: dict[str, dict[int, dict[int, int]]] = {}
    for row in points:
        if (
            not isinstance(row, list)
            or len(row) != 4
            or row[0] not in ("prefill", "decode", "any")
            or not pos_int(row[1])
            or not pos_int(row[2])
            or not pos_int(row[3])
        ):
            raise ValueError(
                "calib_points entries must be ['prefill'|'decode'|'any', pos_int, pos_int, pos_int]"
            )
        phase, q_tok, kv_len, lat = row
        by_q = grouped.setdefault(phase, {})
        by_kv = by_q.setdefault(q_tok, {})
        if kv_len in by_kv:
            raise ValueError(f"duplicate calib_points entry for ({phase!r}, {q_tok}, {kv_len})")
        by_kv[kv_len] = lat
    out: dict[str, tuple[tuple[int, tuple[tuple[int, int], ...]], ...]] = {}
    for phase, by_q in grouped.items():
        slices = tuple(
            (q_tok, tuple(sorted(by_kv.items()))) for q_tok, by_kv in sorted(by_q.items())
        )
        out[phase] = slices
    return out


def interp_1d_clamped(
    points: tuple[tuple[int, int], ...], x: int | Fraction
) -> tuple[Fraction, Fraction]:
    """Exact piecewise-linear 1D interpolation clamped to [x_min, x_max]. Returns (x_anchor, y_ns)."""
    xf = Fraction(x)
    if xf <= points[0][0]:
        return Fraction(points[0][0]), Fraction(points[0][1])
    if xf >= points[-1][0]:
        return Fraction(points[-1][0]), Fraction(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if xf <= x1:
            return xf, Fraction(y0) + Fraction(y1 - y0, x1 - x0) * (xf - x0)
    return Fraction(points[-1][0]), Fraction(points[-1][1])


def interp_2d_clamped(
    slices: tuple[tuple[int, tuple[tuple[int, int], ...]], ...],
    q: int | Fraction,
    kv: int | Fraction,
) -> tuple[Fraction, Fraction, Fraction]:
    """Exact bilinear 2D interpolation clamped to the measured box. Returns (q_anchor, kv_anchor, y_ns)."""
    qf = Fraction(q)
    kvf = Fraction(kv)
    if qf <= slices[0][0]:
        kv_c, y = interp_1d_clamped(slices[0][1], kvf)
        return Fraction(slices[0][0]), kv_c, y
    if qf >= slices[-1][0]:
        kv_c, y = interp_1d_clamped(slices[-1][1], kvf)
        return Fraction(slices[-1][0]), kv_c, y
    for (q0, s0), (q1, s1) in zip(slices, slices[1:]):
        if qf <= q1:
            if qf == q0:
                kv_c, y = interp_1d_clamped(s0, kvf)
                return qf, kv_c, y
            if qf == q1:
                kv_c, y = interp_1d_clamped(s1, kvf)
                return qf, kv_c, y
            kv0_c, y0 = interp_1d_clamped(s0, kvf)
            kv1_c, y1 = interp_1d_clamped(s1, kvf)
            w = Fraction(qf - q0, q1 - q0)
            return qf, kv0_c + (kv1_c - kv0_c) * w, y0 + (y1 - y0) * w
    kv_c, y = interp_1d_clamped(slices[-1][1], kvf)
    return Fraction(slices[-1][0]), kv_c, y
