"""Shared validation and roofline flow helpers for operator components."""

from __future__ import annotations

import math
import re
from fractions import Fraction

from infrarig.core.rates import Flow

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


def _rational_quantity(value: int | Fraction, name: str, *, allow_zero: bool = True) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)):
        raise ValueError(f"{name} must be an int or Fraction, got {value!r}")
    frac = Fraction(value)
    if frac < 0 or (not allow_zero and frac == 0):
        op = ">=" if allow_zero else ">"
        raise ValueError(f"{name} must be {op} 0, got {value!r}")
    return frac


def sector_amplified_bytes(
    logical_bytes: int | Fraction,
    access_granularity_bytes: int | Fraction,
    sector_bytes: int,
) -> Fraction:
    """Inflate logical memory bytes to exact memory-controller sector transaction volume.

    Mathematical Model:
        Given logical transfer volume ``B_log >= 0``, per-access contiguous granularity
        ``g >= 0``, and hardware transaction sector size ``s >= 0`` (integer bytes):
        - If ``s == 0`` or ``B_log == 0``: returns ``Fraction(B_log)`` unchanged.
        - Otherwise requires ``g > 0`` and computes the integer sector-aligned transaction size
          per access and exact rational amplification factor:

              tx_per_access = ceil(g / s) * s
              factor        = tx_per_access / g
              B_eff         = B_log * factor

    Reference(s):
        GPGPU-Sim / Accel-Sim ``abstract_hardware_model.cc`` (``ldst_unit`` sector-aligned memory
        transaction coalescing, e.g., 32 B L1/L2 sectors).

    Applicability:
        Coalesced or strided sparse KV, activation, and gathered-row memory traffic where each
        contiguous access rounds up to whole hardware memory sectors.

    Simplifications & Omissions:
        - Models single-access length alignment assuming aligned starting addresses; does not
          model cross-sector misalignment of an unaligned base pointer (which can touch one extra
          sector per straddling access) or intra-warp bank conflicts.
        - Returns exact rational bytes without rounding to whole bytes so downstream ``Flow``
          activities preserve exact conservation ratios.
    """
    if not nonneg_int(sector_bytes):
        raise ValueError(f"sector_bytes must be a non-negative int, got {sector_bytes!r}")
    b_log = _rational_quantity(logical_bytes, "logical_bytes", allow_zero=True)
    if b_log == 0:
        _rational_quantity(access_granularity_bytes, "access_granularity_bytes", allow_zero=True)
        return Fraction(0)
    gran = _rational_quantity(access_granularity_bytes, "access_granularity_bytes", allow_zero=False)
    if sector_bytes == 0:
        return b_log
    tx_per_access = math.ceil(gran / sector_bytes) * sector_bytes
    return b_log * Fraction(tx_per_access) / gran


def inflight_bandwidth_cap(
    *,
    max_rate: int | str | Fraction | None = None,
    max_inflight_bytes: int = 0,
    link_latency_ns: int = 0,
) -> Fraction | None:
    """Compute an exact rational ``Flow.max_rate`` ceiling combining explicit cap and Little's Law.

    Mathematical Model:
        Given optional explicit rate limit ``R_exp`` (positive ``int``, ``'p/q'`` string, or
        positive ``Fraction`` in B/ns), maximum in-flight bytes ``M >= 0``, and round-trip or
        one-way pipeline latency ``L >= 0`` (ns):
        - Rejects partial specification where exactly one of ``(M > 0, L > 0)`` holds.
        - When ``M > 0`` and ``L > 0``, computes the Little's Law throughput ceiling:

              R_little = M / L    [B/ns]

        - Returns ``min(R_exp, R_little)`` when both are specified, whichever is present when only
          one is specified, or ``None`` when neither constrains the flow.

    Reference(s):
        Little's Law (``L = lambda * W``); GPGPU-Sim ``gpu-cache.cc`` (``mshr_table`` outstanding
        miss limit) and gem5 ``mshr_queue.cc`` in-flight bandwidth throttling.

    Applicability:
        Modeling finite MSHR, DMA descriptor, or PCIe/NVLink/interconnect credit-limited flows
        that saturate below peak link bandwidth under non-zero latency.

    Simplifications & Omissions:
        - Assumes steady-state uniform packet/miss latency ``L`` independent of instantaneous link
          queueing delay (pair with shared link contention for queueing-induced backpressure).
        - Does not model discrete credit return bursts or flow-control ACK packet overhead.
    """
    if not nonneg_int(max_inflight_bytes) or not nonneg_int(link_latency_ns):
        raise ValueError("max_inflight_bytes and link_latency_ns must be non-negative ints")
    if (max_inflight_bytes > 0) != (link_latency_ns > 0):
        raise ValueError(
            "max_inflight_bytes and link_latency_ns must both be 0 or both be >= 1"
        )
    little_cap = (
        Fraction(max_inflight_bytes, link_latency_ns) if max_inflight_bytes > 0 else None
    )
    if max_rate is None:
        explicit = None
    elif isinstance(max_rate, Fraction):
        if max_rate <= 0:
            raise ValueError(f"max_rate must be positive, got {max_rate!r}")
        explicit = max_rate
    else:
        explicit = pos_rational(max_rate)

    if explicit is not None and little_cap is not None:
        return min(explicit, little_cap)
    return explicit if explicit is not None else little_cap


def roofline_flow(
    compute: str, memory: str, eff_compute_work: Fraction, eff_memory_work: Fraction
) -> Flow | None:
    """Build a coupled compute/memory Roofline ``Flow`` preserving exact contention ratios.

    Mathematical Model:
        Constructs a single indivisible fluid activity whose isolated latency on device rates
        ``(R_c, R_m)`` (FLOP/ns, B/ns) equals ``max(W_c / R_c, W_m / R_m)``:
        - When ``W_c > 0`` and ``W_m > 0``: ``Flow(W_c, ((compute, 1), (memory, W_m / W_c)))``
          with instantaneous arithmetic intensity ``W_c / W_m``.
        - When only one demand is positive: a single-resource ``Flow`` on that resource.
        - When both are zero: returns ``None`` (no device activity submitted).

    Reference(s):
        Williams et al., "Roofline: An Insightful Visual Performance Model for Multicore
        Architectures" (2009); InfraRig ``INFERENCE_SIMULATION_PRINCIPLES.md``.

    Applicability:
        Any single-kernel or aggregated stage exhibiting full overlap between compute execution
        and memory data movement down to the tighter hardware ceiling.

    Simplifications & Omissions:
        - Assumes perfect overlap between compute pipelines and memory transfers (zero pipeline
          drain/startup inefficiency outside explicit launch overhead or ``MFU``/``MBU`` factors).
        - Does not explicitly separate on-chip cache (SRAM/L2) hit rates from device HBM traffic.
    """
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
    """Compute exact uncontended 100%-efficiency theoretical Roofline latency in nanoseconds.

    Mathematical Model:
        T_roof = max(T_c, T_m), where
            T_c = raw_compute / ref_compute_rate   (if raw_compute > 0 and ref_compute_rate > 0 else 0)
            T_m = raw_memory  / ref_memory_rate    (if raw_memory  > 0 and ref_memory_rate  > 0 else 0)

    Reference(s):
        Williams et al., Roofline Model (UCB EECS-2008-134).

    Applicability:
        Analytical hardware lower-bound diagnostic and anchor denominator in ``calibrate_work()``.

    Simplifications & Omissions:
        Assumes 100% MFU/MBU and zero kernel launch or synchronization overhead.
    """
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
    """Scale analytical Roofline work to match empirical microbenchmark latency while retaining contention.

    Mathematical Model:
        Given raw geometric demand ``(W_c(x), W_m(x))``, clamped anchor coordinate
        ``x_hat = clamp(x, box)``, and interpolated measured solo latency ``T_meas(x_hat)``,
        computes the empirical-to-theoretical slow-down scale factor:

            scale = T_meas(x_hat) / T_roof(W_c(x_hat), W_m(x_hat))
            (W_c^eff, W_m^eff) = (scale * W_c(x), scale * W_m(x))

        Inside the measured box (``x_hat == x``), solo latency on reference rates equals
        ``T_meas(x)`` identically while maintaining the compute-to-memory demand ratio ``W_m / W_c``.
        Outside the measured box, ``T_roof(x)`` extrapolates with the boundary efficiency ratio
        ``scale`` held constant (preserving quadratic attention or coupon-collector scaling).

    Reference(s):
        Hybrid empirical-analytical Roofline scaling motivated by KernelSight-LM (arXiv:2606.28565)
        and Vidur / NVIDIA AIConfigurator profiling tables, integrated into InfraRig ``Flow`` contention.

    Applicability:
        Single-operator microbenchmarks on uncontended GPUs/NPUs/TPUs replayed inside arbitrary
        multi-stream or bandwidth-throttled discrete-event workloads.

    Simplifications & Omissions:
        - Scales both compute and memory demands uniformly by ``scale``, so an operator that shifts
          between memory-bound and compute-bound due to microbenchmark inefficiency retains its
          analytical ``W_m / W_c`` bottleneck classification under multi-stream contention.
        - Constant-efficiency extrapolation beyond ``[x_min, x_max]`` assumes kernel tiling
          efficiency matches the nearest boundary anchor rather than hitting a new discontinuity.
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
    """Exact rational piecewise-linear 1D interpolation clamped to measured domain bounds.

    Mathematical Model:
        For sorted knots ``(x_0, y_0), ..., (x_k, y_k)`` with ``x_0 < ... < x_k``:
        - ``x <= x_0``: returns ``(x_0, y_0)``.
        - ``x >= x_k``: returns ``(x_k, y_k)``.
        - ``x_j <= x <= x_{j+1}``: returns ``(x, y_j + ((y_{j+1} - y_j) / (x_{j+1} - x_j)) * (x - x_j))``.

    Reference(s):
        InfraRig ``calibration.py`` & ``_common.py`` boundary-clamped empirical anchor interpolation.

    Applicability:
        Clamped anchor coordinate lookup paired with ``calibrate_work()`` so extrapolation outside
        ``[x_0, x_k]`` is governed by analytical Roofline scaling rather than linear tangent slopes.

    Simplifications & Omissions:
        Linear interpolation between measured token grid knots assumes no sharp kernel-dispatch
        phase jump strictly between consecutive grid points.
    """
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
    """Exact rational bilinear 2D interpolation clamped to the measured ``(q, kv)`` box.

    Mathematical Model:
        Each slice ``q_j`` holds sorted 1D knots in ``kv``. Computes ``kv_0, y_0`` and
        ``kv_1, y_1`` via ``interp_1d_clamped`` on bracketing slices ``q_0 <= q <= q_1``
        (or clamps ``q`` to ``q_min`` / ``q_max``), then linearly interpolates with weight
        ``w = (q - q_0) / (q_1 - q_0)``:
        ``(q_hat, kv_hat, y_hat) = (q, kv_0 + w * (kv_1 - kv_0), y_0 + w * (y_1 - y_0))``.

    Reference(s):
        Two-dimensional attention microbenchmark lookup aligned with Vidur / AIConfigurator grids.

    Applicability:
        2D attention calibration tables parameterized by ``(query_tokens, kv_len)`` paired with
        ``calibrate_work()``.

    Simplifications & Omissions:
        Non-rectangular slice grids interpolate independently along ``kv`` per bracketing ``q``
        slice before blending, meaning ``kv_hat`` interpolates between adjacent ``kv`` domains
        when slices have unequal min/max ``kv_len``.
    """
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
