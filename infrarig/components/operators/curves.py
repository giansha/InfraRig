"""Empirical piecewise-linear latency curve proxy mapped onto a shared compute flow."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import streams
from infrarig.core.events import Emit
from infrarig.core.rates import Flow

from ._common import nonneg_int, pos_int, valid_stage


def _validate_points(points, name: str) -> tuple[tuple[int, int], ...]:
    if not isinstance(points, list):
        raise ValueError(f"{name} must be a list of [x, ns] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in points:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not nonneg_int(pair[0])
            or not nonneg_int(pair[1])
        ):
            raise ValueError(f"{name} entries must be [nonneg_int, nonneg_int]")
        if parsed and (pair[0] <= parsed[-1][0] or pair[1] < parsed[-1][1]):
            raise ValueError(f"{name} must have strictly increasing x and nondecreasing ns")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def _interp(points: tuple[tuple[int, int], ...], x: int) -> Fraction:
    if not points or x == 0:
        return Fraction(0)
    if len(points) == 1:
        x0, y0 = points[0]
        return Fraction(y0) if x0 == 0 else Fraction(y0 * x, x0)
    if x <= points[0][0]:
        x0, y0 = points[0]
        return Fraction(y0) if x0 == 0 else Fraction(y0 * x, x0)
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x <= x1:
            return y0 + Fraction((y1 - y0) * (x - x0), x1 - x0)
    (x0, y0), (x1, y1) = points[-2], points[-1]
    return y1 + Fraction((y1 - y0) * (x - x1), x1 - x0)


def curve_op(ctx: Binding):
    """Empirical piecewise-linear multi-axis lookup table mapped onto a shared compute ``Flow``.

    Mathematical Model:
        Evaluates uncontended step duration (ns) as an additive separable sum over three
        piecewise-linear tables ``prefill_points``, ``decode_points``, and ``kv_points``:

            solo_ns = base_ns + f_p(prefill) + f_d(decode) + f_kv(total_kv)

        where each monotone non-decreasing table ``{(x_j, y_j)}`` evaluates ``f(x)`` via ``_interp``:
        - Empty table or ``x == 0`` -> ``0``.
        - ``0 < x <= x_0`` -> ``y_0`` if ``x_0 == 0`` else ``(y_0 / x_0) * x``.
        - ``x_j <= x <= x_{j+1}`` -> ``y_j + ((y_{j+1} - y_j) / (x_{j+1} - x_j)) * (x - x_j)``.
        - ``x > x_last`` -> ``y_last + ((y_last - y_{last-1}) / (x_last - x_{last-1})) * (x - x_last)``
          (or ``(y_0 / x_0) * x`` for single-point tables).

        Projects ``solo_ns`` into ``Flow(solo_ns * ref_compute_rate, ((compute, 1),))`` so concurrent
        actors scale down proportionally when contending on ``compute``.

    Reference(s):
        Empirical profiling lookup approach used in Microsoft Vidur (Agrawal et al., MLSys 2024)
        and NVIDIA Dynamo AIConfigurator LUTs, adapted to InfraRig ``Flow`` sharing.

    Applicability:
        Coarse end-to-end black-box or single-stage empirical fits where first-principles white-box
        decomposition into GEMM / Attention / MoE / LinearAttn is not needed.

    Simplifications & Omissions:
        - Assumes strict additive separability across ``prefill``, ``decode``, and ``total_kv``
          (ignores cross-term interaction between batch size and KV scan length unless pre-baked).
        - Linear extrapolation beyond ``x_last`` underestimates quadratic O(p^2) prefill attention
          growth; bind calibrated first-principles operators for long-context extrapolation.
        - Binds only ``compute`` (cannot shift cleanly between compute-bound and memory-bound behavior
          when memory bandwidth throttles independently).
    """
    expected = {
        "ref_compute_rate",
        "base_ns",
        "prefill_points",
        "decode_points",
        "kv_points",
        "streams",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or not pos_int(p["ref_compute_rate"])
        or not nonneg_int(p["base_ns"])
        or not pos_int(p["streams"])
        or not valid_stage(p["stage"])
    ):
        raise ValueError("invalid curve_op parameters")

    prefill_pts = _validate_points(p["prefill_points"], "prefill_points")
    decode_pts = _validate_points(p["decode_points"], "decode_points")
    kv_pts = _validate_points(p["kv_points"], "kv_points")
    ref_rate = p["ref_compute_rate"]
    base_ns = Fraction(p["base_ns"])
    compute = ctx.resources["compute"]

    def work(batch):
        _, prefill, decode, _, _, total_kv = batch[:6]
        solo_ns = (
            base_ns
            + _interp(prefill_pts, prefill)
            + _interp(decode_pts, decode)
            + _interp(kv_pts, total_kv)
        )
        if solo_ns == 0:
            return None
        return Flow(solo_ns * ref_rate, ((compute, 1),))

    return streams(
        p["streams"],
        p["stage"],
        work,
        lambda batch: Emit("done", (batch[0], "ok")),
    )
