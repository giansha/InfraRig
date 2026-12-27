"""Pure Layer 1 uncertainty distribution and no-prior sensitivity kernel.

Mathematical Model:
    1. Speculative Decoding Acceptance Distributions (``spec_accept_distribution``):
       For draft length ``K >= 1``, each step emits ``T = k + 1 in {1, 2, ..., K + 1}``
       tokens where ``k in {0, ..., K}`` draft tokens are accepted plus one bonus token.
       Integer weights ``w = (w_0, ..., w_K)`` with ``w_k >= 0`` and ``sum(w) > 0``
       satisfy ``P(T = k + 1) = w_k / sum(w)`` and feed directly into
       ``spec_serving_batcher@1`` as ``spec_accept_weights``.

       - Truncated geometric (``accept_prob = p in [0, 1]``):
             P(k) = p^k (1 - p)  for 0 <= k < K,    P(K) = p^K,
         with exact mean
             E[T] = (1 - p^(K + 1)) / (1 - p)   (limit K + 1 at p = 1, 1 at p = 0).
         When ``target_mean in [1, K + 1]`` is supplied instead of ``accept_prob``,
         ``p`` is inverted deterministically by bisection on ``[0, 1]``.

       - Beta-binomial (``target_mean in [1, K + 1]``, ``concentration = kappa > 0``):
         At endpoints ``target_mean == 1`` or ``K + 1``, collapses to point mass.
         For interior ``m = (target_mean - 1) / K in (0, 1)``, with
         ``alpha = m * kappa`` and ``beta = (1 - m) * kappa``:
             P(k) = C(K, k) * B(k + alpha, K - k + beta) / B(alpha, beta),
         evaluated in log space via ``math.lgamma``. Preserves ``E[T] = target_mean``
         while sweeping dispersion from concentrated bell (``kappa >= 10``) to
         bimodal U-shaped / ceiling-hugging tails (``0 < kappa < 1``).

       - Uniform, degenerate (nearest support integer to ``target_mean``), and
         raw non-negative integer histogram families.

       Probability vectors are quantized to integer weights summing to ``scale``
       via largest-remainder (Hamilton) apportionment, bounding per-bin rounding
       error by ``1 / scale``.

    2. No-Prior Physical-Domain Sensitivity (``summarize_uncertainty_sensitivity``):
       Spans each uncertain factor's full physically feasible interval without
       assuming a prior density. Envelopes report deterministic ``(min, median, max)``
       and percentage spread
           spread_pct = 100 * (max - min) / max(|median|, 1e-12)
       across feasible scenarios. Reuses ``infrarig.analysis.dse.select_shortlist``
       for strict K=1 abstention and Minimax-Regret Top-K selection. Detects:
       - Ranking reversal brackets ``[lo_val, hi_val]`` where the best feasible
         winner flips across adjacent distinct values along a factor axis;
       - Feasibility cliff brackets where a candidate's feasibility status flips;
       - Matched-mean shape sensitivity between scenarios sharing the same scalar
         ``value`` with differing ``shape`` labels (e.g., ``concentrated`` vs
         ``bimodal``), reporting max objective delta and winner flips;
       - Auto-synthesized regime hypotheses compatible with ``HypothesisSpec`` for
         downstream VoI probe planning via ``plan_discriminating_probes()``.

Reference(s):
    infrarig/components/device/batching.py (``_parse_spec_params`` contract),
    infrarig/analysis/dse.py (Pareto, Minimax-Regret, SVG conventions),
    infrarig/analysis/research.py (``HypothesisSpec`` and VoI probe contract),
    docs/zh/ARCHITECTURE_V03A.md, and docs/zh/ARCHITECTURE_V03B.md.

Applicability:
    Pure Layer 1 distribution synthesis, no-prior scenario generation, envelope
    and sensitivity summarization, and L1 Markdown/SVG export. Python standard
    library only with zero ``infrarig.library`` imports.

Simplifications & Omissions:
    Envelopes are deterministic physical-domain worst/best bounds, NOT statistical
    confidence intervals or Bayesian posteriors. Integer weight quantization via
    Hamilton apportionment introduces at most ``1 / scale`` per-bin probability
    error; summary moments (``mean``, ``std``, ``p_min``, ``p_max``) are always
    reported from the quantized integer weights that simulators actually sample.
    Axis sweeps ignore cross-factor interactions unless ``mode="cartesian"`` is
    selected.
"""

from __future__ import annotations

import html
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .dse import (
    EvaluationRecord,
    ObjectiveSpec,
    _PALETTE,
    _fmt_num,
    _json_number,
    _json_sanitize,
    _objective_to_dict,
    _resolve_primary,
    _signed_value,
    _svg_header,
    _validate_finite_real,
    _validate_nonempty_str,
    _validate_nonneg_int,
    _validate_objectives,
    select_shortlist,
)
from .research import HypothesisSpec

DistributionFamily = Literal[
    "truncated_geometric",
    "beta_binomial",
    "uniform",
    "degenerate",
    "histogram",
]
ScenarioMode = Literal["axis_sweep", "cartesian"]

_EPS_DENOM = 1e-12
_VALID_FAMILIES = (
    "truncated_geometric",
    "beta_binomial",
    "uniform",
    "degenerate",
    "histogram",
)
_VALID_SCENARIO_MODES = ("axis_sweep", "cartesian")
_PRIMARY_SHAPE_PRIORITY = {
    "geometric": 0,
    "grid": 1,
    "floor": 2,
    "ceiling": 3,
    "uniform": 4,
    "clustered": 5,
    "concentrated": 6,
    "histogram": 7,
    "bimodal": 8,
    "scattered": 9,
}
_PRIOR_NOTE = (
    "Deterministic physical-domain envelope across feasible parameter values; "
    "NOT a statistical confidence interval or posterior probability."
)


def _clean_zero(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"computed non-finite float: {value!r}")
    return 0.0 if value == 0.0 else value


def _moment_stats(
    support: tuple[int | float, ...],
    weights: tuple[int, ...],
) -> tuple[float, float, float, float]:
    total = sum(weights)
    probs = [w / total for w in weights]
    mean = sum(float(s) * p for s, p in zip(support, probs))
    var = sum(p * (float(s) - mean) ** 2 for s, p in zip(support, probs))
    std = math.sqrt(max(0.0, var))
    min_s = min(support)
    max_s = max(support)
    p_min = sum(p for s, p in zip(support, probs) if s == min_s)
    p_max = sum(p for s, p in zip(support, probs) if s == max_s)
    return _clean_zero(mean), _clean_zero(std), _clean_zero(p_min), _clean_zero(p_max)


def _quantize_weights(probs: Sequence[float], scale: int) -> tuple[int, ...]:
    if not probs:
        raise ValueError("probs must be non-empty")
    cleaned = [max(0.0, float(p)) for p in probs]
    total = sum(cleaned)
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("probability vector must have a finite positive sum")
    normed = [p / total for p in cleaned]
    raw = [p * scale for p in normed]
    floors = [int(math.floor(x)) for x in raw]
    remainder = scale - sum(floors)
    if remainder > 0:
        order = sorted(
            range(len(raw)),
            key=lambda i: (-(raw[i] - floors[i]), -normed[i], i),
        )
        for idx in order[:remainder]:
            floors[idx] += 1
    elif remainder < 0:
        order = sorted(
            range(len(raw)),
            key=lambda i: ((raw[i] - floors[i]), -floors[i], i),
        )
        need = -remainder
        for idx in order:
            if need == 0:
                break
            if floors[idx] > 0:
                floors[idx] -= 1
                need -= 1
    if sum(floors) <= 0:
        best_idx = max(range(len(normed)), key=lambda i: (normed[i], -i))
        floors[best_idx] = scale
    return tuple(floors)


def _trunc_geom_probs(draft_tokens: int, accept_prob: float) -> list[float]:
    if accept_prob == 0.0:
        return [1.0] + [0.0] * draft_tokens
    if accept_prob == 1.0:
        return [0.0] * draft_tokens + [1.0]
    q = 1.0 - accept_prob
    probs = [(accept_prob**k) * q for k in range(draft_tokens)]
    probs.append(accept_prob**draft_tokens)
    return probs


def _trunc_geom_mean(draft_tokens: int, accept_prob: float) -> float:
    if accept_prob == 0.0:
        return 1.0
    if accept_prob == 1.0:
        return float(draft_tokens + 1)
    denom = 1.0 - accept_prob
    if denom <= 1e-15:
        return float(draft_tokens + 1)
    return (1.0 - accept_prob ** (draft_tokens + 1)) / denom


def _solve_trunc_geom_prob(draft_tokens: int, target_mean: float) -> float:
    upper = float(draft_tokens + 1)
    if target_mean <= 1.0:
        return 0.0
    if target_mean >= upper:
        return 1.0
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _trunc_geom_mean(draft_tokens, mid) < target_mean:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _beta_binomial_probs(
    draft_tokens: int,
    target_mean: float,
    concentration: float,
) -> list[float]:
    upper = float(draft_tokens + 1)
    if target_mean <= 1.0:
        return [1.0] + [0.0] * draft_tokens
    if target_mean >= upper:
        return [0.0] * draft_tokens + [1.0]
    m = (target_mean - 1.0) / float(draft_tokens)
    alpha = m * concentration
    beta = (1.0 - m) * concentration
    log_norm = (
        math.lgamma(draft_tokens + 1)
        - math.lgamma(draft_tokens + alpha + beta)
        + math.lgamma(alpha + beta)
        - math.lgamma(alpha)
        - math.lgamma(beta)
    )
    log_probs = [
        log_norm
        - math.lgamma(k + 1)
        - math.lgamma(draft_tokens - k + 1)
        + math.lgamma(k + alpha)
        + math.lgamma(draft_tokens - k + beta)
        for k in range(draft_tokens + 1)
    ]
    max_lp = max(log_probs)
    exps = [math.exp(lp - max_lp) for lp in log_probs]
    total = sum(exps)
    return [e / total for e in exps]


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return _clean_zero(ordered[mid])
    return _clean_zero(0.5 * (ordered[mid - 1] + ordered[mid]))


@dataclass(frozen=True)
class DiscreteDistribution:
    """Immutable discrete probability distribution backed by integer weights.

    Mathematical Model:
        Represents a discrete random variable over ordered support
        ``S = (s_0, ..., s_K)`` with non-negative integer weights
        ``w = (w_0, ..., w_K)`` satisfying ``W = sum_k w_k > 0``:
            P(X = s_k) = w_k / W,
            mean = sum_k s_k P(X = s_k),
            std  = sqrt(sum_k P(X = s_k) (s_k - mean)^2),
            p_min = P(X = min(S)),    p_max = P(X = max(S)).

    Reference(s):
        infrarig/components/device/batching.py (``spec_accept_weights`` contract).

    Applicability:
        Pure Layer 1 representation of discrete parameter uncertainty (e.g.,
        speculative decoding accepted-plus-bonus tokens per verify step).

    Simplifications & Omissions:
        Integer weights quantize continuous PMFs to resolution ``1 / sum(w)``.
        Summary moments reflect the quantized integer weights directly.
    """

    name: str
    family: str
    params: dict[str, Any]
    support: tuple[int | float, ...]
    weights: tuple[int, ...]
    mean: float
    std: float
    p_min: float
    p_max: float

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, "DiscreteDistribution.name")
        _validate_nonempty_str(self.family, "DiscreteDistribution.family")
        if not isinstance(self.params, Mapping):
            raise ValueError("DiscreteDistribution.params must be a mapping")
        object.__setattr__(self, "params", _json_sanitize(dict(self.params)))
        if not isinstance(self.support, tuple):
            object.__setattr__(self, "support", tuple(self.support))
        if not isinstance(self.weights, tuple):
            object.__setattr__(self, "weights", tuple(self.weights))
        if len(self.support) == 0 or len(self.support) != len(self.weights):
            raise ValueError("support and weights must be non-empty and have equal length")
        for s in self.support:
            _validate_finite_real(s, "support element")
        for w in self.weights:
            _validate_nonneg_int(w, "weight", minimum=0)
        if sum(self.weights) <= 0:
            raise ValueError("weights must have a strictly positive sum")
        object.__setattr__(self, "mean", _clean_zero(float(_validate_finite_real(self.mean, "mean"))))
        std_val = float(_validate_finite_real(self.std, "std"))
        if std_val < 0.0:
            raise ValueError(f"std must be >= 0, got {self.std!r}")
        object.__setattr__(self, "std", _clean_zero(std_val))
        p_min_val = float(_validate_finite_real(self.p_min, "p_min"))
        p_max_val = float(_validate_finite_real(self.p_max, "p_max"))
        if not (0.0 <= p_min_val <= 1.0) or not (0.0 <= p_max_val <= 1.0):
            raise ValueError("p_min and p_max must lie in [0, 1]")
        object.__setattr__(self, "p_min", _clean_zero(p_min_val))
        object.__setattr__(self, "p_max", _clean_zero(p_max_val))

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-safe dictionary representation.

        Mathematical Model:
            Bijective serialization of support, integer weights, parameters, and
            exact summary moments (``mean``, ``std``, ``p_min``, ``p_max``).

        Reference(s):
            infrarig/analysis/dse.py (``_json_sanitize`` contract).

        Applicability:
            Direct export to ``json.dumps(..., sort_keys=True, allow_nan=False)``.

        Simplifications & Omissions:
            Tuples are serialized as JSON arrays.
        """
        return {
            "name": self.name,
            "family": self.family,
            "params": _json_sanitize(dict(self.params)),
            "support": [_json_number(s, "support") for s in self.support],
            "weights": [int(w) for w in self.weights],
            "mean": _clean_zero(self.mean),
            "std": _clean_zero(self.std),
            "p_min": _clean_zero(self.p_min),
            "p_max": _clean_zero(self.p_max),
        }


def spec_accept_distribution(
    draft_tokens: int,
    *,
    family: DistributionFamily = "truncated_geometric",
    accept_prob: float | None = None,
    target_mean: float | None = None,
    concentration: float | None = None,
    weights: Sequence[int] | None = None,
    scale: int = 1000,
    name: str | None = None,
) -> DiscreteDistribution:
    """Construct a speculative-decoding acceptance-length distribution.

    Mathematical Model:
        For ``K = draft_tokens >= 1``, support is ``(1, 2, ..., K + 1)`` where
        index ``k in {0, ..., K}`` represents ``k`` accepted draft tokens plus
        one bonus token (``k + 1`` tokens/verify step):

        - ``truncated_geometric``: ``P(k) = p^k (1 - p)`` for ``k < K`` and
          ``P(K) = p^K``, with mean ``E[T] = (1 - p^(K + 1)) / (1 - p)``.
          Accepts either ``accept_prob = p in [0, 1]`` or ``target_mean in [1, K + 1]``
          (inverted via deterministic bisection).
        - ``beta_binomial``: ``P(k) = C(K, k) B(k + alpha, K - k + beta) / B(alpha, beta)``
          with ``m = (target_mean - 1) / K``, ``alpha = m * kappa``,
          ``beta = (1 - m) * kappa``, and ``kappa = concentration > 0``.
          Exact degenerate point masses at ``target_mean == 1`` or ``K + 1``.
        - ``uniform``: equal probability ``1 / (K + 1)`` across all outcomes.
        - ``degenerate``: point mass ``scale`` at the nearest integer in ``[1, K + 1]``.
        - ``histogram``: validates user-supplied non-negative integer ``weights``
          of length ``K + 1`` with positive sum without rescaling.

    Reference(s):
        infrarig/components/device/batching.py (``_parse_spec_params``).

    Applicability:
        Produces ``weights`` directly assignable to ``spec_serving_batcher@1``'s
        ``spec_accept_weights`` parameter.

    Simplifications & Omissions:
        Continuous PMFs are quantized to integer weights summing to ``scale`` via
        Hamilton apportionment; reported ``mean``, ``std``, ``p_min``, and ``p_max``
        are computed from the resulting integer weights.
    """
    k_draft = _validate_nonneg_int(draft_tokens, "draft_tokens", minimum=1)
    scale_i = _validate_nonneg_int(scale, "scale", minimum=1)
    if family not in _VALID_FAMILIES:
        raise ValueError(f"family must be one of {_VALID_FAMILIES}, got {family!r}")

    support: tuple[int | float, ...] = tuple(range(1, k_draft + 2))
    upper = float(k_draft + 1)
    params: dict[str, Any] = {"draft_tokens": k_draft, "scale": scale_i}

    if family == "truncated_geometric":
        if (accept_prob is None) == (target_mean is None):
            raise ValueError(
                "truncated_geometric requires exactly one of accept_prob or target_mean"
            )
        if accept_prob is not None:
            p = float(_validate_finite_real(accept_prob, "accept_prob"))
            if not (0.0 <= p <= 1.0):
                raise ValueError(f"accept_prob must lie in [0, 1], got {accept_prob!r}")
            params["accept_prob"] = _clean_zero(p)
        else:
            tm = float(_validate_finite_real(target_mean, "target_mean"))
            if not (1.0 <= tm <= upper):
                raise ValueError(f"target_mean must lie in [1, {upper}], got {target_mean!r}")
            p = _solve_trunc_geom_prob(k_draft, tm)
            params["target_mean"] = _clean_zero(tm)
            params["accept_prob"] = _clean_zero(p)
        w_tuple = _quantize_weights(_trunc_geom_probs(k_draft, p), scale_i)

    elif family == "beta_binomial":
        if target_mean is None or concentration is None:
            raise ValueError("beta_binomial requires both target_mean and concentration")
        tm = float(_validate_finite_real(target_mean, "target_mean"))
        if not (1.0 <= tm <= upper):
            raise ValueError(f"target_mean must lie in [1, {upper}], got {target_mean!r}")
        kappa = float(_validate_finite_real(concentration, "concentration"))
        if kappa <= 0.0:
            raise ValueError(f"concentration must be > 0, got {concentration!r}")
        params["target_mean"] = _clean_zero(tm)
        params["concentration"] = _clean_zero(kappa)
        w_tuple = _quantize_weights(_beta_binomial_probs(k_draft, tm, kappa), scale_i)

    elif family == "uniform":
        probs = [1.0 / float(k_draft + 1)] * (k_draft + 1)
        w_tuple = _quantize_weights(probs, scale_i)

    elif family == "degenerate":
        if target_mean is None:
            raise ValueError("degenerate requires target_mean")
        tm = float(_validate_finite_real(target_mean, "target_mean"))
        if not (1.0 <= tm <= upper):
            raise ValueError(f"target_mean must lie in [1, {upper}], got {target_mean!r}")
        idx = int(math.floor(tm - 1.0 + 0.5))
        idx = max(0, min(k_draft, idx))
        w_list = [0] * (k_draft + 1)
        w_list[idx] = scale_i
        w_tuple = tuple(w_list)
        params["target_mean"] = _clean_zero(tm)
        params["point_mass"] = int(support[idx])

    else:  # histogram
        if weights is None:
            raise ValueError("histogram requires weights")
        if not isinstance(weights, Sequence) or isinstance(weights, (str, bytes)):
            raise ValueError("histogram weights must be a sequence of integers")
        raw_w = list(weights)
        if len(raw_w) != k_draft + 1:
            raise ValueError(
                f"histogram weights must have length {k_draft + 1}, got {len(raw_w)}"
            )
        for item in raw_w:
            _validate_nonneg_int(item, "histogram weight", minimum=0)
        if sum(raw_w) <= 0:
            raise ValueError("histogram weights must have a strictly positive sum")
        w_tuple = tuple(raw_w)
        params["scale"] = sum(raw_w)

    mean, std, p_min, p_max = _moment_stats(support, w_tuple)
    dist_name = name if name is not None else f"{family}_k{k_draft}_m{mean:.2f}"
    return DiscreteDistribution(
        name=dist_name,
        family=family,
        params=params,
        support=support,
        weights=w_tuple,
        mean=mean,
        std=std,
        p_min=p_min,
        p_max=p_max,
    )


def spec_accept_no_prior_suite(
    draft_tokens: int,
    *,
    mean_points: int = 5,
    include_bimodal: bool = True,
    scale: int = 1000,
) -> tuple[DiscreteDistribution, ...]:
    """Generate a full-domain no-prior speculative acceptance distribution suite.

    Mathematical Model:
        Places ``mean_points >= 2`` evenly spaced mean anchors spanning the full
        physically feasible range ``[1, K + 1]`` where ``K = draft_tokens``:
        - Exact floor ``1.0`` (degenerate point mass at 1 token/step);
        - Interior anchors via ``truncated_geometric`` inverted to each mean;
        - Exact ceiling ``K + 1`` (degenerate point mass at ``K + 1`` tokens/step).
        When ``include_bimodal=True``, adds a matched-mean shape-comparison pair
        at the highest interior mean anchor (or midpoint when ``mean_points == 2``):
        concentrated Beta-Binomial (``kappa = 16.0``) vs bimodal ceiling-hugging
        Beta-Binomial (``kappa = 0.35``).

    Reference(s):
        infrarig/components/device/batching.py (``spec_accept_weights`` contract).

    Applicability:
        Stress-tests speculative decoding designs without assuming an unverified
        hardware acceptance mean or distribution shape.

    Simplifications & Omissions:
        Uses a single matched-mean shape pair by default; callers requiring
        broader dispersion sweeps can invoke ``spec_accept_distribution`` directly.
    """
    k_draft = _validate_nonneg_int(draft_tokens, "draft_tokens", minimum=1)
    n_pts = _validate_nonneg_int(mean_points, "mean_points", minimum=2)
    scale_i = _validate_nonneg_int(scale, "scale", minimum=1)

    means = [1.0 + float(k_draft) * i / float(n_pts - 1) for i in range(n_pts)]
    dists: list[DiscreteDistribution] = []
    for idx, m in enumerate(means):
        if idx == 0:
            dists.append(
                spec_accept_distribution(
                    k_draft,
                    family="degenerate",
                    target_mean=1.0,
                    scale=scale_i,
                    name=f"floor_{1.0:.2f}",
                )
            )
        elif idx == n_pts - 1:
            ceiling = float(k_draft + 1)
            dists.append(
                spec_accept_distribution(
                    k_draft,
                    family="degenerate",
                    target_mean=ceiling,
                    scale=scale_i,
                    name=f"ceiling_{ceiling:.2f}",
                )
            )
        else:
            dists.append(
                spec_accept_distribution(
                    k_draft,
                    family="truncated_geometric",
                    target_mean=m,
                    scale=scale_i,
                    name=f"geom_{m:.2f}",
                )
            )

    if include_bimodal:
        interior = means[1:-1]
        anchor = interior[-1] if interior else 1.0 + 0.5 * float(k_draft)
        dists.append(
            spec_accept_distribution(
                k_draft,
                family="beta_binomial",
                target_mean=anchor,
                concentration=16.0,
                scale=scale_i,
                name=f"concentrated_{anchor:.2f}",
            )
        )
        dists.append(
            spec_accept_distribution(
                k_draft,
                family="beta_binomial",
                target_mean=anchor,
                concentration=0.35,
                scale=scale_i,
                name=f"bimodal_ceiling_{anchor:.2f}",
            )
        )

    return tuple(dists)


@dataclass(frozen=True)
class UncertainFactor:
    """Declarative representation of one uncertain physical parameter axis.

    Mathematical Model:
        Specifies a bounded feasible interval ``bounds = (lo, hi)`` with
        ``lo <= hi`` and a finite tuple of deterministic scenario probes
        ``{(label, value, shape, payload)}`` covering that domain.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md and docs/zh/ARCHITECTURE_V03B.md.

    Applicability:
        Input to ``build_no_prior_scenarios`` for 1D axis sweeps or Cartesian
        design-space grids without assuming prior densities.

    Simplifications & Omissions:
        Encodes discrete representative probes rather than continuous measure
        objects.
    """

    name: str
    kind: str
    bounds: tuple[float, float]
    unit: str = ""
    description: str = ""
    scenarios: tuple[dict[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, "UncertainFactor.name")
        _validate_nonempty_str(self.kind, "UncertainFactor.kind")
        if not isinstance(self.unit, str):
            raise ValueError("UncertainFactor.unit must be a string")
        if not isinstance(self.description, str):
            raise ValueError("UncertainFactor.description must be a string")
        if len(self.bounds) != 2:
            raise ValueError("UncertainFactor.bounds must be a 2-tuple (lo, hi)")
        lo = _clean_zero(float(_validate_finite_real(self.bounds[0], "bounds[0]")))
        hi = _clean_zero(float(_validate_finite_real(self.bounds[1], "bounds[1]")))
        if lo > hi:
            raise ValueError(f"UncertainFactor.bounds must satisfy lo <= hi, got ({lo}, {hi})")
        object.__setattr__(self, "bounds", (lo, hi))

        normalized: list[dict[str, Any]] = []
        seen_labels: set[str] = set()
        for sc in self.scenarios:
            if not isinstance(sc, Mapping):
                raise ValueError("each scenario entry must be a mapping")
            for req in ("label", "value", "shape", "payload"):
                if req not in sc:
                    raise ValueError(f"scenario entry missing required key {req!r}")
            label = _validate_nonempty_str(sc["label"], "scenario.label")
            if label in seen_labels:
                raise ValueError(f"duplicate scenario label {label!r} in factor {self.name!r}")
            seen_labels.add(label)
            shape = _validate_nonempty_str(sc["shape"], "scenario.shape")
            val = _clean_zero(float(_validate_finite_real(sc["value"], "scenario.value")))
            payload = sc["payload"]
            if not isinstance(payload, Mapping):
                raise ValueError("scenario.payload must be a mapping")
            normalized.append(
                {
                    "label": label,
                    "value": val,
                    "shape": shape,
                    "payload": _json_sanitize(dict(payload)),
                }
            )
        object.__setattr__(self, "scenarios", tuple(normalized))

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-safe dictionary representation.

        Mathematical Model:
            Direct structural serialization of bounds, unit, metadata, and
            scenario probe payloads.

        Reference(s):
            infrarig/analysis/dse.py (``_json_sanitize`` contract).

        Applicability:
            Archiving or logging uncertainty factor definitions.

        Simplifications & Omissions:
            Tuples are emitted as JSON arrays.
        """
        return {
            "name": self.name,
            "kind": self.kind,
            "bounds": [self.bounds[0], self.bounds[1]],
            "unit": self.unit,
            "description": self.description,
            "scenarios": _json_sanitize(list(self.scenarios)),
        }


def _spec_shape_label(dist: DiscreteDistribution) -> str:
    if dist.name.startswith("floor_"):
        return "floor"
    if dist.name.startswith("ceiling_"):
        return "ceiling"
    if dist.name.startswith("concentrated_"):
        return "concentrated"
    if dist.name.startswith("bimodal_"):
        return "bimodal"
    if dist.family == "truncated_geometric":
        return "geometric"
    if dist.family == "beta_binomial":
        kappa = float(dist.params.get("concentration", 1.0))
        return "bimodal" if kappa < 1.0 else "concentrated"
    return dist.family


def spec_accept_factor(
    name: str = "spec_accept",
    draft_tokens: int = 7,
    *,
    mean_points: int = 5,
    include_bimodal: bool = True,
    scale: int = 1000,
) -> UncertainFactor:
    """Build an ``UncertainFactor`` spanning feasible speculative acceptance lengths.

    Mathematical Model:
        Wraps ``spec_accept_no_prior_suite(draft_tokens, ...)`` over the full
        physical interval ``[1, K + 1]`` tokens/verify step, emitting payloads
        ``{"spec_draft_tokens": K, "spec_accept_weights": list(dist.weights)}``.

    Reference(s):
        infrarig/components/device/batching.py (``_parse_spec_params``).

    Applicability:
        Direct input to ``build_no_prior_scenarios`` for speculative decoding
        sensitivity sweeps without unverified acceptance priors.

    Simplifications & Omissions:
        Discrete integer-weight distributions quantized at resolution ``1 / scale``.
    """
    dists = spec_accept_no_prior_suite(
        draft_tokens,
        mean_points=mean_points,
        include_bimodal=include_bimodal,
        scale=scale,
    )
    scenarios = tuple(
        {
            "label": d.name,
            "value": float(d.params.get("target_mean", d.mean)),
            "shape": _spec_shape_label(d),
            "payload": {
                "spec_draft_tokens": draft_tokens,
                "spec_accept_weights": list(d.weights),
            },
        }
        for d in dists
    )
    return UncertainFactor(
        name=name,
        kind="spec_accept",
        bounds=(1.0, float(draft_tokens + 1)),
        unit="tokens/step",
        description=(
            f"Full-domain speculative acceptance distribution (K={draft_tokens}) "
            "including floor, ceiling, truncated-geometric means, and optional "
            "matched-mean concentrated vs bimodal shape pairs."
        ),
        scenarios=scenarios,
    )


def _fmt_level(lvl: float) -> str:
    if abs(lvl * 100.0 - round(lvl * 100.0)) <= 1e-9:
        return f"{lvl:.2f}"
    return f"{lvl:.6g}"


def resolve_spec_accept_weights(
    draft_tokens: int,
    level: float,
    *,
    shape: str = "geometric",
    scale: int = 1000,
) -> list[int]:
    """Map a normalized speculative acceptance level in ``[0, 1]`` to integer weights for any ``K``.

    Mathematical Model:
        For draft length ``K = draft_tokens >= 1`` and normalized level
        ``u in [0, 1]``, maps linearly onto target mean acceptance length:
            E[T] = 1 + u * K  in [1, K + 1],
        and delegates PMF synthesis and Hamilton integer quantization (summing
        to ``scale``) to ``spec_accept_distribution`` according to ``shape``:
        - ``"geometric"`` / ``"truncated_geometric"``: truncated geometric
          inverted via bisection to ``target_mean = E[T]``.
        - ``"floor"`` (requires ``u == 0.0``): degenerate point mass at ``1``.
        - ``"ceiling"`` (requires ``u == 1.0``): degenerate point mass at ``K + 1``.
        - ``"degenerate"``: degenerate point mass nearest ``E[T]``.
        - ``"uniform"``: uniform weights across ``{1, ..., K + 1}``.
        - ``"concentrated"``: Beta-Binomial at ``target_mean = E[T]`` with ``kappa = 16.0``.
        - ``"bimodal"``: Beta-Binomial at ``target_mean = E[T]`` with ``kappa = 0.35``.

    Reference(s):
        infrarig/components/device/batching.py (``_parse_spec_params``) and
        ``spec_accept_distribution`` / ``spec_accept_no_prior_suite`` in this module.

    Applicability:
        Variant builders comparing heterogeneous draft lengths ``K`` within a
        single uncertainty sweep generated by ``spec_accept_level_factor()``.

    Simplifications & Omissions:
        Continuous PMFs are quantized to integer weights summing to ``scale``
        with at most ``1 / scale`` per-bin rounding error. Beta-Binomial dispersion
        anchors (``kappa = 16.0`` and ``0.35``) match ``spec_accept_no_prior_suite``.
    """
    k_draft = _validate_nonneg_int(draft_tokens, "draft_tokens", minimum=1)
    lvl = _clean_zero(float(_validate_finite_real(level, "level")))
    if not (0.0 <= lvl <= 1.0):
        raise ValueError(f"level must lie in [0, 1], got {level!r}")
    scale_i = _validate_nonneg_int(scale, "scale", minimum=1)
    shape_key = _validate_nonempty_str(shape, "shape").strip().lower()

    upper = float(k_draft + 1)
    target_mean = min(upper, max(1.0, 1.0 + lvl * float(k_draft)))

    if shape_key in ("geometric", "truncated_geometric"):
        dist = spec_accept_distribution(
            k_draft,
            family="truncated_geometric",
            target_mean=target_mean,
            scale=scale_i,
        )
    elif shape_key == "floor":
        if lvl != 0.0:
            raise ValueError(f"shape='floor' requires level == 0.0, got {level!r}")
        dist = spec_accept_distribution(
            k_draft,
            family="degenerate",
            target_mean=1.0,
            scale=scale_i,
        )
    elif shape_key == "ceiling":
        if lvl != 1.0:
            raise ValueError(f"shape='ceiling' requires level == 1.0, got {level!r}")
        dist = spec_accept_distribution(
            k_draft,
            family="degenerate",
            target_mean=upper,
            scale=scale_i,
        )
    elif shape_key == "degenerate":
        dist = spec_accept_distribution(
            k_draft,
            family="degenerate",
            target_mean=target_mean,
            scale=scale_i,
        )
    elif shape_key == "uniform":
        dist = spec_accept_distribution(
            k_draft,
            family="uniform",
            scale=scale_i,
        )
    elif shape_key == "concentrated":
        dist = spec_accept_distribution(
            k_draft,
            family="beta_binomial",
            target_mean=target_mean,
            concentration=16.0,
            scale=scale_i,
        )
    elif shape_key == "bimodal":
        dist = spec_accept_distribution(
            k_draft,
            family="beta_binomial",
            target_mean=target_mean,
            concentration=0.35,
            scale=scale_i,
        )
    else:
        raise ValueError(
            "shape must be one of ('geometric', 'truncated_geometric', 'floor', "
            "'ceiling', 'degenerate', 'uniform', 'concentrated', 'bimodal'), "
            f"got {shape!r}"
        )
    return list(dist.weights)


def spec_accept_level_factor(
    name: str = "spec_accept_level",
    levels: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    include_bimodal: bool = False,
) -> UncertainFactor:
    """Build a cross-``K`` normalized speculative acceptance ``UncertainFactor``.

    Mathematical Model:
        Represents speculative acceptance quality over the dimensionless interval
        ``u in [0.0, 1.0]`` (corresponding to ``E[T] = 1 + u * K`` for any draft
        length ``K >= 1``) instead of baking fixed-length ``spec_accept_weights``
        into scenario payloads. Each scenario stores:
            {"spec_accept_level": float(u), "spec_accept_shape": shape},
        where ``u == 0.0`` uses ``shape="floor"``, ``u == 1.0`` uses
        ``shape="ceiling"``, and interior levels use ``shape="geometric"``.
        When ``include_bimodal=True``, appends a matched-level dispersion pair
        (``shape="concentrated"`` vs ``shape="bimodal"``) at the highest interior
        level (or ``0.5`` when no interior level is supplied).

    Reference(s):
        ``resolve_spec_accept_weights`` and ``spec_accept_factor`` in this module;
        docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        Single uncertainty sweeps comparing variants with different draft lengths
        ``K`` (e.g., ``spec=2`` vs ``spec=3`` vs ``spec=7``). Each variant resolves
        its own weights inside ``build_model(scenario)`` via
        ``resolve_spec_accept_weights(K, scenario["spec_accept_level"], shape=scenario["spec_accept_shape"])``.

    Simplifications & Omissions:
        Emits normalized ``(level, shape)`` descriptors rather than precomputed
        weight vectors. Uses fixed ``kappa = 16.0`` (concentrated) and
        ``kappa = 0.35`` (bimodal) when ``include_bimodal=True``.
    """
    _validate_nonempty_str(name, "name")
    if not isinstance(levels, Sequence) or isinstance(levels, (str, bytes)):
        raise ValueError("levels must be a non-empty sequence of floats in [0, 1]")
    if len(levels) == 0:
        raise ValueError("levels must be non-empty")

    seen_vals: set[float] = set()
    level_vals: list[float] = []
    for raw_lvl in levels:
        lvl = _clean_zero(float(_validate_finite_real(raw_lvl, "level")))
        if not (0.0 <= lvl <= 1.0):
            raise ValueError(f"each level must lie in [0, 1], got {raw_lvl!r}")
        if lvl in seen_vals:
            raise ValueError(f"duplicate level value {lvl!r} in factor {name!r}")
        seen_vals.add(lvl)
        level_vals.append(lvl)
    level_vals.sort()

    scenarios: list[dict[str, Any]] = []
    for lvl in level_vals:
        if lvl == 0.0:
            shape = "floor"
            label = f"floor_{_fmt_level(lvl)}"
        elif lvl == 1.0:
            shape = "ceiling"
            label = f"ceiling_{_fmt_level(lvl)}"
        else:
            shape = "geometric"
            label = f"geom_{_fmt_level(lvl)}"
        scenarios.append(
            {
                "label": label,
                "value": lvl,
                "shape": shape,
                "payload": {
                    "spec_accept_level": lvl,
                    "spec_accept_shape": shape,
                },
            }
        )

    if include_bimodal:
        interior = [lvl for lvl in level_vals if 0.0 < lvl < 1.0]
        anchor = interior[-1] if interior else 0.5
        anchor_str = _fmt_level(anchor)
        scenarios.append(
            {
                "label": f"concentrated_{anchor_str}",
                "value": anchor,
                "shape": "concentrated",
                "payload": {
                    "spec_accept_level": anchor,
                    "spec_accept_shape": "concentrated",
                },
            }
        )
        scenarios.append(
            {
                "label": f"bimodal_{anchor_str}",
                "value": anchor,
                "shape": "bimodal",
                "payload": {
                    "spec_accept_level": anchor,
                    "spec_accept_shape": "bimodal",
                },
            }
        )

    return UncertainFactor(
        name=name,
        kind="spec_accept",
        bounds=(0.0, 1.0),
        unit="norm",
        description=(
            "Cross-K normalized speculative acceptance level in [0, 1] "
            "(E[T] = 1 + level * K), resolved per variant via "
            "resolve_spec_accept_weights()."
        ),
        scenarios=tuple(scenarios),
    )


def _linear_grid(lo: float, hi: float, n_points: int) -> list[float]:
    if n_points == 1 or lo == hi:
        return [_clean_zero(lo)] * n_points if lo != hi else [_clean_zero(lo)]
    return [_clean_zero(lo + (hi - lo) * i / float(n_points - 1)) for i in range(n_points)]


def sparse_attention_factor(
    name: str = "sparse_kv_retention",
    *,
    min_retention: float = 0.05,
    max_retention: float = 1.0,
    n_points: int = 5,
    include_tile_union: bool = False,
) -> UncertainFactor:
    """Build an ``UncertainFactor`` spanning sparse attention KV retention ratios.

    Mathematical Model:
        Evaluates ``n_points`` evenly spaced retention ratios
        ``r in [min_retention, max_retention] subset (0, 1]``. When
        ``include_tile_union=True``, adds ``attn_tile_union_factor = 1.0`` on the
        base grid and appends a matched-retention scattered-tile probe
        (``attn_tile_union_factor = 4.0``, ``shape="scattered"``) versus
        clustered tiles (``1.0``, ``shape="clustered"``) at the midpoint anchor.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md (no-prior sparse attention bounds).

    Applicability:
        Sensitivity analysis of sparse KV selection methods (e.g., QSA/DSA) where
        workload-dependent retention ratio and page-union amplification are unknown.

    Simplifications & Omissions:
        Models retention as a scalar average ratio rather than per-layer or
        per-head retention distributions.
    """
    lo = float(_validate_finite_real(min_retention, "min_retention"))
    hi = float(_validate_finite_real(max_retention, "max_retention"))
    n_pts = _validate_nonneg_int(n_points, "n_points", minimum=2)
    if not (0.0 < lo <= hi <= 1.0):
        raise ValueError(
            f"sparse retention bounds must satisfy 0 < min_retention <= max_retention <= 1, got ({lo}, {hi})"
        )
    vals = _linear_grid(lo, hi, n_pts)
    scenarios: list[dict[str, Any]] = []
    for v in vals:
        payload: dict[str, Any] = {name: v}
        if include_tile_union:
            payload["attn_tile_union_factor"] = 1.0
        scenarios.append(
            {
                "label": f"ret_{v:.4g}",
                "value": v,
                "shape": "grid",
                "payload": payload,
            }
        )
    if include_tile_union:
        mid = vals[len(vals) // 2]
        scenarios.append(
            {
                "label": f"ret_{mid:.4g}_clustered",
                "value": mid,
                "shape": "clustered",
                "payload": {name: mid, "attn_tile_union_factor": 1.0},
            }
        )
        scenarios.append(
            {
                "label": f"ret_{mid:.4g}_scattered",
                "value": mid,
                "shape": "scattered",
                "payload": {name: mid, "attn_tile_union_factor": 4.0},
            }
        )
    return UncertainFactor(
        name=name,
        kind="sparse_attention",
        bounds=(lo, hi),
        unit="ratio",
        description="Sparse attention KV token retention ratio across its feasible interval.",
        scenarios=tuple(scenarios),
    )


def tile_union_factor_spec(
    name: str = "attn_tile_union_factor",
    *,
    lo: float = 1.0,
    hi: float = 4.0,
    n_points: int = 5,
) -> UncertainFactor:
    """Build an ``UncertainFactor`` for sparse-attention page/tile-union amplification.

    Mathematical Model:
        Linearly partitions ``[lo, hi]`` with ``1.0 <= lo <= hi`` into ``n_points``
        probes measuring the multiplier between logical retained tokens and
        physical KV tiles fetched due to scattered token positions.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        Quantifying paged-KV memory amplification under sparse index selection.

    Simplifications & Omissions:
        Treats amplification as a scalar multiplier independent of sequence length
        or query-head grouping.
    """
    lo_f = float(_validate_finite_real(lo, "lo"))
    hi_f = float(_validate_finite_real(hi, "hi"))
    n_pts = _validate_nonneg_int(n_points, "n_points", minimum=2)
    if lo_f < 1.0 or lo_f > hi_f:
        raise ValueError(f"tile_union bounds must satisfy 1.0 <= lo <= hi, got ({lo_f}, {hi_f})")
    vals = _linear_grid(lo_f, hi_f, n_pts)
    scenarios = tuple(
        {
            "label": f"tu_{v:.4g}",
            "value": v,
            "shape": "grid",
            "payload": {name: v},
        }
        for v in vals
    )
    return UncertainFactor(
        name=name,
        kind="tile_union",
        bounds=(lo_f, hi_f),
        unit="factor",
        description="Sparse attention physical-tile-to-logical-token union amplification factor.",
        scenarios=scenarios,
    )


def routing_skew_factor(
    name: str = "routing_skew_bps",
    *,
    lo: int = 0,
    hi: int = 10_000,
    n_points: int = 5,
) -> UncertainFactor:
    """Build an ``UncertainFactor`` for MoE/expert routing skew in basis points.

    Mathematical Model:
        Linearly samples integer basis-point anchors across ``[lo, hi]`` inside
        ``[0, 10000]`` (where ``0`` denotes balanced routing and ``10000`` denotes
        maximum skew).

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        Sensitivity analysis of MoE load imbalance and all-to-all stragglers.

    Simplifications & Omissions:
        Scalar skew parameter does not encode full per-expert arrival histograms.
    """
    lo_i = _validate_nonneg_int(lo, "lo", minimum=0)
    hi_i = _validate_nonneg_int(hi, "hi", minimum=0)
    n_pts = _validate_nonneg_int(n_points, "n_points", minimum=2)
    if lo_i > hi_i or hi_i > 10_000:
        raise ValueError(f"routing_skew bounds must satisfy 0 <= lo <= hi <= 10000, got ({lo_i}, {hi_i})")
    if lo_i == hi_i:
        int_vals = [lo_i]
    else:
        int_vals = [
            int(math.floor(lo_i + (hi_i - lo_i) * i / float(n_pts - 1) + 0.5))
            for i in range(n_pts)
        ]
    scenarios = tuple(
        {
            "label": f"skew_{v}",
            "value": float(v),
            "shape": "grid",
            "payload": {name: v},
        }
        for v in int_vals
    )
    return UncertainFactor(
        name=name,
        kind="routing_skew",
        bounds=(float(lo_i), float(hi_i)),
        unit="bps",
        description="MoE expert routing skew in basis points (0=balanced, 10000=max skew).",
        scenarios=scenarios,
    )


def cache_hit_rate_factor(
    name: str = "prefix_hit_rate",
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    n_points: int = 5,
) -> UncertainFactor:
    """Build an ``UncertainFactor`` spanning prefix/KV cache hit rates in ``[0, 1]``.

    Mathematical Model:
        Linearly partitions ``[lo, hi] subset [0, 1]`` into ``n_points`` probes.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        Prefix-caching and radix-tree hit-rate sensitivity sweeps.

    Simplifications & Omissions:
        Models stationary mean hit rate rather than bursty session-local reuse.
    """
    lo_f = float(_validate_finite_real(lo, "lo"))
    hi_f = float(_validate_finite_real(hi, "hi"))
    n_pts = _validate_nonneg_int(n_points, "n_points", minimum=2)
    if not (0.0 <= lo_f <= hi_f <= 1.0):
        raise ValueError(f"cache hit rate bounds must satisfy 0 <= lo <= hi <= 1, got ({lo_f}, {hi_f})")
    vals = _linear_grid(lo_f, hi_f, n_pts)
    scenarios = tuple(
        {
            "label": f"hit_{v:.4g}",
            "value": v,
            "shape": "grid",
            "payload": {name: v},
        }
        for v in vals
    )
    return UncertainFactor(
        name=name,
        kind="cache_hit_rate",
        bounds=(lo_f, hi_f),
        unit="ratio",
        description="Prefix/KV cache hit rate across its feasible [0, 1] interval.",
        scenarios=scenarios,
    )


def continuous_factor(
    name: str,
    lo: float,
    hi: float,
    *,
    n_points: int = 5,
    unit: str = "",
    description: str = "",
    log_scale: bool = False,
) -> UncertainFactor:
    """Build a generic continuous ``UncertainFactor`` with linear or log spacing.

    Mathematical Model:
        For ``t_i = i / (n_points - 1)`` with ``i = 0, ..., n_points - 1``:
        - Linear scale: ``x_i = lo + (hi - lo) * t_i``;
        - Log scale (requires ``lo > 0``): ``x_i = exp(ln(lo) + (ln(hi) - ln(lo)) * t_i)``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md.

    Applicability:
        General bounded continuous parameters (bandwidth, latency, arrival rate,
        headroom factors, etc.) under no-prior axis or Cartesian sweeps.

    Simplifications & Omissions:
        Fixed uniform grid spacing in linear or log coordinates; does not adapt
        grid density around suspected thresholds.
    """
    _validate_nonempty_str(name, "name")
    lo_f = float(_validate_finite_real(lo, "lo"))
    hi_f = float(_validate_finite_real(hi, "hi"))
    n_pts = _validate_nonneg_int(n_points, "n_points", minimum=2)
    if lo_f > hi_f:
        raise ValueError(f"bounds must satisfy lo <= hi, got ({lo_f}, {hi_f})")
    if log_scale:
        if lo_f <= 0.0:
            raise ValueError(f"log_scale requires lo > 0, got {lo_f!r}")
        if lo_f == hi_f:
            vals = [_clean_zero(lo_f)]
        else:
            l0 = math.log(lo_f)
            l1 = math.log(hi_f)
            vals = [
                _clean_zero(math.exp(l0 + (l1 - l0) * i / float(n_pts - 1)))
                for i in range(n_pts)
            ]
    else:
        vals = _linear_grid(lo_f, hi_f, n_pts)
    scenarios = tuple(
        {
            "label": f"{v:.4g}",
            "value": v,
            "shape": "grid",
            "payload": {name: v},
        }
        for v in vals
    )
    return UncertainFactor(
        name=name,
        kind="continuous",
        bounds=(lo_f, hi_f),
        unit=unit,
        description=description or f"Continuous bounded factor {name!r}.",
        scenarios=scenarios,
    )


def _matches_nominal(payload: Mapping[str, Any], nominal: Mapping[str, Any]) -> bool:
    if not nominal:
        return False
    return all(k in nominal and nominal[k] == v for k, v in payload.items())


def build_no_prior_scenarios(
    factors: Sequence[UncertainFactor],
    *,
    mode: ScenarioMode = "axis_sweep",
    nominal: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Expand uncertain factors into scenario dicts and provenance metadata.

    Mathematical Model:
        Given factors ``F_1, ..., F_d`` with scenario lists ``S_j`` and optional
        nominal baseline configuration ``x_0``:
        - ``mode="axis_sweep"`` produces ``sum_j |S_j|`` one-factor-at-a-time
          scenarios overriding ``x_0`` with each scenario payload.
        - ``mode="cartesian"`` produces ``prod_j |S_j|`` joint scenarios merging
          payloads in factor order over ``x_0``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md and docs/zh/ARCHITECTURE_V03B.md.

    Applicability:
        Feeds directly into ``run_research_study`` or ``run_workspace_dse``.
        Metadata preserves ``factor``, ``label``, ``value``, ``shape``, and
        ``is_baseline_anchor`` for downstream sensitivity decomposition.

    Simplifications & Omissions:
        Axis sweeps omit multi-factor interaction corners; Cartesian sweeps grow
        multiplicatively with factor count.
    """
    factor_list = list(factors)
    if not factor_list:
        raise ValueError("at least one UncertainFactor is required")
    if mode not in _VALID_SCENARIO_MODES:
        raise ValueError(f"mode must be one of {_VALID_SCENARIO_MODES}, got {mode!r}")

    seen_names: set[str] = set()
    for f in factor_list:
        if f.name in seen_names:
            raise ValueError(f"duplicate factor name: {f.name!r}")
        if not f.scenarios:
            raise ValueError(f"factor {f.name!r} has no scenarios")
        seen_names.add(f.name)

    base = _json_sanitize(dict(nominal)) if nominal else {}
    scenarios: dict[str, dict[str, Any]] = {}
    meta: dict[str, dict[str, Any]] = {}

    if mode == "axis_sweep":
        for f in factor_list:
            for sc in f.scenarios:
                sid = f"{f.name}__{sc['label']}"
                if sid in scenarios:
                    raise ValueError(f"duplicate generated scenario id: {sid!r}")
                payload = _json_sanitize(dict(sc["payload"]))
                merged = dict(base)
                merged.update(payload)
                scenarios[sid] = merged
                meta[sid] = {
                    "factor": f.name,
                    "label": sc["label"],
                    "value": _json_number(sc["value"], "value"),
                    "shape": sc["shape"],
                    "is_baseline_anchor": _matches_nominal(payload, base),
                }
    else:
        for combo in itertools.product(*(f.scenarios for f in factor_list)):
            sid = "__".join(f"{f.name}={sc['label']}" for f, sc in zip(factor_list, combo))
            if sid in scenarios:
                raise ValueError(f"duplicate generated scenario id: {sid!r}")
            merged = dict(base)
            combined_payload: dict[str, Any] = {}
            per_factor: dict[str, dict[str, Any]] = {}
            for f, sc in zip(factor_list, combo):
                p = _json_sanitize(dict(sc["payload"]))
                merged.update(p)
                combined_payload.update(p)
                per_factor[f.name] = {
                    "label": sc["label"],
                    "value": _json_number(sc["value"], "value"),
                    "shape": sc["shape"],
                }
            scenarios[sid] = merged
            meta[sid] = {
                "factor": factor_list[0].name if len(factor_list) == 1 else "cartesian",
                "label": "|".join(sc["label"] for sc in combo),
                "value": (
                    _json_number(combo[0]["value"], "value") if len(factor_list) == 1 else None
                ),
                "shape": combo[0]["shape"] if len(factor_list) == 1 else "cartesian",
                "is_baseline_anchor": _matches_nominal(combined_payload, base),
                "factors": per_factor,
            }

    return scenarios, meta


def _representative_point(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return min(
        group,
        key=lambda p: (
            _PRIMARY_SHAPE_PRIORITY.get(str(p.get("shape", "")), 99),
            str(p.get("shape", "")),
            str(p.get("scenario_id", "")),
        ),
    )


def summarize_uncertainty_sensitivity(
    records_by_scenario: Mapping[str, Sequence[EvaluationRecord]],
    scenario_meta: Mapping[str, Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    *,
    baseline_id: str | None = None,
    primary_objective: str | None = None,
    tie_fraction: float = 0.03,
    budget_k: int = 2,
) -> dict[str, Any]:
    """Summarize deterministic physical-domain envelopes, reversals, and shape shifts.

    Mathematical Model:
        Given evaluation records across scenarios ``s in S`` with metadata
        ``(factor, label, value, shape)``, objectives ``m in M``, and primary
        objective ``m*``:
        - Variant envelopes report ``(min, median, max)`` over feasible scenarios
          and percentage spread ``100 * (max - min) / max(|median|, 1e-12)``.
        - DSE shortlist reuses ``select_shortlist`` for strict K=1 abstention,
          unanimous exclusions, and Minimax-Regret Top-K selection.
        - Along each ordered factor axis (distinct scalar ``value`` anchors,
          selecting one canonical representative per value when multiple shapes
          coexist), detects ranking reversal brackets where the winning variant
          changes and feasibility cliff brackets where any candidate's status changes.
        - Across matched-mean scenario pairs sharing ``factor`` and scalar ``value``
          with differing ``shape``, computes maximum absolute and relative shift
              rel_pct = 100 * |y_a - y_b| / max(|y_a|, |y_b|, 1e-12)
          and flags whether the winning variant flipped.
        - Synthesizes one ``HypothesisSpec``-compatible dictionary per distinct
          winning feasible variant across scenarios.

    Reference(s):
        infrarig/analysis/dse.py (``select_shortlist``),
        infrarig/analysis/research.py (``HypothesisSpec``),
        docs/zh/ARCHITECTURE_V03A.md, and docs/zh/ARCHITECTURE_V03B.md.

    Applicability:
        Pure Layer 1 post-processing for no-prior uncertainty studies; strictly
        JSON-safe (``allow_nan=False``).

    Simplifications & Omissions:
        Reports deterministic envelopes without assigning prior probabilities or
        confidence intervals. Multi-factor ``"cartesian"`` rows contribute to
        variant envelopes, shortlist, and regime hypotheses, while 1D reversal
        curves are extracted strictly from single-factor rows.
    """
    if not records_by_scenario:
        raise ValueError("records_by_scenario must be non-empty")
    if not isinstance(scenario_meta, Mapping):
        raise ValueError(
            "scenario_meta must be a mapping keyed by scenario_id "
            "(e.g. {scenario_id: {'factor': str, 'label': str, 'value': float, 'shape': str}}, "
            "as returned by build_no_prior_scenarios()), "
            f"got {type(scenario_meta).__name__}"
        )
    objs = _validate_objectives(objectives)
    primary = _resolve_primary(objs, primary_objective)
    if baseline_id is not None:
        _validate_nonempty_str(baseline_id, "baseline_id")

    sl_raw = select_shortlist(
        records_by_scenario,
        objs,
        budget_k=budget_k,
        tie_fraction=tie_fraction,
        primary_objective=primary.name,
    )
    scenario_ids = list(records_by_scenario.keys())
    rec_map: dict[str, dict[str, EvaluationRecord]] = {
        sid: {r.candidate_id: r for r in records_by_scenario[sid]}
        for sid in scenario_ids
    }
    all_candidates = sorted(rec_map[scenario_ids[0]].keys())

    # 1. Variant envelopes across all scenarios (feasible values only).
    variant_envelopes: dict[str, dict[str, Any]] = {}
    for cid in all_candidates:
        feas_sids = [sid for sid in scenario_ids if rec_map[sid][cid].status == "feasible"]
        entry: dict[str, Any] = {
            "feasible_count": len(feas_sids),
            "total_scenarios": len(scenario_ids),
            "objectives": {},
        }
        for obj in objs:
            vals = [
                _clean_zero(float(rec_map[sid][cid].objectives[obj.name]))
                for sid in feas_sids
                if obj.name in rec_map[sid][cid].objectives
            ]
            if vals:
                vmin = _clean_zero(min(vals))
                vmax = _clean_zero(max(vals))
                vmed = _median(vals)
                denom = max(abs(vmed), _EPS_DENOM)
                spread_pct = _clean_zero(100.0 * (vmax - vmin) / denom)
                obj_env = {
                    "min": vmin,
                    "median": vmed,
                    "max": vmax,
                    "spread_pct": spread_pct,
                    "feasible_count": len(vals),
                    "total_scenarios": len(scenario_ids),
                }
            else:
                obj_env = {
                    "min": None,
                    "median": None,
                    "max": None,
                    "spread_pct": None,
                    "feasible_count": 0,
                    "total_scenarios": len(scenario_ids),
                }
            entry["objectives"][obj.name] = obj_env
        variant_envelopes[cid] = entry

    # 2. Per-scenario winners and DSE summary.
    per_scenario_meta = sl_raw["per_scenario"]
    winner_counts: dict[str, int] = {}
    abstention_count = 0
    winners_to_sids: dict[str, list[str]] = {}
    for sid in scenario_ids:
        winner = per_scenario_meta[sid]["winner"]
        if winner is None:
            abstention_count += 1
        else:
            winner_counts[winner] = winner_counts.get(winner, 0) + 1
            winners_to_sids.setdefault(winner, []).append(sid)

    sorted_winner_counts = {
        k: winner_counts[k]
        for k in sorted(winner_counts, key=lambda w: (-winner_counts[w], w))
    }
    sl_trimmed = _json_sanitize({k: v for k, v in sl_raw.items() if k != "pareto_by_scenario"})
    dse_summary = {
        "shortlist": sl_trimmed,
        "unanimous_exclusions": _json_sanitize(sl_raw["unanimous_exclusions"]),
        "consensus_choice": sl_raw["consensus_choice"],
        "winner_counts": sorted_winner_counts,
        "abstention_count": abstention_count,
    }

    # 3. Single-factor ordered sweeps, ranking reversals, feasibility cliffs & shape sensitivity.
    by_factor: dict[str, list[str]] = {}
    for sid in scenario_ids:
        meta = scenario_meta.get(sid)
        if not meta:
            continue
        fname = str(meta.get("factor", ""))
        fval = meta.get("value")
        if not fname or fname == "cartesian" or fval is None:
            continue
        by_factor.setdefault(fname, []).append(sid)

    factor_sweeps: dict[str, dict[str, Any]] = {}
    shape_sensitivity: list[dict[str, Any]] = []

    for fname in sorted(by_factor):
        f_sids = by_factor[fname]
        points: list[dict[str, Any]] = []
        for sid in f_sids:
            meta = scenario_meta[sid]
            val = _clean_zero(float(_validate_finite_real(meta["value"], "scenario_meta.value")))
            shape = str(meta.get("shape", "grid"))
            label = str(meta.get("label", sid))
            winner = per_scenario_meta[sid]["winner"]
            best_obj: float | None = None
            feas = [
                rec_map[sid][cid]
                for cid in all_candidates
                if rec_map[sid][cid].status == "feasible"
            ]
            if feas:
                feas.sort(
                    key=lambda r: (
                        float(_signed_value(r.objectives[primary.name], primary.direction)),
                        r.candidate_id,
                    )
                )
                best_obj = _clean_zero(float(feas[0].objectives[primary.name]))
            obj_by_var = {
                cid: {
                    o.name: _clean_zero(float(rec_map[sid][cid].objectives[o.name]))
                    for o in objs
                    if o.name in rec_map[sid][cid].objectives
                }
                for cid in all_candidates
            }
            status_by_var = {cid: rec_map[sid][cid].status for cid in all_candidates}
            points.append(
                {
                    "scenario_id": sid,
                    "label": label,
                    "value": val,
                    "shape": shape,
                    "winner": winner,
                    "best_objective": best_obj,
                    "objectives_by_variant": obj_by_var,
                    "status_by_variant": status_by_var,
                }
            )
        points.sort(key=lambda p: (p["value"], p["shape"], p["scenario_id"]))

        # Group by rounded scalar value for axis curves vs matched-mean shape comparisons.
        val_groups: dict[float, list[dict[str, Any]]] = {}
        for p in points:
            key = round(p["value"], 9)
            val_groups.setdefault(key, []).append(p)

        ordered_keys = sorted(val_groups)
        axis_curve = [_representative_point(val_groups[k]) for k in ordered_keys]

        ranking_reversals: list[dict[str, Any]] = []
        feasibility_cliffs: list[dict[str, Any]] = []
        for left, right in zip(axis_curve, axis_curve[1:]):
            if left["winner"] != right["winner"]:
                ranking_reversals.append(
                    {
                        "lo_val": left["value"],
                        "hi_val": right["value"],
                        "left_scenario": left["scenario_id"],
                        "right_scenario": right["scenario_id"],
                        "left_winner": left["winner"],
                        "right_winner": right["winner"],
                    }
                )
            for cid in all_candidates:
                l_st = left["status_by_variant"][cid]
                r_st = right["status_by_variant"][cid]
                if l_st != r_st:
                    feasibility_cliffs.append(
                        {
                            "candidate_id": cid,
                            "lo_val": left["value"],
                            "hi_val": right["value"],
                            "left_scenario": left["scenario_id"],
                            "right_scenario": right["scenario_id"],
                            "left_status": l_st,
                            "right_status": r_st,
                        }
                    )

        for key in ordered_keys:
            grp = val_groups[key]
            for idx_a in range(len(grp)):
                for idx_b in range(idx_a + 1, len(grp)):
                    pa = grp[idx_a]
                    pb = grp[idx_b]
                    if pa["shape"] == pb["shape"]:
                        continue
                    per_obj_shift: dict[str, dict[str, Any]] = {}
                    overall_max_rel = 0.0
                    overall_max_info: dict[str, Any] | None = None
                    for obj in objs:
                        best_shift: dict[str, Any] | None = None
                        for cid in all_candidates:
                            if (
                                pa["status_by_variant"][cid] != "feasible"
                                or pb["status_by_variant"][cid] != "feasible"
                            ):
                                continue
                            va = pa["objectives_by_variant"][cid].get(obj.name)
                            vb = pb["objectives_by_variant"][cid].get(obj.name)
                            if va is None or vb is None:
                                continue
                            abs_d = _clean_zero(abs(va - vb))
                            denom = max(abs(va), abs(vb), _EPS_DENOM)
                            rel_pct = _clean_zero(100.0 * abs_d / denom)
                            if best_shift is None or rel_pct > best_shift["rel_pct"]:
                                best_shift = {
                                    "candidate_id": cid,
                                    "value_a": va,
                                    "value_b": vb,
                                    "abs_delta": abs_d,
                                    "rel_pct": rel_pct,
                                }
                        if best_shift is not None:
                            per_obj_shift[obj.name] = best_shift
                            if (
                                overall_max_info is None
                                or best_shift["rel_pct"] > overall_max_rel
                            ):
                                overall_max_rel = best_shift["rel_pct"]
                                overall_max_info = {
                                    "objective": obj.name,
                                    **best_shift,
                                }
                    shape_sensitivity.append(
                        {
                            "factor": fname,
                            "value": pa["value"],
                            "scenario_a": pa["scenario_id"],
                            "shape_a": pa["shape"],
                            "scenario_b": pb["scenario_id"],
                            "shape_b": pb["shape"],
                            "winner_a": pa["winner"],
                            "winner_b": pb["winner"],
                            "winner_flipped": pa["winner"] != pb["winner"],
                            "max_objective_shift": overall_max_info,
                            "per_objective_max_shift": per_obj_shift,
                        }
                    )

        vals_all = [p["value"] for p in points]
        factor_sweeps[fname] = {
            "factor": fname,
            "bounds": [min(vals_all), max(vals_all)],
            "n_points": len(points),
            "points": points,
            "axis_curve": axis_curve,
            "ranking_reversals": ranking_reversals,
            "feasibility_cliffs": feasibility_cliffs,
        }

    # 4. Auto-synthesized HypothesisSpec-compatible regime hypotheses (JSON-safe dicts).
    regime_hypotheses: list[dict[str, Any]] = []
    for winner in sorted(winners_to_sids):
        win_sids = tuple(sorted(winners_to_sids[winner]))
        spec = HypothesisSpec(
            hypothesis_id=f"regime_{winner}",
            description=(
                f"Variant {winner!r} is the optimal feasible regime "
                f"(wins {len(win_sids)} of {len(scenario_ids)} scenarios)."
            ),
            prior_weight=1.0,
            assumptions=win_sids,
            predicted_decision=winner,
        )
        regime_hypotheses.append(
            {
                "hypothesis_id": spec.hypothesis_id,
                "description": spec.description,
                "prior_weight": spec.prior_weight,
                "assumptions": list(spec.assumptions),
                "predicted_decision": spec.predicted_decision,
            }
        )

    return _json_sanitize(
        {
            "schema": 1,
            "prior_mode": "no_prior_physical_envelope",
            "prior_note": _PRIOR_NOTE,
            "baseline_id": baseline_id,
            "primary_objective": primary.name,
            "objectives": [_objective_to_dict(o) for o in objs],
            "variant_ids": all_candidates,
            "variant_envelopes": variant_envelopes,
            "dse_summary": dse_summary,
            "factor_sweeps": factor_sweeps,
            "shape_sensitivity": shape_sensitivity,
            "regime_hypotheses": regime_hypotheses,
        }
    )


def regime_hypotheses_as_specs(report: Mapping[str, Any]) -> list[HypothesisSpec]:
    """Convert serialized ``regime_hypotheses`` entries into ``HypothesisSpec`` instances.

    Mathematical Model:
        Identity projection from validated JSON dictionaries to immutable
        ``HypothesisSpec`` records consumable by ``plan_discriminating_probes()``.

    Reference(s):
        infrarig/analysis/research.py (``HypothesisSpec``).

    Applicability:
        Bridges JSON-safe ``summarize_uncertainty_sensitivity`` reports to the
        Layer 1 hypothesis/VoI probe planner.

    Simplifications & Omissions:
        Assigns uniform prior weights as recorded in the source report.
    """
    raw = report.get("regime_hypotheses") or ()
    return [
        HypothesisSpec(
            hypothesis_id=str(item["hypothesis_id"]),
            description=str(item.get("description", "")),
            prior_weight=float(item.get("prior_weight", 1.0)),
            assumptions=tuple(str(a) for a in item.get("assumptions", ())),
            predicted_decision=item.get("predicted_decision"),
        )
        for item in raw
    ]


def export_uncertainty_markdown(report: Mapping[str, Any]) -> str:
    """Render a self-contained L1 Markdown report for no-prior sensitivity analysis.

    Mathematical Model:
        Deterministic presentation mapping from a ``schema: 1`` uncertainty
        sensitivity report to GitHub-Flavored Markdown tables covering envelopes,
        reversals, feasibility cliffs, matched-mean shape shifts, and regime
        hypotheses.

    Reference(s):
        infrarig/analysis/dse.py (``export_dse_markdown`` formatting style).

    Applicability:
        Zero-dependency human-review export suitable for PRs, archives, and CLI.

    Simplifications & Omissions:
        Numeric values are rounded for compact table display; exact floats remain
        in the source JSON report.
    """
    lines: list[str] = ["# InfraRig No-Prior Uncertainty Sensitivity Report", ""]
    lines.append(
        f"- **Schema:** `{report.get('schema', 1)}`  "
        f"**Prior Mode:** `{report.get('prior_mode', 'no_prior_physical_envelope')}`  "
        f"**Primary Objective:** `{report.get('primary_objective', '-')}`"
    )
    if report.get("baseline_id") is not None:
        lines.append(f"- **Baseline:** `{report['baseline_id']}`")
    note = report.get("prior_note", _PRIOR_NOTE)
    lines.append(f"- **Note:** {note}")
    lines.append("")

    dse = report.get("dse_summary") or {}
    sl = dse.get("shortlist") or {}
    lines.append("## 1. DSE Shortlist & Consensus")
    lines.append("")
    choice = dse.get("consensus_choice")
    if choice is None:
        lines.append(
            f"- **Consensus (K=1):** `null` (abstention: `{sl.get('abstention_reason')}`)"
        )
    else:
        lines.append(f"- **Consensus (K=1):** `{choice}`")
    lines.append(
        f"- **Shortlist (K={sl.get('budget_k')}, solver=`{sl.get('solver')}`):** "
        f"`{', '.join(sl.get('shortlist_ids', ())) or '-'}`"
    )
    lines.append(f"- **Worst-case Regret:** `{_fmt_num(sl.get('worst_case_regret'))}`")
    wc = dse.get("winner_counts") or {}
    if wc:
        wc_str = ", ".join(f"{k}: {v}" for k, v in wc.items())
        lines.append(f"- **Winner Counts:** {wc_str}")
    excl = dse.get("unanimous_exclusions") or []
    if excl:
        excl_str = ", ".join(f"{e['candidate_id']} ({e['reason']})" for e in excl)
        lines.append(f"- **Unanimous Exclusions:** {excl_str}")
    lines.append("")

    envelopes = report.get("variant_envelopes") or {}
    objs = list(report.get("objectives") or ())
    lines.append("## 2. Variant Physical-Domain Envelopes")
    lines.append("")
    if envelopes and objs:
        lines.append("| Variant | Objective | Min | Median | Max | Spread % | Feasible |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for cid in sorted(envelopes):
            env = envelopes[cid]
            for obj in objs:
                oe = (env.get("objectives") or {}).get(obj["name"]) or {}
                lines.append(
                    f"| `{cid}` | `{obj['name']}` | `{_fmt_num(oe.get('min'))}` | "
                    f"`{_fmt_num(oe.get('median'))}` | `{_fmt_num(oe.get('max'))}` | "
                    f"`{_fmt_num(oe.get('spread_pct'))}` | "
                    f"{oe.get('feasible_count', 0)}/{oe.get('total_scenarios', 0)} |"
                )
        lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    sweeps = report.get("factor_sweeps") or {}
    lines.append("## 3. Factor Sweeps, Reversals & Feasibility Cliffs")
    lines.append("")
    if sweeps:
        for fname in sorted(sweeps):
            sw = sweeps[fname]
            bounds = sw.get("bounds") or [None, None]
            lines.append(
                f"### Factor `{fname}` (`[{_fmt_num(bounds[0])}, {_fmt_num(bounds[1])}]`, "
                f"{sw.get('n_points', 0)} points)"
            )
            lines.append("")
            revs = sw.get("ranking_reversals") or []
            if revs:
                for rev in revs:
                    lines.append(
                        f"- **Ranking reversal:** `{rev.get('left_winner')}` -> "
                        f"`{rev.get('right_winner')}` in "
                        f"`[{_fmt_num(rev.get('lo_val'))}, {_fmt_num(rev.get('hi_val'))}]`"
                    )
            else:
                lines.append("- No ranking reversals detected along this axis.")
            cliffs = sw.get("feasibility_cliffs") or []
            for cl in cliffs:
                lines.append(
                    f"- **Feasibility cliff:** `{cl.get('candidate_id')}` "
                    f"`{cl.get('left_status')}` -> `{cl.get('right_status')}` in "
                    f"`[{_fmt_num(cl.get('lo_val'))}, {_fmt_num(cl.get('hi_val'))}]`"
                )
            lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    shapes = report.get("shape_sensitivity") or []
    lines.append("## 4. Matched-Mean Shape Sensitivity")
    lines.append("")
    if shapes:
        lines.append(
            "| Factor | Value | Shape A | Shape B | Max Shift % | Objective | Winner Flipped |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for sh in shapes:
            ms = sh.get("max_objective_shift") or {}
            lines.append(
                f"| `{sh['factor']}` | `{_fmt_num(sh['value'])}` | "
                f"`{sh['shape_a']}` | `{sh['shape_b']}` | "
                f"`{_fmt_num(ms.get('rel_pct'))}` | `{ms.get('objective', '-')}` | "
                f"`{sh['winner_flipped']}` |"
            )
        lines.append("")
    else:
        lines.append("_No matched-mean shape comparison pairs._")
        lines.append("")

    hyps = report.get("regime_hypotheses") or []
    lines.append("## 5. Regime Hypotheses")
    lines.append("")
    if hyps:
        for h in hyps:
            lines.append(
                f"- `{h['hypothesis_id']}` -> decision `{h.get('predicted_decision')}`: "
                f"{h.get('description', '')}"
            )
        lines.append("")
    else:
        lines.append("_None_")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_uncertainty_svg(
    report: Mapping[str, Any],
    *,
    factor_name: str,
    objective_name: str,
) -> str:
    """Render a pure-SVG multi-variant sensitivity curve across one factor domain.

    Mathematical Model:
        Linearly projects factor coordinate ``x in [x_min, x_max]`` and objective
        value ``y in [y_min, y_max]`` onto an SVG plot viewport. Draws one
        polyline per variant connecting feasible primary-sweep points, marks
        non-primary matched-mean shape probes (e.g., ``bimodal``, ``scattered``)
        as diamond markers, and draws vertical dashed lines at the midpoint of
        every ranking reversal bracket ``[lo_val, hi_val]``.

    Reference(s):
        infrarig/analysis/dse.py (``_svg_header`` and palette conventions).

    Applicability:
        Zero-dependency valid XML SVG chart for no-prior uncertainty reports.

    Simplifications & Omissions:
        Infeasible or unknown-status points are omitted from variant polylines
        rather than interpolated across discontinuities.
    """
    sweeps = report.get("factor_sweeps") or {}
    if factor_name not in sweeps:
        raise ValueError(f"unknown factor_name {factor_name!r}; available: {sorted(sweeps)}")
    sw = sweeps[factor_name]
    points = list(sw.get("points") or ())
    if not points:
        raise ValueError(f"factor {factor_name!r} has no sweep points")

    axis_curve = list(sw.get("axis_curve") or points)
    primary_sids = {p["scenario_id"] for p in axis_curve}
    variant_ids = sorted(report.get("variant_ids") or ())
    if not variant_ids:
        variant_ids = sorted(points[0].get("objectives_by_variant", {}).keys())

    x_vals = [float(p["value"]) for p in points]
    y_vals: list[float] = []
    for p in points:
        for cid in variant_ids:
            if p["status_by_variant"].get(cid) != "feasible":
                continue
            val = (p.get("objectives_by_variant", {}).get(cid) or {}).get(objective_name)
            if val is not None:
                y_vals.append(float(val))
    if not y_vals:
        raise ValueError(
            f"no feasible values found for objective {objective_name!r} on factor {factor_name!r}"
        )

    width, height = 820, 440
    left, right, top, bottom = 78, 190, 62, 68
    plot_w = width - left - right
    plot_h = height - top - bottom

    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else max(abs(y_max) * 0.1, 1.0)
    y_lo = y_min - 0.08 * y_span
    y_hi = y_max + 0.08 * y_span
    y_total = y_hi - y_lo

    def sx(xv: float) -> float:
        if x_max == x_min:
            return left + 0.5 * plot_w
        return left + (xv - x_min) / x_span * plot_w

    def sy(yv: float) -> float:
        return top + plot_h - (yv - y_lo) / y_total * plot_h

    title = f"Sensitivity: {objective_name} vs {factor_name}"
    svg = _svg_header(width, height, title)
    svg.append(
        f'  <text x="20" y="46" font-size="11" fill="#6b7280">'
        "No-Prior Physical Envelope (deterministic bounds, not a statistical CI)</text>"
    )
    svg.append(
        f'  <rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" '
        'fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>'
    )

    # Grid ticks.
    for i in range(5):
        frac = i / 4.0
        yv = y_lo + frac * y_total
        yp = sy(yv)
        svg.append(
            f'  <line x1="{left}" y1="{yp:.1f}" x2="{left + plot_w}" y2="{yp:.1f}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        svg.append(
            f'  <text x="{left - 8}" y="{yp + 4:.1f}" font-size="11" fill="#374151" '
            f'text-anchor="end">{html.escape(_fmt_num(yv), quote=True)}</text>'
        )
        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        svg.append(
            f'  <line x1="{xp:.1f}" y1="{top}" x2="{xp:.1f}" y2="{top + plot_h}" '
            'stroke="#e5e7eb" stroke-width="1"/>'
        )
        svg.append(
            f'  <text x="{xp:.1f}" y="{top + plot_h + 18}" font-size="11" fill="#374151" '
            f'text-anchor="middle">{html.escape(_fmt_num(xv), quote=True)}</text>'
        )

    # Reversal markers.
    for rev in sw.get("ranking_reversals") or ():
        x_mid = sx(0.5 * (float(rev["lo_val"]) + float(rev["hi_val"])))
        svg.append(
            f'  <line x1="{x_mid:.1f}" y1="{top}" x2="{x_mid:.1f}" y2="{top + plot_h}" '
            'stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>'
        )
        label = f"{rev.get('left_winner')} -> {rev.get('right_winner')}"
        svg.append(
            f'  <text x="{x_mid:.1f}" y="{top - 6}" font-size="10" fill="#dc2626" '
            f'text-anchor="middle">{html.escape(label, quote=True)}</text>'
        )

    # Variant polylines and shape markers.
    for idx, cid in enumerate(variant_ids):
        color = _PALETTE[idx % len(_PALETTE)]
        line_pts: list[str] = []
        for p in axis_curve:
            if p["status_by_variant"].get(cid) != "feasible":
                continue
            val = (p.get("objectives_by_variant", {}).get(cid) or {}).get(objective_name)
            if val is None:
                continue
            px, py = sx(float(p["value"])), sy(float(val))
            line_pts.append(f"{px:.1f},{py:.1f}")
        if len(line_pts) >= 2:
            svg.append(
                f'  <polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{" ".join(line_pts)}"/>'
            )
        for p in points:
            if p["status_by_variant"].get(cid) != "feasible":
                continue
            val = (p.get("objectives_by_variant", {}).get(cid) or {}).get(objective_name)
            if val is None:
                continue
            px, py = sx(float(p["value"])), sy(float(val))
            tip = html.escape(
                f"{cid} | {p['shape']} | {factor_name}={_fmt_num(p['value'])} | "
                f"{objective_name}={_fmt_num(val)}",
                quote=True,
            )
            if p["scenario_id"] in primary_sids:
                svg.append(
                    f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{color}">'
                    f"<title>{tip}</title></circle>"
                )
            else:
                d = 5.0
                svg.append(
                    f'  <polygon points="{px:.1f},{py - d:.1f} {px + d:.1f},{py:.1f} '
                    f'{px:.1f},{py + d:.1f} {px - d:.1f},{py:.1f}" '
                    f'fill="#ffffff" stroke="{color}" stroke-width="1.8">'
                    f"<title>{tip}</title></polygon>"
                )

    # Axis titles.
    svg.append(
        f'  <text x="{left + plot_w / 2:.1f}" y="{height - 18}" font-size="12" '
        f'fill="#111827" text-anchor="middle">{html.escape(factor_name, quote=True)}</text>'
    )
    svg.append(
        f'  <text x="18" y="{top + plot_h / 2:.1f}" font-size="12" fill="#111827" '
        f'text-anchor="middle" transform="rotate(-90 18 {top + plot_h / 2:.1f})">'
        f"{html.escape(objective_name, quote=True)}</text>"
    )

    # Legend.
    lx = left + plot_w + 18
    ly = top + 14
    svg.append(
        f'  <text x="{lx}" y="{ly}" font-size="11" font-weight="600" fill="#111827">'
        "Variants</text>"
    )
    for idx, cid in enumerate(variant_ids):
        color = _PALETTE[idx % len(_PALETTE)]
        yy = ly + 20 + idx * 20
        if yy > height - 48:
            break
        svg.append(
            f'  <line x1="{lx}" y1="{yy - 4}" x2="{lx + 18}" y2="{yy - 4}" '
            f'stroke="{color}" stroke-width="2.5"/>'
        )
        svg.append(
            f'  <text x="{lx + 24}" y="{yy}" font-size="11" fill="#374151">'
            f"{html.escape(cid, quote=True)}</text>"
        )
    my = height - 26
    svg.append(
        f'  <polygon points="{lx + 6},{my - 5} {lx + 11},{my} {lx + 6},{my + 5} {lx + 1},{my}" '
        'fill="#ffffff" stroke="#475569" stroke-width="1.5"/>'
    )
    svg.append(
        f'  <text x="{lx + 18}" y="{my + 4}" font-size="10" fill="#4b5563">'
        "Alt. shape probe</text>"
    )
    svg.append("</svg>")
    return "\n".join(svg)
