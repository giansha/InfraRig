"""Fluid work sharing with exact, activity-rate weighted max-min fairness."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Protocol


def _quantity(value: int | Fraction) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)) or value < 0:
        raise ValueError(f"expected a non-negative int or Fraction, got {value!r}")
    return Fraction(value)


def _efficiency_ratio(value: int | Fraction | str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction, str)):
        raise ValueError(f"expected rational efficiency in (0, 1], got {value!r}")
    try:
        ratio = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"invalid rational efficiency {value!r}") from exc
    if not (0 < ratio <= 1):
        raise ValueError(f"efficiency must lie in (0, 1], got {ratio!r}")
    return ratio


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    """Sharing policy for a ``FlowResource``: ``'shared'``, ``'fatpipe'``, or ``'nonlinear'``.

    Mathematical Model:
        Controls how active flows ``i`` with positive demand ``a_{r,i} > 0`` share nominal
        capacity ``C_r`` on resource ``r``:
        - ``'shared'`` (default): standard linear conservation ``sum_i a_{r,i} * v_i <= C_r``.
        - ``'fatpipe'``: non-contending per-flow ceiling ``max_i (a_{r,i} * v_i) <= C_r``
          (models non-blocking switch backplanes or independent multi-port crossbars).
        - ``'nonlinear'``: concurrency-degraded conservation
          ``sum_i a_{r,i} * v_i <= C_r * eta_r(k_r)`` where ``k_r = |{i : a_{r,i} > 0}|`` is
          the instantaneous active flow count and ``eta_r(k) in (0, 1]`` is exact piecewise-linear
          rational interpolation over strictly increasing anchors
          ``concurrency_curve = ((k_0, e_0), ...)`` (clamped at both ends).

    Reference(s):
        - SimGrid ``src/kernel/lmm/maxmin.cpp`` (``SharingPolicy::SHARED``, ``FATPIPE``,
          ``NONLINEAR`` dynamic concurrency bound callback ``dyn_constraint_cb_``).
        - ColocationSim / C-Koordinator microarchitectural contention inflation mapped to
          aggregate effective bandwidth degradation.
        - InfraRig ``ARCHITECTURE_V01.md`` §5.1 & ``docs/zh/SIMULATOR_SURVEY.md``.

    Applicability:
        Exact rational modeling of non-blocking switch fabrics (``fatpipe``) and multi-flow
        incast, HBM bank conflict, or colocated noisy-neighbor degradation (``nonlinear``).

    Simplifications & Omissions:
        - ``'nonlinear'`` depends on active flow count ``k_r`` on resource ``r`` alone (preserving
          connected-component locality ``component_local=True``) rather than per-flow workload class
          interaction matrices; asymmetric QoS priority throttling should pair with ``SetCapacity``.
    """

    sharing: str = "shared"
    concurrency_curve: tuple[tuple[int, Fraction], ...] = ()

    def __post_init__(self):
        if self.sharing not in ("shared", "fatpipe", "nonlinear"):
            raise ValueError(f"unsupported sharing policy {self.sharing!r}")
        parsed: list[tuple[int, Fraction]] = []
        for entry in self.concurrency_curve:
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ValueError("concurrency_curve entries must be (concurrency>=1, eff in (0,1])")
            k, eff = entry
            if isinstance(k, bool) or type(k) is not int or k < 1:
                raise ValueError(f"concurrency anchor must be int>=1, got {k!r}")
            if parsed and k <= parsed[-1][0]:
                raise ValueError("concurrency_curve anchors must be strictly increasing")
            parsed.append((k, _efficiency_ratio(eff)))
        if self.sharing == "nonlinear":
            if not parsed:
                raise ValueError("nonlinear sharing requires a non-empty concurrency_curve")
        elif parsed:
            raise ValueError("concurrency_curve is only valid for sharing='nonlinear'")
        object.__setattr__(self, "concurrency_curve", tuple(parsed))

    def effective_capacity(self, base: Fraction, concurrency: int) -> Fraction:
        """Compute exact rational effective capacity for ``concurrency`` active flows."""
        if self.sharing != "nonlinear" or concurrency <= 0 or base == 0:
            return base
        curve = self.concurrency_curve
        if concurrency <= curve[0][0]:
            return base * curve[0][1]
        for (k0, e0), (k1, e1) in zip(curve, curve[1:]):
            if concurrency <= k1:
                eta = e0 + (e1 - e0) * Fraction(concurrency - k0, k1 - k0)
                return base * eta
        return base * curve[-1][1]


@dataclass(frozen=True, slots=True)
class Flow:
    """Divisible fluid workload sharing one or more rate-limited resources.

    Mathematical Model:
        Represents an activity with remaining work ``W = remaining > 0`` (in arbitrary
        activity units, e.g., FLOP or B), non-negative resource demand coefficients
        ``a_{r,i}`` (resource units consumed per activity unit), relative sharing
        weight ``w_i > 0``, and optional instantaneous speed ceiling ``v_{i,max} = max_rate``.
        Under rescaling by positive factor ``k``, the physical resource shares and
        completion time remain invariant when transforming:
        ``(W, a_{r,i}, w_i, v_{i,max}) -> (k * W, a_{r,i} / k, k * w_i, k * v_{i,max})``.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §5.1; SimGrid Linear Constraint Rate Model
        (https://simgrid.org/doc/latest/Models.html).

    Applicability:
        Single- or multi-resource rate contention (compute-memory roofline coupling,
        multi-hop network links, or per-thread rate-capped host CPU pools).

    Simplifications & Omissions:
        - Assumes continuously divisible fluid progress rather than discrete packet or
          warp-level quantization.
        - Requires at least one strictly positive demand and positive weight.
    """

    remaining: Fraction | int
    demands: tuple[tuple[str, Fraction | int], ...]
    weight: Fraction | int = 1
    max_rate: Fraction | int | None = None

    def __post_init__(self):
        work, weight = _quantity(self.remaining), _quantity(self.weight)
        demands = tuple((r, _quantity(cost)) for r, cost in self.demands)
        if not weight or not any(cost for _, cost in demands):
            raise ValueError("flow needs a positive weight and at least one positive demand")
        if len(dict(demands)) != len(demands):
            raise ValueError("duplicate resource in demands")
        cap = None if self.max_rate is None else _quantity(self.max_rate)
        if cap is not None and cap == 0:
            raise ValueError("max_rate must be positive or None")
        object.__setattr__(self, "remaining", work)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "demands", tuple((r, c) for r, c in demands if c))
        object.__setattr__(self, "max_rate", cap)


_EMPTY_POLICIES: Mapping[str, ResourcePolicy] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class RateProblem:
    capacities: Mapping[str, Fraction]
    flows: Mapping[str, Flow]
    policies: Mapping[str, ResourcePolicy] = field(default_factory=lambda: _EMPTY_POLICIES)


class RateSolver(Protocol):
    def solve(self, problem: RateProblem) -> Mapping[str, Fraction]: ...


_DEFAULT_POLICY = ResourcePolicy()


def _policy(problem: RateProblem, resource: str) -> ResourcePolicy:
    return problem.policies.get(resource, _DEFAULT_POLICY)


def _concurrency_counts(problem: RateProblem) -> dict[str, int]:
    counts: dict[str, int] = dict.fromkeys(problem.capacities, 0)
    for flow in problem.flows.values():
        for r, cost in flow.demands:
            if cost > 0:
                counts[r] = counts.get(r, 0) + 1
    return counts


class GlobalFractionRateSolver:
    """Exact weighted max-min fair solver for linear, fatpipe, and nonlinear constraints.

    Mathematical Model:
        Given resource capacities ``C_r``, policies ``P_r in {shared, fatpipe, nonlinear}``, and
        active flows ``i in U`` with weights ``w_i > 0``, demands ``a_{r,i} >= 0``, and optional
        caps ``v_{i,max}``, solves for exact rational progress rates ``v_i >= 0`` (work units / ns):

            sum_i a_{r,i} * v_i <= C_r                for shared resources r
            sum_i a_{r,i} * v_i <= C_r * eta_r(k_r)   for nonlinear resources r (k_r active flows)
            max_i (a_{r,i} * v_i) <= C_r              for fatpipe resources r
            0 <= v_i <= v_{i,max}                     for all flows i

        Fatpipe constraints fold into each flow's exact upper bound
        ``v_{i,cap} = min(v_{i,max}, min_{r in fatpipe, a_{r,i} > 0} C_r / a_{r,i})``, while
        nonlinear resources initialize ``C_r^rem = C_r * eta_r(k_r)``. Water-filling iterates:

            Delta_lambda = min(
                min_{r not in fatpipe, slope_r > 0} C_r^rem / slope_r,
                min_{i in U: v_{i,cap} is not None} (v_{i,cap} - v_i) / w_i,
            )

        with ``slope_r = sum_{i in U} a_{r,i} * w_i``, updating ``v_i += w_i * Delta_lambda``
        and ``C_r^rem -= Delta_lambda * slope_r``, freezing flows touching any saturated resource
        or reaching ``v_{i,cap}`` until ``U`` is empty.

    Reference(s):
        - SimGrid ``src/kernel/lmm/maxmin.cpp`` Linear Max-Min (LMM) Resource Sharing Model
          with ``SHARED``, ``FATPIPE``, and ``NONLINEAR`` dynamic concurrency bounds.
        - InfraRig ``ARCHITECTURE_V01.md`` §5.1 (RateSolver contract).

    Applicability:
        Exact deterministic fluid sharing in ``Fraction`` arithmetic for arbitrary bipartite
        resource-activity graphs; supports per-flow caps, non-blocking switch fabrics (``fatpipe``),
        and concurrency-degraded congested links or colocated memory tiers (``nonlinear``).

    Simplifications & Omissions:
        - Assumes instantaneous equilibrium reallocation across competing activities at every
          discrete arrival, completion, or capacity-update instant.
        - Omits discrete packet serialization boundaries, non-work-conserving hardware QoS
          scheduling, and priority preemption inside a single resource.
    """

    component_local = True

    def solve(self, problem: RateProblem) -> dict[str, Fraction]:
        counts = _concurrency_counts(problem)
        fatpipes = {r for r in problem.capacities if _policy(problem, r).sharing == "fatpipe"}
        free = {
            r: _policy(problem, r).effective_capacity(cap, counts[r])
            for r, cap in problem.capacities.items()
            if r not in fatpipes
        }
        caps: dict[str, Fraction | None] = {}
        active: dict[str, Flow] = {}
        rates = dict.fromkeys(problem.flows, Fraction(0))
        for name, flow in problem.flows.items():
            cap = flow.max_rate
            for r, cost in flow.demands:
                if r in fatpipes:
                    fp_cap = problem.capacities[r] / cost
                    cap = fp_cap if cap is None else min(cap, fp_cap)
            caps[name] = cap
            if cap is None or cap > 0:
                active[name] = flow

        while active:
            slopes: dict[str, Fraction] = {}
            for flow in active.values():
                for resource, cost in flow.demands:
                    if resource not in fatpipes:
                        slopes[resource] = slopes.get(resource, Fraction(0)) + cost * flow.weight
            steps = [free[r] / slope for r, slope in slopes.items()]
            for name, flow in active.items():
                cap = caps[name]
                if cap is not None:
                    steps.append((cap - rates[name]) / flow.weight)
            step = min(steps)
            for r, slope in slopes.items():
                free[r] -= step * slope
            for name, flow in list(active.items()):
                rates[name] += step * flow.weight
                cap = caps[name]
                if (cap is not None and rates[name] == cap) or any(
                    free[r] == 0 for r, _ in flow.demands if r not in fatpipes
                ):
                    del active[name]
        return rates


def _checked(problem: RateProblem, rates: Mapping[str, Fraction]) -> dict[str, Fraction]:
    if not isinstance(rates, Mapping) or rates.keys() != problem.flows.keys():
        raise ValueError("rate solver must return exactly one rate for each activity")
    checked = {key: _quantity(rate) for key, rate in rates.items()}
    counts = _concurrency_counts(problem)
    fatpipes = {r for r in problem.capacities if _policy(problem, r).sharing == "fatpipe"}
    slack = {
        r: _policy(problem, r).effective_capacity(cap, counts[r])
        for r, cap in problem.capacities.items()
        if r not in fatpipes
    }
    for name, flow in problem.flows.items():
        if flow.max_rate is not None and checked[name] > flow.max_rate:
            raise ValueError(f"rate solver exceeded max_rate for {name!r}")
        for r, cost in flow.demands:
            if r in fatpipes:
                if cost * checked[name] > problem.capacities[r]:
                    raise ValueError(f"rate solver exceeded fatpipe capacity of {r!r}")
            else:
                slack[r] -= cost * checked[name]
                if slack[r] < 0:
                    raise ValueError(f"rate solver exceeded capacity of {r!r}")
    return checked


class FlowNetwork:
    """Event-driven fluid work integrator with connected-component incremental re-solving.

    Mathematical Model:
        Maintains piecewise-constant exact rational rates ``v_i`` between network edits.
        Advancing logical time from ``t_0`` to ``t >= t_0`` integrates remaining work linearly:

            W_i(t) = W_i(t_0) - v_i * (t - t_0) >= 0

        completing activities with ``W_i(t) == 0``. When ``local=True`` and ``solver``
        is component-local, dirty resources propagate through the bipartite resource-activity
        incidence graph so only affected connected components are re-solved; predicted
        completion timers ``t_end = now + W_i / v_i`` carry monotonic ``schedule_epoch``
        tags so superseded timers remain inert.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §5.2; SimGrid event-driven fluid advancement.

    Applicability:
        Arbitrary coupled ``Flow`` topologies requiring exact rational timing without floating-
        point drift and without fixed time-step discretization error.

    Simplifications & Omissions:
        - Resource capacities may change only at discrete event instants via ``set_capacity()``.
        - Zero-rate (stalled) flows schedule no timer and resume only when an incident resource
          becomes positive again.
    """

    def __init__(
        self,
        capacities: Mapping[str, int | Fraction],
        *,
        local: bool = True,
        solver: RateSolver | None = None,
        policies: Mapping[str, ResourcePolicy] | None = None,
    ):
        self.solver = GlobalFractionRateSolver() if solver is None else solver
        self.local = local and getattr(self.solver, "component_local", False)
        self._capacities = {r: _quantity(c) for r, c in capacities.items()}
        self._policies: dict[str, ResourcePolicy] = {}
        if policies:
            for r, pol in policies.items():
                if r not in self._capacities:
                    raise ValueError(f"policy references unknown resource {r!r}")
                if not isinstance(pol, ResourcePolicy):
                    raise ValueError(f"expected ResourcePolicy for {r!r}, got {pol!r}")
                self._policies[r] = pol
        self._members: dict[str, set[str]] = {r: set() for r in capacities}
        self._dirty: set[str] = set()
        self._flows: dict[str, Flow] = {}
        self._epochs: dict[str, int] = {}
        self.now = Fraction(0)
        self.rates: dict[str, Fraction] = {}
        self.remaining: dict[str, Fraction] = {}

    def advance(self, t: int | Fraction) -> tuple[str, ...]:
        elapsed = _quantity(t) - self.now
        if elapsed == 0:
            return ()
        if elapsed < 0 or self._dirty:
            raise ValueError("time must advance after solving pending changes")
        updated = {i: w - self.rates[i] * elapsed for i, w in self.remaining.items()}
        if any(w < 0 for w in updated.values()):
            raise ValueError("advance would skip a flow completion")
        self.now += elapsed
        self.remaining = updated
        done = tuple(sorted(i for i, w in updated.items() if w == 0))
        for name in done:
            self.remove(name)
        return done

    def add(self, activity_id: str, flow: Flow) -> None:
        if activity_id in self._epochs or flow.remaining == 0:
            raise ValueError("expected a new activity with positive work")
        if any(r not in self._capacities for r, _ in flow.demands):
            raise ValueError("flow uses an unknown resource")
        self._flows[activity_id] = flow
        self._epochs[activity_id] = 0
        self.remaining[activity_id] = flow.remaining
        self.rates[activity_id] = Fraction(0)
        for r, _ in flow.demands:
            self._members[r].add(activity_id)
            self._dirty.add(r)

    def remove(self, activity_id: str) -> None:
        if activity_id not in self._flows:
            raise ValueError(f"unknown activity {activity_id!r}")
        for r, _ in self._flows.pop(activity_id).demands:
            self._members[r].remove(activity_id)
            self._dirty.add(r)
        del self.remaining[activity_id], self.rates[activity_id]

    def set_capacity(self, resource_id: str, capacity: int | Fraction) -> None:
        if resource_id not in self._capacities:
            raise ValueError(f"unknown resource {resource_id!r}")
        value = _quantity(capacity)
        if self._capacities[resource_id] != value:
            self._capacities[resource_id] = value
            self._dirty.add(resource_id)

    def _components(self) -> Iterator[tuple[set[str], set[str]]]:
        if not self.local:
            yield set(self._capacities), set(self._flows)
            return
        # Mark every incident resource on both insertion and removal. After a
        # bridge disappears each resulting piece still has a marked endpoint.
        visited: set[str] = set()
        for root in sorted(self._dirty):
            if root in visited:
                continue
            resources, names, frontier = set(), set(), [root]
            while frontier:
                r = frontier.pop()
                if r in resources:
                    continue
                resources.add(r)
                for i in self._members[r] - names:
                    names.add(i)
                    frontier.extend(s for s, _ in self._flows[i].demands)
            visited.update(resources)
            yield resources, names

    def solve(self) -> tuple[tuple[Fraction, str, int], ...]:
        if not self._dirty:
            return ()
        changes = {}
        for resources, names in self._components():
            if not names:
                continue
            problem = RateProblem(
                MappingProxyType({r: self._capacities[r] for r in sorted(resources)}),
                MappingProxyType(
                    {i: replace(self._flows[i], remaining=self.remaining[i]) for i in sorted(names)}
                ),
                MappingProxyType(
                    {r: self._policies[r] for r in sorted(resources) if r in self._policies}
                ),
            )
            changes.update(_checked(problem, self.solver.solve(problem)))
        self._dirty.clear()
        timers = []
        for name, rate in changes.items():
            self.rates[name] = rate
            self._epochs[name] += 1
            if rate > 0:
                end = self.now + self.remaining[name] / rate
                timers.append((end, name, self._epochs[name]))
        return tuple(sorted(timers))

    def valid(self, activity_id: str, epoch: int) -> bool:
        return self.rates.get(activity_id, 0) > 0 and self._epochs[activity_id] == epoch
