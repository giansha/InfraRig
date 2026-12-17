"""Fluid work sharing with exact, activity-rate weighted max-min fairness."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import Protocol


def _quantity(value: int | Fraction) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, Fraction)) or value < 0:
        raise ValueError(f"expected a non-negative int or Fraction, got {value!r}")
    return Fraction(value)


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


@dataclass(frozen=True, slots=True)
class RateProblem:
    capacities: Mapping[str, Fraction]
    flows: Mapping[str, Flow]


class RateSolver(Protocol):
    def solve(self, problem: RateProblem) -> Mapping[str, Fraction]: ...


class GlobalFractionRateSolver:
    """Exact weighted max-min fair rate solver for coupled linear resource constraints.

    Mathematical Model:
        Given remaining resource capacities ``C_r`` and active flows ``i in U`` with
        weights ``w_i > 0``, demands ``a_{r,i} >= 0``, and optional caps ``v_{i,max}``,
        solves for exact rational progress rates ``v_i >= 0`` (work units / ns) satisfying:

            sum_i a_{r,i} * v_i <= C_r   for all resources r
            0 <= v_i <= v_{i,max}        for all flows i

        Starting from ``v_i = 0`` and ``C_r^rem = C_r``, each water-filling round computes
        the largest feasible uniform normalized increment:

            Delta_lambda = min(
                min_{r: sum_{i in U} a_{r,i} * w_i > 0} C_r^rem / sum_{i in U} a_{r,i} * w_i,
                min_{i in U: max_rate_i is not None} (v_{i,max} - v_i) / w_i,
            )

        updates ``v_i += w_i * Delta_lambda`` and ``C_r^rem -= Delta_lambda * sum_i a_{r,i} * w_i``,
        and freezes every flow touching a saturated resource (``C_r^rem == 0``) or its
        ``max_rate`` ceiling until ``U`` is empty.

    Reference(s):
        - SimGrid Linear Max-Min (LMM) Resource Sharing Model
          (https://simgrid.org/doc/latest/Models.html).
        - InfraRig ``ARCHITECTURE_V01.md`` §5.1 (RateSolver contract).

    Applicability:
        Exact deterministic fluid sharing in ``Fraction`` arithmetic for arbitrary bipartite
        resource-activity graphs; supports dynamic per-flow rate ceilings (e.g., per-core
        single-thread limits inside a multi-core CPU pool).

    Simplifications & Omissions:
        - Assumes instantaneous equilibrium reallocation across competing activities at every
          discrete arrival, completion, or capacity-update instant.
        - Omits discrete packet serialization boundaries, non-work-conserving hardware QoS
          scheduling, priority preemption inside a resource, and non-linear congestion losses.
    """

    component_local = True

    def solve(self, problem: RateProblem) -> dict[str, Fraction]:
        free = dict(problem.capacities)
        active = dict(problem.flows)
        rates = dict.fromkeys(active, Fraction(0))
        while active:
            slopes: dict[str, Fraction] = {}
            for flow in active.values():
                for resource, cost in flow.demands:
                    slopes[resource] = slopes.get(resource, 0) + cost * flow.weight
            steps = [free[r] / slope for r, slope in slopes.items()]
            for name, flow in active.items():
                if flow.max_rate is not None:
                    steps.append((flow.max_rate - rates[name]) / flow.weight)
            step = min(steps)
            for r, slope in slopes.items():
                free[r] -= step * slope
            for name, flow in list(active.items()):
                rates[name] += step * flow.weight
                if (flow.max_rate is not None and rates[name] == flow.max_rate) or any(
                    free[r] == 0 for r, _ in flow.demands
                ):
                    del active[name]
        return rates


def _checked(problem: RateProblem, rates: Mapping[str, Fraction]) -> dict[str, Fraction]:
    if not isinstance(rates, Mapping) or rates.keys() != problem.flows.keys():
        raise ValueError("rate solver must return exactly one rate for each activity")
    checked = {key: _quantity(rate) for key, rate in rates.items()}
    slack = dict(problem.capacities)
    for name, flow in problem.flows.items():
        if flow.max_rate is not None and checked[name] > flow.max_rate:
            raise ValueError(f"rate solver exceeded max_rate for {name!r}")
        for r, cost in flow.demands:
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
    ):
        self.solver = GlobalFractionRateSolver() if solver is None else solver
        self.local = local and getattr(self.solver, "component_local", False)
        self._capacities = {r: _quantity(c) for r, c in capacities.items()}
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
