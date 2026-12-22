"""Compare fixed workspace alternatives over named scenarios.

Mathematical Model:
    Use one signed objective per scenario. Feasible values within tie_fraction
    of the best magnitude form the tie set. Return a first trial only when
    every scenario has the same unique winner and no unknown feasibility
    can turn that winner into a tie or loss.
References:
    docs/zh/FIRST_TRIAL.md and INFERENCE_SIMULATION_PRINCIPLES.md.
Applicability:
    Two to four comparable policies with reproducible workspace estimates.
Simplifications & Omissions:
    Scenario spread is not a statistical interval. No search, measured-data
    fitting, budget scheduling, or inferred feasibility.
"""

from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TrialEstimate:
    value: float
    constraints: dict[str, bool | None]


def first_trial(
    candidates,
    scenarios,
    *,
    reference,
    metric,
    unit,
    direction,
    boundary,
    tie_fraction,
    evidence,
    measurement_budget,
):
    """Return a JSON-compatible comparison of candidate callables on equal scenarios.

    Each callable accepts a scenario's settings and returns a TrialEstimate.
    All estimates must declare the same constraints. A constraint value of
    None represents unknown feasibility. Candidate names and scenario IDs
    should identify replayable inputs owned by the workspace.
    """
    if not 2 <= len(candidates) <= 4 or reference not in candidates or not scenarios:
        raise ValueError("provide two to four candidates, a reference, and at least one scenario")
    if direction not in ("lower", "higher") or not isfinite(tie_fraction) or tie_fraction < 0:
        raise ValueError("invalid metric direction or tie fraction")
    if not all((metric, unit, boundary, evidence)) or measurement_budget != 1:
        raise ValueError("provide a metric boundary, evidence, and a one-candidate budget")
    sign = 1 if direction == "lower" else -1
    comparisons = {}
    required = None
    for scenario, settings in scenarios.items():
        rows, feasible, uncertain = {}, {}, {}
        for name, predict in candidates.items():
            estimate = predict(settings)
            if required is None:
                required = set(estimate.constraints)
            if set(estimate.constraints) != required or any(
                value is not None and type(value) is not bool
                for value in estimate.constraints.values()
            ):
                raise ValueError(
                    "all predictions must declare the same boolean or unknown constraints"
                )
            if not isfinite(estimate.value):
                raise ValueError("predicted objective must be finite")
            values = estimate.constraints.values()
            status = (
                "infeasible" if False in values else "unknown" if None in values else "feasible"
            )
            rows[name] = {
                "value": estimate.value,
                "constraints": dict(estimate.constraints),
                "status": status,
            }
            if status == "feasible":
                feasible[name] = sign * estimate.value
            elif status == "unknown":
                uncertain[name] = sign * estimate.value
        best = min(feasible.values(), default=None)
        limit = None if best is None else best + abs(best) * tie_fraction
        tied = [name for name, value in feasible.items() if limit is not None and value <= limit]
        unresolved = [name for name, value in uncertain.items() if limit is None or value <= limit]
        comparisons[scenario] = {
            "settings": settings,
            "candidates": rows,
            "tied": tied,
            "unresolved": unresolved,
            "winner": tied[0] if len(tied) == 1 and not unresolved else None,
        }

    winners = {row["winner"] for row in comparisons.values()}
    choice = next(iter(winners)) if len(winners) == 1 else None
    reversals, discriminants = [], set()
    previous = []
    for name, row in comparisons.items():
        for other, earlier in previous:
            if row["winner"] == earlier["winner"]:
                continue
            now, before = row["settings"], earlier["settings"]
            changed = sorted(
                key
                for key in now.keys() | before.keys()
                if key not in now or key not in before or now[key] != before[key]
            )
            reversals.append({"scenarios": [other, name], "changed_settings": changed})
            if len(changed) == 1:
                discriminants.add(changed[0])
        previous.append((name, row))
    return {
        "schema": 1,
        "reference": reference,
        "metric": {"name": metric, "unit": unit, "direction": direction, "boundary": boundary},
        "tie_fraction": tie_fraction,
        "evidence": evidence,
        "measurement_budget": measurement_budget,
        "first_trial": choice,
        "comparison": comparisons,
        "reversal_conditions": reversals,
        "discriminating_settings": sorted(discriminants),
    }
