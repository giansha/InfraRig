"""Replay a built-in graph without an agent. Output one exact JSON report."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

from infragym.assembly import Model
from infragym.core.schedulers import HeapScheduler, SimPyScheduler
from infragym.library.runner import replay
from infragym.pipeline import BUILTINS, with_policy


def _exact(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else str(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    parser.add_argument("--policy", choices=BUILTINS, help="replace all queue policies")
    parser.add_argument(
        "--save-model", type=Path, help="write the effective manifest after success"
    )
    args = parser.parse_args()
    try:
        model = Model.load(args.model)
        if args.policy:
            model = with_policy(model, args.policy)
            if not any(
                spec.get("type") == "admission@1" for spec in model.document["components"].values()
            ):
                raise ValueError("--policy requires an admission@1 component")
        scheduler = HeapScheduler if args.backend == "heap" else SimPyScheduler
        report = replay(model, scheduler=scheduler)
        if args.save_model:
            model.save(args.save_model)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.error(str(error))
    print(json.dumps(report, default=_exact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
