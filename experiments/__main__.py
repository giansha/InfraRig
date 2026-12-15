"""Reproduce offline M3 experiments. No serving endpoint or GPU is required."""

import argparse
import json

from infragym import HeapScheduler, SimPyScheduler

from .report import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("heap", "simpy"), default="heap")
    args = parser.parse_args()
    scheduler = HeapScheduler if args.backend == "heap" else SimPyScheduler
    print(json.dumps(run(scheduler=scheduler), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
