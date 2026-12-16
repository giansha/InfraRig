"""Print the built-in model catalog for a human or a coding agent."""

import argparse
import json
import sys

from . import describe, templates
from .definitions import LAYERS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "block",
        nargs="?",
        help="Optional block type (e.g. grouped_moe_op@1 or open_workload) to inspect in detail",
    )
    parser.add_argument(
        "--layer",
        choices=LAYERS,
        default=None,
        help="Filter catalog blocks by structural scale layer",
    )
    parser.add_argument("--templates", action="store_true", help="List full graph builders")
    args = parser.parse_args(argv)
    if args.templates:
        data = templates()
    else:
        catalog = describe()
        if args.layer is not None:
            catalog = {k: v for k, v in catalog.items() if v["layer"] == args.layer}
        if args.block is None:
            data = catalog
        elif args.block in catalog:
            data = {args.block: catalog[args.block]}
        elif f"{args.block}@1" in catalog:
            key = f"{args.block}@1"
            data = {key: catalog[key]}
        else:
            parser.error(f"unknown block {args.block!r}; available: {', '.join(sorted(catalog))}")
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
