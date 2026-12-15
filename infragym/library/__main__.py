"""Print the built-in model catalog for a human or a coding agent."""

import argparse
import json

from . import describe, templates

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates", action="store_true", help="List full graph builders")
    print(
        json.dumps(
            templates() if parser.parse_args().templates else describe(), indent=2, sort_keys=True
        )
    )
