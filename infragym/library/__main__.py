"""Print the built-in model catalog for a human or a coding agent."""

import json

from . import describe


if __name__ == "__main__":
    print(json.dumps(describe(), indent=2, sort_keys=True))
