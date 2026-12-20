"""Check within-mode stability for a repeated synthetic prompt."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def summarize(path):
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    groups = {"baseline": [], "candidate": []}
    for row in rows:
        if row["mode"] not in groups or row["cached_tokens"] != 0:
            raise ValueError("invalid mode or non-cold request")
        ids = row.get("output_ids")
        if not isinstance(ids, list) or len(ids) != 16:
            raise ValueError("missing generated IDs")
        fingerprint = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
        groups[row["mode"]].append(fingerprint)
    if len({row["offset"] for row in rows}) != 1 or any(not x for x in groups.values()):
        raise ValueError("expected one prompt in both modes")
    return {
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "offset": rows[0]["offset"],
        "modes": {name: dict(Counter(values)) for name, values in groups.items()},
    }


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2, sort_keys=True))
