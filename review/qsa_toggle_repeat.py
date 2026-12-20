"""Repeat one synthetic prompt in both modes after cache flush."""

import json

from qsa_toggle_ab import run

for mode in ("baseline", "candidate") * 4:
    print(json.dumps(run(2200, mode)), flush=True)
