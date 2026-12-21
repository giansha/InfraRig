"""Probe one synthetic cold request via the isolated loopback SGLang server."""

import json
import time
import urllib.request

payload = {
    "input_ids": [1000 + (i * 37 + 749) % 10000 for i in range(10240)],
    "sampling_params": {"max_new_tokens": 32, "temperature": 0, "ignore_eos": True},
    "stream": True,
}
request = urllib.request.Request(
    "http://127.0.0.1:10073/generate",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.monotonic()
first = None
last = None
with urllib.request.urlopen(request, timeout=600) as response:
    for line in response:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        item = json.loads(line[6:])
        if first is None:
            first = time.monotonic() - start
        last = item
elapsed = time.monotonic() - start
print(json.dumps({"first_stream_s": first, "wall_s": elapsed, "last": last}), flush=True)
