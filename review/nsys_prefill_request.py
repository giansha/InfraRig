"""Send one deterministic synthetic request to the isolated profiling service."""

import json
import sys
import time
import urllib.request

length = int(sys.argv[1])
offset = int(sys.argv[2])
body = {
    "input_ids": [1000 + (i * 37 + offset) % 10000 for i in range(length)],
    "sampling_params": {"max_new_tokens": 4, "temperature": 0},
}
request = urllib.request.Request(
    "http://127.0.0.1:10072/generate",
    data=json.dumps(body).encode(),
    headers={"Content-Type": "application/json"},
)
start = time.monotonic()
with urllib.request.urlopen(request, timeout=600) as response:
    result = json.load(response)
print(json.dumps({"wall_s": time.monotonic() - start, "meta": result.get("meta_info")}))
