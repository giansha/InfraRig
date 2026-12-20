"""Record synthetic cold-request timings and generated IDs for an isolated A/B."""

import json
import time
import urllib.request


def request(offset):
    body = {
        "input_ids": [1000 + (i * 37 + offset) % 10000 for i in range(10240)],
        "sampling_params": {"max_new_tokens": 16, "temperature": 0},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:10072/generate",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    info = result["meta_info"]
    return {
        "offset": offset,
        "wall_s": time.monotonic() - start,
        "ttft_s": info["first_token_latency"],
        "prompt_tokens": info["prompt_tokens"],
        "cached_tokens": info["cached_tokens"],
        "output_ids": result.get("output_ids"),
        "output_text": result.get("text"),
    }


for value in (1504, 1605, 1706, 1807):
    print(json.dumps(request(value)), flush=True)
