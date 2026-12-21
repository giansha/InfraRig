"""Capture a separate diagnostic trace of one cold synthetic prefill."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import urllib.request

KEY = Path("/opt/qwen4/work/infrarig-p0-2a/admin-key").read_text()


def post(path, payload):
    req = urllib.request.Request(
        "http://127.0.0.1:10073" + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        return response.read().decode()


print(
    post(
        "/start_profile",
        {
            "output_dir": "/tmp/infrarig-p0-profile",
            "activities": ["CPU", "GPU"],
            "with_stack": False,
            "record_shapes": False,
        },
    ),
    flush=True,
)
try:

    def request(offset):
        result = json.loads(
            post(
                "/generate",
                {
                    "input_ids": [1000 + (i * 37 + offset) % 10000 for i in range(10240)],
                    "sampling_params": {"max_new_tokens": 32, "temperature": 0, "ignore_eos": True},
                },
            )
        )
        return result["meta_info"]

    with ThreadPoolExecutor(max_workers=4) as pool:
        print(json.dumps(list(pool.map(request, range(8801, 8805)))), flush=True)
finally:
    print(post("/stop_profile", {}), flush=True)
