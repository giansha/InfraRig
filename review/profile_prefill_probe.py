"""Capture a diagnostic SGLang CPU/CUDA trace for fixed synthetic requests."""
import json
from pathlib import Path
import time
import urllib.request

ROOT = "http://127.0.0.1:10072"
KEY = Path("/opt/qwen4/work/infrarig-profile-key").read_text()


def post(path, payload):
    request = urllib.request.Request(
        ROOT + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read()
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return body.decode()


def request(length, offset=0):
    return post(
        "/generate",
        {
            "input_ids": [1000 + ((i * 37 + offset) % 10000) for i in range(length)],
            "sampling_params": {"max_new_tokens": 4, "temperature": 0},
        },
    )


start = time.monotonic()
warm = request(2048)
print("warm", time.monotonic() - start, warm.get("meta_info"), flush=True)
print(post("/start_profile", {"output_dir": "/tmp/infrarig-profile-traces", "activities": ["CPU", "GPU"], "with_stack": True, "record_shapes": True}), flush=True)
try:
    start = time.monotonic()
    result = request(10240, 131)
    print("captured", time.monotonic() - start, result.get("meta_info"), flush=True)
finally:
    print(post("/stop_profile", {}), flush=True)
