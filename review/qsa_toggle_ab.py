"""Interleave baseline and candidate QSA paths within one isolated server.

The caller starts the instrumented service, warms one request, then runs this
script. SIGUSR1 is delivered only between requests. The radix cache is flushed
before each measurement and a nonzero cached-token count invalidates it.
The GPU clock samples bracket requests; they are not per-kernel clocks.
"""

import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = "http://127.0.0.1:10072"
MODE = Path("/opt/qwen4/work/infrarig-qsa-toggle-mode")
KEY = Path("/opt/qwen4/work/infrarig-profile-key").read_text()


def post(path, payload=None):
    request = urllib.request.Request(
        ROOT + path,
        data=json.dumps(payload or {}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY},
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        body = response.read()
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            return body.decode()


def set_mode(target):
    pid, current = MODE.read_text().split()
    if current != target:
        os.kill(int(pid), signal.SIGUSR1)
        for _ in range(100):
            time.sleep(0.02)
            try:
                new_pid, new_mode = MODE.read_text().split()
            except (OSError, ValueError):
                continue
            if new_pid == pid and new_mode == target:
                break
        else:
            raise RuntimeError("scheduler did not acknowledge mode")


def flush():
    for _ in range(10):
        try:
            if "Cache flushed" in post("/flush_cache"):
                return
        except urllib.error.HTTPError:
            time.sleep(0.2)
    raise RuntimeError("radix cache was not flushed")


def gpu_clock():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return out
    except (OSError, subprocess.SubprocessError):
        return None


def run(offset, mode):
    set_mode(mode)
    flush()
    before = gpu_clock()
    body = {
        "input_ids": [1000 + (i * 37 + offset) % 10000 for i in range(10240)],
        "sampling_params": {"max_new_tokens": 16, "temperature": 0},
    }
    start = time.monotonic()
    response = post("/generate", body)
    wall = time.monotonic() - start
    after = gpu_clock()
    info = response["meta_info"]
    if info["prompt_tokens"] != 10240 or info["cached_tokens"] != 0:
        raise RuntimeError("request did not use a cold 10240-token prompt")
    if not isinstance(response.get("output_ids"), list) or len(response["output_ids"]) != 16:
        raise RuntimeError("missing 16 generated token IDs")
    return {
        "offset": offset,
        "mode": mode,
        "wall_s": wall,
        "ttft_s": info["first_token_latency"],
        "cached_tokens": info["cached_tokens"],
        "output_ids": response.get("output_ids"),
        "clock_before": before,
        "clock_after": after,
    }


if __name__ == "__main__":
    pairs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    start_offset = int(sys.argv[2]) if len(sys.argv) > 2 else 2200
    orders = [("baseline", "candidate"), ("candidate", "baseline")] * ((pairs + 1) // 2)
    random.Random(741).shuffle(orders)
    for index, order in enumerate(orders[:pairs]):
        for mode in order:
            print(json.dumps(run(start_offset + 101 * index, mode)), flush=True)
