"""Capture a block of cold synthetic SGLang requests; retain every response."""

import concurrent.futures
import json
import sys
import time
import urllib.request

ROOT = "http://127.0.0.1:10073"


def run(length, offset):
    payload = {
        "input_ids": [1000 + (i * 37 + offset) % 10000 for i in range(length)],
        "sampling_params": {"max_new_tokens": 32, "temperature": 0, "ignore_eos": True},
        "stream": True,
    }
    req = urllib.request.Request(
        ROOT + "/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.monotonic()
    first = last = None
    with urllib.request.urlopen(req, timeout=1200) as response:
        for line in response:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                item = json.loads(line[6:])
                if first is None:
                    first = time.monotonic() - start
                last = item
    return {"offset": offset, "ttft_s": first, "wall_s": time.monotonic() - start, "last": last}


if __name__ == "__main__":
    budget, block, reps = map(int, sys.argv[1:4])
    output = open(sys.argv[4], "a", encoding="utf-8")
    long_reps = int(sys.argv[5]) if len(sys.argv) > 5 else reps
    for load, length, count in [("burst", 10240, 4), ("long", 131072, 1)]:
        for rep in range(long_reps if load == "long" else reps):
            # Unique first tokens prevent cross-request prefix reuse without a global cache flush.
            offsets = [
                block * 1000 + (500 if load == "long" else 0) + rep * 11 + i for i in range(count)
            ]
            start = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=count) as pool:
                results = list(pool.map(lambda offset: run(length, offset), offsets))
            print(
                json.dumps(
                    {
                        "budget": budget,
                        "block": block,
                        "load": load,
                        "rep": rep,
                        "wall_s": time.monotonic() - start,
                        "requests": results,
                    }
                ),
                file=output,
                flush=True,
            )
