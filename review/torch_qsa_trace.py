"""Extract CPU-only nesting around QSA tensor creation from a Kineto trace.

Only CPU scopes on the same thread are compared. GPU timestamps are excluded
because the original service capture showed incompatible CUDA/CPU timing.
"""

import gzip
import json
import sys


def extract(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        events = json.load(stream)["traceEvents"]
    qsa = [
        x
        for x in events
        if x.get("cat") == "python_function"
        and "qwen_sparse_attn_backend.py" in x.get("name", "")
        and "_forward_extend" in x["name"]
    ]
    tensor = [
        x
        for x in events
        if x.get("cat") == "python_function"
        and x.get("name", "").startswith("<built-in method tensor of type object")
    ]
    sync = [
        x
        for x in events
        if x.get("cat") == "cuda_runtime" and "cudaStreamSynchronize" in x.get("name", "")
    ]

    def encloses(parent, child):
        return (
            parent.get("tid") == child.get("tid")
            and parent["ts"] <= child["ts"]
            and parent["ts"] + parent.get("dur", 0) >= child["ts"] + child.get("dur", 0)
        )

    records = []
    for call in tensor:
        if any(encloses(q, call) for q in qsa):
            nested = [x for x in sync if encloses(call, x)]
            records.append(
                {
                    "tensor_ms": call["dur"] / 1000,
                    "sync_ms": [x["dur"] / 1000 for x in nested],
                }
            )
    return records


if __name__ == "__main__":
    print(json.dumps(extract(sys.argv[1]), indent=2))
