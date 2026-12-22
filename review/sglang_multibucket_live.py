"""Replay a frozen open-loop trace into a one-in-flight local SGLang engine."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from sglang_prefill_graph_live import engine_options, run_request, run_scheduler_probe

ARMS = {
    "eager": ("eager", 1024),
    "startup-1536": ("pre_capture", 1536),
    "demand-1024": ("on_demand", 1024),
}
PREFIX = "INFRARIG_MULTIBUCKET "


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_arm(name, block, arrivals, events, *, timed):
    from sglang.srt.entrypoints.engine import Engine

    class ExperimentEngine(Engine):
        run_scheduler_process_func = staticmethod(run_scheduler_probe)

    mode, bucket = ARMS[name]
    trigger = next(i for i, (_, length) in enumerate(arrivals) if length == bucket)
    os.environ.update(
        INFRARIG_GRAPH_ARM=mode,
        INFRARIG_GRAPH_BUCKET=str(bucket),
        INFRARIG_GRAPH_EXACT_BUCKET="1",
        INFRARIG_GRAPH_TRIGGER_RID=f"measure-{trigger}",
        INFRARIG_GRAPH_EVENTS=str(events.resolve()),
        INFRARIG_GRAPH_TIMED=str(int(timed)),
    )
    if events.exists():
        raise FileExistsError(events)
    options = engine_options(mode, bucket)
    options["max_running_requests"] = 1
    engine = ExperimentEngine(**options)
    ready = time.perf_counter_ns() if timed else None
    try:
        for i in range(3):
            run_request(engine, 1280, 20000 + i, f"warm-{i}", timed=False)
        # All arrivals are external offsets. The FIFO owns their waiting time
        # even if the engine can accept only one in-flight request.
        epoch = time.perf_counter_ns()
        source_offset = arrivals[0][0]
        outputs, inputs, latency, service = [], [], [], []
        for i, (at, length) in enumerate(arrivals):
            arrival = epoch + (at - source_offset) * 1_000_000
            wait = arrival - time.perf_counter_ns()
            if timed and wait > 0:
                time.sleep(wait / 1_000_000_000)
            cost, token, ids, first_at = run_request(
                engine,
                length,
                21000 + block * 96 + i,
                f"measure-{i}",
                timed=timed,
                first_timestamp=True,
            )
            if timed:
                latency.append(first_at - arrival)
                service.append(cost)
            outputs.append(token)
            inputs.append(ids)
    finally:
        engine.shutdown()

    records = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    captures = [record for record in records if record["kind"] == "capture"]
    prefills = [record for record in records if record["kind"] == "prefill"]
    warm, tested = prefills[:3], prefills[3:]
    if len(warm) != 3 or any(record["segments"] or record["tokens"] != 1280 for record in warm):
        raise RuntimeError("warmup did not use the common 1280-token eager path")
    if len(tested) != len(arrivals):
        raise RuntimeError("expected exactly one prefill per request")
    for i, ((_, length), record) in enumerate(zip(arrivals, tested, strict=True)):
        graph = mode != "eager" and length == bucket
        if (
            record["rid"] != f"measure-{i}"
            or record["tokens"] != length
            or (record["segments"] > 0) != graph
            or record["graph"] != graph
        ):
            raise RuntimeError(f"unexpected actual replay path for request {i}: {record}")
    if len(captures) != int(mode != "eager"):
        raise RuntimeError(f"unexpected capture count: {captures}")
    if mode == "on_demand" and (
        captures[0]["rid"] != f"measure-{trigger}"
        or records.index(captures[0]) > records.index(tested[trigger])
    ):
        raise RuntimeError("capture did not precede first matching replay")
    return {
        "arm": name,
        "block": block,
        "ready_at_ns": ready,
        "capture_ns": captures[0]["elapsed_ns"] if captures else None,
        "ttft_ns": latency,
        "service_ns": service,
        "first_token_ids": outputs,
        "prompt_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        "graph_replay_segments": [record["segments"] for record in tested],
        "peak_allocated_bytes": max(record["allocated"] for record in prefills),
        "peak_reserved_bytes": max(record["reserved"] for record in prefills),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        row = run_arm(args.arm, 0, [(0, 1536), (0, 1024)], args.events, timed=False)
        print(PREFIX + json.dumps(row), flush=True)
        return
    frozen = json.loads(args.frozen.read_bytes())
    if args.arm:
        row = run_arm(args.arm, args.block, frozen["arrivals"], args.events, timed=True)
        print(PREFIX + json.dumps(row), flush=True)
        return

    with args.output.open("x", encoding="utf-8") as output:
        for block, order in enumerate(frozen["run_order"]):
            for position, name in enumerate(order):
                stem = args.output.with_suffix(f".{block}.{name}")
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--frozen",
                    str(args.frozen),
                    "--arm",
                    name,
                    "--block",
                    str(block),
                    "--events",
                    str(stem) + ".events.jsonl",
                ]
                with (
                    Path(str(stem) + ".log").open("x", encoding="utf-8") as log,
                    Path(str(stem) + ".gpu.csv").open("x", encoding="utf-8") as samples,
                ):
                    sampler = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used",
                            "--format=csv,noheader,nounits",
                            "-lms",
                            "200",
                        ],
                        stdout=samples,
                        stderr=log,
                    )
                    start = time.perf_counter_ns()
                    try:
                        proc = subprocess.run(
                            command, capture_output=True, text=True, timeout=300, check=False
                        )
                    finally:
                        sampler.terminate()
                        sampler.wait(timeout=10)
                    log.write(proc.stdout)
                    log.write(proc.stderr)
                lines = [
                    line[len(PREFIX) :]
                    for line in proc.stdout.splitlines()
                    if line.startswith(PREFIX)
                ]
                if proc.returncode or len(lines) != 1:
                    raise RuntimeError(f"{name} failed in block {block}; see {stem}.log")
                row = json.loads(lines[0])
                gpu_samples = Path(str(stem) + ".gpu.csv").read_text(encoding="utf-8").splitlines()
                if not gpu_samples or any(not value.strip().isdigit() for value in gpu_samples):
                    raise RuntimeError(f"invalid board-memory samples for {name} in block {block}")
                row["peak_board_mib"] = max(int(value) for value in gpu_samples)
                row["start_to_ready_ns"] = row.pop("ready_at_ns") - start
                row.update(position=position, forecast_sha256=file_sha(args.frozen))
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(f"block {block + 1}: {name} path checks passed", flush=True)


if __name__ == "__main__":
    main()
