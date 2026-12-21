"""Run fixed-length EvoEngine first-token timing in fresh CUDA processes."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path

POLICIES = ("eager", "pre_capture", "on_demand")
PREFIX = "INFRARIG_PREFILL "


def worker(args):
    import torch
    from enginetailor.models.qwen3.graph_decode import GraphDecoder
    from enginetailor.models.qwen3.loader import load_qwen3
    from enginetailor.models.qwen3.model import Qwen3

    class TimedDecoder(GraphDecoder):
        capture_ns = None

        def _capture_prefill_graph(self, n_tokens):
            if self.capture_ns is not None:
                raise RuntimeError("unexpected repeat capture")
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            entry = super()._capture_prefill_graph(n_tokens)
            torch.cuda.synchronize()
            self.capture_ns = time.perf_counter_ns() - start
            return entry

    torch.set_num_threads(1)
    with torch.inference_mode():
        cfg, weights = load_qwen3(args.model, device="cuda", dtype=torch.bfloat16)
        model = Qwen3(cfg, weights, "cuda")
        decoder = TimedDecoder(model, args.tokens + 8)
        generator = torch.Generator().manual_seed(args.seed)
        cpu_ids = torch.randint(1000, 32000, (args.requests + 3, args.tokens), generator=generator)
        if len(set(cpu_ids[:, 0].tolist())) != len(cpu_ids):
            raise RuntimeError("warmup and measured requests must have distinct leading tokens")
        prompt_sha = hashlib.sha256(cpu_ids.numpy().tobytes()).hexdigest()
        rows = cpu_ids.to("cuda").unbind()
        for ids in rows[:3]:
            decoder._prefill_eager(ids)
        torch.cuda.synchronize()

        load_peak = {
            "allocated_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        torch.cuda.reset_peak_memory_stats()
        prep_start = time.perf_counter_ns()
        if args.arm == "pre_capture":
            decoder._prefill_graphs[args.tokens] = decoder._capture_prefill_graph(args.tokens)
        ready = time.perf_counter_ns()
        resident_at_ready = torch.cuda.memory_reserved()
        samples = []
        output_ids = []
        prefill = decoder._prefill_eager if args.arm == "eager" else decoder._prefill_graph
        for ids in rows[3:]:
            t0 = time.perf_counter_ns()
            output_id = prefill(ids)
            torch.cuda.synchronize()
            samples.append(time.perf_counter_ns() - t0)
            output_ids.append(output_id)

        has_graph = args.arm != "eager"
        if (decoder.capture_ns is not None) != has_graph:
            raise RuntimeError("GPU graph state does not match the registered policy")
        probe = torch.cuda.get_device_properties(0)
        row = {
            "arm": args.arm,
            "pid": os.getpid(),
            "seed": args.seed,
            "tokens": args.tokens,
            "ready_at_ns": ready,
            "prep_after_common_warm_ns": ready - prep_start,
            "capture_ns": decoder.capture_ns,
            "samples_ns": samples,
            "first_token_ids": output_ids,
            "prompt_sha256": prompt_sha,
            "gpu": probe.name,
            "gpu_cc": [probe.major, probe.minor],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "backends": [model.norm_backend, model.rope_backend, model.attn_backend],
            "peak_since_common_warm_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_since_common_warm_reserved_bytes": torch.cuda.max_memory_reserved(),
            "ready_reserved_bytes": resident_at_ready,
            "load_and_warm_peak": load_peak,
        }
        print(PREFIX + json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--requests", type=int, default=16)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--arm", choices=POLICIES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    if args.arm:
        worker(args)
        return
    if not args.output:
        parser.error("--output is required for a campaign")
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENGINETAILOR_")}
    env["CUDA_VISIBLE_DEVICES"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    with args.output.open("x", encoding="utf-8") as output:
        for block, order in enumerate(itertools.permutations(POLICIES)):
            for position, arm in enumerate(order):
                log = args.output.with_suffix(f".{block}.{position}.log")
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--model",
                    str(args.model),
                    "--tokens",
                    str(args.tokens),
                    "--requests",
                    str(args.requests),
                    "--arm",
                    arm,
                    "--seed",
                    str(32100 + block),
                ]
                with log.open("x", encoding="utf-8") as errors:
                    start = time.perf_counter_ns()
                    result = subprocess.run(
                        command,
                        env=env,
                        text=True,
                        timeout=180,
                        stdout=subprocess.PIPE,
                        stderr=errors,
                        check=False,
                    )
                    timings = [
                        line for line in result.stdout.splitlines() if line.startswith(PREFIX)
                    ]
                    errors.write(result.stdout)
                if result.returncode != 0 or len(timings) != 1:
                    raise RuntimeError(f"block {block} {arm} failed; see {log}")
                row = json.loads(timings[0][len(PREFIX) :])
                row["start_to_ready_ns"] = row.pop("ready_at_ns") - start
                row.update(block=block, position=position)
                output.write(json.dumps(row) + "\n")
                output.flush()
                # Keep worker teardown away from the next process's initialization.
                time.sleep(2)


if __name__ == "__main__":
    main()
