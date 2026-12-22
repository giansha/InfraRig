"""Run a fixed-bucket Prefill Graph experiment against the installed SGLang."""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/opt/qwen4/models")
MODEL = ROOT / "Qwen4-35B-A3B-NVFP4-Abliterated"
DRAFT = ROOT / "Qwen4-35B-A3B-Dflash2"
BUCKET = 1024
WARM_TOKENS = 1536
MODES = ("eager", "pre_capture", "on_demand")
PREFIX = "INFRARIG_QWEN_PREFILL "


def emit(path, **record):
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(record) + "\n")


def run_scheduler_probe(*args, **kwargs):
    """Install scheduler-process hooks outside the runtime source checkout."""
    import torch
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components import cuda_graph_setup as setup
    from sglang.srt.model_executor.runner import PrefillCudaGraphRunner
    from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
        BreakableCudaGraphBackend,
    )

    arm = os.environ["INFRARIG_GRAPH_ARM"]
    path = Path(os.environ["INFRARIG_GRAPH_EVENTS"])
    timed = os.environ["INFRARIG_GRAPH_TIMED"] == "1"
    bucket = int(os.environ.get("INFRARIG_GRAPH_BUCKET", BUCKET))
    trigger_rid = os.environ.get("INFRARIG_GRAPH_TRIGGER_RID")
    exact_bucket = os.environ.get("INFRARIG_GRAPH_EXACT_BUCKET") == "1"
    original_capture = setup.capture_prefill_graph
    original_handle = Scheduler.handle_generate_request
    original_forward = ModelRunner._forward_raw
    original_replay = BreakableCudaGraphBackend.replay
    original_can_run = PrefillCudaGraphRunner.can_run_graph
    seen_measurement = False
    current_rid = None
    replay_segments = 0

    def capture_time(call, phase):
        torch.cuda.synchronize()
        start = time.perf_counter_ns() if timed else None
        runner = call()
        torch.cuda.synchronize()
        if not isinstance(runner, PrefillCudaGraphRunner):
            raise TypeError(f"{phase} fell back to {type(runner).__name__}")
        elapsed = time.perf_counter_ns() - start if timed else None
        emit(path, kind="capture", phase=phase, elapsed_ns=elapsed, rid=current_rid)

    def capture_startup(*, model_runner, eager_runner, **options):
        if model_runner.is_draft_worker or arm == "eager":
            return original_capture(model_runner=model_runner, eager_runner=eager_runner, **options)
        if arm == "on_demand":
            emit(path, kind="deferred")
            return setup.GraphCapture(
                runner=eager_runner, memory_phase="prefill", memory_usage_gb=0, capture_time=0
            )

        def create_runner():
            nonlocal result
            result = original_capture(
                model_runner=model_runner, eager_runner=eager_runner, **options
            )
            return result.runner

        result = None
        capture_time(create_runner, "startup")
        return result

    def handle(self, recv_req, **options):
        nonlocal seen_measurement, current_rid
        current_rid = recv_req.rid
        trigger = current_rid == trigger_rid if trigger_rid else current_rid.startswith("measure-")
        if trigger and not seen_measurement:
            seen_measurement = True
            if recv_req.input_ids is None or len(recv_req.input_ids) != bucket:
                raise RuntimeError("first measured request does not match the registered bucket")
            emit(
                path,
                kind="common_warmup_complete",
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
            torch.cuda.reset_peak_memory_stats()
            if arm == "on_demand":
                model_runner = self.tp_worker.model_runner

                def create_runner():
                    model_runner.init_prefill_cuda_graph()
                    return model_runner.prefill_cuda_graph_runner

                capture_time(create_runner, "first_request")
        return original_handle(self, recv_req, **options)

    def replay(self, shape_key, *args, **kwargs):
        nonlocal replay_segments
        result = original_replay(self, shape_key, *args, **kwargs)
        replay_segments += len(self._graphs[shape_key]._segments)
        return result

    def can_run(self, batch):
        return (not exact_bucket or len(batch.input_ids) == bucket) and original_can_run(
            self, batch
        )

    def forward(self, batch, *args, **kwargs):
        previous = replay_segments
        output = original_forward(self, batch, *args, **kwargs)
        if not self.is_draft_worker and batch.forward_mode.is_extend():
            emit(
                path,
                kind="prefill",
                rid=current_rid,
                tokens=len(batch.input_ids),
                graph=bool(output.can_run_graph),
                segments=replay_segments - previous,
                allocated=torch.cuda.max_memory_allocated(),
                reserved=torch.cuda.max_memory_reserved(),
            )
        return output

    setup.capture_prefill_graph = capture_startup
    Scheduler.handle_generate_request = handle
    ModelRunner._forward_raw = forward
    BreakableCudaGraphBackend.replay = replay
    if exact_bucket:
        PrefillCudaGraphRunner.can_run_graph = can_run
    return run_scheduler_process(*args, **kwargs)


def engine_options(arm, bucket=BUCKET):
    return {
        "model_path": str(MODEL),
        "trust_remote_code": True,
        "skip_tokenizer_init": True,
        "skip_server_warmup": True,
        "kv_cache_dtype": "fp4_e4m3_block16",
        "qsa_indexer_dtype": "fp8_e4m3",
        "ple_offload_embedding": True,
        "ple_offload_backend": "pinned",
        "mm_attention_backend": "sdpa",
        "linear_attn_prefill_backend": "triton",
        "linear_attn_decode_backend": "flashinfer",
        "mamba_ssm_dtype": "bfloat16",
        "max_running_requests": 2,
        "max_mamba_cache_size": 11,
        "cuda_graph_max_bs_decode": 2,
        "cuda_graph_backend_prefill": "disabled" if arm == "eager" else "breakable",
        "cuda_graph_bs_prefill": [bucket],
        "chunked_prefill_size": 2048,
        "context_length": 8192,
        "max_total_tokens": 8192,
        "mem_fraction_static": 0.92,
        "enable_hierarchical_cache": True,
        "hicache_size": 10,
        "enable_cache_report": True,
        "disable_overlap_schedule": True,
        "speculative_algorithm": "DFLASH",
        "speculative_draft_model_path": str(DRAFT),
        "speculative_dflash_block_size": 8,
        "speculative_draft_attention_backend": "fa4",
        "speculative_use_block_verification": True,
        "moe_runner_backend": "flashinfer_cutlass",
        "log_level": "info",
    }


def run_request(engine, length, seed, label, *, timed, first_timestamp=False):
    generator = random.Random(seed)
    ids = [1000 + seed % 900] + [generator.randrange(2000, 16000) for _ in range(length - 1)]
    start = time.perf_counter_ns() if timed else None
    chunks = engine.generate(
        input_ids=ids,
        sampling_params={"max_new_tokens": 1, "temperature": 0, "ignore_eos": True},
        rid=label,
        stream=True,
    )
    first = next(chunks)
    first_at = time.perf_counter_ns() if timed else None
    latency = first_at - start if timed else None
    for _ in chunks:
        raise RuntimeError("unexpected second stream item for single-token output")
    meta = first["meta_info"]
    if meta["prompt_tokens"] != length or meta["cached_tokens"] != 0:
        raise RuntimeError(f"request {label} did not run as a cold {length}-token input")
    if len(first["output_ids"]) != 1:
        raise RuntimeError("expected exactly one generated token")
    result = latency, first["output_ids"][0], ids
    return (*result, first_at) if first_timestamp else result


def run_arm(arm, block, count, events, *, timed):
    import torch
    from sglang.srt.entrypoints.engine import Engine

    class ExperimentEngine(Engine):
        run_scheduler_process_func = staticmethod(run_scheduler_probe)

    if events.exists():
        raise FileExistsError(events)
    os.environ["INFRARIG_GRAPH_ARM"] = arm
    os.environ["INFRARIG_GRAPH_EVENTS"] = str(events.resolve())
    os.environ["INFRARIG_GRAPH_TIMED"] = str(int(timed))
    runner = ExperimentEngine(**engine_options(arm))
    ready = time.perf_counter_ns() if timed else None
    try:
        for i in range(3):
            run_request(runner, WARM_TOKENS, 9100 + block * 32 + i, f"warm-{i}", timed=False)
        samples, outputs, inputs = [], [], []
        for i in range(count):
            ns, token, ids = run_request(
                runner, BUCKET, 9103 + block * 32 + i, f"measure-{i}", timed=timed
            )
            samples.append(ns)
            outputs.append(token)
            inputs.append(ids)
    finally:
        runner.shutdown()
    log = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    before = [event for event in log if event["kind"] == "common_warmup_complete"]
    captures = [event for event in log if event["kind"] == "capture"]
    warm = [e for e in log if e["kind"] == "prefill" and str(e["rid"]).startswith("warm-")]
    tested = [e for e in log if e["kind"] == "prefill" and str(e["rid"]).startswith("measure-")]
    expect_graph = arm != "eager"
    if len(warm) != 3 or any(e["tokens"] != WARM_TOKENS or e["graph"] for e in warm):
        raise RuntimeError(f"warmup must be three uncaptured prefills: {warm}")
    if [e["rid"] for e in tested] != [f"measure-{i}" for i in range(count)] or any(
        e["graph"] != expect_graph or e["tokens"] != BUCKET or (e["segments"] > 0) != expect_graph
        for e in tested
    ):
        raise RuntimeError(f"inconsistent measured path: {tested}")
    if len(before) != 1 or len(captures) != int(expect_graph):
        raise RuntimeError(f"expected one warmup report and one capture for Graph: {captures}")
    if arm == "on_demand" and (
        captures[0]["rid"] != "measure-0"
        or log.index(captures[0]) > log.index(tested[0])
        or not any(e["kind"] == "deferred" for e in log)
    ):
        raise RuntimeError("on-demand capture must precede replay on the first measured request")
    return {
        "arm": arm,
        "block": block,
        "ready_at_ns": ready,
        "capture_ns": captures[0]["elapsed_ns"] if expect_graph else None,
        "first_token_ids": outputs,
        "prompt_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest(),
        "samples_ns": samples,
        "tokens": BUCKET,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "backends": ["fp4_e4m3_block16", "Exact-V", "DFLASH", "HiCache"],
        "graph_replay_segments": [event["segments"] for event in tested],
        "load_and_warm_peak": {k + "_bytes": before[0][k] for k in ("allocated", "reserved")},
        "peak_since_common_warm_allocated_bytes": max(event["allocated"] for event in tested),
        "peak_since_common_warm_reserved_bytes": max(event["reserved"] for event in tested),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=MODES)
    parser.add_argument("--block", type=int, default=0)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    if args.arm:
        if not args.events:
            parser.error("--arm requires --events")
        row = run_arm(
            args.arm, args.block, 2 if args.smoke else 16, args.events, timed=not args.smoke
        )
        print(PREFIX + json.dumps(row), flush=True)
        return
    if not args.frozen or not args.output:
        parser.error("a campaign requires --frozen and --output")
    blocks = json.loads(args.frozen.read_text(encoding="utf-8"))["blocks"]
    with args.output.open("x", encoding="utf-8") as output:
        for block, order in enumerate(blocks):
            for position, arm in enumerate(order):
                log = args.output.with_suffix(f".{block}.{arm}.log")
                events = args.output.with_suffix(f".{block}.{arm}.events.jsonl")
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--arm",
                    arm,
                    "--block",
                    str(block),
                    "--events",
                    str(events),
                ]
                with log.open("x", encoding="utf-8") as errors:
                    start = time.perf_counter_ns()
                    process = subprocess.run(
                        command,
                        stdout=subprocess.PIPE,
                        stderr=errors,
                        text=True,
                        timeout=240,
                        check=False,
                    )
                    errors.write(process.stdout)
                rows = [line for line in process.stdout.splitlines() if line.startswith(PREFIX)]
                if process.returncode or len(rows) != 1:
                    raise RuntimeError(f"arm {arm} failed in block {block}; see {log}")
                row = json.loads(rows[0][len(PREFIX) :])
                row["start_to_ready_ns"] = row.pop("ready_at_ns") - start
                row["position"] = position
                output.write(json.dumps(row) + "\n")
                output.flush()
                print(
                    f"block {block + 1}/{len(blocks)} {arm}: quality and path checks passed",
                    flush=True,
                )
                time.sleep(2)


if __name__ == "__main__":
    main()
