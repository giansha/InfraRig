"""Collect and offline-rescore Gate 3.3a mixed-length cold-prefix serving observations.

Mathematical Model:
    Executes the pre-registered ``service-mixed-cold`` experiment (Gate 3.3a) on an
    isolated loopback SGLang server matching ``/opt/qwen4/run_qwen4.sh`` and
    ``review/p0_serving_start.sh`` with only ``--chunked-prefill-size`` swept across
    ``B in {2048, 4096, 8192}`` (``max_total_tokens = 524288``, ``max_running_requests = 2``):

    1. **Cold-Prefix Token Generation (Zero-Overlap Isolation):**
       For each block ``b in {0..N-1}`` (``N >= 6``), budget ``c in {2048, 4096, 8192}``,
       and request index ``r in {0, 1, 2}`` with prompt lengths
       ``L = (6144, 9216, 14336)`` and ``output_tokens = 32``:

           seed(b, c, r) = f"service-mixed-cold:b{b}:c{c}:r{r}"
           h_0           = SHA-256(seed(b, c, r))
           header[j]     = tok_min + (u32(SHA-256(f"{seed}:p{j}")) mod |V_safe|)   for j < 64
           body[k]       = PRNG(int(h_0)).randrange(tok_min, tok_max)               for k < L_r - 64

       where ``V_safe = [100, 240000)`` strictly excludes all special/added tokens
       (``>= 248044`` in Qwen4 ``tokenizer_config.json``). Every request must satisfy
       ``cached_tokens == 0``, ``prompt_tokens == L_r``, and ``completion_tokens == 32``.

    2. **Simultaneous Arrival and Latency Metrics:**
       Three worker threads synchronize on ``threading.Barrier(3)`` so all requests are
       dispatched at ``t_0 = perf_counter()``. For each request ``r``:

           TTFT_r     = (t_first_chunk_r - t_send_r) * 1000         [ms]
           E2E_r      = (t_done_r - t_send_r) * 1000                [ms]
           TPOT_r     = (E2E_r - TTFT_r) / (completion_tokens - 1)  [ms/token]
           makespan   = (max_r t_done_r - t_0) * 1000               [ms]

       Per-request SLO passes iff ``TTFT_r <= 0.25 * L_r`` and ``TPOT_r <= 20.0 ms``.
       Round Goodput is ``passed_requests / (makespan / 1000)`` [req/s].

    3. **Paired Randomized Blocking and Dispersion:**
       Each block draws a deterministic random permutation of ``(2048, 4096, 8192)``
       from PRNG seed ``SHA-256("service-mixed-cold:perm:v1")``. Each ``(b, c)`` launches
       a fresh warmed isolated SGLang server (two untimed ``[6144, 9216, 14336]`` warmup
       rounds using distinct ``warmup-preflight:...`` seeds) before executing the single
       canonical timed round. Cross-block dispersion is summarized via median and
       relative MAD ``100 * median(|x_i - median(x)|) / |median(x)|``.

    4. **Offline Rescoring:**
       Raw JSONL rows are never dropped or filtered before saving. Contaminated rows
       (``cached_tokens > 0``, ``completion_tokens != 32``, HTTP errors, timeouts) are
       retained with explicit flags and scored via immutable
       ``service_mixed_cold_study.score_observed`` against frozen SHA-256
       ``439662f5453c84b216c0d404cd62b4325f2b60a0fc8b3527b998cacf83f42f6a``.

Reference(s):
    - ``experiments/qwen/SERVICE_MIXED_COLD_PROTOCOL.md`` (Gate 3.3a pre-registered protocol).
    - ``experiments/qwen/service_mixed_cold_frozen.json`` (immutable forecast artifact).
    - ``experiments/qwen/service_mixed_cold_study.py`` (verify/score implementation).
    - ``review/p0_serving_start.sh`` & ``review/p0_serving_block.py`` (serving launch & client).

Applicability:
    Remote collection on ``campus-target`` RTX 5090 D WSL2 ``Ubuntu-Qwen4`` serving
    ``Qwen4-35B-A3B-NVFP4-Abliterated`` with SGLang tree
    ``/opt/qwen4/work/fp4-pv-prefill-sglang/python`` and offline scoring locally with
    Python + ``simpy==4.1.2``.

Simplifications & Omissions:
    - Client-side ``TTFT_r`` and ``TPOT_r`` include loopback HTTP/SSE framing overhead
      (typically < 1 ms); SGLang server-reported ``meta_info.first_token_latency``,
      ``e2e_latency``, ``queue_time``, and ``prefill_latency`` are recorded alongside for
      cross-checking.
    - GPU telemetry from ``nvidia-smi`` polling (200 ms) captures instantaneous snapshots
      and may miss sub-200 ms spikes; Windows WDDM ``GPU Adapter Memory`` shared/dedicated
      usage counters are merged separately when available.
    - Uses synthetic non-special token IDs rather than natural-language prose prompts,
      matching the frozen protocol's deterministic prefix-isolation rule.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import median
from typing import Any

CANDIDATE_ID = "service-mixed-cold"
PROMPT_TOKENS: tuple[int, ...] = (6144, 9216, 14336)
OUTPUT_TOKENS_EACH = 32
BUDGETS: tuple[int, ...] = (2048, 4096, 8192)
HEADER_TOKENS = 64
SAFE_TOKEN_MIN = 100
SAFE_TOKEN_MAX = 240_000  # Strictly below Qwen4 added/special tokens (>= 248044)
TTFT_MS_PER_PROMPT_TOKEN = 0.25
MAX_TPOT_MS = 20.0
PERM_SEED_LABEL = "service-mixed-cold:perm:v1"

DEFAULT_PORT = 10073
DEFAULT_RUN_SCRIPT = Path("/opt/qwen4/run_qwen4.sh")
DEFAULT_OLD_SGLANG = "/opt/qwen4/work/qsa-prefill-indexer-sglang/python"
DEFAULT_NEW_SGLANG = "/opt/qwen4/work/fp4-pv-prefill-sglang/python"
DEFAULT_OLD_LOG = "/opt/qwen4/sglang.log"
DEFAULT_SGLANG_TREE = Path("/opt/qwen4/work/fp4-pv-prefill-sglang")
DEFAULT_MODEL_PATH = Path("/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated")


def generate_cold_prefix_seed(block: int, budget: int, req_idx: int) -> str:
    """Return the canonical pre-registered cold-prefix seed string."""
    return f"{CANDIDATE_ID}:b{block}:c{budget}:r{req_idx}"


def derive_seed_sha256(seed: str) -> str:
    """Return SHA-256 hex digest of an arbitrary seed string."""
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def build_cold_input_ids(seed: str, length: int) -> tuple[list[int], str]:
    """Generate deterministic non-special token IDs with a unique 64-token SHA-256 header."""
    if length <= HEADER_TOKENS:
        raise ValueError(f"prompt length must exceed header size {HEADER_TOKENS}: {length}")
    span = SAFE_TOKEN_MAX - SAFE_TOKEN_MIN
    seed_digest = hashlib.sha256(seed.encode("utf-8")).digest()
    header = [
        SAFE_TOKEN_MIN
        + (int.from_bytes(hashlib.sha256(f"{seed}:p{j}".encode("utf-8")).digest()[:4], "big") % span)
        for j in range(HEADER_TOKENS)
    ]
    rng = random.Random(int.from_bytes(seed_digest, "big"))
    body = [rng.randrange(SAFE_TOKEN_MIN, SAFE_TOKEN_MAX) for _ in range(length - HEADER_TOKENS)]
    return header + body, seed_digest.hex()


def build_block_schedule(num_blocks: int) -> list[tuple[int, list[int]]]:
    """Build deterministic randomized permutations of ``{2048, 4096, 8192}`` per block."""
    rng = random.Random(int.from_bytes(hashlib.sha256(PERM_SEED_LABEL.encode("utf-8")).digest(), "big"))
    schedule: list[tuple[int, list[int]]] = []
    for block in range(num_blocks):
        order = list(BUDGETS)
        rng.shuffle(order)
        schedule.append((block, order))
    return schedule


def _relative_mad_pct(values: list[float]) -> float:
    if not values:
        return 0.0
    med = median(values)
    if med == 0:
        return 0.0
    return (median([abs(v - med) for v in values]) / abs(med)) * 100.0


def _capture_env_metadata() -> dict[str, Any]:
    """Capture non-intrusive serving stack metadata for preflight provenance."""
    meta: dict[str, Any] = {
        "captured_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sglang_tree": str(DEFAULT_NEW_SGLANG),
        "model_path": str(DEFAULT_MODEL_PATH),
    }
    try:
        meta["sglang_git_head"] = subprocess.check_output(
            ["git", "-C", str(DEFAULT_SGLANG_TREE), "rev-parse", "HEAD"], text=True
        ).strip()
        meta["sglang_git_dirty_files"] = subprocess.check_output(
            ["git", "-C", str(DEFAULT_SGLANG_TREE), "status", "--short"], text=True
        ).strip().splitlines()
    except Exception as exc:
        meta["sglang_git_error"] = repr(exc)

    try:
        gpu_line = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        meta["gpu"] = gpu_line
    except Exception as exc:
        meta["gpu_error"] = repr(exc)

    try:
        py_out = subprocess.check_output(
            [
                "/opt/qwen4/venv/bin/python",
                "-c",
                (
                    "import json, sys, torch, triton; "
                    f"sys.path.insert(0, {DEFAULT_NEW_SGLANG!r}); "
                    "import sglang; "
                    "print(json.dumps({"
                    "'python': sys.version.split()[0], "
                    "'torch': torch.__version__, "
                    "'cuda': torch.version.cuda, "
                    "'triton': triton.__version__, "
                    "'sglang_file': sglang.__file__"
                    "}))"
                ),
            ],
            text=True,
        ).strip()
        meta["runtime"] = json.loads(py_out)
    except Exception as exc:
        meta["runtime_error"] = repr(exc)

    for fname in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
        fpath = DEFAULT_MODEL_PATH / fname
        if fpath.exists():
            raw = fpath.read_bytes()
            meta[f"model_{fname}_sha256"] = hashlib.sha256(raw).hexdigest()
            meta[f"model_{fname}_bytes"] = len(raw)
    return meta


def _write_isolated_launcher(workdir: Path, block: int, budget: int, port: int, log_path: Path) -> Path:
    """Derive a per-(block, budget) loopback launcher without modifying /opt/qwen4/run_qwen4.sh."""
    if budget not in BUDGETS:
        raise ValueError(f"unsupported budget: {budget}")
    source = DEFAULT_RUN_SCRIPT.read_text(encoding="utf-8")
    replacements = [
        (DEFAULT_OLD_SGLANG, DEFAULT_NEW_SGLANG, 1),
        (DEFAULT_OLD_LOG, str(log_path), 2),
        ('--host "0.0.0.0"', '--host "127.0.0.1"', 1),
        ('--port "10061"', f'--port "{port}"', 1),
        ('--chunked-prefill-size "2048"', f'--chunked-prefill-size "{budget}"', 1),
    ]
    for old, new, count in replacements:
        if source.count(old) != count:
            raise RuntimeError(f"unexpected launch marker {old!r}: count={source.count(old)} expected={count}")
        source = source.replace(old, new)
    launcher = workdir / f"launch-b{block}-c{budget}.sh"
    launcher.write_text(source, encoding="utf-8")
    os.chmod(launcher, 0o700)
    return launcher


def _wait_server_ready(port: int, proc: subprocess.Popen[Any], timeout_s: float = 360.0) -> float:
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"SGLang exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return time.monotonic() - t0
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"SGLang failed to become healthy within {timeout_s}s on port {port}")


def _stop_server(proc: subprocess.Popen[Any], port: int) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait(timeout=15)
    # Wait briefly for GPU memory release before next isolated server.
    for _ in range(30):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            mem_mib = int(out.splitlines()[0].strip())
            if mem_mib <= 50:
                break
        except Exception:
            break
        time.sleep(1.0)
    # Confirm port is free.
    for _ in range(15):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1):
                time.sleep(1.0)
        except Exception:
            break


class _NvidiaSmiPoller:
    """Lightweight 200 ms ``nvidia-smi`` sampler for a single timed or warmup window."""

    QUERY = (
        "timestamp,memory.used,memory.free,memory.total,utilization.gpu,"
        "utilization.memory,clocks.current.sm,clocks.current.memory,"
        "power.draw,temperature.gpu,pstate"
    )

    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self._stop = threading.Event()
        self.samples: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        self._thread.join(timeout=5.0)
        return self.summarize()

    def _run(self) -> None:
        while not self._stop.is_set():
            ts_utc = time.time()
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", f"--query-gpu={self.QUERY}", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=3.0,
                ).strip()
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) == 11:
                    self.samples.append(
                        {
                            "ts_utc": round(ts_utc, 4),
                            "gpu_ts": parts[0],
                            "mem_used_mib": _safe_float(parts[1]),
                            "mem_free_mib": _safe_float(parts[2]),
                            "mem_total_mib": _safe_float(parts[3]),
                            "util_gpu_pct": _safe_float(parts[4]),
                            "util_mem_pct": _safe_float(parts[5]),
                            "sm_clock_mhz": _safe_float(parts[6]),
                            "mem_clock_mhz": _safe_float(parts[7]),
                            "power_w": _safe_float(parts[8]),
                            "temp_c": _safe_float(parts[9]),
                            "pstate": parts[10],
                        }
                    )
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def summarize(self) -> dict[str, Any]:
        if not self.samples:
            return {"n_samples": 0}
        def _stats(key: str) -> dict[str, float | None]:
            vals = [s[key] for s in self.samples if s.get(key) is not None]
            if not vals:
                return {"min": None, "med": None, "max": None}
            return {
                "min": round(min(vals), 2),
                "med": round(median(vals), 2),
                "max": round(max(vals), 2),
            }
        return {
            "n_samples": len(self.samples),
            "t_start_utc": self.samples[0]["ts_utc"],
            "t_end_utc": self.samples[-1]["ts_utc"],
            "mem_used_mib": _stats("mem_used_mib"),
            "mem_free_mib": _stats("mem_free_mib"),
            "util_gpu_pct": _stats("util_gpu_pct"),
            "util_mem_pct": _stats("util_mem_pct"),
            "sm_clock_mhz": _stats("sm_clock_mhz"),
            "mem_clock_mhz": _stats("mem_clock_mhz"),
            "power_w": _stats("power_w"),
            "temp_c": _stats("temp_c"),
        }


def _safe_float(val: str) -> float | None:
    try:
        return float(val)
    except ValueError:
        return None


def _send_one_request(
    port: int,
    req_idx: int,
    prompt_len: int,
    seed: str,
    input_ids: list[int],
    seed_sha256: str,
    barrier: threading.Barrier,
    t0_holder: list[float],
) -> dict[str, Any]:
    """Wait at barrier for simultaneous t=0 release, then stream one SGLang /generate request."""
    url = f"http://127.0.0.1:{port}/generate"
    payload = json.dumps(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "max_new_tokens": OUTPUT_TOKENS_EACH,
                "temperature": 0,
                "ignore_eos": True,
            },
            "stream": True,
            "return_output_ids": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    barrier.wait()
    # Barrier action sets t0_holder[0] before any thread is released.
    t_send = time.perf_counter()
    t_first: float | None = None
    last_item: dict[str, Any] | None = None
    error_msg: str | None = None
    chunk_count = 0

    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            for raw_line in resp:
                if raw_line.startswith(b"data: ") and raw_line.strip() != b"data: [DONE]":
                    item = json.loads(raw_line[6:])
                    chunk_count += 1
                    if t_first is None:
                        t_first = time.perf_counter()
                    last_item = item
    except Exception as exc:
        error_msg = repr(exc)
    t_end = time.perf_counter()

    if error_msg is not None or last_item is None or t_first is None:
        return {
            "req_idx": req_idx,
            "id": f"r{req_idx}",
            "seed": seed,
            "seed_sha256": seed_sha256,
            "prompt_tokens": prompt_len,
            "cached_tokens": -1,
            "completion_tokens": -1,
            "error": error_msg or "missing_sse_response",
        }

    meta = last_item.get("meta_info") or {}
    comp_tok = int(meta.get("completion_tokens", -1))
    cached_tok = int(meta.get("cached_tokens", -1))
    prompt_tok_obs = int(meta.get("prompt_tokens", -1))

    ttft_ms = (t_first - t_send) * 1000.0
    e2e_ms = (t_end - t_send) * 1000.0
    tpot_ms = (e2e_ms - ttft_ms) / max(1, comp_tok - 1) if comp_tok > 1 else None

    if "output_ids" in last_item and isinstance(last_item["output_ids"], list):
        out_hash_src = "output_ids"
        out_hash = hashlib.sha256(json.dumps(last_item["output_ids"]).encode("utf-8")).hexdigest()
    else:
        out_hash_src = "text"
        out_hash = hashlib.sha256(str(last_item.get("text", "")).encode("utf-8")).hexdigest()

    return {
        "req_idx": req_idx,
        "id": f"r{req_idx}",
        "seed": seed,
        "seed_sha256": seed_sha256,
        "prompt_tokens": prompt_tok_obs,
        "expected_prompt_tokens": prompt_len,
        "cached_tokens": cached_tok,
        "completion_tokens": comp_tok,
        "ttft_ms": round(ttft_ms, 4),
        "tpot_ms": round(tpot_ms, 4) if tpot_ms is not None else None,
        "e2e_latency_ms": round(e2e_ms, 4),
        "send_offset_ms": round((t_send - (t0_holder[0] or t_send)) * 1000.0, 4),
        "done_offset_ms": round((t_end - (t0_holder[0] or t_send)) * 1000.0, 4),
        "sse_chunks": chunk_count,
        "queue_time_ms": round(float(meta["queue_time"]) * 1000.0, 4) if meta.get("queue_time") is not None else None,
        "prefill_latency_ms": round(float(meta["prefill_latency"]) * 1000.0, 4) if meta.get("prefill_latency") is not None else None,
        "server_first_token_latency_ms": round(float(meta["first_token_latency"]) * 1000.0, 4) if meta.get("first_token_latency") is not None else None,
        "server_e2e_latency_ms": round(float(meta["e2e_latency"]) * 1000.0, 4) if meta.get("e2e_latency") is not None else None,
        "spec_accept_length": meta.get("spec_accept_length"),
        "spec_accept_rate": meta.get("spec_accept_rate"),
        "spec_verify_ct": meta.get("spec_verify_ct"),
        "spec_num_correct_drafts": meta.get("spec_num_correct_drafts"),
        "spec_num_proposed_drafts": meta.get("spec_num_proposed_drafts"),
        "spec_correct_drafts_histogram": meta.get("spec_correct_drafts_histogram"),
        "num_retractions": meta.get("num_retractions"),
        "output_ids_sha256": out_hash,
        "output_hash_source": out_hash_src,
        "finish_reason": meta.get("finish_reason"),
    }


def _execute_round(
    port: int,
    block: int,
    budget: int,
    seed_prefix: str,
    log_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one simultaneous 3-request round and return ``(obs_row, round_telemetry)``."""
    prepared = []
    for req_idx, plen in enumerate(PROMPT_TOKENS):
        seed = f"{seed_prefix}:b{block}:c{budget}:r{req_idx}"
        ids, digest = build_cold_input_ids(seed, plen)
        prepared.append((req_idx, plen, seed, ids, digest))

    log_start_offset = log_path.stat().st_size if log_path.exists() else 0
    poller = _NvidiaSmiPoller(interval_s=0.2)
    poller.start()
    t_wall_utc_start = time.time()
    t_wall_mono_start = time.perf_counter()

    t0_holder = [0.0]
    barrier = threading.Barrier(
        len(PROMPT_TOKENS),
        action=lambda: t0_holder.__setitem__(0, time.perf_counter()),
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(PROMPT_TOKENS)) as pool:
        futs = [
            pool.submit(_send_one_request, port, ri, pl, sd, ids, dg, barrier, t0_holder)
            for ri, pl, sd, ids, dg in prepared
        ]
        reqs = [f.result() for f in futs]

    t_wall_mono_end = time.perf_counter()
    t_wall_utc_end = time.time()
    # Allow scheduler log flush.
    time.sleep(0.5)
    gpu_summary = poller.stop()
    log_slice = _read_log_slice(log_path, log_start_offset)
    parsed_log = _parse_log_slice(log_slice)

    t0_ref = t0_holder[0] or t_wall_mono_start
    done_offsets = [r["done_offset_ms"] for r in reqs if r.get("done_offset_ms") is not None]
    makespan_ms = max(done_offsets) if done_offsets else (t_wall_mono_end - t0_ref) * 1000.0

    errors: list[str] = []
    passed = 0
    for r in reqs:
        if r.get("error"):
            errors.append(f"r{r['req_idx']}:{r['error']}")
            continue
        if r["cached_tokens"] != 0:
            errors.append(f"r{r['req_idx']}:cached_tokens={r['cached_tokens']}")
        if r["completion_tokens"] != OUTPUT_TOKENS_EACH:
            errors.append(f"r{r['req_idx']}:completion_tokens={r['completion_tokens']}")
        if r["prompt_tokens"] != r["expected_prompt_tokens"]:
            errors.append(f"r{r['req_idx']}:prompt_tokens={r['prompt_tokens']}")
        ttft_lim = r["expected_prompt_tokens"] * TTFT_MS_PER_PROMPT_TOKEN
        if (
            r["ttft_ms"] is not None
            and r["tpot_ms"] is not None
            and r["ttft_ms"] <= ttft_lim
            and r["tpot_ms"] <= MAX_TPOT_MS
        ):
            passed += 1

    goodput_rps = (passed * 1000.0 / makespan_ms) if makespan_ms > 0 else 0.0
    row = {
        "candidate_id": CANDIDATE_ID,
        "block": block,
        "chunked_prefill_size": budget,
        "budget": budget,
        "t_start_utc": round(t_wall_utc_start, 4),
        "t_end_utc": round(t_wall_utc_end, 4),
        "makespan_ms": round(makespan_ms, 4),
        "passed_requests": passed,
        "total_requests": len(PROMPT_TOKENS),
        "goodput_rps": round(goodput_rps, 6),
        "excluded": bool(errors),
        "error": "; ".join(errors) if errors else None,
        "prefill_batch_count": len(parsed_log["prefill_batches"]),
        "decode_batch_count": len(parsed_log["decode_batches"]),
        "triton_late_load_warnings": len(parsed_log["triton_warnings"]),
        "requests": reqs,
    }
    telem = {
        "block": block,
        "budget": budget,
        "t_start_utc": round(t_wall_utc_start, 4),
        "t_end_utc": round(t_wall_utc_end, 4),
        "gpu": gpu_summary,
        "scheduler": parsed_log,
    }
    return row, telem


def _read_log_slice(log_path: Path, offset: int) -> str:
    if not log_path.exists():
        return ""
    with log_path.open("rb") as fh:
        fh.seek(offset)
        return fh.read().decode("utf-8", errors="replace")


_PREFILL_RE = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    r"full token usage: ([0-9.]+), mamba usage: ([0-9.]+), #running-req: (\d+), "
    r"#queue-req: (\d+), #pending-token: (\d+), cuda graph: (True|False), "
    r"input throughput \(token/s\): ([0-9.]+)"
)
_DECODE_RE = re.compile(
    r"Decode batch, #running-req: (\d+), #full token: (\d+), full token usage: ([0-9.]+), "
    r"mamba num: (\d+), mamba usage: ([0-9.]+), accept len: ([0-9.]+), "
    r"accept rate: ([0-9.]+), cuda graph: (True|False), gen throughput \(token/s\): ([0-9.]+), "
    r"#queue-req: (\d+)"
)


def _parse_log_slice(text: str) -> dict[str, Any]:
    prefill_batches = []
    decode_batches = []
    triton_warnings = []
    other_warnings = []
    for line in text.splitlines():
        mp = _PREFILL_RE.search(line)
        if mp:
            prefill_batches.append(
                {
                    "new_seq": int(mp.group(1)),
                    "new_token": int(mp.group(2)),
                    "cached_token": int(mp.group(3)),
                    "full_token_usage": float(mp.group(4)),
                    "mamba_usage": float(mp.group(5)),
                    "running_req": int(mp.group(6)),
                    "queue_req": int(mp.group(7)),
                    "pending_token": int(mp.group(8)),
                    "cuda_graph": mp.group(9) == "True",
                    "input_tok_s": float(mp.group(10)),
                }
            )
            continue
        md = _DECODE_RE.search(line)
        if md:
            decode_batches.append(
                {
                    "running_req": int(md.group(1)),
                    "full_token": int(md.group(2)),
                    "full_token_usage": float(md.group(3)),
                    "mamba_num": int(md.group(4)),
                    "mamba_usage": float(md.group(5)),
                    "accept_len": float(md.group(6)),
                    "accept_rate": float(md.group(7)),
                    "cuda_graph": md.group(8) == "True",
                    "gen_tok_s": float(md.group(9)),
                    "queue_req": int(md.group(10)),
                }
            )
            continue
        if "Triton kernel" in line and "device-loaded" in line:
            triton_warnings.append(line.strip())
        elif any(tok in line.lower() for tok in ("retract", "out of memory", "cuda oom", "spill")):
            other_warnings.append(line.strip())
    return {
        "prefill_batches": prefill_batches,
        "decode_batches": decode_batches,
        "triton_warnings": triton_warnings,
        "other_warnings": other_warnings,
    }


def _parse_startup_info(log_path: Path) -> dict[str, Any]:
    if not log_path.exists():
        return {}
    text = log_path.read_text(encoding="utf-8", errors="replace")
    info: dict[str, Any] = {
        "kv_alloc_lines": [],
        "capacity_lines": [],
        "dflash_prewarm_lines": [],
        "triton_startup_warnings": [],
    }
    for line in text.splitlines():
        if "KV Cache is allocated" in line:
            info["kv_alloc_lines"].append(line.strip())
        elif "max_total_num_tokens=" in line:
            info["capacity_lines"].append(line.strip())
        elif "DFLASH sampling pre-warm" in line:
            info["dflash_prewarm_lines"].append(line.strip())
        elif "Triton kernel" in line and "device-loaded" in line:
            info["triton_startup_warnings"].append(line.strip())
    return info


def collect(
    output_jsonl: Path,
    telemetry_json: Path,
    workdir: Path,
    num_blocks: int,
    port: int,
    warmups: int,
) -> None:
    """Execute randomized paired interleaved blocks across ``{2048, 4096, 8192}``."""
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    telemetry_json.parent.mkdir(parents=True, exist_ok=True)

    schedule = build_block_schedule(num_blocks)
    env_meta = _capture_env_metadata()
    print(f"[Gate 3.3a] Schedule ({num_blocks} blocks): {schedule}", flush=True)
    print(f"[Gate 3.3a] Environment: {json.dumps(env_meta, ensure_ascii=True)}", flush=True)

    telemetry_doc: dict[str, Any] = {
        "schema": 1,
        "gate": "3.3a",
        "candidate_id": CANDIDATE_ID,
        "num_blocks": num_blocks,
        "warmups_per_server": warmups,
        "perm_seed_label": PERM_SEED_LABEL,
        "schedule": [{"block": b, "order": order} for b, order in schedule],
        "environment": env_meta,
        "rounds": [],
        "startup_info": [],
    }

    # Overwrite output JSONL cleanly for this run.
    with output_jsonl.open("w", encoding="utf-8") as out_fh:
        for block, order in schedule:
            for budget in order:
                tag = f"b{block}-c{budget}"
                log_path = log_dir / f"service-{tag}.log"
                if log_path.exists():
                    log_path.unlink()
                launcher = _write_isolated_launcher(workdir, block, budget, port, log_path)
                print(f"\n[Gate 3.3a] Launching {tag} on 127.0.0.1:{port} ...", flush=True)
                proc = subprocess.Popen(
                    ["bash", str(launcher)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
                try:
                    ready_s = _wait_server_ready(port, proc, timeout_s=360.0)
                    print(f"[Gate 3.3a] {tag} ready in {ready_s:.1f}s", flush=True)

                    warmup_warnings = 0
                    for w in range(warmups):
                        w_row, w_telem = _execute_round(
                            port, block, budget, f"warmup-preflight-w{w}", log_path
                        )
                        warmup_warnings += len(w_telem["scheduler"]["triton_warnings"])
                        if w_row["excluded"]:
                            print(
                                f"[Gate 3.3a] {tag} warmup w{w} warning: {w_row['error']}",
                                flush=True,
                            )
                        else:
                            print(
                                f"[Gate 3.3a] {tag} warmup w{w} ok (cached=0, comp=32, "
                                f"triton_late={len(w_telem['scheduler']['triton_warnings'])})",
                                flush=True,
                            )

                    row, telem = _execute_round(
                        port, block, budget, CANDIDATE_ID, log_path
                    )
                    out_fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                    out_fh.flush()

                    startup = _parse_startup_info(log_path)
                    startup["block"] = block
                    startup["budget"] = budget
                    startup["ready_s"] = round(ready_s, 2)
                    startup["warmup_triton_late_warnings"] = warmup_warnings
                    telemetry_doc["startup_info"].append(startup)
                    telemetry_doc["rounds"].append(telem)
                    telemetry_json.write_text(json.dumps(telemetry_doc, indent=2) + "\n", encoding="utf-8")

                    ttfts = [r.get("ttft_ms") for r in row["requests"]]
                    tpots = [r.get("tpot_ms") for r in row["requests"]]
                    print(
                        f"[Gate 3.3a] {tag} TIMED: makespan={row['makespan_ms']:.2f}ms "
                        f"goodput={row['goodput_rps']:.4f} ({row['passed_requests']}/3) "
                        f"ttft={ttfts} tpot={tpots} "
                        f"prefill_batches={row['prefill_batch_count']} "
                        f"triton_late={row['triton_late_load_warnings']} "
                        f"excluded={row['excluded']} err={row['error']}",
                        flush=True,
                    )
                finally:
                    _stop_server(proc, port)
                    print(f"[Gate 3.3a] {tag} server stopped.", flush=True)


def run_preflight(workdir: Path, port: int) -> None:
    """Zero-timing correctness check on budget=4096 verifying token IDs and meta_info fields."""
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "service-preflight-c4096.log"
    if log_path.exists():
        log_path.unlink()
    launcher = _write_isolated_launcher(workdir, 99, 4096, port, log_path)
    print(f"[Preflight] Launching isolated budget=4096 server on 127.0.0.1:{port} ...", flush=True)
    proc = subprocess.Popen(
        ["bash", str(launcher)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )
    try:
        _wait_server_ready(port, proc, timeout_s=360.0)
        row, telem = _execute_round(port, 99, 4096, "preflight-only", log_path)
        checks = []
        for r in row["requests"]:
            checks.append(
                {
                    "id": r["id"],
                    "prompt_tokens_ok": r["prompt_tokens"] == r.get("expected_prompt_tokens"),
                    "cached_zero": r["cached_tokens"] == 0,
                    "completion_32": r["completion_tokens"] == 32,
                    "output_hash_source": r.get("output_hash_source"),
                    "has_spec_accept_len": r.get("spec_accept_length") is not None,
                    "has_prefill_latency": r.get("prefill_latency_ms") is not None,
                    "has_queue_time": r.get("queue_time_ms") is not None,
                    "error": r.get("error"),
                }
            )
        print(
            json.dumps(
                {
                    "preflight_only_no_timing_disclosed": True,
                    "all_ok": not row["excluded"],
                    "error": row["error"],
                    "prefill_batch_count": row["prefill_batch_count"],
                    "decode_batch_count": row["decode_batch_count"],
                    "triton_late_warnings": len(telem["scheduler"]["triton_warnings"]),
                    "checks": checks,
                },
                indent=2,
            ),
            flush=True,
        )
        if row["excluded"]:
            raise RuntimeError(f"preflight failed: {row['error']}")
    finally:
        _stop_server(proc, port)
        print("[Preflight] Server stopped.", flush=True)


def merge_wddm_csv(telemetry_path: Path, wddm_csv: Path) -> dict[str, Any]:
    """Attach per-round Windows WDDM Dedicated/Shared GPU Memory counter summaries."""
    doc = json.loads(telemetry_path.read_text(encoding="utf-8"))
    rows = []
    with wddm_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            try:
                rows.append(
                    {
                        "ts_utc": float(r["ts_utc"]),
                        "instance": r["instance"],
                        "counter": r["counter"],
                        "mib": float(r["bytes"]) / (1024.0 * 1024.0),
                    }
                )
            except Exception:
                continue

    # Identify active GPU adapter LUID by highest peak dedicated usage.
    ded_peak: dict[str, float] = {}
    for r in rows:
        if "dedicated usage" in r["counter"].lower():
            inst = r["instance"]
            ded_peak[inst] = max(ded_peak.get(inst, 0.0), r["mib"])
    primary_inst = max(ded_peak, key=ded_peak.get) if ded_peak else None

    for rd in doc.get("rounds", []):
        t0 = float(rd["t_start_utc"]) - 0.5
        t1 = float(rd["t_end_utc"]) + 0.5
        ded_vals = [
            r["mib"]
            for r in rows
            if r["instance"] == primary_inst
            and "dedicated usage" in r["counter"].lower()
            and t0 <= r["ts_utc"] <= t1
        ]
        shr_vals = [
            r["mib"]
            for r in rows
            if r["instance"] == primary_inst
            and "shared usage" in r["counter"].lower()
            and t0 <= r["ts_utc"] <= t1
        ]
        rd["wddm"] = {
            "primary_instance": primary_inst,
            "n_dedicated": len(ded_vals),
            "n_shared": len(shr_vals),
            "dedicated_mib": (
                {"min": round(min(ded_vals), 1), "med": round(median(ded_vals), 1), "max": round(max(ded_vals), 1)}
                if ded_vals
                else None
            ),
            "shared_mib": (
                {"min": round(min(shr_vals), 1), "med": round(median(shr_vals), 1), "max": round(max(shr_vals), 1)}
                if shr_vals
                else None
            ),
        }

    doc["wddm_summary"] = {
        "primary_instance": primary_inst,
        "total_csv_rows": len(rows),
        "adapter_peak_dedicated_mib": {k: round(v, 1) for k, v in sorted(ded_peak.items())},
    }
    telemetry_path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc["wddm_summary"]


def rescore_offline(observed_path: Path) -> dict[str, Any]:
    """Offline rescore via immutable ``service_mixed_cold_study.score_observed``."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.qwen import service_mixed_cold_study as study

    return study.score_observed(observed_path, study.FROZEN_PATH)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gate 3.3a service-mixed-cold reveal runner")
    parser.add_argument("--collect", action="store_true", help="Run live serving blocks on WSL2")
    parser.add_argument("--preflight", action="store_true", help="Run zero-timing correctness check")
    parser.add_argument("--merge-wddm", type=Path, help="Merge Windows WDDM CSV into telemetry JSON")
    parser.add_argument("--rescore", type=Path, help="Offline rescore JSONL against frozen forecast")
    parser.add_argument("--output", type=Path, default=Path("service_mixed_cold_observed.jsonl"))
    parser.add_argument("--telemetry", type=Path, default=Path("service_mixed_cold_telemetry.json"))
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/infrarig_gate33a"))
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--warmups", type=int, default=2)
    args = parser.parse_args(argv)

    if not any((args.collect, args.preflight, args.merge_wddm, args.rescore)):
        parser.print_help()
        return 1

    if args.preflight:
        run_preflight(args.workdir, args.port)
    if args.collect:
        if args.blocks < 6:
            raise ValueError(f"protocol requires blocks >= 6, got {args.blocks}")
        collect(args.output, args.telemetry, args.workdir, args.blocks, args.port, args.warmups)
    if args.merge_wddm is not None:
        summary = merge_wddm_csv(args.telemetry, args.merge_wddm)
        print(json.dumps(summary, indent=2))
    if args.rescore is not None:
        report = rescore_offline(args.rescore)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
