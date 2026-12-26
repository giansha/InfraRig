"""Collect and offline-rescore the D3 prospective 12-candidate 3D serving DSE reveal.

Mathematical Model:
    Executes the pre-registered ``d3-serving-dse`` prospective reveal on an isolated
    loopback SGLang server matching ``/opt/qwen4/run_qwen4.sh`` and Gate 3.3a
    (``/opt/qwen4/work/fp4-pv-prefill-sglang/python``, non-hybrid batching, no prefill
    CUDA graph, FP4 KV, Exact-V FP16 PV, DFLASH block size 8, HiCache enabled) while
    varying ONLY ``--chunked-prefill-size``, ``--max-running-requests``, and
    ``--max-total-tokens`` over the 12-candidate Cartesian grid:

        B in {2048, 4096, 8192}  x  C in {1, 2}  x  M in {131072, 524288}

    1. **Cold-Prefix Token Generation (Zero-Overlap Isolation):**
       For each randomized block ``b in {0, 1}``, candidate label
       ``cand = f"{B}_cap{C}_mt{M}"``, repetition ``r in {0, 1, 2}``, and request index
       ``q in {0, 1, 2, 3}`` with prompt lengths ``L = (4096, 8192, 12288, 16384)``
       (``total = 40,960`` prompt tokens, ``output_tokens = 32`` each):

           seed(b, r, cand, q) = f"d3-serving-dse:b{b}:r{r}:c{cand}:q{q}"
           h_0                 = SHA-256(seed)
           header[j]           = tok_min + (u32(SHA-256(f"{seed}:p{j}")) mod |V_safe|)   for j < 64
           body[k]             = PRNG(int(h_0)).randrange(tok_min, tok_max)              for k < L_q - 64

       where ``V_safe = [100, 240000)`` strictly excludes Qwen4 special/added tokens
       (``>= 248044``). Every timed request enforces ``cached_tokens == 0``,
       ``prompt_tokens == L_q``, and ``completion_tokens == 32``.

    2. **Simultaneous Arrival, Latency, and SLO Metrics:**
       Four worker threads synchronize on ``threading.Barrier(4)`` to release all
       requests simultaneously at ``t_0 = perf_counter()``:

           TTFT_q   = (t_first_chunk_q - t_send_q) * 1000         [ms]
           E2E_q    = (t_done_q - t_send_q) * 1000                [ms]
           TPOT_q   = (E2E_q - TTFT_q) / (completion_tokens - 1)  [ms/token]
           makespan = (max_q t_done_q - t_0) * 1000               [ms]

       Per-request SLO passes iff ``TTFT_q <= 0.25 * L_q`` (``1024/2048/3072/4096 ms``)
       and ``TPOT_q <= 20.0 ms``. Round Goodput is ``passed_requests / (makespan / 1000)``
       [req/s]. Hard feasibility thresholds (``min_slo_pass_ratio >= 0.50`` and
       ``max_req_tpot_ms <= 30.0 ms``) are evaluated offline by the immutable scorer.

    3. **Two-Block Interleaved Design and Dispersion:**
       Each block draws a deterministic random permutation of all 12 candidates from
       ``PRNG(int(SHA-256("d3-serving-dse:perm:v1")))``. Each ``(block, config)`` starts
       one fresh isolated server, runs ``2`` untimed cold-prefix warmups (using distinct
       ``warmup-d3-w{w}:...`` seeds), and executes ``3`` consecutive independent
       cold-prefix timed reps (``2 x 3 = 6`` samples/config, ``72`` rounds, ``288``
       cold requests). Cross-round dispersion is reported via median and relative MAD
       ``100 * median(|x_i - median(x)|) / |median(x)|``.

    4. **Offline Rescoring and Data Integrity:**
       Raw JSONL rows are never dropped or cherry-picked. Any contaminated or failed
       row (``cached_tokens > 0``, ``completion_tokens != 32``, HTTP/timeout errors) is
       persisted with ``excluded=True`` and an explicit ``error`` string. Offline
       scoring delegates exclusively to immutable
       ``experiments.qwen.d3_multi_dim_dse_study.score_observed`` against frozen SHA-256
       ``b57b0f3191a663889067926a2dbbf2a73a37569ce7643e0504a836f409882bc0``.

Reference(s):
    - ``experiments/qwen/D3_MULTI_DIM_DSE_PROTOCOL.md`` (pre-registered D3 protocol).
    - ``experiments/qwen/d3_multi_dim_dse_frozen.json`` (immutable frozen forecast).
    - ``experiments/qwen/d3_multi_dim_dse_study.py`` (verify/score implementation).
    - ``experiments/qwen/service_mixed_cold_reveal.py`` (reused isolated launcher,
      SSE client, cold-prefix token generator, and telemetry collector).

Applicability:
    Remote collection on ``campus-target`` RTX 5090 D WSL2 ``Ubuntu-Qwen4`` serving
    ``Qwen4-35B-A3B-NVFP4-Abliterated`` with SGLang tree
    ``/opt/qwen4/work/fp4-pv-prefill-sglang/python``; offline rescoring runs locally
    with Python + ``simpy==4.1.2``.

Simplifications & Omissions:
    - Client-side ``TTFT_q`` and ``TPOT_q`` include loopback HTTP/SSE framing overhead
      (typically < 1 ms); server-reported ``meta_info.first_token_latency``,
      ``e2e_latency``, ``queue_time``, and ``prefill_latency`` are recorded alongside.
    - ``nvidia-smi`` polling (200 ms) captures instantaneous snapshots and may miss
      sub-200 ms transient spikes; Windows WDDM Dedicated/Shared adapter memory
      counters are merged separately via ``--merge-wddm`` when collected.
    - Uses synthetic non-special token IDs rather than natural-language prose prompts,
      matching the frozen protocol's deterministic SHA-256 prefix-isolation rule.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import itertools
import json
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from statistics import median
from typing import Any

STUDY_ID = "d3-serving-dse"
PROMPT_TOKENS: tuple[int, ...] = (4096, 8192, 12288, 16384)
OUTPUT_TOKENS_EACH = 32
CHUNKS: tuple[int, ...] = (2048, 4096, 8192)
ADMISSION_CAPS: tuple[int, ...] = (1, 2)
MAX_TOTAL_TOKENS_OPTS: tuple[int, ...] = (131_072, 524_288)
HEADER_TOKENS = 64
SAFE_TOKEN_MIN = 100
SAFE_TOKEN_MAX = 240_000  # Strictly below Qwen4 special/added tokens (>= 248044)
TTFT_MS_PER_PROMPT_TOKEN = 0.25
MAX_TPOT_MS = 20.0
PERM_SEED_LABEL = "d3-serving-dse:perm:v1"

DEFAULT_PORT = 10073
DEFAULT_RUN_SCRIPT = Path("/opt/qwen4/run_qwen4.sh")
DEFAULT_OLD_SGLANG = "/opt/qwen4/work/qsa-prefill-indexer-sglang/python"
DEFAULT_NEW_SGLANG = "/opt/qwen4/work/fp4-pv-prefill-sglang/python"
DEFAULT_OLD_LOG = "/opt/qwen4/sglang.log"
DEFAULT_SGLANG_TREE = Path("/opt/qwen4/work/fp4-pv-prefill-sglang")
DEFAULT_MODEL_PATH = Path("/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated")


def all_configs() -> list[tuple[int, int, int]]:
    """Return all 12 ``(chunked_prefill_size, admission_cap, max_total_tokens)`` tuples."""
    return list(itertools.product(CHUNKS, ADMISSION_CAPS, MAX_TOTAL_TOKENS_OPTS))


def cand_label(chunk: int, cap: int, mt: int) -> str:
    """Return the compact seed label matching the frozen D3 protocol."""
    return f"{chunk}_cap{cap}_mt{mt}"


def canonical_candidate_id(chunk: int, cap: int, mt: int) -> str:
    """Return the canonical ``DesignSpace`` candidate ID expected by ``--score``."""
    return f"chunked_prefill_size={chunk}_admission_cap={cap}_max_total_tokens={mt}"


def generate_cold_prefix_seed(
    block: int, rep: int, label: str, req_idx: int, prefix: str = STUDY_ID
) -> str:
    """Return the canonical D3 cold-prefix seed string."""
    return f"{prefix}:b{block}:r{rep}:c{label}:q{req_idx}"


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


def build_block_schedule(num_blocks: int) -> list[tuple[int, list[tuple[int, int, int]]]]:
    """Build deterministic randomized permutations of all 12 configs per block."""
    rng = random.Random(int.from_bytes(hashlib.sha256(PERM_SEED_LABEL.encode("utf-8")).digest(), "big"))
    base = all_configs()
    schedule: list[tuple[int, list[tuple[int, int, int]]]] = []
    for block in range(num_blocks):
        order = list(base)
        rng.shuffle(order)
        schedule.append((block, order))
    return schedule


def _safe_float(val: str) -> float | None:
    try:
        return float(val)
    except ValueError:
        return None


def _query_gpu_mem_used_mib() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
        ).strip()
        return _safe_float(out.splitlines()[0].strip())
    except Exception:
        return None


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
        meta["gpu"] = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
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

    if DEFAULT_RUN_SCRIPT.exists():
        meta["run_qwen4_sh_sha256"] = hashlib.sha256(DEFAULT_RUN_SCRIPT.read_bytes()).hexdigest()
    return meta


def _write_isolated_launcher(
    workdir: Path,
    block: int,
    chunk: int,
    cap: int,
    mt: int,
    port: int,
    log_path: Path,
) -> Path:
    """Derive a per-(block, config) loopback launcher without modifying /opt/qwen4/run_qwen4.sh."""
    if chunk not in CHUNKS:
        raise ValueError(f"unsupported chunked_prefill_size: {chunk}")
    if cap not in ADMISSION_CAPS:
        raise ValueError(f"unsupported admission_cap: {cap}")
    if mt not in MAX_TOTAL_TOKENS_OPTS:
        raise ValueError(f"unsupported max_total_tokens: {mt}")

    source = DEFAULT_RUN_SCRIPT.read_text(encoding="utf-8")
    replacements = [
        (DEFAULT_OLD_SGLANG, DEFAULT_NEW_SGLANG, 1),
        (DEFAULT_OLD_LOG, str(log_path), 2),
        ('--host "0.0.0.0"', '--host "127.0.0.1"', 1),
        ('--port "10061"', f'--port "{port}"', 1),
        ('--chunked-prefill-size "2048"', f'--chunked-prefill-size "{chunk}"', 1),
        ('--max-running-requests "2"', f'--max-running-requests "{cap}"', 1),
        ('--max-total-tokens "524288"', f'--max-total-tokens "{mt}"', 1),
    ]
    for old, new, count in replacements:
        actual = source.count(old)
        if actual != count:
            raise RuntimeError(
                f"unexpected launch marker {old!r}: count={actual} expected={count}"
            )
        source = source.replace(old, new)

    launcher = workdir / f"launch-b{block}-{cand_label(chunk, cap, mt)}.sh"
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
    for _ in range(45):
        mem_mib = _query_gpu_mem_used_mib()
        if mem_mib is None or mem_mib <= 50.0:
            break
        time.sleep(1.0)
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
            "expected_prompt_tokens": prompt_len,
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
        elif any(
            tok in line.lower()
            for tok in ("retract", "out of memory", "cuda oom", "spill", "low memory", "triton")
        ):
            if "triton" in line.lower() and "warning" not in line.lower() and "error" not in line.lower():
                continue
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
        "other_startup_warnings": [],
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
        elif any(tok in line.lower() for tok in ("out of memory", "cuda oom", "available gpu memory", "mem_fraction")):
            info["other_startup_warnings"].append(line.strip())
    return info


def _execute_round(
    port: int,
    block: int,
    rep: int,
    chunk: int,
    cap: int,
    mt: int,
    seed_prefix: str,
    log_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one simultaneous 4-request round and return ``(obs_row, round_telemetry)``."""
    label = cand_label(chunk, cap, mt)
    cid = canonical_candidate_id(chunk, cap, mt)
    prepared = []
    for req_idx, plen in enumerate(PROMPT_TOKENS):
        seed = generate_cold_prefix_seed(block, rep, label, req_idx, prefix=seed_prefix)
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
            r.get("ttft_ms") is not None
            and r.get("tpot_ms") is not None
            and r["ttft_ms"] <= ttft_lim
            and r["tpot_ms"] <= MAX_TPOT_MS
        ):
            passed += 1

    goodput_rps = (passed * 1000.0 / makespan_ms) if makespan_ms > 0 else 0.0
    row = {
        "study_id": STUDY_ID,
        "candidate_id": cid,
        "cand_label": label,
        "block": block,
        "rep": rep,
        "chunked_prefill_size": chunk,
        "admission_cap": cap,
        "max_total_tokens": mt,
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
        "rep": rep,
        "candidate_id": cid,
        "cand_label": label,
        "chunked_prefill_size": chunk,
        "admission_cap": cap,
        "max_total_tokens": mt,
        "t_start_utc": round(t_wall_utc_start, 4),
        "t_end_utc": round(t_wall_utc_end, 4),
        "gpu": gpu_summary,
        "scheduler": parsed_log,
    }
    return row, telem


def _save_telemetry(path: Path, doc: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def collect(
    output_jsonl: Path,
    telemetry_json: Path,
    workdir: Path,
    num_blocks: int,
    reps_per_server: int,
    port: int,
    warmups: int,
    resume: bool,
) -> None:
    """Execute randomized interleaved blocks over all 12 configs."""
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    telemetry_json.parent.mkdir(parents=True, exist_ok=True)

    schedule = build_block_schedule(num_blocks)
    done_servers: set[tuple[int, str]] = set()
    telemetry_doc: dict[str, Any]

    if resume and output_jsonl.exists() and telemetry_json.exists():
        telemetry_doc = json.loads(telemetry_json.read_text(encoding="utf-8"))
        for st in telemetry_doc.get("startup_info", []):
            done_servers.add((int(st["block"]), str(st["cand_label"])))
        print(f"[D3] Resuming with {len(done_servers)} completed servers.", flush=True)
    else:
        env_meta = _capture_env_metadata()
        print(f"[D3] Schedule ({num_blocks} blocks x 12 configs, {reps_per_server} reps/server):", flush=True)
        for b, order in schedule:
            print(f"  block {b}: {[cand_label(*cfg) for cfg in order]}", flush=True)
        print(f"[D3] Environment: {json.dumps(env_meta, ensure_ascii=True)}", flush=True)
        telemetry_doc = {
            "schema": 1,
            "milestone": "D3",
            "study_id": STUDY_ID,
            "num_blocks": num_blocks,
            "reps_per_server": reps_per_server,
            "warmups_per_server": warmups,
            "perm_seed_label": PERM_SEED_LABEL,
            "prompt_tokens": list(PROMPT_TOKENS),
            "output_tokens_each": OUTPUT_TOKENS_EACH,
            "schedule": [
                {"block": b, "order": [cand_label(*cfg) for cfg in order]}
                for b, order in schedule
            ],
            "environment": env_meta,
            "startup_info": [],
            "rounds": [],
        }
        output_jsonl.write_text("", encoding="utf-8")
        _save_telemetry(telemetry_json, telemetry_doc)

    total_servers = num_blocks * len(all_configs())
    server_idx = 0
    with output_jsonl.open("a", encoding="utf-8") as out_fh:
        for block, order in schedule:
            for chunk, cap, mt in order:
                server_idx += 1
                label = cand_label(chunk, cap, mt)
                tag = f"b{block}-{label}"
                if (block, label) in done_servers:
                    print(f"[D3] ({server_idx}/{total_servers}) Skipping completed {tag}", flush=True)
                    continue

                log_path = log_dir / f"d3-{tag}.log"
                if log_path.exists():
                    log_path.unlink()
                launcher = _write_isolated_launcher(workdir, block, chunk, cap, mt, port, log_path)
                print(
                    f"\n[D3] ({server_idx}/{total_servers}) Launching {tag} on 127.0.0.1:{port} ...",
                    flush=True,
                )
                proc = subprocess.Popen(
                    ["bash", str(launcher)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid,
                )
                try:
                    ready_s = _wait_server_ready(port, proc, timeout_s=360.0)
                    mem_after_load = _query_gpu_mem_used_mib()
                    print(
                        f"[D3] {tag} ready in {ready_s:.1f}s (idle mem_used={mem_after_load} MiB)",
                        flush=True,
                    )

                    warmup_warnings = 0
                    warmup_errors = 0
                    for w in range(warmups):
                        w_row, w_telem = _execute_round(
                            port, block, w, chunk, cap, mt, f"warmup-d3-w{w}", log_path
                        )
                        warmup_warnings += len(w_telem["scheduler"]["triton_warnings"])
                        if w_row["excluded"]:
                            warmup_errors += 1
                            print(f"[D3] {tag} warmup w{w} WARNING: {w_row['error']}", flush=True)
                        else:
                            print(
                                f"[D3] {tag} warmup w{w} ok (mk={w_row['makespan_ms']:.1f}ms, "
                                f"cached=0, comp=32, triton_late={len(w_telem['scheduler']['triton_warnings'])})",
                                flush=True,
                            )

                    for rep in range(reps_per_server):
                        row, telem = _execute_round(
                            port, block, rep, chunk, cap, mt, STUDY_ID, log_path
                        )
                        out_fh.write(json.dumps(row, ensure_ascii=True) + "\n")
                        out_fh.flush()
                        telemetry_doc["rounds"].append(telem)
                        _save_telemetry(telemetry_json, telemetry_doc)

                        ttfts = [r.get("ttft_ms") for r in row["requests"]]
                        tpots = [r.get("tpot_ms") for r in row["requests"]]
                        spec_lens = [r.get("spec_accept_length") for r in row["requests"]]
                        print(
                            f"[D3] {tag} r{rep} TIMED: mk={row['makespan_ms']:.2f}ms "
                            f"gp={row['goodput_rps']:.4f} ({row['passed_requests']}/4) "
                            f"ttft={ttfts} tpot={tpots} spec={spec_lens} "
                            f"pf={row['prefill_batch_count']} dec={row['decode_batch_count']} "
                            f"triton_late={row['triton_late_load_warnings']} "
                            f"excl={row['excluded']} err={row['error']}",
                            flush=True,
                        )

                    startup = _parse_startup_info(log_path)
                    startup.update(
                        {
                            "block": block,
                            "cand_label": label,
                            "candidate_id": canonical_candidate_id(chunk, cap, mt),
                            "chunked_prefill_size": chunk,
                            "admission_cap": cap,
                            "max_total_tokens": mt,
                            "ready_s": round(ready_s, 2),
                            "mem_used_after_load_mib": mem_after_load,
                            "warmup_triton_late_warnings": warmup_warnings,
                            "warmup_errors": warmup_errors,
                        }
                    )
                    telemetry_doc["startup_info"].append(startup)
                    _save_telemetry(telemetry_json, telemetry_doc)
                except Exception as exc:
                    print(f"[D3] {tag} SERVER ERROR: {exc!r}", flush=True)
                    for rep in range(reps_per_server):
                        err_row = {
                            "study_id": STUDY_ID,
                            "candidate_id": canonical_candidate_id(chunk, cap, mt),
                            "cand_label": label,
                            "block": block,
                            "rep": rep,
                            "chunked_prefill_size": chunk,
                            "admission_cap": cap,
                            "max_total_tokens": mt,
                            "t_start_utc": round(time.time(), 4),
                            "t_end_utc": round(time.time(), 4),
                            "makespan_ms": 0.0,
                            "passed_requests": 0,
                            "total_requests": len(PROMPT_TOKENS),
                            "goodput_rps": 0.0,
                            "excluded": True,
                            "error": f"server_launch_or_runtime_error:{exc!r}",
                            "prefill_batch_count": 0,
                            "decode_batch_count": 0,
                            "triton_late_load_warnings": 0,
                            "requests": [],
                        }
                        out_fh.write(json.dumps(err_row, ensure_ascii=True) + "\n")
                        out_fh.flush()
                    startup = _parse_startup_info(log_path)
                    startup.update(
                        {
                            "block": block,
                            "cand_label": label,
                            "candidate_id": canonical_candidate_id(chunk, cap, mt),
                            "chunked_prefill_size": chunk,
                            "admission_cap": cap,
                            "max_total_tokens": mt,
                            "launch_error": repr(exc),
                        }
                    )
                    telemetry_doc["startup_info"].append(startup)
                    _save_telemetry(telemetry_json, telemetry_doc)
                finally:
                    _stop_server(proc, port)
                    print(f"[D3] {tag} server stopped (mem_used={_query_gpu_mem_used_mib()} MiB).", flush=True)


def run_preflight(workdir: Path, port: int) -> None:
    """Zero-timing correctness check on non-default (4096, cap=1, mt=131072)."""
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir = workdir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    chunk, cap, mt = 4096, 1, 131_072
    log_path = log_dir / f"d3-preflight-{cand_label(chunk, cap, mt)}.log"
    if log_path.exists():
        log_path.unlink()
    launcher = _write_isolated_launcher(workdir, 99, chunk, cap, mt, port, log_path)
    print(
        f"[D3 Preflight] Launching {cand_label(chunk, cap, mt)} on 127.0.0.1:{port} ...",
        flush=True,
    )
    proc = subprocess.Popen(
        ["bash", str(launcher)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=os.setsid,
    )
    try:
        ready_s = _wait_server_ready(port, proc, timeout_s=360.0)
        mem_idle = _query_gpu_mem_used_mib()
        startup = _parse_startup_info(log_path)
        row, telem = _execute_round(port, 99, 0, chunk, cap, mt, "preflight-d3-only", log_path)
        checks = [
            {
                "id": r["id"],
                "prompt_ok": r["prompt_tokens"] == r.get("expected_prompt_tokens"),
                "cached_zero": r["cached_tokens"] == 0,
                "comp_32": r["completion_tokens"] == OUTPUT_TOKENS_EACH,
                "has_spec": r.get("spec_accept_length") is not None,
                "error": r.get("error"),
            }
            for r in row["requests"]
        ]
        print(
            json.dumps(
                {
                    "preflight_only_no_timing_disclosed": True,
                    "ready_s": round(ready_s, 2),
                    "mem_used_after_load_mib": mem_idle,
                    "kv_alloc_lines": startup.get("kv_alloc_lines"),
                    "capacity_lines": startup.get("capacity_lines"),
                    "all_ok": not row["excluded"],
                    "error": row["error"],
                    "prefill_batches": row["prefill_batch_count"],
                    "decode_batches": row["decode_batch_count"],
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
        print(f"[D3 Preflight] Server stopped (mem_used={_query_gpu_mem_used_mib()} MiB).", flush=True)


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
    _save_telemetry(telemetry_path, doc)
    return doc["wddm_summary"]


def rescore_offline(observed_path: Path) -> dict[str, Any]:
    """Offline rescore via immutable ``d3_multi_dim_dse_study.score_observed``."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from experiments.qwen import d3_multi_dim_dse_study as study

    return study.score_observed(observed_path, study.FROZEN_PATH)


def verify_seed_digests() -> dict[str, Any]:
    """Verify generated cold-prefix SHA-256 digests match frozen D3 protocol."""
    sample = [
        build_cold_input_ids(generate_cold_prefix_seed(0, 0, "8192_cap2_mt524288", q), pt)[1]
        for q, pt in enumerate(PROMPT_TOKENS)
    ]
    frozen_path = Path(__file__).resolve().parent / "d3_multi_dim_dse_frozen.json"
    expected = json.loads(frozen_path.read_text(encoding="utf-8"))["data"]["workload"][
        "prefix_isolation"
    ]["sample_b0_r0_c8192_cap2_mt524288_sha256"]
    ok = sample == expected
    if not ok:
        raise ValueError(f"seed digest mismatch: actual={sample} expected={expected}")
    return {"ok": ok, "sample_b0_r0_c8192_cap2_mt524288_sha256": sample}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="D3 prospective 12-candidate serving DSE reveal runner")
    parser.add_argument("--collect", action="store_true", help="Run live serving blocks on WSL2")
    parser.add_argument("--preflight", action="store_true", help="Run zero-timing check on (4096, cap=1, mt=131072)")
    parser.add_argument("--verify-seeds", action="store_true", help="Verify cold-prefix SHA-256 digests vs frozen JSON")
    parser.add_argument("--merge-wddm", type=Path, help="Merge Windows WDDM CSV into telemetry JSON")
    parser.add_argument("--rescore", type=Path, help="Offline rescore JSONL against frozen forecast")
    parser.add_argument("--output", type=Path, default=Path("d3_multi_dim_dse_observed.jsonl"))
    parser.add_argument("--telemetry", type=Path, default=Path("d3_multi_dim_dse_telemetry.json"))
    parser.add_argument("--workdir", type=Path, default=Path("/tmp/infrarig_d3_dse"))
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Resume from existing output/telemetry files")
    args = parser.parse_args(argv)

    if not any((args.collect, args.preflight, args.verify_seeds, args.merge_wddm, args.rescore)):
        parser.print_help()
        return 1

    if args.verify_seeds:
        print(json.dumps(verify_seed_digests(), indent=2))
    if args.preflight:
        run_preflight(args.workdir, args.port)
    if args.collect:
        if args.blocks < 2:
            raise ValueError(f"protocol requires blocks >= 2, got {args.blocks}")
        collect(
            args.output,
            args.telemetry,
            args.workdir,
            args.blocks,
            args.reps,
            args.port,
            args.warmups,
            args.resume,
        )
    if args.merge_wddm is not None:
        summary = merge_wddm_csv(args.telemetry, args.merge_wddm)
        print(json.dumps(summary, indent=2))
    if args.rescore is not None:
        report = rescore_offline(args.rescore)
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
