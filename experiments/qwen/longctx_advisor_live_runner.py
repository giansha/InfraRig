"""Isolated WSL2 live runner for the ultra-long context + complex concurrency advisor loop.

Runs inside Ubuntu-Qwen4 on campus-target using /opt/qwen4/venv/bin/python.
Derives temporary loopback SGLang launchers (127.0.0.1:10073) in /var/tmp WITHOUT
modifying /opt/qwen4/run_qwen4.sh or any SGLang source files.
"""

from __future__ import annotations

import argparse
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

RUN_SH = Path("/opt/qwen4/run_qwen4.sh")
EXPECTED_RUN_SH_SHA = "63423b4aaf87da866f601d3db0921cd5ffc3e900108980d318d2bfba39c190d2"
MODEL_DIR = "/opt/qwen4/models/Qwen4-35B-A3B-NVFP4-Abliterated"
CORPUS_ROOT = Path("/opt/qwen4/work/qsa-prefill-indexer-sglang/python/sglang")
HOST = "127.0.0.1"
PORT = 10073
BASE_URL = f"http://{HOST}:{PORT}"
OUTPUT_TOKENS = 128
SAFE_LO = 100
SAFE_HI = 240_000


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_run_sh_untouched() -> str:
    h = sha256_file(RUN_SH)
    if h != EXPECTED_RUN_SH_SHA:
        raise RuntimeError(f"ABORT: {RUN_SH} SHA-256 mismatch: {h} != {EXPECTED_RUN_SH_SHA}")
    return h


def query_gpu() -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,temperature.gpu,clocks.sm,pcie.link.gen.current,pcie.link.width.current",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "vram_used_mib": float(parts[0]),
        "vram_total_mib": float(parts[1]),
        "util_gpu_pct": float(parts[2]),
        "power_w": float(parts[3]),
        "temp_c": float(parts[4]),
        "sm_clock_mhz": float(parts[5]),
        "pcie_gen": int(parts[6]),
        "pcie_width": int(parts[7]),
    }


class GpuPoller:
    def __init__(self, interval_s: float = 0.2) -> None:
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._thr: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                s = query_gpu()
                s["t"] = time.perf_counter()
                self.samples.append(s)
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thr is not None:
            self._thr.join(timeout=2.0)
        if not self.samples:
            return {"n_samples": 0}
        return {
            "n_samples": len(self.samples),
            "peak_vram_mib": max(s["vram_used_mib"] for s in self.samples),
            "min_vram_mib": min(s["vram_used_mib"] for s in self.samples),
            "max_power_w": max(s["power_w"] for s in self.samples),
            "mean_power_w": round(sum(s["power_w"] for s in self.samples) / len(self.samples), 2),
            "max_temp_c": max(s["temp_c"] for s in self.samples),
            "mean_util_pct": round(sum(s["util_gpu_pct"] for s in self.samples) / len(self.samples), 2),
            "max_util_pct": max(s["util_gpu_pct"] for s in self.samples),
            "median_sm_clock_mhz": median(s["sm_clock_mhz"] for s in self.samples),
            "pcie_gen_max": max(s["pcie_gen"] for s in self.samples),
            "pcie_width_max": max(s["pcie_width"] for s in self.samples),
        }


def build_launcher(cfg: dict[str, Any], out_path: Path, log_path: Path) -> str:
    raw = RUN_SH.read_text(encoding="utf-8")
    lines = raw.splitlines()
    out_lines: list[str] = []
    spec_mode = cfg["spec_mode"]
    chunk = int(cfg["chunked_prefill_size"])
    cap = int(cfg["admission_cap"])
    mt = int(cfg["max_total_tokens"])
    removed: list[str] = []

    for line in lines:
        s = line.strip()
        # Update dashboard log & exec log redirection
        if s.startswith("export SGLANG_DASHBOARD_LOG_PATH="):
            out_lines.append(f"export SGLANG_DASHBOARD_LOG_PATH={log_path}")
            continue
        if spec_mode == "ar" and s == "export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1":
            removed.append(s)
            continue
        if spec_mode == "ar" and s.startswith("--speculative-"):
            removed.append(s)
            continue
        if s.startswith("--host "):
            out_lines.append(f'  --host "{HOST}"')
            continue
        if s.startswith("--port "):
            out_lines.append(f'  --port "{PORT}"')
            continue
        if s.startswith("--chunked-prefill-size "):
            out_lines.append(f'  --chunked-prefill-size "{chunk}"')
            continue
        if s.startswith("--max-running-requests "):
            out_lines.append(f'  --max-running-requests "{cap}"')
            continue
        if s.startswith("--max-mamba-cache-size ") and cfg.get("max_mamba_cache_size") is not None:
            out_lines.append(f'  --max-mamba-cache-size "{int(cfg["max_mamba_cache_size"])}"')
            continue
        if s.startswith("--cuda-graph-max-bs-decode "):
            out_lines.append(f'  --cuda-graph-max-bs-decode "{cap}"')
            continue
        if s.startswith("--max-total-tokens "):
            out_lines.append(f'  --max-total-tokens "{mt}"')
            continue
        if ">> /opt/qwen4/sglang.log 2>&1" in line:
            out_lines.append(line.replace("/opt/qwen4/sglang.log", str(log_path)))
            continue
        out_lines.append(line)

    if spec_mode == "ar":
        if len(removed) != 6:
            raise RuntimeError(f"Expected 6 DFLASH removals for AR, got {len(removed)}: {removed}")
    script = "\n".join(out_lines) + "\n"
    out_path.write_text(script, encoding="utf-8")
    os.chmod(out_path, 0o755)
    return script


def wait_healthy(timeout_s: float = 240.0) -> float:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3.0) as resp:
                if resp.status == 200:
                    return round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Server failed to become healthy within {timeout_s}s")


def stop_server(proc: subprocess.Popen[Any]) -> dict[str, Any]:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=25.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=10.0)
    # Wait for GPU VRAM to drop <= 100 MiB
    t0 = time.perf_counter()
    last = query_gpu()
    while last["vram_used_mib"] > 100.0 and time.perf_counter() - t0 < 45.0:
        time.sleep(1.0)
        last = query_gpu()
    return last


def wait_until_idle(timeout_s: float = 20.0) -> None:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5.0) as resp:
                text = resp.read().decode("utf-8", errors="ignore")
            running = 0.0
            waiting = 0.0
            for ln in text.splitlines():
                if ln.startswith("sglang:num_running_reqs{"):
                    running = float(ln.split()[-1])
                elif ln.startswith("sglang:num_queue_reqs{"):
                    waiting = float(ln.split()[-1])
            if running == 0.0 and waiting == 0.0:
                return
        except Exception:
            pass
        time.sleep(0.25)


def flush_cache() -> dict[str, Any]:
    wait_until_idle()
    for attempt in range(5):
        req = urllib.request.Request(f"{BASE_URL}/flush_cache", method="POST", data=b"")
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                body = resp.read().decode("utf-8", errors="ignore").strip()
                return {"ok": True, "status": resp.status, "attempt": attempt + 1, "body": body[:200]}
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore").strip()
            if attempt < 4:
                time.sleep(1.0)
                continue
            return {"ok": False, "status": e.code, "attempt": attempt + 1, "body": body[:200]}
    return {"ok": False, "status": -1}


def scrape_metrics() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"{BASE_URL}/metrics", timeout=5.0) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for ln in text.splitlines():
            if not ln or ln.startswith("#"):
                continue
            for prefix in (
                "sglang:hicache_backup_bytes_total",
                "sglang:hicache_backup_duration_seconds_sum",
                "sglang:hicache_backup_duration_seconds_count",
                "sglang:hicache_host_used_tokens",
                "sglang:hicache_host_mamba_used_states",
                "sglang:cached_tokens_total",
                "sglang:num_retractions",
            ):
                if ln.startswith(prefix):
                    try:
                        out[ln.split()[0]] = float(ln.split()[-1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def metrics_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    d: dict[str, float] = {}
    for k, v in after.items():
        diff = v - before.get(k, 0.0)
        if abs(diff) > 1e-9:
            d[k] = round(diff, 6)
    return d


def build_safe_corpus_tokens(seed: int = 20261230, target_tokens: int = 420_000) -> list[int]:
    """Tokenize real disjoint .py files from SGLang into safe [100, 240000) token IDs."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    files = sorted(CORPUS_ROOT.rglob("*.py"))
    rng = random.Random(seed)
    rng.shuffle(files)
    buf: list[int] = []
    used = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(text) < 200:
            continue
        ids = tok.encode(f"\n# FILE: {f.relative_to(CORPUS_ROOT)}\n" + text, add_special_tokens=False)
        safe = [tid for tid in ids if SAFE_LO <= tid < SAFE_HI]
        buf.extend(safe)
        used += 1
        if len(buf) >= target_tokens:
            break
    if len(buf) < target_tokens:
        raise RuntimeError(f"Insufficient safe tokens collected: {len(buf)} < {target_tokens}")
    print(f"CORPUS_READY files={used} tokens={len(buf)}", flush=True)
    return buf


def make_round_payloads(base_tokens: list[int], round_tag: str) -> dict[str, list[int]]:
    """Build globally disjoint payloads with unique 64-tok round nonces so rounds never collide."""
    def nonce(label: str) -> list[int]:
        h = hashlib.sha256(f"{round_tag}:{label}".encode("utf-8")).digest()
        # Deterministic 64 safe token IDs in [1000, 200000)
        return [1000 + ((h[i % 32] << 8) | h[(i + 7) % 32]) % 199_000 for i in range(64)]

    # Disjoint slices from base_tokens
    # Total slices needed: (131072-64) + (65536-64) + 2048 + 2048 + (16384-64) + 4096 = 221,056
    p = 0
    repo = nonce("repo128k") + base_tokens[p : p + (131_072 - 64)]
    p += 131_072 - 64
    c64 = nonce("cold64k") + base_tokens[p : p + (65_536 - 64)]
    p += 65_536 - 64
    da = base_tokens[p : p + 2048]
    p += 2048
    db = base_tokens[p : p + 2048]
    p += 2048
    c16 = nonce("cold16k") + base_tokens[p : p + (16_384 - 64)]
    p += 16_384 - 64
    dc = base_tokens[p : p + 4096]
    p += 4096
    # Ensure distinct branch start tokens for a/b/c
    da = nonce("br_a") + da[64:]
    db = nonce("br_b") + db[64:]
    dc = nonce("br_c") + dc[64:]

    payloads = {
        "S0_cold_128k": repo,
        "cold_64k": c64,
        "warm_128k_a": repo + da,
        "warm_128k_b": repo + db,
        "cold_16k": c16,
        "warm_128k_c": repo + dc,
    }
    expected = {
        "S0_cold_128k": 131_072,
        "cold_64k": 65_536,
        "warm_128k_a": 133_120,
        "warm_128k_b": 133_120,
        "cold_16k": 16_384,
        "warm_128k_c": 135_168,
    }
    for k, ids in payloads.items():
        assert len(ids) == expected[k], f"{k} len mismatch {len(ids)} != {expected[k]}"
        assert len(ids) % 64 == 0, f"{k} not multiple of 64"
        assert all(SAFE_LO <= t < SAFE_HI for t in ids), f"{k} unsafe token id"
    return payloads


def send_stream_req(req_id: str, input_ids: list[int], out_tokens: int, t_ref: float, offset_s: float) -> dict[str, Any]:
    target = t_ref + offset_s
    wait = target - time.perf_counter()
    if wait > 0:
        time.sleep(wait)
    t_send = time.perf_counter()
    body = json.dumps(
        {
            "input_ids": input_ids,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": out_tokens,
                "ignore_eos": True,
            },
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{BASE_URL}/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t_first: float | None = None
    last_meta: dict[str, Any] = {}
    sse_chunks = 0
    err: str | None = None
    try:
        with urllib.request.urlopen(req, timeout=300.0) as resp:
            for raw_ln in resp:
                ln = raw_ln.decode("utf-8", errors="replace").strip()
                if not ln.startswith("data:"):
                    continue
                data = ln[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                sse_chunks += 1
                if t_first is None:
                    mi = obj.get("meta_info") or {}
                    if (mi.get("completion_tokens") or 0) >= 1:
                        t_first = time.perf_counter()
                if "meta_info" in obj:
                    last_meta = obj["meta_info"]
    except Exception as exc:
        err = repr(exc)
    t_done = time.perf_counter()
    ttft_client_ms = (t_first - t_send) * 1000.0 if t_first is not None else -1.0
    total_client_ms = (t_done - t_send) * 1000.0
    decode_client_ms = (t_done - t_first) * 1000.0 if t_first is not None else -1.0
    comp = int(last_meta.get("completion_tokens") or 0)
    ttft_srv_ms = float(last_meta.get("first_token_latency") or 0.0) * 1000.0
    e2e_srv_ms = float(last_meta.get("e2e_latency") or 0.0) * 1000.0
    tpot_client_ms = decode_client_ms / max(1, comp - 1) if comp > 1 else -1.0
    tpot_srv_ms = (e2e_srv_ms - ttft_srv_ms) / max(1, comp - 1) if comp > 1 and e2e_srv_ms > ttft_srv_ms else -1.0
    return {
        "request_id": req_id,
        "status": "ok" if err is None and comp == out_tokens else "error",
        "error": err,
        "scheduled_offset_ms": round(offset_s * 1000.0, 2),
        "actual_send_offset_ms": round((t_send - t_ref) * 1000.0, 3),
        "finish_rel_ms": round((t_done - t_ref) * 1000.0, 3),
        "prompt_tokens": int(last_meta.get("prompt_tokens") or len(input_ids)),
        "cached_tokens": int(last_meta.get("cached_tokens") or 0),
        "cached_tokens_details": last_meta.get("cached_tokens_details"),
        "completion_tokens": comp,
        "ttft_client_ms": round(ttft_client_ms, 4),
        "ttft_server_ms": round(ttft_srv_ms, 4),
        "decode_client_ms": round(decode_client_ms, 4),
        "tpot_client_ms": round(tpot_client_ms, 4),
        "tpot_server_ms": round(tpot_srv_ms, 4),
        "total_client_ms": round(total_client_ms, 4),
        "total_server_ms": round(e2e_srv_ms, 4),
        "queue_time_ms": round(float(last_meta.get("queue_time") or 0.0) * 1000.0, 4),
        "prefill_latency_ms": round(float(last_meta.get("prefill_latency") or 0.0) * 1000.0, 4),
        "num_retractions": int(last_meta.get("num_retractions") or 0),
        "spec_accept_length": last_meta.get("spec_accept_length"),
        "spec_verify_ct": last_meta.get("spec_verify_ct"),
        "spec_correct_drafts_histogram": last_meta.get("spec_correct_drafts_histogram"),
        "sse_chunks": sse_chunks,
    }


def run_one_round(payloads: dict[str, list[int]], label: str) -> dict[str, Any]:
    flush_info = flush_cache()
    poller = GpuPoller(0.2)
    m_before = scrape_metrics()
    poller.start()
    t0 = time.perf_counter()

    # Phase 1: S0_cold_128k (seeds 131,072 shared prefix)
    s0 = send_stream_req("S0_cold_128k", payloads["S0_cold_128k"], OUTPUT_TOKENS, t0, 0.0)
    t_wave_start = time.perf_counter()
    phase1_ms = (t_wave_start - t0) * 1000.0

    # Phase 2: Staggered 5-request mixed concurrent wave
    wave_spec = [
        ("cold_64k", 0.000),
        ("warm_128k_a", 0.050),
        ("warm_128k_b", 0.100),
        ("cold_16k", 0.150),
        ("warm_128k_c", 0.200),
    ]
    results: dict[str, dict[str, Any]] = {"S0_cold_128k": s0}
    lock = threading.Lock()

    def worker(rid: str, off: float) -> None:
        r = send_stream_req(rid, payloads[rid], OUTPUT_TOKENS, t_wave_start, off)
        with lock:
            results[rid] = r

    threads = [threading.Thread(target=worker, args=(rid, off)) for rid, off in wave_spec]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t_end = time.perf_counter()
    gpu_stats = poller.stop()
    m_after = scrape_metrics()

    full_makespan_ms = (t_end - t0) * 1000.0
    wave_makespan_ms = (t_end - t_wave_start) * 1000.0
    cold_ttfts = [results[k]["ttft_server_ms"] for k in ("S0_cold_128k", "cold_64k", "cold_16k")]
    warm_ttfts = [results[k]["ttft_server_ms"] for k in ("warm_128k_a", "warm_128k_b", "warm_128k_c")]
    tpots = [results[k]["tpot_server_ms"] for k in results]
    tpots_client = [results[k]["tpot_client_ms"] for k in results]

    slo_pass = 0
    for rid, r in results.items():
        if rid.startswith("warm_"):
            ok = r["ttft_server_ms"] <= 2500.0 and r["tpot_server_ms"] <= 20.0
        else:
            ok = r["ttft_server_ms"] <= 0.15 * r["prompt_tokens"] and r["tpot_server_ms"] <= 20.0
        if ok and r["status"] == "ok":
            slo_pass += 1

    print(
        f"ROUND {label}: full={full_makespan_ms:.1f}ms wave={wave_makespan_ms:.1f}ms "
        f"cold_ttft={sum(cold_ttfts)/3:.1f}ms warm_ttft={sum(warm_ttfts)/3:.1f}ms "
        f"tpot={sum(tpots)/6:.3f}ms slo={slo_pass}/6 "
        f"cached=[{results['S0_cold_128k']['cached_tokens']},{results['cold_64k']['cached_tokens']},"
        f"{results['warm_128k_a']['cached_tokens']},{results['warm_128k_b']['cached_tokens']},"
        f"{results['cold_16k']['cached_tokens']},{results['warm_128k_c']['cached_tokens']}] "
        f"retr={sum(r['num_retractions'] for r in results.values())} "
        f"peak_vram={gpu_stats.get('peak_vram_mib')}MiB",
        flush=True,
    )
    return {
        "label": label,
        "flush_info": flush_info,
        "full_makespan_ms": round(full_makespan_ms, 3),
        "wave_makespan_ms": round(wave_makespan_ms, 3),
        "phase1_s0_ms": round(phase1_ms, 3),
        "mean_cold_ttft_server_ms": round(sum(cold_ttfts) / len(cold_ttfts), 3),
        "mean_warm_ttft_server_ms": round(sum(warm_ttfts) / len(warm_ttfts), 3),
        "mean_cold_ttft_client_ms": round(sum(results[k]["ttft_client_ms"] for k in ("S0_cold_128k", "cold_64k", "cold_16k")) / 3.0, 3),
        "mean_warm_ttft_client_ms": round(sum(results[k]["ttft_client_ms"] for k in ("warm_128k_a", "warm_128k_b", "warm_128k_c")) / 3.0, 3),
        "mean_tpot_server_ms": round(sum(tpots) / len(tpots), 4),
        "mean_tpot_client_ms": round(sum(tpots_client) / len(tpots_client), 4),
        "max_req_tpot_server_ms": round(max(tpots), 4),
        "slo_pass_count": slo_pass,
        "goodput_rps": round(slo_pass / (full_makespan_ms / 1000.0), 4),
        "agg_output_tok_s": round((6 * OUTPUT_TOKENS) / (full_makespan_ms / 1000.0), 2),
        "agg_prompt_tok_s": round(614_400.0 / (full_makespan_ms / 1000.0), 1),
        "total_retractions": sum(r["num_retractions"] for r in results.values()),
        "gpu_stats": gpu_stats,
        "metrics_delta": metrics_delta(m_before, m_after),
        "requests": results,
    }


def extract_log_highlights(log_path: Path) -> list[str]:
    if not log_path.exists():
        return []
    pats = (
        "Setting page size",
        "Mamba Cache is allocated",
        "KV Cache is allocated",
        "DFLASH draft KV ring",
        "QSA compressed indexer cache",
        "max_total_num_tokens=",
        "Allocating kv hierarchical",
        "Allocating 0.",
        "Allocating 2.",
        "Tree cache initialized",
        "Using in-place SM120",
        "Application startup complete",
        "retract",
        "OOM",
        "CUDA out of memory",
        "error",
    )
    hits = []
    for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if any(p.lower() in ln.lower() for p in pats):
            hits.append(ln[:300])
    return hits[:40]


def run_config(cfg: dict[str, Any], base_tokens: list[int], n_warmup: int, n_reps: int) -> dict[str, Any]:
    cid = cfg["config_id"]
    print(f"\n=== CONFIG {cid} ({cfg}) ===", flush=True)
    sha_before = assert_run_sh_untouched()
    pre_gpu = query_gpu()
    launch_path = Path(f"/var/tmp/launch_{cid}.sh")
    log_path = Path(f"/var/tmp/sglang_{cid}.log")
    if log_path.exists():
        log_path.unlink()
    build_launcher(cfg, launch_path, log_path)

    proc = subprocess.Popen(
        ["bash", str(launch_path)],
        preexec_fn=os.setsid,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        boot_s = wait_healthy(240.0)
        idle_gpu = query_gpu()
        print(f"HEALTHY {cid} boot={boot_s}s idle_vram={idle_gpu['vram_used_mib']}MiB", flush=True)

        warmup_rounds = []
        for wi in range(n_warmup):
            pl = make_round_payloads(base_tokens, f"{cid}:warmup:{wi}")
            warmup_rounds.append(run_one_round(pl, f"{cid}:W{wi}"))

        timed_rounds = []
        for ri in range(n_reps):
            pl = make_round_payloads(base_tokens, f"{cid}:timed:{ri}")
            timed_rounds.append(run_one_round(pl, f"{cid}:R{ri}"))

        log_highlights = extract_log_highlights(log_path)
    finally:
        post_gpu = stop_server(proc)
        sha_after = assert_run_sh_untouched()
        print(f"STOPPED {cid} post_vram={post_gpu['vram_used_mib']}MiB run_sh_ok={sha_after == EXPECTED_RUN_SH_SHA}", flush=True)

    # Summaries across timed rounds (median + rel MAD)
    def med_mad(vals: list[float]) -> dict[str, float]:
        m = median(vals)
        mad = median([abs(v - m) for v in vals])
        return {"median": round(m, 4), "mad": round(mad, 4), "rel_mad_pct": round(100.0 * mad / max(abs(m), 1e-9), 3)}

    summary = {
        "full_makespan_ms": med_mad([r["full_makespan_ms"] for r in timed_rounds]),
        "wave_makespan_ms": med_mad([r["wave_makespan_ms"] for r in timed_rounds]),
        "phase1_s0_ms": med_mad([r["phase1_s0_ms"] for r in timed_rounds]),
        "mean_cold_ttft_server_ms": med_mad([r["mean_cold_ttft_server_ms"] for r in timed_rounds]),
        "mean_warm_ttft_server_ms": med_mad([r["mean_warm_ttft_server_ms"] for r in timed_rounds]),
        "mean_cold_ttft_client_ms": med_mad([r["mean_cold_ttft_client_ms"] for r in timed_rounds]),
        "mean_warm_ttft_client_ms": med_mad([r["mean_warm_ttft_client_ms"] for r in timed_rounds]),
        "mean_tpot_server_ms": med_mad([r["mean_tpot_server_ms"] for r in timed_rounds]),
        "mean_tpot_client_ms": med_mad([r["mean_tpot_client_ms"] for r in timed_rounds]),
        "goodput_rps": med_mad([r["goodput_rps"] for r in timed_rounds]),
        "agg_output_tok_s": med_mad([r["agg_output_tok_s"] for r in timed_rounds]),
        "agg_prompt_tok_s": med_mad([r["agg_prompt_tok_s"] for r in timed_rounds]),
        "peak_vram_mib": max(r["gpu_stats"].get("peak_vram_mib", 0.0) for r in timed_rounds),
        "total_retractions": sum(r["total_retractions"] for r in timed_rounds),
    }
    return {
        "config": cfg,
        "run_sh_sha256_before": sha_before,
        "run_sh_sha256_after": sha_after,
        "pre_gpu": pre_gpu,
        "boot_s": boot_s,
        "idle_gpu_after_boot": idle_gpu,
        "post_gpu_after_stop": post_gpu,
        "log_highlights": log_highlights,
        "warmup_rounds": warmup_rounds,
        "timed_rounds": timed_rounds,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs-json", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reps", type=int, default=3)
    args = parser.parse_args()

    cfgs = json.loads(args.configs_json)
    assert_run_sh_untouched()
    base_tokens = build_safe_corpus_tokens()
    results = []
    for cfg in cfgs:
        results.append(run_config(cfg, base_tokens, args.warmup, args.reps))
    out = {
        "study_id": "longctx-advisor-live",
        "run_sh_sha256_final": assert_run_sh_untouched(),
        "warmup_rounds_per_config": args.warmup,
        "timed_rounds_per_config": args.reps,
        "configs": results,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"SAVED {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
