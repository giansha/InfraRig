"""Live RTX 5090 D runner and post-freeze analyzer for Gate 3.3b (coloc-qos-unseen).

Mathematical Model:
    Executes and analyzes the pre-registered 24 s tidal/bimodal asymmetric colocation QoS
    holdout against live SGLang (``Qwen4-35B-A3B-NVFP4`` + DFLASH + HiCache, port 10061)
    using the exact C1b/C3a duty-cycled GPU BE worker and ``qos_controller@1`` discrete-time
    control law:

    - **Schedule**: ``horizon = 24.0 s``, ``interval = 0.250 s`` (97 ticks ``0..96``),
      with phases ``[0, 6)`` heavy (LS active, ``be_demand = 100%``), ``[6, 10)`` idle_1
      (LS idle, ``be_demand = 100%``), ``[10, 20)`` medium (LS active, ``be_demand = 60%``),
      and ``[20, 24)`` idle_2 (LS idle, ``be_demand = 100%``).
    - **BE Plant**: Each BE quantum runs 4 iterations of a 16M-float32 device copy plus a
      ``2048x2048`` BF16 ``torch.mm`` followed by ``cuda.synchronize()``. Effective cap applied
      on interval ``[t, t + dt)`` is ``eff_cap = 0`` (``solo_ls``) or
      ``min(C_cur, be_demand(t))``. For ``0 < eff_cap < 100``, inter-quantum sleep enforces
      ``target_period = solo_q_ms / (eff_cap / 100)``.
    - **Controller (``qos_controller@1``)**: Every tick samples the median LS step ITL (in
      ``0.01 ms`` integer units, defaulting to ``855`` when no LS steps arrived in the past
      250 ms) and publishes a telemetry snapshot with delivery lag ``poll_lag = 50 ms``.
      Given the latest snapshot with ``delivered_at <= now``:
      ``if obs > high_wm: C_next = max(0, (C_cur * suppress_bps) // 10_000)``;
      ``elif obs < low_wm and C_cur < 100: C_next = min(100, C_cur + restore_step)``
      with ``low_wm = high_wm - 100`` and ``restore_step = max(1, (100 * 2500) // 10_000) = 25``.
    - **Scoring**: Compares live 3-block medians across all 6 grid points and 2 reference arms
      against immutable ``coloc_qos_frozen.json`` under joint SLO (``severe <= 25%`` AND
      ``p95 <= 13.0 ms``), secondary ``severe_only <= 25%``, naive baselines
      (``coloc_uncontrolled``, ``h9.5_s6500``, ``h12.5_s3500``), and relative MAD stability
      (``<= 10.0%``).

Reference(s):
    - ``experiments/colocation/COLOC_QOS_HOLDOUT_PROTOCOL.md``
    - ``experiments/colocation/coloc_qos_holdout.py``
    - ``experiments/colocation/coloc_qos_frozen.json``
    - C1b/C3a live harness: ``experiments/colocation/data/c1b_sglang_colocation.json``,
      ``experiments/colocation/data/c3a_qos_colocation.json``.

Applicability:
    - ``--run-live`` executes on RTX 5090 D WSL2 ``Ubuntu-Qwen4`` with unmodified
      ``/opt/qwen4/run_qwen4.sh`` serving port ``10061`` (no ``infrarig`` dependency needed).
    - ``--analyze`` runs offline inside the InfraRig repository to score archived
      observations against ``coloc_qos_frozen.json`` and diagnose latch-down and phase behavior.

Simplifications & Omissions:
    - Live HTTP streaming timestamps include localhost TCP/JSON parsing overhead (shared
      identically across all arms within randomized interleaved blocks).
    - Active LS windows stop launching new requests ``0.15 s`` before window end to match the
      C3a burst driver; an in-flight request can briefly overlap into the start of an idle gap.
    - Duty-cycle sleep pacing uses ``time.sleep`` when ``sleep_s > 0.2 ms``, matching C1b/C3a
      exact worker timing semantics.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Unseen 24 s tidal/bimodal schedule (matches coloc_qos_frozen.json verbatim)
INTERVAL_S = 0.250
HORIZON_S = 24.0
POLL_LAG_S = 0.050
NOMINAL_CAP = 100
MIN_CAP = 0
RESTORE_BPS = 2500
IDLE_BASELINE_X100 = 855  # 8.55 ms disclosed C1b solo baseline
SEVERE_MS = 13.0

PHASES: tuple[tuple[float, float, str, bool, int], ...] = (
    (0.0, 6.0, "heavy", True, 100),
    (6.0, 10.0, "idle_1", False, 100),
    (10.0, 20.0, "medium", True, 60),
    (20.0, 24.0, "idle_2", False, 100),
)
BURST_WINDOWS: tuple[tuple[float, float, str], ...] = (
    (0.0, 6.0, "heavy"),
    (10.0, 20.0, "medium"),
)

# 8 arms: 2 reference arms + 6-point unseen QoS grid
HIGH_WMS_X100: tuple[int, ...] = (950, 1100, 1250)
SUPPRESS_BPS_GRID: tuple[int, ...] = (3500, 6500)
HYSTERESIS_X100 = 100


def _arm_id(high_wm_x100: int, suppress_bps: int) -> str:
    return f"h{high_wm_x100 // 100}.{(high_wm_x100 % 100) // 10}_s{suppress_bps}"


def _build_arm_specs() -> list[dict[str, Any]]:
    arms: list[dict[str, Any]] = [
        {
            "arm_id": "solo_ls",
            "mode": "solo_ls",
            "high_wm_x100": None,
            "low_wm_x100": None,
            "suppress_bps": None,
            "restore_bps": None,
            "lag_s": None,
        },
        {
            "arm_id": "coloc_uncontrolled",
            "mode": "uncontrolled",
            "high_wm_x100": None,
            "low_wm_x100": None,
            "suppress_bps": None,
            "restore_bps": None,
            "lag_s": None,
        },
    ]
    for hwm in HIGH_WMS_X100:
        for sup_bps in SUPPRESS_BPS_GRID:
            arms.append(
                {
                    "arm_id": _arm_id(hwm, sup_bps),
                    "mode": "qos",
                    "high_wm_x100": hwm,
                    "low_wm_x100": hwm - HYSTERESIS_X100,
                    "suppress_bps": sup_bps,
                    "restore_bps": RESTORE_BPS,
                    "lag_s": POLL_LAG_S,
                }
            )
    return arms


def _phase_info(t_s: float) -> tuple[str, bool, int]:
    for start_s, end_s, name, ls_active, be_demand in PHASES:
        if start_s <= t_s < end_s:
            return name, ls_active, be_demand
    return "idle_2", False, 100


def _percentile_holdout(values: list[float], q: float = 0.95) -> float:
    """Match coloc_qos_holdout.py index formula: sorted_vals[int(q * (n - 1))]."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(q * (len(s) - 1))))
    return s[idx]


def _query_gpu_telemetry() -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        raw = subprocess.check_output(cmd, text=True, timeout=10).strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        try:
            cmd[0] = "/usr/lib/wsl/lib/nvidia-smi"
            raw = subprocess.check_output(cmd, text=True, timeout=10).strip()
        except Exception as exc:
            return {"raw": None, "error": repr(exc)}
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) >= 8:
        def _flt(x: str) -> float | None:
            try:
                return float(x)
            except ValueError:
                return None

        return {
            "raw": raw,
            "name": parts[0],
            "memory_used_mib": _flt(parts[1]),
            "memory_total_mib": _flt(parts[2]),
            "utilization_gpu_pct": _flt(parts[3]),
            "temperature_c": _flt(parts[4]),
            "clock_sm_mhz": _flt(parts[5]),
            "clock_mem_mhz": _flt(parts[6]),
            "power_draw_w": _flt(parts[7]),
        }
    return {"raw": raw}


def _wait_health(base_url: str, timeout_s: float = 300.0) -> float:
    health_url = base_url.rstrip("/") + "/health"
    t0 = time.perf_counter()
    last_err = None
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(health_url, timeout=5) as resp:
                if resp.status == 200:
                    return time.perf_counter() - t0
        except Exception as exc:
            last_err = repr(exc)
        time.sleep(2.0)
    raise RuntimeError(f"SGLang /health not ready within {timeout_s}s: last_err={last_err}")


def _send_stream_req(
    url: str,
    seed: int,
    max_new_tokens: int = 160,
    prompt_len: int = 512,
    on_itl: Any | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    ids = [1000 + (seed % 900)] + [rng.randrange(2000, 16000) for _ in range(prompt_len - 1)]
    payload = json.dumps(
        {
            "input_ids": ids,
            "sampling_params": {
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            "stream": True,
        }
    ).encode()
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ts: list[float] = []
    meta: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=120) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if line.startswith("data: "):
                d = line[6:]
                if d == "[DONE]":
                    break
                t_now = time.perf_counter()
                if ts and on_itl is not None:
                    on_itl(t_now, (t_now - ts[-1]) * 1000.0)
                ts.append(t_now)
                parsed = json.loads(d)
                if "meta_info" in parsed and parsed["meta_info"]:
                    meta = parsed["meta_info"]
    t1 = time.perf_counter()
    itls = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts))]
    return {
        "seed": seed,
        "t0": t0,
        "t1": t1,
        "ts": ts,
        "itls": itls,
        "ttft_ms": (ts[0] - t0) * 1000.0 if ts else 0.0,
        "total_ms": (t1 - t0) * 1000.0,
        "chunks": len(ts),
        "meta": meta,
    }


def _be_worker_proc(cap_val: Any, stop_flag: Any, completed_units: Any, ready_ev: Any, quantum_ms_val: Any) -> None:
    """Exact C1b/C3a duty-cycled CUDA BE worker process."""
    import torch

    dev = torch.device("cuda:0")
    buf_a = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=dev).fill_(1.0)
    buf_b = torch.empty(16 * 1024 * 1024, dtype=torch.float32, device=dev)
    m_a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    m_b = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
    m_c = torch.empty((2048, 2048), dtype=torch.bfloat16, device=dev)

    def run_quantum() -> None:
        for _ in range(4):
            buf_b.copy_(buf_a)
            torch.mm(m_a, m_b, out=m_c)
        torch.cuda.synchronize()

    for _ in range(10):
        run_quantum()
    cal: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        run_quantum()
        cal.append((time.perf_counter() - t0) * 1000.0)
    solo_q_ms = statistics.median(cal)
    quantum_ms_val.value = solo_q_ms
    ready_ev.set()

    while not stop_flag.value:
        cap = cap_val.value
        if cap <= 0:
            time.sleep(0.005)
            continue
        t0 = time.perf_counter()
        run_quantum()
        dt = time.perf_counter() - t0
        with completed_units.get_lock():
            completed_units.value += 1
        if cap < 100:
            target_period = (solo_q_ms / 1000.0) / (cap / 100.0)
            sleep_s = target_period - dt
            if sleep_s > 0.0002:
                time.sleep(sleep_s)


def _run_ls_burst_driver(
    gen_url: str,
    t_episode0: float,
    seeds: list[int],
    itl_events: list[tuple[float, float, str]],
    req_results: list[dict[str, Any]],
    errors: list[dict[str, Any]],
    lock: threading.Lock,
    stop_ev: threading.Event,
) -> None:
    seed_idx = 0
    for win_idx, (w_start, w_end, win_name) in enumerate(BURST_WINDOWS):
        while not stop_ev.is_set():
            now = time.perf_counter() - t_episode0
            if now >= w_start:
                break
            time.sleep(min(0.01, w_start - now))
        while not stop_ev.is_set():
            now = time.perf_counter() - t_episode0
            if now >= w_end - 0.15:
                break
            seed = seeds[seed_idx % len(seeds)]
            seed_idx += 1
            def _push_itl(t_now: float, itl_ms: float, _wn: str = win_name) -> None:
                with lock:
                    itl_events.append((t_now - t_episode0, itl_ms, _wn))

            try:
                res = _send_stream_req(
                    gen_url, seed=seed, max_new_tokens=160, prompt_len=512, on_itl=_push_itl
                )
            except Exception as exc:
                with lock:
                    errors.append(
                        {
                            "at_s": time.perf_counter() - t_episode0,
                            "window": win_name,
                            "seed": seed,
                            "error": repr(exc),
                        }
                    )
                time.sleep(0.05)
                continue

            itls = res["itls"]
            meta = res["meta"]
            with lock:
                req_results.append(
                    {
                        "window": win_name,
                        "window_idx": win_idx,
                        "seed": seed,
                        "start_s": res["t0"] - t_episode0,
                        "end_s": res["t1"] - t_episode0,
                        "ttft_ms": res["ttft_ms"],
                        "total_ms": res["total_ms"],
                        "chunks": res["chunks"],
                        "prompt_tokens": meta.get("prompt_tokens"),
                        "cached_tokens": meta.get("cached_tokens"),
                        "completion_tokens": meta.get("completion_tokens"),
                        "median_step_itl_ms": statistics.median(itls) if itls else 0.0,
                        "p95_step_itl_ms": _percentile_holdout(itls, 0.95),
                        "severe_gt13ms_steps": sum(1 for x in itls if x > SEVERE_MS),
                        "total_steps": len(itls),
                    }
                )


def _run_episode(
    gen_url: str,
    spec: dict[str, Any],
    block: int,
    pos: int,
    seeds: list[int],
    eff_cap_val: Any,
    completed_units: Any,
) -> dict[str, Any]:
    arm_id = spec["arm_id"]
    mode = spec["mode"]
    high_wm = spec["high_wm_x100"]
    low_wm = spec["low_wm_x100"]
    suppress_bps = spec["suppress_bps"]
    restore_bps = spec["restore_bps"]
    lag_s = spec["lag_s"]

    itl_events: list[tuple[float, float, str]] = []
    req_results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    lock = threading.Lock()
    stop_ev = threading.Event()

    eff_cap_val.value = 0
    time.sleep(0.15)
    with completed_units.get_lock():
        completed_units.value = 0

    t0 = time.perf_counter()
    cur_cap = 0 if mode == "solo_ls" else NOMINAL_CAP
    phase0, _, demand0 = _phase_info(0.0)
    eff_cap0 = 0 if mode == "solo_ls" else min(cur_cap, demand0)
    eff_cap_val.value = eff_cap0

    driver = threading.Thread(
        target=_run_ls_burst_driver,
        args=(gen_url, t0, seeds, itl_events, req_results, errors, lock, stop_ev),
        daemon=True,
    )
    driver.start()

    restore_step = max(1, (NOMINAL_CAP * RESTORE_BPS) // 10_000)
    snapshots: list[dict[str, Any]] = []
    transitions: list[dict[str, Any]] = []
    timeline: list[dict[str, Any]] = []
    suppress_events = 0
    restore_events = 0
    version = 0

    n_ticks = int(round(HORIZON_S / INTERVAL_S))
    for tick in range(n_ticks + 1):
        target_t = tick * INTERVAL_S
        now = time.perf_counter() - t0
        if target_t > now:
            time.sleep(target_t - now)
        now = time.perf_counter() - t0
        phase_name, _, be_demand = _phase_info(target_t)

        with lock:
            recent = [v for (ts_s, v, _) in itl_events if (now - INTERVAL_S) <= ts_s <= now]
        if recent:
            sample_val_x100 = int(round(statistics.median(recent) * 100.0))
        else:
            sample_val_x100 = IDLE_BASELINE_X100

        version += 1
        snap_lag = 0.0 if lag_s is None else lag_s
        snapshots.append(
            {
                "version": version,
                "sampled_at_s": round(now, 6),
                "delivered_at_s": round(now + snap_lag, 6),
                "value_x100": sample_val_x100,
                "phase": phase_name,
            }
        )

        visible = None
        for s in reversed(snapshots):
            if s["delivered_at_s"] <= now + 1e-6:
                visible = s
                break
        obs_val = None if visible is None else visible["value_x100"]

        if mode == "qos":
            next_cap = cur_cap
            if obs_val is not None and obs_val > high_wm:
                next_cap = max(MIN_CAP, (cur_cap * suppress_bps) // 10_000)
                if next_cap < cur_cap:
                    suppress_events += 1
            elif obs_val is not None and obs_val < low_wm and cur_cap < NOMINAL_CAP:
                next_cap = min(NOMINAL_CAP, cur_cap + restore_step)
                if next_cap > cur_cap:
                    restore_events += 1
            if next_cap != cur_cap:
                cur_cap = next_cap
                transitions.append(
                    {
                        "at_s": round(now, 6),
                        "tick": tick,
                        "phase": phase_name,
                        "capacity": cur_cap,
                        "observed_x100": obs_val,
                    }
                )

        eff_cap = 0 if mode == "solo_ls" else min(cur_cap, be_demand)
        eff_cap_val.value = eff_cap

        timeline.append(
            {
                "tick": tick,
                "at_s": round(now, 6),
                "phase": phase_name,
                "be_demand_pct": be_demand,
                "capacity": cur_cap,
                "eff_cap": eff_cap,
                "sampled_x100": sample_val_x100,
                "observed_x100": obs_val,
                "be_units_cum": completed_units.value,
            }
        )

    # Snapshot BE total right at horizon=24.0 s before stopping/joining driver
    eff_cap_val.value = 0
    total_be_units = int(completed_units.value)
    stop_ev.set()
    driver.join(timeout=20)

    all_itls = [v for (_, v, _) in itl_events]
    heavy_itls = [v for (_, v, w) in itl_events if w == "heavy"]
    medium_itls = [v for (_, v, w) in itl_events if w == "medium"]
    severe_steps = sum(1 for v in all_itls if v > SEVERE_MS)
    med_itl = statistics.median(all_itls) if all_itls else 0.0
    p95_itl = _percentile_holdout(all_itls, 0.95)
    p95_itl_c3a_idx = (
        sorted(all_itls)[min(len(all_itls) - 1, int(0.95 * len(all_itls)))] if all_itls else 0.0
    )
    med_ttft = statistics.median(r["ttft_ms"] for r in req_results) if req_results else 0.0
    max_cached = max((r["cached_tokens"] or 0 for r in req_results), default=0)

    rec = {
        "arm": arm_id,
        "mode": mode,
        "block": block,
        "position": pos,
        "high_watermark_x100": high_wm,
        "low_watermark_x100": low_wm,
        "suppress_bps": suppress_bps,
        "restore_bps": restore_bps,
        "lag_s": lag_s,
        "ls_requests": len(req_results),
        "ls_total_steps": len(all_itls),
        "ls_max_cached_tokens": max_cached,
        "ls_ttft_median_ms": med_ttft,
        "ls_step_itl_median_ms": med_itl,
        "ls_step_itl_p95_ms": p95_itl,
        "ls_step_itl_p95_c3a_idx_ms": p95_itl_c3a_idx,
        "ls_severe_gt13ms_pct": 100.0 * severe_steps / max(1, len(all_itls)),
        "heavy_steps": len(heavy_itls),
        "heavy_itl_median_ms": statistics.median(heavy_itls) if heavy_itls else 0.0,
        "heavy_itl_p95_ms": _percentile_holdout(heavy_itls, 0.95),
        "heavy_severe_gt13ms_pct": (
            100.0 * sum(1 for v in heavy_itls if v > SEVERE_MS) / max(1, len(heavy_itls))
        ),
        "medium_steps": len(medium_itls),
        "medium_itl_median_ms": statistics.median(medium_itls) if medium_itls else 0.0,
        "medium_itl_p95_ms": _percentile_holdout(medium_itls, 0.95),
        "medium_severe_gt13ms_pct": (
            100.0 * sum(1 for v in medium_itls if v > SEVERE_MS) / max(1, len(medium_itls))
        ),
        "be_total_units": total_be_units,
        "be_mean_units_per_s": total_be_units / HORIZON_S,
        "suppress_events": suppress_events,
        "restore_events": restore_events,
        "final_capacity": cur_cap,
        "errors": errors,
        "transitions": transitions,
        "snapshots": snapshots,
        "timeline": timeline,
        "requests": req_results,
    }
    print(
        f"blk={block} pos={pos} {arm_id:18s} | reqs={len(req_results):2d} steps={len(all_itls):4d} "
        f"TTFT={med_ttft:5.1f}ms ITL={med_itl:5.2f}ms (p95={p95_itl:5.2f}ms) "
        f">13ms={rec['ls_severe_gt13ms_pct']:5.1f}% | BE={total_be_units:5d}u "
        f"({rec['be_mean_units_per_s']:5.1f}q/s) sup={suppress_events:2d} res={restore_events:2d} "
        f"finC={cur_cap:3d} cached_max={max_cached} errs={len(errors)}",
        flush=True,
    )
    return rec


def run_live(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path.parent
    base_url = args.base_url.rstrip("/")
    gen_url = base_url + "/generate"

    print(f"Waiting for SGLang /health at {base_url} ...", flush=True)
    ready_s = _wait_health(base_url, timeout_s=args.health_timeout_s)
    print(f"SGLang ready in {ready_s:.1f}s", flush=True)

    gpu_start = _query_gpu_telemetry()
    print(f"GPU after boot: {gpu_start.get('raw')}", flush=True)

    # Warm up SGLang with 3 cold streaming requests (distinct seeds, no BE contention)
    warmup_rows = []
    for i in range(3):
        res = _send_stream_req(gen_url, seed=90000 + i, max_new_tokens=160, prompt_len=512)
        warmup_rows.append(
            {
                "seed": res["seed"],
                "ttft_ms": round(res["ttft_ms"], 3),
                "total_ms": round(res["total_ms"], 3),
                "steps": len(res["itls"]),
                "median_step_itl_ms": round(statistics.median(res["itls"]), 3) if res["itls"] else 0.0,
                "p95_step_itl_ms": round(_percentile_holdout(res["itls"], 0.95), 3),
                "cached_tokens": res["meta"].get("cached_tokens"),
            }
        )
        print(f"warmup[{i}]: {warmup_rows[-1]}", flush=True)

    mp.set_start_method("spawn")
    eff_cap_val = mp.Value("i", 0)
    stop_flag = mp.Value("i", 0)
    completed_units = mp.Value("l", 0)
    quantum_ms_val = mp.Value("d", 0.0)
    ready_ev = mp.Event()

    proc = mp.Process(
        target=_be_worker_proc,
        args=(eff_cap_val, stop_flag, completed_units, ready_ev, quantum_ms_val),
    )
    proc.start()
    try:
        if not ready_ev.wait(timeout=60):
            raise RuntimeError("BE worker failed to initialize within 60s")
        solo_q_ms = quantum_ms_val.value
        print(f"BE worker ready: solo_q={solo_q_ms:.4f} ms ({1000.0 / solo_q_ms:.1f} q/s)", flush=True)

        arm_specs = _build_arm_specs()
        rng = random.Random(args.seed)
        episodes: list[dict[str, Any]] = []
        block_telemetry: list[dict[str, Any]] = []
        base_seed = 70000

        for blk in range(args.blocks):
            order = list(arm_specs)
            rng.shuffle(order)
            gpu_before = _query_gpu_telemetry()
            print(
                f"\n=== BLOCK {blk}/{args.blocks - 1} START | order={[a['arm_id'] for a in order]} | "
                f"GPU={gpu_before.get('raw')} ===",
                flush=True,
            )
            blk_eps = []
            for pos, spec in enumerate(order):
                ep_seeds = [base_seed + blk * 10000 + pos * 500 + i for i in range(120)]
                ep = _run_episode(gen_url, spec, blk, pos, ep_seeds, eff_cap_val, completed_units)
                episodes.append(ep)
                blk_eps.append(ep)
                time.sleep(args.cooldown_s)
            gpu_after = _query_gpu_telemetry()
            block_telemetry.append(
                {
                    "block": blk,
                    "order": [a["arm_id"] for a in order],
                    "gpu_before": gpu_before,
                    "gpu_after": gpu_after,
                }
            )
            print(f"=== BLOCK {blk} END | GPU={gpu_after.get('raw')} ===", flush=True)
            ckpt_path = ckpt_dir / f"checkpoint_blk{blk}.json"
            ckpt_path.write_text(json.dumps({"block": blk, "episodes": blk_eps}, indent=2), encoding="utf-8")
    finally:
        eff_cap_val.value = 0
        stop_flag.value = 1
        proc.join(timeout=15)
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)

    # Assemble schema expected by coloc_qos_holdout.score_observations + full archive
    arms_blocks: dict[str, dict[str, Any]] = {}
    summary_by_arm: dict[str, dict[str, Any]] = {}
    for spec in _build_arm_specs():
        aid = spec["arm_id"]
        rows = sorted((e for e in episodes if e["arm"] == aid), key=lambda r: r["block"])
        arms_blocks[aid] = {
            "blocks": [
                {
                    "block": r["block"],
                    "position": r["position"],
                    "be_total_units": r["be_total_units"],
                    "be_mean_units_per_s": r["be_mean_units_per_s"],
                    "ls_step_itl_median_ms": r["ls_step_itl_median_ms"],
                    "ls_step_itl_p95_ms": r["ls_step_itl_p95_ms"],
                    "ls_severe_gt13ms_pct": r["ls_severe_gt13ms_pct"],
                    "ls_ttft_median_ms": r["ls_ttft_median_ms"],
                    "suppress_events": r["suppress_events"],
                    "restore_events": r["restore_events"],
                    "final_capacity": r["final_capacity"],
                    "ls_total_steps": r["ls_total_steps"],
                    "errors": len(r["errors"]),
                }
                for r in rows
            ]
        }
        bes = [float(r["be_total_units"]) for r in rows]
        be_med = statistics.median(bes)
        be_mad_pct = (
            100.0 * statistics.median(abs(x - be_med) for x in bes) / be_med if be_med > 0 else 0.0
        )
        p95_med = statistics.median(r["ls_step_itl_p95_ms"] for r in rows)
        sev_med = statistics.median(r["ls_severe_gt13ms_pct"] for r in rows)
        summary_by_arm[aid] = {
            "mode": spec["mode"],
            "high_watermark_ms": None if spec["high_wm_x100"] is None else spec["high_wm_x100"] / 100.0,
            "low_watermark_ms": None if spec["low_wm_x100"] is None else spec["low_wm_x100"] / 100.0,
            "suppress_bps": spec["suppress_bps"],
            "be_total_units_median": round(be_med, 2),
            "be_relative_mad_pct": round(be_mad_pct, 2),
            "be_mean_units_per_s_median": round(be_med / HORIZON_S, 2),
            "ls_ttft_median_ms": round(statistics.median(r["ls_ttft_median_ms"] for r in rows), 3),
            "ls_step_itl_median_ms": round(statistics.median(r["ls_step_itl_median_ms"] for r in rows), 3),
            "ls_step_itl_p95_ms_median": round(p95_med, 3),
            "ls_severe_gt13ms_pct_median": round(sev_med, 2),
            "suppress_events_median": statistics.median(r["suppress_events"] for r in rows),
            "restore_events_median": statistics.median(r["restore_events"] for r in rows),
            "final_capacity_median": statistics.median(r["final_capacity"] for r in rows),
            "feasible_joint_slo": sev_med <= 25.0 and p95_med <= 13.0,
            "feasible_severe_only": sev_med <= 25.0,
            "total_errors": sum(len(r["errors"]) for r in rows),
        }

    payload = {
        "schema": 1,
        "gate": "3.3b",
        "candidate_id": "coloc-qos-unseen",
        "experiment": "Gate3.3b_coloc_qos_unseen_holdout_reveal",
        "server": "SGLang Qwen4-35B-A3B-NVFP4 + DFLASH + HiCache (/opt/qwen4/run_qwen4.sh, port 10061)",
        "hardware": "NVIDIA GeForce RTX 5090 D (campus-target WSL2 Ubuntu-Qwen4)",
        "captured_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "random_seed": args.seed,
        "blocks": args.blocks,
        "cooldown_s": args.cooldown_s,
        "be_solo_quantum_ms": solo_q_ms,
        "health_ready_s": round(ready_s, 2),
        "gpu_after_boot": gpu_start,
        "warmup": warmup_rows,
        "controller_params": {
            "interval_ns": int(INTERVAL_S * 1e9),
            "horizon_ns": int(HORIZON_S * 1e9),
            "poll_lag_ns": int(POLL_LAG_S * 1e9),
            "nominal_capacity": NOMINAL_CAP,
            "min_capacity": MIN_CAP,
            "restore_bps": RESTORE_BPS,
            "low_watermark_offset_x100": -HYSTERESIS_X100,
            "idle_baseline_x100": IDLE_BASELINE_X100,
        },
        "schedule": {
            "horizon_s": HORIZON_S,
            "interval_s": INTERVAL_S,
            "phases": [
                {"start_s": s, "end_s": e, "name": n, "ls_active": a, "be_demand_pct": d}
                for s, e, n, a, d in PHASES
            ],
        },
        "block_telemetry": block_telemetry,
        "arms": arms_blocks,
        "summary_by_arm": summary_by_arm,
        "episodes": episodes,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote observed JSON -> {out_path}", flush=True)
    print("\n=== SUMMARY BY ARM ===", flush=True)
    for aid, s in summary_by_arm.items():
        print(
            f"{aid:18s} | BE={s['be_total_units_median']:7.1f}u (MAD={s['be_relative_mad_pct']:4.1f}%) "
            f"| p95={s['ls_step_itl_p95_ms_median']:5.2f}ms | >13ms={s['ls_severe_gt13ms_pct_median']:5.1f}% "
            f"| sup={s['suppress_events_median']:4.1f} res={s['restore_events_median']:4.1f} finC={s['final_capacity_median']:5.1f} "
            f"| joint={s['feasible_joint_slo']} sev={s['feasible_severe_only']}",
            flush=True,
        )


def analyze_observed(observed_path: Path, frozen_path: Path) -> dict[str, Any]:
    """Offline analysis combining official scorer output with baselines, scenarios, and cliff checks."""
    from experiments.colocation.coloc_qos_holdout import score_observations

    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    observed = json.loads(observed_path.read_text(encoding="utf-8"))
    official = score_observations(frozen, observed)

    data = frozen["data"]
    obs_all = observed["summary_by_arm"]
    episodes = observed["episodes"]

    # Reference arm comparison (not inside score_observations' 6-arm dict)
    refs_compare = {}
    for ref_id in ("solo_ls", "coloc_uncontrolled"):
        pred_c = data["forecasts"]["central"]["references"][ref_id]
        obs_r = obs_all[ref_id]
        refs_compare[ref_id] = {
            "pred_be_units": pred_c["be_total_units"],
            "obs_be_units": obs_r["be_total_units_median"],
            "be_err_pct": (
                round(100.0 * (pred_c["be_total_units"] - obs_r["be_total_units_median"]) / obs_r["be_total_units_median"], 2)
                if obs_r["be_total_units_median"] > 0
                else 0.0
            ),
            "pred_p95_ms": pred_c["ls_step_itl_p95_ms"],
            "obs_p95_ms": obs_r["ls_step_itl_p95_ms_median"],
            "pred_severe_pct": pred_c["ls_severe_gt13ms_pct"],
            "obs_severe_pct": obs_r["ls_severe_gt13ms_pct_median"],
            "rel_mad_pct": obs_r["be_relative_mad_pct"],
        }

    # All-scenario accuracy on the 6-point grid
    scenario_metrics = {}
    for sc_name, sc_payload in data["forecasts"].items():
        cands = sc_payload["candidates"]
        n = len(cands)
        jc = sum(
            1
            for k in cands
            if cands[k]["feasible_joint_slo"] == official["observed_summary"][k]["obs_feasible_joint_slo"]
        )
        sc = sum(
            1
            for k in cands
            if cands[k]["feasible_severe_only"] == official["observed_summary"][k]["obs_feasible_severe_only"]
        )
        sev_mae = sum(
            abs(cands[k]["ls_severe_gt13ms_pct"] - official["observed_summary"][k]["ls_severe_gt13ms_pct_median"])
            for k in cands
        ) / n
        p95_mae = sum(
            abs(cands[k]["ls_step_itl_p95_ms"] - official["observed_summary"][k]["ls_step_itl_p95_ms_median"])
            for k in cands
        ) / n
        be_mape = 100.0 * sum(
            abs(cands[k]["be_total_units"] - official["observed_summary"][k]["be_total_units_median"])
            / official["observed_summary"][k]["be_total_units_median"]
            for k in cands
            if official["observed_summary"][k]["be_total_units_median"] > 0
        ) / n
        scenario_metrics[sc_name] = {
            "joint_slo_acc_pct": round(100.0 * jc / n, 2),
            "joint_slo_correct": f"{jc}/{n}",
            "severe_only_acc_pct": round(100.0 * sc / n, 2),
            "severe_only_correct": f"{sc}/{n}",
            "severe_breach_mae_pp": round(sev_mae, 2),
            "p95_itl_mae_ms": round(p95_mae, 3),
            "be_throughput_mape_pct": round(be_mape, 2),
        }

    # Check latch-down cliff across h9.5 vs h11.0 vs h12.5
    cliff_table = {}
    for aid in ("h9.5_s3500", "h9.5_s6500", "h11.0_s3500", "h11.0_s6500", "h12.5_s3500", "h12.5_s6500"):
        pc = data["forecasts"]["central"]["candidates"][aid]
        po = data["forecasts"]["optimistic"]["candidates"][aid]
        rows = [e for e in episodes if e["arm"] == aid]
        cliff_table[aid] = {
            "pred_central_sup": pc["suppress_events"],
            "pred_central_res": pc["restore_events"],
            "pred_central_finC": pc["final_capacity"],
            "pred_central_be": pc["be_total_units"],
            "pred_opt_be": po["be_total_units"],
            "obs_sup_blocks": [r["suppress_events"] for r in sorted(rows, key=lambda x: x["block"])],
            "obs_res_blocks": [r["restore_events"] for r in sorted(rows, key=lambda x: x["block"])],
            "obs_finC_blocks": [r["final_capacity"] for r in sorted(rows, key=lambda x: x["block"])],
            "obs_be_blocks": [r["be_total_units"] for r in sorted(rows, key=lambda x: x["block"])],
            "obs_be_med": obs_all[aid]["be_total_units_median"],
            "obs_p95_med": obs_all[aid]["ls_step_itl_p95_ms_median"],
            "obs_sev_med": obs_all[aid]["ls_severe_gt13ms_pct_median"],
            "obs_heavy_p95_med": round(statistics.median(r["heavy_itl_p95_ms"] for r in rows), 3),
            "obs_medium_p95_med": round(statistics.median(r["medium_itl_p95_ms"] for r in rows), 3),
            "obs_heavy_sev_med": round(statistics.median(r["heavy_severe_gt13ms_pct"] for r in rows), 2),
            "obs_medium_sev_med": round(statistics.median(r["medium_severe_gt13ms_pct"] for r in rows), 2),
        }

    # Baselines under both joint SLO and severe_only
    def _base_eval(aid: str, feas_key: str) -> dict[str, Any]:
        obs_key = "obs_" + feas_key
        feas = {k: v["be_total_units_median"] for k, v in official["observed_summary"].items() if v[obs_key]}
        best_arm = max(feas, key=feas.get) if feas else None
        best_be = feas[best_arm] if best_arm else None
        be = obs_all[aid]["be_total_units_median"]
        ok = obs_all[aid][feas_key]
        return {
            "arm": aid,
            "feasible": ok,
            "be_units": be,
            "p95_ms": obs_all[aid]["ls_step_itl_p95_ms_median"],
            "severe_pct": obs_all[aid]["ls_severe_gt13ms_pct_median"],
            "best_feasible_arm": best_arm,
            "best_feasible_be": best_be,
            "regret_pct": round(100.0 * (best_be - be) / best_be, 2) if (ok and best_be) else None,
        }

    return {
        "official_score": official,
        "references_vs_central": refs_compare,
        "scenario_accuracy": scenario_metrics,
        "latch_cliff_diagnostics": cliff_table,
        "all_baselines_joint_slo": {
            k: _base_eval(k, "feasible_joint_slo")
            for k in ("coloc_uncontrolled", "h9.5_s6500", "h12.5_s3500", "h9.5_s3500", "h12.5_s6500")
        },
        "all_baselines_severe_only": {
            k: _base_eval(k, "feasible_severe_only")
            for k in ("coloc_uncontrolled", "h9.5_s6500", "h12.5_s3500", "h9.5_s3500", "h12.5_s6500")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 3.3b live RTX 5090 D runner and analyzer.")
    parser.add_argument("--run-live", action="store_true", help="Run live 8-arm x 3-block sweep.")
    parser.add_argument("--base-url", default="http://127.0.0.1:10061", help="SGLang base URL.")
    parser.add_argument("--out", default="/tmp/infrarig_gate33b/coloc_qos_holdout_observed.json")
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--cooldown-s", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=2026122503)
    parser.add_argument("--health-timeout-s", type=float, default=300.0)
    parser.add_argument("--analyze", type=Path, help="Offline analysis of observed JSON.")
    parser.add_argument(
        "--frozen",
        type=Path,
        default=Path(__file__).resolve().parent / "coloc_qos_frozen.json",
    )
    args = parser.parse_args()

    if args.run_live:
        run_live(args)
    elif args.analyze is not None:
        print(json.dumps(analyze_observed(args.analyze, args.frozen), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
