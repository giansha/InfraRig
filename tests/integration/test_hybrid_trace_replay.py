"""Integration tests for Chakra-style hybrid trace replay and divergence diagnostics."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig.analysis import (
    ClockValidationError,
    ObservedSlice,
    TraceWindow,
    hybrid_replay_registry,
    locate_earliest_divergence,
    run_hybrid_replay,
    to_perfetto_comparison,
    trace_window_from_p0_summary,
    validate_observed_trace,
    validate_p0_trace_json,
)
from infrarig.assembly import Model
from infrarig.core.schedulers import HeapScheduler, SimPyScheduler

REPO_ROOT = Path(__file__).resolve().parents[2]
P0_TRACE_JSON = REPO_ROOT / "experiments" / "qwen" / "data" / "p0_serving_trace.json"
QSA_TRACE_JSON = REPO_ROOT / "experiments" / "qwen" / "data" / "qsa_toggle_trace.json"

MS = 1_000_000


def _synthetic_window() -> TraceWindow:
    return TraceWindow(
        name="synthetic_step_pair",
        batch_count=2,
        token_count=4096,
        slices=(
            ObservedSlice(0, "host_prep", 0, 2 * MS, "host_api"),
            ObservedSlice(0, "gemm", 2 * MS, 12 * MS, "gpu_kernel", host_launch_start_ns=1 * MS),
            ObservedSlice(0, "allreduce", 12 * MS, 16 * MS, "comm"),
            ObservedSlice(1, "host_prep", 16 * MS, 18 * MS, "host_api"),
            ObservedSlice(1, "gemm", 18 * MS, 28 * MS, "gpu_kernel", host_launch_start_ns=17 * MS),
            ObservedSlice(1, "sync", 28 * MS, 33 * MS, "sync"),
        ),
    )


def test_clock_validator_accepts_clean_trace_and_p0_4096():
    clean = _synthetic_window()
    report = validate_observed_trace(clean, strict=True)
    assert report["passed"] is True
    assert report["violations"] == 0
    assert report["negative_durations"] == 0
    assert report["non_monotonic_count"] == 0
    assert report["cross_domain_violations"] == 0

    data = json.loads(P0_TRACE_JSON.read_text(encoding="utf-8"))
    entry_4096 = next(item for item in data if item["capture"] == "p0-trace4096.gz")
    win_4096 = trace_window_from_p0_summary(entry_4096)
    res_4096 = validate_observed_trace(win_4096, strict=True)
    assert res_4096["passed"] is True
    assert res_4096["violations"] == 0
    assert res_4096["kernel_events"] == 103_229
    assert win_4096.batch_count == 11


def test_clock_validator_rejects_negative_non_monotonic_and_cross_domain():
    neg_win = TraceWindow(
        name="neg",
        slices=(ObservedSlice(0, "gemm", 5 * MS, 4 * MS, "gpu_kernel"),),
    )
    with pytest.raises(ClockValidationError) as exc_neg:
        validate_observed_trace(neg_win, strict=True)
    assert exc_neg.value.negative_durations == 1
    assert exc_neg.value.violations == 1

    non_mono_win = TraceWindow(
        name="non_mono",
        slices=(
            ObservedSlice(0, "gemm", 10 * MS, 12 * MS, "gpu_kernel"),
            ObservedSlice(1, "gemm", 9 * MS, 11 * MS, "gpu_kernel"),
        ),
    )
    with pytest.raises(ClockValidationError) as exc_mono:
        validate_observed_trace(non_mono_win, strict=True)
    assert exc_mono.value.non_monotonic_count == 1
    assert exc_mono.value.violations == 1
    # Disabling per-scope monotonicity accepts out-of-order starts when durations are valid.
    relaxed = validate_observed_trace(non_mono_win, strict=True, check_monotonic_per_scope=False)
    assert relaxed["passed"] is True

    cross_win = TraceWindow(
        name="cross_domain",
        slices=(
            ObservedSlice(0, "gemm", 1 * MS, 5 * MS, "gpu_kernel", host_launch_start_ns=6 * MS),
        ),
    )
    with pytest.raises(ClockValidationError) as exc_cross:
        validate_observed_trace(cross_win, strict=True)
    assert exc_cross.value.cross_domain_violations == 1
    assert exc_cross.value.violations == 1


def test_clock_validator_rejects_p0_8192_with_exact_violation_count():
    summary = validate_p0_trace_json(P0_TRACE_JSON, strict=False)
    assert summary["p0-trace4096.gz"]["passed"] is True
    assert summary["p0-trace4096.gz"]["violations"] == 0
    assert summary["p0-trace4096.gz"]["kernel_events"] == 103_229

    assert summary["p0-trace8192.gz"]["passed"] is False
    assert summary["p0-trace8192.gz"]["violations"] == 15_181
    assert summary["p0-trace8192.gz"]["cross_domain_violations"] == 15_181
    assert summary["p0-trace8192.gz"]["kernel_events"] == 96_019

    with pytest.raises(ClockValidationError) as exc_info:
        validate_p0_trace_json(P0_TRACE_JSON, strict=True)
    assert exc_info.value.violations == 15_181
    assert exc_info.value.cross_domain_violations == 15_181
    assert "p0-trace8192.gz" in exc_info.value.summary


def test_hybrid_replay_heap_simpy_parity_and_schema_v1_roundtrip():
    pytest.importorskip("simpy")
    win = _synthetic_window()
    replacements = {
        "0:gemm": Fraction(15_000_001, 2),  # 7.5000005 ms exact rational
        "allreduce": lambda sl: sl.duration_ns // 2,
    }
    heap_out = run_hybrid_replay(win, replacements=replacements, scheduler="heap")
    simpy_out = run_hybrid_replay(win, replacements=replacements, scheduler="simpy")

    assert heap_out["scheduler_backend"] == "heap"
    assert simpy_out["scheduler_backend"] == "simpy"
    assert heap_out["total_ns"] == simpy_out["total_ns"]
    assert heap_out["result"] == simpy_out["result"]
    assert heap_out["timelines"] == simpy_out["timelines"]

    # Zero-code Schema v1 JSON export & independent replay through both schedulers.
    doc = heap_out["model"]
    assert doc["version"] == 1
    assert {"metadata", "resources", "costs", "components", "links", "inputs"} <= doc.keys()
    serialized = json.dumps(doc)
    reloaded = Model(json.loads(serialized))
    assert reloaded.sha256 == heap_out["model_sha256"]

    reg = hybrid_replay_registry()
    res_heap = reloaded.build(reg, scheduler=HeapScheduler).run()
    res_simpy = reloaded.build(reg, scheduler=SimPyScheduler).run()
    assert res_heap == res_simpy == heap_out["result"]


def test_hybrid_replay_target_swap_propagates_exact_delta():
    win = _synthetic_window()
    base = run_hybrid_replay(win, scheduler="heap")
    assert base["total_ns"] == Fraction(33 * MS)

    delta = 4 * MS
    swapped = run_hybrid_replay(win, replacements={"0:gemm": 10 * MS + delta}, scheduler="heap")
    assert swapped["total_ns"] - base["total_ns"] == Fraction(delta)
    assert swapped["replaced_scopes"] == ["0:gemm"]

    by_idx_base = base["timelines"]
    by_idx_swap = swapped["timelines"]
    # Before target (index 0): unchanged.
    assert by_idx_swap[0]["start_ns"] == by_idx_base[0]["start_ns"]
    assert by_idx_swap[0]["end_ns"] == by_idx_base[0]["end_ns"]
    # Target (index 1): starts at same time, grows by exactly +delta.
    assert by_idx_swap[1]["start_ns"] == by_idx_base[1]["start_ns"]
    assert by_idx_swap[1]["duration_ns"] - by_idx_base[1]["duration_ns"] == Fraction(delta)
    assert by_idx_swap[1]["source"] == "replaced"
    # Downstream nodes (indices 2..5): exact same durations, shifted by +delta.
    for idx in range(2, len(win.slices)):
        assert by_idx_swap[idx]["source"] == "observed"
        assert by_idx_swap[idx]["duration_ns"] == by_idx_base[idx]["duration_ns"]
        assert by_idx_swap[idx]["start_ns"] - by_idx_base[idx]["start_ns"] == Fraction(delta)
        assert by_idx_swap[idx]["end_ns"] - by_idx_base[idx]["end_ns"] == Fraction(delta)


def test_hybrid_replay_dag_parallel_branch_and_float_rejection():
    win = TraceWindow(
        name="diamond_dag",
        slices=(
            ObservedSlice(0, "host_prep", 0, 1 * MS, "host_api"),
            ObservedSlice(0, "gemm", 1 * MS, 6 * MS, "gpu_kernel", depends_on=("0:host_prep",)),
            ObservedSlice(0, "comm", 1 * MS, 9 * MS, "comm", depends_on=("0:host_prep",)),
            ObservedSlice(0, "sync", 9 * MS, 10 * MS, "sync", depends_on=("0:gemm", "0:comm")),
        ),
    )
    out = run_hybrid_replay(win, scheduler="heap")
    assert out["total_ns"] == Fraction(10 * MS)
    # Extending hidden branch from 5ms to 7ms stays behind 8ms comm -> total unchanged.
    hidden = run_hybrid_replay(win, replacements={"0:gemm": 7 * MS}, scheduler="heap")
    assert hidden["total_ns"] == Fraction(10 * MS)
    # Extending hidden branch to 10ms exposes +2ms on the critical path.
    exposed = run_hybrid_replay(win, replacements={"0:gemm": 10 * MS}, scheduler="heap")
    assert exposed["total_ns"] == Fraction(12 * MS)

    with pytest.raises(TypeError):
        run_hybrid_replay(win, replacements={"0:gemm": 7.5})  # type: ignore[dict-item]


def test_earliest_divergence_structural_service_and_wait_shift():
    # (a) Step-count structural mismatch.
    obs_a = TraceWindow(
        name="obs_a",
        batch_count=2,
        slices=(
            ObservedSlice(0, "prefill", 0, 10 * MS, "step"),
            ObservedSlice(1, "prefill", 10 * MS, 20 * MS, "step"),
        ),
    )
    sim_a = TraceWindow(
        name="sim_a",
        batch_count=3,
        slices=(
            ObservedSlice(0, "prefill", 0, 10 * MS, "step"),
            ObservedSlice(1, "prefill", 10 * MS, 20 * MS, "step"),
            ObservedSlice(2, "prefill", 20 * MS, 30 * MS, "step"),
        ),
    )
    div_a = locate_earliest_divergence(obs_a, sim_a)
    assert div_a["step_count_mismatch"] is True
    assert div_a["batch_count_mismatch"] is True
    assert div_a["extra_steps"] == [2]
    assert div_a["earliest_divergence"]["divergence_type"] == "structural"
    assert div_a["earliest_divergence"]["step_id"] == 2
    assert div_a["structural_delta_ns"] == 10 * MS
    assert div_a["step_service_delta_ns"] == 0
    assert div_a["exposed_wait_delta_ns"] == 0
    assert (
        div_a["structural_delta_ns"]
        + div_a["step_service_delta_ns"]
        + div_a["exposed_wait_delta_ns"]
        == div_a["total_delta_ns"]
    )

    # (b) Single-step GPU service inflation.
    obs_b = _synthetic_window()
    sim_b = run_hybrid_replay(obs_b, replacements={"1:gemm": 15 * MS}, scheduler="heap")[
        "simulated_window"
    ]
    div_b = locate_earliest_divergence(obs_b, sim_b)
    assert div_b["earliest_divergence"]["divergence_type"] == "step_service"
    assert div_b["earliest_divergence"]["step_id"] == 1
    assert div_b["earliest_divergence"]["scope"] == "gemm"
    assert div_b["step_service_delta_ns"] == 5 * MS
    assert div_b["exposed_wait_delta_ns"] == 0
    assert div_b["structural_delta_ns"] == 0
    assert (
        div_b["structural_delta_ns"]
        + div_b["step_service_delta_ns"]
        + div_b["exposed_wait_delta_ns"]
        == div_b["total_delta_ns"]
    )

    # (c) QSA-style wait-shift: sync drops while host_api/backpressure grows.
    obs_c = TraceWindow(
        name="obs_c",
        slices=(
            ObservedSlice(0, "gemm", 0, 5 * MS, "gpu_kernel"),
            ObservedSlice(0, "sync", 5 * MS, 25 * MS, "sync"),
            ObservedSlice(0, "host_launch", 25 * MS, 27 * MS, "host_api"),
        ),
    )
    sim_c = TraceWindow(
        name="sim_c",
        slices=(
            ObservedSlice(0, "gemm", 0, 5 * MS, "gpu_kernel"),
            ObservedSlice(0, "sync", 5 * MS, 7 * MS, "sync"),
            ObservedSlice(0, "host_launch", 7 * MS, 27 * MS, "host_api"),
        ),
    )
    div_c = locate_earliest_divergence(obs_c, sim_c)
    assert div_c["earliest_divergence"]["divergence_type"] == "exposed_wait"
    assert div_c["earliest_divergence"]["scope"] == "sync"
    assert div_c["step_service_delta_ns"] == 0
    assert div_c["exposed_wait_delta_ns"] == 0  # -18ms sync + +18ms host_launch
    assert div_c["total_delta_ns"] == 0
    assert len(div_c["divergences"]) == 2
    assert (
        div_c["structural_delta_ns"]
        + div_c["step_service_delta_ns"]
        + div_c["exposed_wait_delta_ns"]
        == div_c["total_delta_ns"]
    )


def test_real_data_qsa_toggle_and_perfetto_comparison():
    qsa = json.loads(QSA_TRACE_JSON.read_text(encoding="utf-8"))
    base = qsa["modes"]["baseline"]
    cand = qsa["modes"]["candidate"]

    def build_mode_window(name: str, mode: dict) -> TraceWindow:
        slices: list[ObservedSlice] = []
        cursor = 0
        # Host CUDA API scopes
        for api_name, stats in sorted(mode["cuda_calls"].items()):
            dur = round(stats["total_ms"] * MS)
            kind = "sync" if "Synchronize" in api_name else "host_api"
            slices.append(ObservedSlice(0, api_name, cursor, cursor + dur, kind))
            cursor += dur
        # Device kernel total
        dev_dur = round(mode["device_kernel_total_ms"] * MS)
        slices.append(ObservedSlice(0, "device_kernels", cursor, cursor + dev_dur, "gpu_kernel"))
        return TraceWindow(name=name, slices=tuple(slices), batch_count=mode["ranges"])

    win_base = build_mode_window("qsa_baseline", base)
    win_cand = build_mode_window("qsa_candidate", cand)
    assert validate_observed_trace(win_base)["passed"] is True
    assert validate_observed_trace(win_cand)["passed"] is True

    div = locate_earliest_divergence(win_base, win_cand)
    assert div["earliest_divergence"] is not None
    assert (
        div["structural_delta_ns"]
        + div["step_service_delta_ns"]
        + div["exposed_wait_delta_ns"]
        == div["total_delta_ns"]
    )
    # Candidate eliminates ~171.79 ms of cudaStreamSynchronize_v3020.
    sync_entries = [d for d in div["divergences"] if d["scope"] == "cudaStreamSynchronize_v3020"]
    assert len(sync_entries) == 1
    assert sync_entries[0]["divergence_type"] == "structural"
    assert sync_entries[0]["observed_ns"] == round(171.790671 * MS)

    # Also validate p0_4096 replay smoke test.
    p0_entries = json.loads(P0_TRACE_JSON.read_text(encoding="utf-8"))
    win_4096 = trace_window_from_p0_summary(
        next(e for e in p0_entries if e["capture"] == "p0-trace4096.gz")
    )
    p0_replay = run_hybrid_replay(win_4096, scheduler="heap")
    p0_div = locate_earliest_divergence(win_4096, p0_replay["simulated_window"])
    assert p0_div["earliest_divergence"] is None
    assert p0_div["total_delta_ns"] == 0

    # Verify L1 Perfetto comparison JSON schema.
    perfetto = to_perfetto_comparison(win_base, win_cand, div)
    assert perfetto["displayTimeUnit"] == "ns"
    events = perfetto["traceEvents"]
    assert isinstance(events, list) and len(events) > 0
    proc_names = {e["args"]["name"] for e in events if e.get("name") == "process_name"}
    assert proc_names == {"Observed", "Simulated"}
    markers = [e for e in events if e.get("ph") == "i" and e.get("cat") == "divergence"]
    assert len(markers) == 1
    assert markers[0]["s"] == "g"
    assert markers[0]["args"]["at_ns"] == str(div["earliest_divergence"]["at_ns"])
    # Must round-trip cleanly as strict JSON.
    json.loads(json.dumps(perfetto, allow_nan=False))
