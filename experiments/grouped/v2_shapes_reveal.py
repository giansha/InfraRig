"""Independent V2-new-shapes CUDA Graph measurement and offline scoring.

Mathematical Model:
    For each load c in {v2_graded, v2_extreme} and tile height M in {4, 8, 16},
    let S_{c,M} be the 21 interleaved CUDA Graph timings (ns, each divided by
    64 launches per graph). Compute robust center and spread:
        y_{c,M} = median(S_{c,M})
        MAD_{c,M} = median(|t - y_{c,M}| for t in S_{c,M}) / y_{c,M}
    Relative error is e_{c,M} = p_{c,M} / y_{c,M} - 1, and overall MAPE is
    mean(|e_{c,M}|) over all 6 (c, M) points. A load is stable iff
    max_M MAD_{c,M} <= 0.10. For pair (a, b) with prediction tie band
    tau = 0.03 and measured tie band tau_obs = max(0.03, 2*max(MAD_a, MAD_b)):
        decidable(a, b) iff stable and |y_a / y_b - 1| > tau_obs
        pred_decides(a, b) iff |p_a / p_b - 1| > tau
        match(a, b) iff (p_a < p_b) == (y_a < y_b) when decidable and pred_decides
    Kendall tau-b is sum(sign(dp)*sign(dy)) / sqrt(nonzero_dp * nonzero_dy).
    The 3% screening set is R_c = {M : p_{c,M} <= (1 + tau) * min_M' p_{c,M'}},
    with observed regret r_{c,M} = (y_{c,M} / min_M' y_{c,M'} - 1) * 100%,
    reporting min_{M in R_c} r_{c,M} and max_{M in R_c} r_{c,M}. Consensus
    recommendation selects M* iff all three scenarios (central, fast, slow)
    agree on the same unique winner under the 3% tie band; otherwise abstains.

Reference(s):
    - ``experiments/grouped/V2_SHAPES_PROTOCOL.md`` (freeze-before-reveal rules).
    - ``experiments/grouped/v2_shapes_study.py`` (frozen payload builder and
      canonical ``score()`` evaluator).
    - ``experiments/grouped/reveal.py`` (T6 interleaved measurement protocol).

Applicability:
    Validates unseen four-expert FP32 SIMT grouped GEMM row distributions
    ``[113, 89, 59, 39]`` and ``[281, 9, 7, 3]`` (N=128, K=256, benchmark.cu) on
    local RTX 4070 Laptop GPU 0 against frozen ``v2_shapes_frozen.json``. Default
    mode ``--score`` runs fully offline against archived ``v2_shapes_observed.json``.

Simplifications & Omissions:
    - No outlier removal, drift correction, DVFS compensation, or hardware
      counter attribution; all 21 measured rounds per configuration are retained.
    - ``physical_central_clock_ns`` and ``pipeline_central_clock_ns`` baselines
      vary scenario latency only while holding nominal 1.98 GHz clock fixed per
      ``v2_shapes_study.predict_point``; their cross-scenario envelopes therefore
      do not reflect clock shifts.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean, median
import subprocess

from .forecast import MAPPINGS
from .v2_shapes_study import FROZEN_PATH, ROOT, _digest, _sha256_lf, _winner
from .v2_shapes_study import score as study_score

REPO_ROOT = ROOT.parents[1]
OBSERVED_PATH = ROOT / "v2_shapes_observed.json"
MODELS = ("subcore_des_ns", "physical_central_clock_ns", "pipeline_central_clock_ns")
SCENARIO_NAMES = ("central", "fast", "slow")
ROUNDS = 21


def _resolve_source_path(rel: str) -> Path:
    """Resolve locked source paths relative to experiments/grouped or repo root."""
    candidate_root = ROOT / rel
    if candidate_root.exists():
        return candidate_root
    return REPO_ROOT / rel


def verify_locked_sources(doc: dict) -> dict[str, str]:
    """Verify frozen payload SHA-256 and all LF-normalized locked source hashes."""
    data = doc["data"]
    if _digest(data) != doc.get("sha256"):
        raise ValueError("frozen payload SHA-256 mismatch")
    checked: dict[str, str] = {}
    for rel, expected in data["sources"].items():
        path = _resolve_source_path(rel)
        if not path.is_file():
            raise ValueError(f"missing locked source: {rel}")
        actual = _sha256_lf(path)
        if actual != expected:
            raise ValueError(f"modified locked source: {rel} (expected {expected}, got {actual})")
        checked[rel] = actual
    return checked


def load_frozen(path: Path = FROZEN_PATH) -> dict:
    """Load and digest-verify ``v2_shapes_frozen.json``."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    if _digest(doc["data"]) != doc.get("sha256"):
        raise ValueError("frozen payload SHA-256 mismatch")
    return doc


def _gpu_snapshot() -> dict[str, str | float]:
    """Capture a point-in-time RTX 4070 Laptop clock/thermal/power snapshot."""
    query = "name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw"
    raw = subprocess.check_output(
        ["nvidia-smi", "--id=0", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    fields = [item.strip() for item in raw.split(",")]
    if len(fields) != 7:
        raise ValueError(f"unexpected nvidia-smi output: {raw!r}")
    return {
        "name": fields[0],
        "driver_version": fields[1],
        "pstate": fields[2],
        "clocks_sm_mhz": float(fields[3]),
        "clocks_mem_mhz": float(fields[4]),
        "temperature_gpu_c": float(fields[5]),
        "power_draw_w": float(fields[6]),
    }


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def _ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def summarize_samples(samples_ns: dict[str, dict[str, list[float]]]) -> dict[str, tuple[dict[str, float], dict[str, float]]]:
    """Validate raw 21-round samples and compute (median_ns, relative_mad) per load."""
    expected_m = {str(m) for m in MAPPINGS}
    summarized: dict[str, tuple[dict[str, float], dict[str, float]]] = {}
    for case, by_m in samples_ns.items():
        if set(by_m) != expected_m:
            raise ValueError(f"unexpected tile keys for {case}: {sorted(by_m)}")
        centers: dict[str, float] = {}
        mads: dict[str, float] = {}
        for m in map(str, MAPPINGS):
            vals = by_m[m]
            if len(vals) != ROUNDS or not all(isfinite(v) and v > 0 for v in vals):
                raise ValueError(f"invalid sample array for {case} M={m}")
            med = median(vals)
            centers[m] = med
            mads[m] = median(abs(v - med) for v in vals) / med
        summarized[case] = (centers, mads)
    return summarized


def measure(exe: Path, frozen_path: Path = FROZEN_PATH) -> dict:
    """Verify locked sources and binary properties, then collect interleaved CUDA Graph timings."""
    doc = load_frozen(frozen_path)
    verify_locked_sources(doc)
    data = doc["data"]

    exe = Path(exe).resolve(strict=True)
    device_line = subprocess.check_output([exe], text=True).strip()
    if device_line != data["device"]:
        raise ValueError(
            f"unexpected device or binary properties:\n  expected: {data['device']}\n  got:      {device_line}"
        )

    snap_before = _gpu_snapshot()
    samples_ns: dict[str, dict[str, list[float]]] = {}
    for case, loads in data["loads"].items():
        out = subprocess.check_output([exe, "--measure", *map(str, loads)], text=True).splitlines()
        if not out or out[0] != data["device"] or len(out) != 1 + 3 * ROUNDS:
            raise ValueError(f"incomplete measurement for {case}: got {len(out)} lines")
        times: dict[str, list[float]] = {str(m): [] for m in MAPPINGS}
        for index, line in enumerate(out[1:]):
            r_str, m_str, t_str = line.split()
            r_idx = int(r_str)
            expected_m = str(4 << ((index + r_idx) % 3))
            if r_idx != index // 3 or m_str != expected_m:
                raise ValueError(f"unexpected measurement order in {case} row {index}: {line!r}")
            val = float(t_str)
            if not isfinite(val) or val <= 0:
                raise ValueError(f"invalid timing in {case} row {index}: {line!r}")
            times[m_str].append(val)
        samples_ns[case] = times
    snap_after = _gpu_snapshot()

    summarize_samples(samples_ns)
    return {
        "schema": 1,
        "candidate_id": data["candidate_id"],
        "forecast": doc["sha256"],
        "binary_sha256": sha256(exe.read_bytes()).hexdigest(),
        "cpu_reference": "exact",
        "device": device_line,
        "gpu_snapshot_before": snap_before,
        "gpu_snapshot_after": snap_after,
        "samples_ns": samples_ns,
    }


def _assess_model(doc: dict, summarized: dict[str, tuple[dict[str, float], dict[str, float]]], field: str) -> dict:
    """Compute MAPE, pair direction accuracy, Kendall tau-b, screening set regret, and consensus."""
    data = doc["data"]
    tie_base = data["bounds"]["tie_percent"] / 100
    mad_cap = data["bounds"]["relative_mad_percent"] / 100
    m_keys = [str(m) for m in MAPPINGS]

    all_errs: list[float] = []
    dir_correct = 0
    dir_decidable = 0
    dir_called = 0
    per_case: dict[str, dict] = {}
    max_screen_regret: float | None = None
    max_consensus_regret: float | None = None

    for case in data["loads"]:
        actual, mad = summarized[case]
        stable = max(mad.values()) <= mad_cap
        by_sc = {
            sc: {m: data["forecasts"][case][sc][m][field] for m in m_keys}
            for sc in SCENARIO_NAMES
        }
        preds = by_sc["central"]
        best_pred = min(preds.values())
        best_obs = min(actual.values())

        per_sc_winners = {sc: _winner(by_sc[sc], tie=tie_base) for sc in SCENARIO_NAMES}
        unique_winners = set(per_sc_winners.values())
        raw_consensus = next(iter(unique_winners)) if len(unique_winners) == 1 else None
        consensus_choice = raw_consensus if stable else None
        central_winner = per_sc_winners["central"]
        status = (
            "unstable"
            if not stable
            else "tie"
            if central_winner is None
            else "abstain"
            if len(unique_winners) > 1
            else "selected"
        )
        consensus_regret_pct = (
            None if consensus_choice is None else (actual[consensus_choice] / best_obs - 1) * 100
        )
        if consensus_regret_pct is not None:
            max_consensus_regret = (
                consensus_regret_pct
                if max_consensus_regret is None
                else max(max_consensus_regret, consensus_regret_pct)
            )

        screening_set = [m for m in m_keys if preds[m] <= best_pred * (1 + tie_base)]
        screening_regrets = {
            m: (actual[m] / best_obs - 1) * 100 for m in screening_set
        }
        screen_min_regret = min(screening_regrets.values())
        screen_max_regret = max(screening_regrets.values())
        if stable:
            max_screen_regret = (
                screen_max_regret
                if max_screen_regret is None
                else max(max_screen_regret, screen_max_regret)
            )

        points: dict[str, dict] = {}
        case_errs: list[float] = []
        for m in m_keys:
            env = [by_sc[sc][m] for sc in SCENARIO_NAMES]
            rel_err_pct = (preds[m] / actual[m] - 1) * 100
            case_errs.append(abs(rel_err_pct))
            points[m] = {
                "predicted_ns": preds[m],
                "observed_median_ns": actual[m],
                "relative_mad_pct": mad[m] * 100,
                "signed_error_pct": rel_err_pct,
                "abs_error_pct": abs(rel_err_pct),
                "in_envelope": min(env) <= actual[m] <= max(env),
                "envelope_min_ns": min(env),
                "envelope_max_ns": max(env),
                "speedup_pred_vs_m4": preds["4"] / preds[m],
                "speedup_obs_vs_m4": actual["4"] / actual[m],
            }
        all_errs.extend(case_errs)

        num = np_cnt = ny_cnt = 0
        case_decidable = case_called = case_correct = 0
        pairs: dict[str, dict] = {}
        for a, b in combinations(m_keys, 2):
            sx = _sign(preds[a] - preds[b])
            sy = _sign(actual[a] - actual[b])
            num += sx * sy
            np_cnt += abs(sx)
            ny_cnt += abs(sy)
            obs_gap = abs(actual[a] / actual[b] - 1)
            pred_gap = abs(preds[a] / preds[b] - 1)
            obs_tie = max(tie_base, 2 * max(mad[a], mad[b]))
            decidable = stable and obs_gap > obs_tie
            pred_decides = pred_gap > tie_base
            match = (
                (preds[a] < preds[b]) == (actual[a] < actual[b])
                if (decidable and pred_decides)
                else None
            )
            if decidable:
                case_decidable += 1
                dir_decidable += 1
                if pred_decides:
                    case_called += 1
                    dir_called += 1
                if match:
                    case_correct += 1
                    dir_correct += 1
            pairs[f"{a}_vs_{b}"] = {
                "obs_gap_pct": obs_gap * 100,
                "pred_gap_pct": pred_gap * 100,
                "obs_tie_pct": obs_tie * 100,
                "decidable": decidable,
                "pred_decides": pred_decides,
                "match": match,
            }

        per_case[case] = {
            "stable": stable,
            "mape_pct": mean(case_errs),
            "status": status,
            "per_scenario_winner": per_sc_winners,
            "consensus_choice": consensus_choice,
            "consensus_regret_pct": consensus_regret_pct,
            "screening_set": screening_set,
            "screening_size": len(screening_set),
            "screening_regrets_pct": screening_regrets,
            "screening_min_regret_pct": screen_min_regret,
            "screening_max_regret_pct": screen_max_regret,
            "tau_b": _ratio(num, sqrt(np_cnt * ny_cnt)),
            "direction_correct": case_correct,
            "direction_called": case_called,
            "direction_decidable": case_decidable,
            "observed_best_m": min(actual, key=actual.get),
            "points": points,
            "pairs": pairs,
        }

    return {
        "overall_mape_pct": mean(all_errs),
        "direction_correct": dir_correct,
        "direction_called": dir_called,
        "direction_decidable": dir_decidable,
        "direction_accuracy_pct": (100.0 * dir_correct / dir_decidable) if dir_decidable else None,
        "direction_accuracy_called_pct": (100.0 * dir_correct / dir_called) if dir_called else None,
        "max_screening_regret_pct": max_screen_regret,
        "max_consensus_regret_pct": max_consensus_regret,
        "envelope_coverage": sum(
            pt["in_envelope"] for c in per_case.values() for pt in c["points"].values()
        )
        / (len(per_case) * len(m_keys)),
        "cases": per_case,
    }


def compare_loads(doc: dict, summarized: dict[str, tuple[dict[str, float], dict[str, float]]]) -> dict:
    """Compare measured v2_graded vs v2_extreme timings (identical frozen CTA counts)."""
    graded_y, graded_mad = summarized["v2_graded"]
    extreme_y, extreme_mad = summarized["v2_extreme"]
    by_m: dict[str, dict] = {}
    for m in map(str, MAPPINGS):
        g_fc = doc["data"]["forecasts"]["v2_graded"]["central"][m]
        e_fc = doc["data"]["forecasts"]["v2_extreme"]["central"][m]
        delta_ns = extreme_y[m] - graded_y[m]
        by_m[m] = {
            "graded_groups": g_fc["groups"],
            "extreme_groups": e_fc["groups"],
            "graded_pred_ns": g_fc["subcore_des_ns"],
            "extreme_pred_ns": e_fc["subcore_des_ns"],
            "graded_median_ns": graded_y[m],
            "extreme_median_ns": extreme_y[m],
            "graded_mad_pct": graded_mad[m] * 100,
            "extreme_mad_pct": extreme_mad[m] * 100,
            "delta_extreme_minus_graded_ns": delta_ns,
            "delta_pct_vs_graded": (delta_ns / graded_y[m]) * 100,
        }
    return by_m


def score_observed(doc: dict, raw: dict) -> dict:
    """Score archived raw observations via canonical ``v2_shapes_study.score`` and baselines."""
    verify_locked_sources(doc)
    if raw.get("forecast") != doc["sha256"]:
        raise ValueError(f"forecast digest mismatch: {raw.get('forecast')} != {doc['sha256']}")
    if raw.get("cpu_reference") != "exact":
        raise ValueError("missing exact CPU reference verification")
    if raw.get("device") != doc["data"]["device"]:
        raise ValueError("device string mismatch between observed and frozen payload")
    if set(raw["samples_ns"]) != set(doc["data"]["loads"]):
        raise ValueError("observed load keys do not match frozen payload")

    summarized = summarize_samples(raw["samples_ns"])
    canonical = study_score(doc, summarized)
    models = {field: _assess_model(doc, summarized, field) for field in MODELS}
    return {
        "candidate_id": doc["data"]["candidate_id"],
        "forecast_sha256": doc["sha256"],
        "binary_sha256": raw["binary_sha256"],
        "device": raw["device"],
        "gpu_snapshot_before": raw.get("gpu_snapshot_before"),
        "gpu_snapshot_after": raw.get("gpu_snapshot_after"),
        "canonical_subcore_score": canonical,
        "models": models,
        "graded_vs_extreme": compare_loads(doc, summarized),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure or offline-score V2-new-shapes blind holdout."
    )
    parser.add_argument(
        "--measure",
        type=Path,
        default=None,
        help="Path to compiled benchmark.cu executable matching frozen device string.",
    )
    parser.add_argument(
        "--score",
        action="store_true",
        help="Run offline scoring against archived v2_shapes_observed.json (default).",
    )
    parser.add_argument(
        "--observed",
        type=Path,
        default=OBSERVED_PATH,
        help="Path to observed JSON file (write target for --measure, read source for --score).",
    )
    args = parser.parse_args()

    doc = load_frozen()
    if args.measure is not None:
        raw = measure(args.measure)
        args.observed.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8", newline="\n")
        report = score_observed(doc, raw)
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        raw = json.loads(args.observed.read_text(encoding="utf-8"))
        report = score_observed(doc, raw)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
