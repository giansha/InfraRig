"""Immutable post-reveal scorer for the v0.3B live RTX 5090 D cross-model migration study.

Mathematical Model:
    Preserves byte-for-byte immutability of all four pre-reveal frozen artifacts
    committed at ``0dd5ac6`` (``v03b_migration_study.py``, ``V03B_MIGRATION_PROTOCOL.md``,
    ``data/v03b_migration_modelA_baseline.json``, and ``v03b_migration_frozen.json``)
    by invoking ``v03b_migration_study``'s frozen calibration, simulation, and
    verification functions verbatim while reading ``variant_envelopes`` from the
    frozen ``sensitivity_report`` for zero-shot coverage diagnostics.

    Evaluates all four pre-registered exit gates from ``V03B_MIGRATION_PROTOCOL.md``:
    - Gate 1 (VRAM Capacity & Overflow): ``8/8`` binary feasibility accuracy and
      ``<= 5.0%`` feasible VRAM MAPE.
    - Gate 2 (Migration Audit & No-Prior Envelope Coverage): drop-in
      ``safe -> overflow``, ``quant_or_backend_changed`` on all 3 Q4_K_M GEMM roles,
      ``dense_ffn`` ranked #1 in ``prioritized_bench_plan``, live probe ``prompt_ms``
      and ``decode_ms`` inside the frozen physical envelope, and
      ``evaluate_hypotheses(rel_tol=0.25)["all_falsified"] == False``.
    - Gate 3 (Shortlist Regret & Config Ranking): ``K=2`` shortlist Regret
      ``<= 5.0%`` on primary ``makespan_ms`` and secondary ``mean_tpot_ms``, plus
      decidable (``> 3%``) ``makespan_ms`` pairwise accuracy ``>= 80.0%``.
    - Gate 4 (Post-1-Probe Accuracy & Integrity): post-1-probe 6-config
      ``makespan_ms`` MAPE ``<= 15.0%`` and ``mean_tpot_ms`` MAPE ``<= 15.0%``,
      ``0`` high-severity unintended ``model_diff`` flags, ``SimPyScheduler`` parity
      ``passed``, ``0`` prompt-cache leaks, and cross-block rel MAD ``<= 10.0%``.

Reference(s):
    - ``experiments/qwen/V03B_MIGRATION_PROTOCOL.md``
    - ``experiments/qwen/v03b_migration_study.py`` (unmodified since freeze ``0dd5ac6``)
    - ``experiments/qwen/v03b_migration_frozen.json`` (SHA-256 ``d23b30b6...``)

Applicability:
    Pure-CPU offline scoring of live RTX 5090 D probe, VRAM, and randomized-block
    reveal datasets via:
        python -m experiments.qwen.v03b_migration_score [--export-dir DIR]

Simplifications & Omissions:
    - Mirrors ``v03b_migration_study.score_study()`` logic verbatim, changing only
      the diagnostic lookup key ``sensitivity_report["variant_envelopes"]`` so the
      frozen script's SHA-256 hash remains strictly untouched.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    evaluate_hypotheses,
    export_research_markdown,
    export_research_svg,
)
from infrarig.analysis.uncertainty import (
    export_uncertainty_markdown,
    export_uncertainty_svg,
)
from infrarig.library.runner import replay_with_artifacts

from . import v03b_migration_study as m


def verify_frozen_hashes_fast() -> dict[str, Any]:
    """Verify frozen envelope SHA-256 and all frozen static source hashes without full rebuild."""
    frozen = json.loads(m.FROZEN_PATH.read_text(encoding="utf-8"))
    expected_env_sha = frozen["frozen_envelope_sha256"]
    actual_env_sha = sha256(m._canonical_without_envelope(frozen).encode("utf-8")).hexdigest()
    if actual_env_sha != expected_env_sha:
        raise AssertionError(
            f"frozen_envelope_sha256 mismatch: expected {expected_env_sha}, got {actual_env_sha}"
        )
    cur_sources = m._source_hashes()
    for rel, exp_sha in frozen["sources"].items():
        if cur_sources.get(rel) != exp_sha:
            raise AssertionError(
                f"Frozen source {rel} changed: expected {exp_sha}, got {cur_sources.get(rel)}"
            )
    return {
        "verified": True,
        "frozen_envelope_sha256": expected_env_sha,
        "sources_checked": len(frozen["sources"]),
    }


def score_migration_reveal(
    *,
    probe_obs_path: Path = m.DEFAULT_PROBE_OBS_PATH,
    reveal_obs_path: Path = m.DEFAULT_REVEAL_OBS_PATH,
    vram_obs_path: Path = m.DEFAULT_VRAM_OBS_PATH,
    export_dir: Path | None = None,
) -> dict[str, Any]:
    """Score live RTX 5090 D observations against the immutable frozen migration forecast."""
    integrity = verify_frozen_hashes_fast()
    frozen = json.loads(m.FROZEN_PATH.read_text(encoding="utf-8"))
    vram_preds = frozen["vram_predictions"]
    vram_obs = json.loads(vram_obs_path.read_text(encoding="utf-8"))
    probe_rows = [
        json.loads(line)
        for line in probe_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    reveal_rows = [
        json.loads(line)
        for line in reveal_obs_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # --- Gate 1: VRAM classification & feasible VRAM MAPE ---
    vram_checks: dict[str, dict[str, Any]] = {}
    class_correct = 0
    feasible_apes: list[float] = []
    for cfg in m.CANDIDATE_CONFIGS:
        vid = cfg["variant_id"]
        pred = vram_preds[vid]
        obs = vram_obs[vid]
        pred_overflow = bool(pred["exceeds_capacity"])
        obs_overflow = bool(obs["overflow_or_failed"])
        match = pred_overflow == obs_overflow
        if match:
            class_correct += 1
        ape_pct: float | None = None
        if not pred_overflow and not obs_overflow and obs.get("vram_loaded_mib"):
            ape_pct = (
                100.0
                * abs(float(pred["total_required_mib"]) - float(obs["vram_loaded_mib"]))
                / float(obs["vram_loaded_mib"])
            )
            feasible_apes.append(ape_pct)
        vram_checks[vid] = {
            "pred_mib": pred["total_required_mib"],
            "pred_regime": pred["regime"],
            "pred_overflow": pred_overflow,
            "obs_mib": obs.get("vram_loaded_mib"),
            "obs_overflow": obs_overflow,
            "obs_note": obs.get("note", ""),
            "class_match": match,
            "ape_pct": round(ape_pct, 2) if ape_pct is not None else None,
        }
    vram_mape_pct = round(sum(feasible_apes) / len(feasible_apes), 2) if feasible_apes else 999.0
    gate1_pass = (class_correct == len(m.CANDIDATE_CONFIGS)) and (vram_mape_pct <= m.MAX_VRAM_MAPE_PCT)

    # --- Gate 2: Migration Audit + No-Prior Envelope Coverage + Probe Hypothesis Discrimination ---
    top_probe_id = frozen["top_probe_id"]
    top_probe_env = frozen["uncertainty_sensitivity"]["probe_envelopes"][top_probe_id]
    probe_prompt_ms = float(median([float(r["prompt_ms"]) for r in probe_rows]))
    probe_decode_ms = float(median([float(r["predicted_ms"]) for r in probe_rows]))
    probe_tpot_ms = probe_decode_ms / max(1, m.OUTPUT_TOKENS_EACH - 1)
    probe_cache_leaks = sum(1 for r in probe_rows if int(r.get("cache_n") or 0) != 0)

    prompt_in_env = top_probe_env["prompt_ms"]["min"] <= probe_prompt_ms <= top_probe_env["prompt_ms"]["max"]
    decode_in_env = top_probe_env["decode_ms"]["min"] <= probe_decode_ms <= top_probe_env["decode_ms"]["max"]

    hyp_specs = [
        HypothesisSpec(
            hypothesis_id=h["hypothesis_id"],
            description=h["label"],
            assumptions=(
                f"q4km_prefill_mfu_bps={h['q4km_prefill_mfu_bps']}",
                f"q4km_decode_mbu_bps={h['q4km_decode_mbu_bps']}",
                f"kv_attn_mbu_bps={h['kv_attn_mbu_bps']}",
            ),
            predicted_decision="b_c32k_q8_p2",
        )
        for h in m.HYPOTHESIS_REGIMES
    ]
    anchor_preds = {
        hid: {
            "prompt_ms": float(pmap[top_probe_id]["prompt_ms"]),
            "decode_ms": float(pmap[top_probe_id]["decode_ms"]),
        }
        for hid, pmap in frozen["probe_predictions_full"].items()
    }
    obs_anchors = [
        ObservationAnchor("prompt_ms", "prompt_ms", probe_prompt_ms, rel_tol=m.PROBE_REL_TOL, unit="ms"),
        ObservationAnchor("decode_ms", "decode_ms", probe_decode_ms, rel_tol=m.PROBE_REL_TOL, unit="ms"),
    ]
    hyp_eval = evaluate_hypotheses(hyp_specs, anchor_preds, obs_anchors)

    mig_audit = frozen["migration_audit_dropin"]
    cov_by_role = {row["role"]: row["tier"] for row in mig_audit["operator_coverage"]}
    audit_ok = (
        mig_audit["memory_comparison"]["regime_transition"] == "safe -> overflow"
        and cov_by_role.get("dense_ffn") == "quant_or_backend_changed"
        and cov_by_role.get("full_proj") == "quant_or_backend_changed"
        and cov_by_role.get("lm_head") == "quant_or_backend_changed"
        and mig_audit["prioritized_bench_plan"][0]["role"] == "dense_ffn"
    )
    gate2_pass = audit_ok and prompt_in_env and decode_in_env and (not hyp_eval["all_falsified"])

    # --- Post-1-Probe Closed-Form Calibration (Zero Fit to Held-Out Matrix) ---
    cal_params = m.calibrate_from_single_probe(
        probe_prompt_ms, probe_decode_ms, frozen["top_probe_roofline_decomp"]
    )
    cal_scen = {"name": "post_1_probe", **cal_params}
    extract_metrics = m._extract_metrics_factory(vram_preds)

    feasible_ids = [
        c["variant_id"] for c in m.CANDIDATE_CONFIGS if not vram_preds[c["variant_id"]]["exceeds_capacity"]
    ]
    post_probe_preds: dict[str, dict[str, float]] = {}
    for vid in feasible_ids:
        cfg = m.CANDIDATE_MAP[vid]
        model = m.build_model_b_workspace(cfg, cal_scen).compile()
        art = replay_with_artifacts(model)
        objs, _ = extract_metrics(art, {"variant_id": vid}, cal_scen)
        post_probe_preds[vid] = {k: round(float(v), 4) for k, v in objs.items()}

    # --- Aggregate Held-Out Reveal Observations ---
    by_vid: dict[str, list[dict[str, Any]]] = {vid: [] for vid in feasible_ids}
    reveal_cache_leaks = 0
    total_reveal_reqs = 0
    for row in reveal_rows:
        vid = row["variant_id"]
        if vid in by_vid:
            by_vid[vid].append(row)
        for req in row.get("requests", []):
            total_reveal_reqs += 1
            if int(req.get("cache_n") or 0) != 0:
                reveal_cache_leaks += 1

    obs_summary: dict[str, dict[str, Any]] = {}
    for vid in feasible_ids:
        rows = by_vid[vid]
        makespans = [float(r["makespan_ms"]) for r in rows]
        tpots = [float(r["mean_tpot_ms"]) for r in rows]
        ttfts = [float(r["mean_ttft_ms"]) for r in rows]
        obs_summary[vid] = {
            "n_rounds": len(rows),
            "makespan_ms": round(float(median(makespans)), 3),
            "makespan_rel_mad_pct": round(m._rel_mad_pct(makespans), 3),
            "mean_tpot_ms": round(float(median(tpots)), 3),
            "tpot_rel_mad_pct": round(m._rel_mad_pct(tpots), 3),
            "mean_ttft_ms": round(float(median(ttfts)), 3),
        }

    # --- Gate 3: Shortlist Regret & Pairwise Ranking ---
    obs_makespan = {vid: obs_summary[vid]["makespan_ms"] for vid in feasible_ids}
    obs_tpot = {vid: obs_summary[vid]["mean_tpot_ms"] for vid in feasible_ids}
    pred_makespan = {vid: post_probe_preds[vid]["makespan_ms"] for vid in feasible_ids}
    pred_tpot = {vid: post_probe_preds[vid]["mean_tpot_ms"] for vid in feasible_ids}

    ms_shortlist = frozen["study_report"]["shortlist"]["shortlist_ids"]
    tpot_shortlist = frozen["secondary_shortlists"]["mean_tpot_ms"]["shortlist_ids"]

    best_obs_ms = min(obs_makespan.values())
    best_sl_ms = min(obs_makespan[vid] for vid in ms_shortlist if vid in obs_makespan)
    ms_regret_pct = round(100.0 * (best_sl_ms - best_obs_ms) / best_obs_ms, 3)

    best_obs_tpot = min(obs_tpot.values())
    best_sl_tpot = min(obs_tpot[vid] for vid in tpot_shortlist if vid in obs_tpot)
    tpot_regret_pct = round(100.0 * (best_sl_tpot - best_obs_tpot) / best_obs_tpot, 3)

    pairwise_ms = m._pairwise_accuracy(obs_makespan, pred_makespan)
    pairwise_tpot = m._pairwise_accuracy(obs_tpot, pred_tpot)
    gate3_pass = (
        ms_regret_pct <= m.MAX_REGRET_PCT
        and tpot_regret_pct <= m.MAX_REGRET_PCT
        and pairwise_ms["accuracy_pct"] >= m.MIN_PAIRWISE_ACC_PCT
    )

    # --- Gate 4: Post-1-Probe Quantitative MAPE & Structural/Execution Integrity ---
    ms_apes = {
        vid: round(100.0 * abs(pred_makespan[vid] - obs_makespan[vid]) / obs_makespan[vid], 2)
        for vid in feasible_ids
    }
    tpot_apes = {
        vid: round(100.0 * abs(pred_tpot[vid] - obs_tpot[vid]) / obs_tpot[vid], 2)
        for vid in feasible_ids
    }
    ms_mape_pct = round(sum(ms_apes.values()) / len(ms_apes), 2)
    tpot_mape_pct = round(sum(tpot_apes.values()) / len(tpot_apes), 2)
    max_mad_pct = round(
        max(
            max(obs_summary[v]["makespan_rel_mad_pct"], obs_summary[v]["tpot_rel_mad_pct"])
            for v in feasible_ids
        ),
        3,
    )
    high_diff_flags = [
        f
        for diff in frozen["study_report"]["model_diffs"].values()
        for f in diff.get("risk_flags", [])
        if f.get("severity") == "high"
        and f.get("code") in ("duplicated_shared_resource", "input_workload_changed", "dropped_control_edge")
    ]
    simpy_status = frozen["study_report"]["simpy_parity"]["status"]
    gate4_pass = (
        ms_mape_pct <= m.MAX_POST_PROBE_MAPE_PCT
        and tpot_mape_pct <= m.MAX_POST_PROBE_MAPE_PCT
        and len(high_diff_flags) == 0
        and simpy_status == "passed"
        and probe_cache_leaks == 0
        and reveal_cache_leaks == 0
        and max_mad_pct <= m.MAX_MAD_PCT
    )

    # Zero-shot envelope coverage on held-out feasible makespan & tpot (diagnostic context).
    sens_envs = frozen["uncertainty_sensitivity"]["sensitivity_report"]["variant_envelopes"]
    zs_ms_covered = sum(
        1
        for vid in feasible_ids
        if sens_envs[vid]["objectives"]["makespan_ms"]["min"]
        <= obs_makespan[vid]
        <= sens_envs[vid]["objectives"]["makespan_ms"]["max"]
    )
    zs_tpot_covered = sum(
        1
        for vid in feasible_ids
        if sens_envs[vid]["objectives"]["mean_tpot_ms"]["min"]
        <= obs_tpot[vid]
        <= sens_envs[vid]["objectives"]["mean_tpot_ms"]["max"]
    )

    score = {
        "schema": 1,
        "study_id": m.STUDY_ID,
        "integrity": integrity,
        "frozen_envelope_sha256": frozen["frozen_envelope_sha256"],
        "n_probe_rounds": len(probe_rows),
        "n_reveal_rounds": len(reveal_rows),
        "n_reveal_requests": total_reveal_reqs,
        "gates": {
            "gate1_vram_capacity": {
                "pass": gate1_pass,
                "class_correct": class_correct,
                "class_total": len(m.CANDIDATE_CONFIGS),
                "feasible_vram_mape_pct": vram_mape_pct,
                "checks": vram_checks,
            },
            "gate2_audit_and_probe": {
                "pass": gate2_pass,
                "audit_ok": audit_ok,
                "top_probe_id": top_probe_id,
                "probe_obs": {
                    "prompt_ms": round(probe_prompt_ms, 3),
                    "decode_ms": round(probe_decode_ms, 3),
                    "tpot_ms": round(probe_tpot_ms, 3),
                    "cache_leaks": probe_cache_leaks,
                },
                "probe_envelope": top_probe_env,
                "prompt_in_envelope": prompt_in_env,
                "decode_in_envelope": decode_in_env,
                "hypothesis_evaluation": hyp_eval,
            },
            "gate3_shortlist_and_ranking": {
                "pass": gate3_pass,
                "makespan_shortlist": ms_shortlist,
                "makespan_regret_pct": ms_regret_pct,
                "tpot_shortlist": tpot_shortlist,
                "tpot_regret_pct": tpot_regret_pct,
                "pairwise_makespan": pairwise_ms,
                "pairwise_tpot": pairwise_tpot,
            },
            "gate4_post_probe_accuracy_and_integrity": {
                "pass": gate4_pass,
                "calibrated_params": cal_params,
                "makespan_mape_pct": ms_mape_pct,
                "tpot_mape_pct": tpot_mape_pct,
                "makespan_ape_by_variant": ms_apes,
                "tpot_ape_by_variant": tpot_apes,
                "max_rel_mad_pct": max_mad_pct,
                "probe_cache_leaks": probe_cache_leaks,
                "reveal_cache_leaks": reveal_cache_leaks,
                "high_diff_flags": len(high_diff_flags),
                "simpy_parity": simpy_status,
            },
        },
        "zero_shot_envelope_coverage": {
            "makespan_covered": zs_ms_covered,
            "tpot_covered": zs_tpot_covered,
            "feasible_total": len(feasible_ids),
        },
        "observed_summary": obs_summary,
        "post_probe_predictions": post_probe_preds,
        "gates_passed": sum(1 for g in (gate1_pass, gate2_pass, gate3_pass, gate4_pass) if g),
        "gates_total": 4,
    }

    if export_dir is not None:
        export_dir.mkdir(parents=True, exist_ok=True)
        (export_dir / "v03b_migration_score.json").write_text(
            json.dumps(score, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_report.md").write_text(
            export_research_markdown(frozen["study_report"]),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_pareto.svg").write_text(
            export_research_svg(
                frozen["study_report"],
                x_objective="makespan_ms",
                y_objective="mean_tpot_ms",
                mode="pareto",
            ),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_sensitivity.md").write_text(
            export_uncertainty_markdown(frozen["uncertainty_sensitivity"]["sensitivity_report"]),
            encoding="utf-8",
        )
        (export_dir / "v03b_migration_sensitivity.svg").write_text(
            export_uncertainty_svg(
                frozen["uncertainty_sensitivity"]["sensitivity_report"],
                factor_name="q4km_decode_mbu_bps",
                objective_name="makespan_ms",
            ),
            encoding="utf-8",
        )
    json.dumps(score, sort_keys=True, allow_nan=False)
    return score


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Score the immutable v0.3B live RTX 5090 D cross-model migration study."
    )
    parser.add_argument("--export-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    score = score_migration_reveal(export_dir=args.export_dir)
    print(json.dumps(score, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
