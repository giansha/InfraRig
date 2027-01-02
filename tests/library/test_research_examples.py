"""Smoke tests for the standalone v0.3B flagship examples."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from examples import llm_migration_study, multi_opt_comparison

_HAS_SIMPY = importlib.util.find_spec("simpy") is not None


def _strict_json_load(path: Path) -> dict:
    def _reject_const(token: str) -> None:
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_const)


def test_llm_migration_study_run_and_exports(tmp_path: Path, capsys) -> None:
    report = llm_migration_study.run_study(verify_simpy_sample=2)
    assert report["schema"] == 1
    assert report["study_kind"] == "migration"
    assert report["review_checklist"]
    assert report["checklist_passed"] is True
    assert report["migration_audit"]["coverage_summary"]["unseen_operator_family"] >= 1
    assert report["migration_audit"]["coverage_summary"]["exact_calibrated"] >= 1
    assert report["migration_audit"]["memory_comparison"]["regime_transition"] == "safe -> overflow"
    assert report["reversal_boundaries"]
    if _HAS_SIMPY:
        assert report["simpy_parity"]["status"] == "passed"
    json.dumps(report, sort_keys=True, allow_nan=False)

    rc = llm_migration_study.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "InfraRig v0.3B LLM Migration Study" in stdout

    json_path = tmp_path / "llm_migration_study.json"
    md_path = tmp_path / "llm_migration_study.md"
    pareto_svg = tmp_path / "llm_migration_study_pareto.svg"
    tradeoff_svg = tmp_path / "llm_migration_study_tradeoff.svg"
    for p in (json_path, md_path, pareto_svg, tradeoff_svg):
        assert p.is_file() and p.stat().st_size > 0

    loaded = _strict_json_load(json_path)
    assert loaded["schema"] == 1
    assert isinstance(loaded["study_digest"], str) and len(loaded["study_digest"]) == 64
    assert loaded["artifacts_sha256"] == report["artifacts_sha256"]
    assert loaded["shortlist"]["shortlist_ids"] == report["shortlist"]["shortlist_ids"]
    assert "# InfraRig Research Review Report" in md_path.read_text(encoding="utf-8")
    assert "<svg" in pareto_svg.read_text(encoding="utf-8")
    assert "<svg" in tradeoff_svg.read_text(encoding="utf-8")


def test_multi_opt_comparison_run_and_exports(tmp_path: Path, capsys) -> None:
    report = multi_opt_comparison.run_study(verify_simpy_sample=2)
    assert report["schema"] == 1
    assert report["study_kind"] == "optimization_comparison"
    assert len(report["variants"]) == 4
    assert report["review_checklist"]
    assert report["checklist_passed"] is True
    assert report["review_checklist"]["workload_parity"]["status"] == "passed"
    assert report["review_checklist"]["resource_integrity"]["status"] == "passed"
    for diff in report["model_diffs"].values():
        assert diff["inputs_changed"] is False
        assert not any(f["code"] == "input_workload_changed" for f in diff["risk_flags"])
        assert not any(f["code"] == "duplicated_shared_resource" for f in diff["risk_flags"])
    assert report["probe_plan"]["ranked_probes"]
    assert report["metadata"]["pre_probe_voi_plan"]["ranked_probes"]
    if _HAS_SIMPY:
        assert report["simpy_parity"]["status"] == "passed"
    json.dumps(report, sort_keys=True, allow_nan=False)

    rc = multi_opt_comparison.main(["--out-dir", str(tmp_path)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "InfraRig v0.3B Multi-Optimization Study" in stdout

    json_path = tmp_path / "multi_opt_comparison.json"
    md_path = tmp_path / "multi_opt_comparison.md"
    svg_path = tmp_path / "multi_opt_comparison_tradeoff.svg"
    for p in (json_path, md_path, svg_path):
        assert p.is_file() and p.stat().st_size > 0

    loaded = _strict_json_load(json_path)
    assert loaded["schema"] == 1
    assert isinstance(loaded["study_digest"], str) and len(loaded["study_digest"]) == 64
    assert loaded["artifacts_sha256"] == report["artifacts_sha256"]
    assert loaded["shortlist"]["shortlist_ids"] == report["shortlist"]["shortlist_ids"]
    assert "# InfraRig Research Review Report" in md_path.read_text(encoding="utf-8")
    assert "<svg" in svg_path.read_text(encoding="utf-8")
