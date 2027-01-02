"""Integration tests for the standalone v0.3A constrained DSE example."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

from infrarig.analysis.dse import export_dse_markdown, export_dse_svg

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_build_serving_dse_demo_report_and_exports():
    from examples.constrained_dse import build_serving_dse_demo

    report = build_serving_dse_demo(verify_simpy_sample=2)

    assert report["schema"] == 1
    assert isinstance(report["space_digest"], str) and len(report["space_digest"]) == 64
    assert report["evidence_mode"] == "workspace_des"

    # Strict JSON serializability with no NaN / Inf / Fraction leakage.
    encoded = json.dumps(report, sort_keys=True, allow_nan=False)
    assert json.loads(encoded)["schema"] == 1

    # SimPy dual-backend parity check when simpy is installed.
    parity = report["simpy_parity"]
    if importlib.util.find_spec("simpy") is not None:
        assert parity["status"] == "passed"
        assert parity["checked"] == 2
        assert parity["mismatches"] == []
    else:
        assert parity["status"] == "skipped_missing_simpy"

    # Non-empty Pareto fronts, unanimous exclusions, and Top-K shortlist.
    pareto = report["pareto_by_scenario"]
    assert {"no_spill", "moderate_spill", "heavy_spill"} <= set(pareto.keys())
    for sid, pf in pareto.items():
        assert pf["front_ids"], f"expected non-empty Pareto front for {sid}"

    assert report["unanimous_exclusions"], "expected at least one unanimously excluded candidate"
    shortlist = report["shortlist"]
    assert shortlist["shortlist_ids"]
    assert shortlist["budget_k"] == 2
    assert shortlist["reduction_ratio"] > 0.0

    # Cost accounting exercises static pruning, Stage-1 coarse pruning, and memoization.
    cost = report["cost_accounting"]
    assert cost["static_pruned"] >= 1
    assert cost["coarse_pruned"] >= 1
    assert cost["cache_hits"] >= 0
    assert cost["exact_runs"] >= 1

    # 1D reversal scan uncovers at least one ranking reversal or feasibility cliff.
    rev_scans = report["reversal_boundaries"]
    assert rev_scans
    total_crossings = sum(
        len(s.get("ranking_reversals", ())) + len(s.get("feasibility_cliffs", ()))
        for s in rev_scans
    )
    assert total_crossings >= 1, "expected at least 1 reversal or feasibility cliff"

    # Bottleneck shift attribution populated across candidates / regimes.
    assert report["bottleneck_shifts"]

    # L1 Markdown and SVG exports.
    md = export_dse_markdown(report)
    assert "# " in md
    assert "## Pareto Frontier" in md
    assert "## Unanimous Exclusions" in md
    assert "## Consensus & Shortlist" in md
    assert "## Cost Accounting" in md

    svg_pareto = export_dse_svg(
        report,
        x_objective="makespan_ms",
        y_objective="throughput_rps",
        mode="pareto",
    )
    assert "<svg" in svg_pareto and "</svg>" in svg_pareto

    svg_boundary = export_dse_svg(report, mode="boundary1d")
    assert "<svg" in svg_boundary and "</svg>" in svg_boundary


def test_constrained_dse_example_cli_smoke(tmp_path: Path):
    json_path = tmp_path / "dse_report.json"
    svg_path = tmp_path / "dse_pareto.svg"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "examples.constrained_dse",
            "--save-json",
            str(json_path),
            "--save-svg",
            str(svg_path),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "## Pareto Frontier" in proc.stdout
    assert "## Cost Accounting" in proc.stdout

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["schema"] == 1
    assert saved["shortlist"]["shortlist_ids"]

    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text and "</svg>" in svg_text
