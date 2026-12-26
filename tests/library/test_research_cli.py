"""End-to-end tests for the ``python -m infrarig.research`` machine-readable CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from infrarig.analysis.dse import EvaluationRecord, ObjectiveSpec
from infrarig.analysis.research import build_research_report

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "infrarig.research", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def _strict_loads(text: str) -> dict:
    def _reject(token: str):
        raise ValueError(f"non-finite JSON constant: {token}")

    return json.loads(text, parse_constant=_reject)


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _dense_hf_config(hidden_size: int = 512, num_layers: int = 4) -> dict:
    return {
        "model_type": "llama",
        "hidden_size": hidden_size,
        "intermediate_size": hidden_size * 4,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": hidden_size // 8,
        "vocab_size": 4096,
    }


def _hybrid_moe_hf_config() -> dict:
    return {
        "model_type": "qwen3_5_moe",
        "hidden_size": 512,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "vocab_size": 4096,
        "num_experts": 16,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 256,
        "shared_expert_intermediate_size": 256,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_num_key_heads": 4,
        "linear_num_value_heads": 8,
        "linear_key_head_dim": 64,
        "linear_value_head_dim": 64,
        "linear_conv_kernel_dim": 4,
    }


def _gpu_device_dict(compute: int = 1000, memory: int = 1000, memory_bytes: int = 16 * 1024**3) -> dict:
    return {
        "arch_family": "gpu",
        "compute": compute,
        "memory": memory,
        "memory_bytes": memory_bytes,
        "compute_rates": {"bf16": compute, "fp8": compute * 2, "nvfp4": compute * 4},
    }


def test_cli_diff_json_and_markdown(tmp_path: Path):
    base = {
        "schema": 1,
        "resources": {"gpu/mem": {"kind": "pool", "unit": "bytes", "capacity": 100}},
        "components": {
            "a": {"type": "worker", "scope": "gpu", "params": {}, "bind": {"mem": "gpu/mem"}},
            "b": {"type": "worker", "scope": "gpu", "params": {}, "bind": {"mem": "gpu/mem"}},
        },
        "links": [["a.out", "b.in", 0]],
        "inputs": [{"at": 0, "to": "a.in", "payload": {"id": 1}}],
        "costs": {},
        "snapshots": [],
        "metadata": {},
    }
    target = {
        "schema": 1,
        "resources": {
            "gpu/mem": {"kind": "pool", "unit": "bytes", "capacity": 100},
            "gpu/mem_dup": {"kind": "pool", "unit": "bytes", "capacity": 100},
        },
        "components": {
            "a": {"type": "worker", "scope": "gpu", "params": {}, "bind": {"mem": "gpu/mem"}},
            "b": {"type": "worker", "scope": "gpu", "params": {}, "bind": {"mem": "gpu/mem_dup"}},
        },
        "links": [["a.out", "b.in", 0]],
        "inputs": [
            {"at": 0, "to": "a.in", "payload": {"id": 1}},
            {"at": 10, "to": "a.in", "payload": {"id": 2}},
        ],
        "costs": {},
        "snapshots": [],
        "metadata": {},
    }
    base_path = _write_json(tmp_path / "base.json", base)
    target_path = _write_json(tmp_path / "target.json", target)

    proc_json = _run_cli(
        "diff", str(base_path), str(target_path), "--base-label", "v0", "--target-label", "v1"
    )
    assert proc_json.returncode == 0, proc_json.stderr
    diff = _strict_loads(proc_json.stdout)
    assert diff["schema"] == 1
    assert diff["base_label"] == "v0"
    assert diff["target_label"] == "v1"
    assert diff["identical"] is False
    codes = {flag["code"] for flag in diff["risk_flags"]}
    assert "duplicated_shared_resource" in codes
    assert "input_workload_changed" in codes

    proc_md = _run_cli(
        "diff",
        str(base_path),
        str(target_path),
        "--base-label",
        "v0",
        "--target-label",
        "v1",
        "--format",
        "md",
    )
    assert proc_md.returncode == 0, proc_md.stderr
    assert "# Model Structural Diff" in proc_md.stdout
    assert "duplicated_shared_resource" in proc_md.stdout
    assert "input_workload_changed" in proc_md.stdout


def test_cli_migrate_audit_same_and_cross_device(tmp_path: Path):
    src_hf = _write_json(tmp_path / "source_hf.json", _dense_hf_config())
    tgt_hf = _write_json(tmp_path / "target_hf.json", _hybrid_moe_hf_config())
    dev_a = _write_json(tmp_path / "dev_a.json", _gpu_device_dict(compute=1000, memory=1000))
    dev_b = _write_json(
        tmp_path / "dev_b.json",
        {
            "arch_family": "npu",
            "cube": 1200,
            "vector": 300,
            "memory": 1200,
            "memory_bytes": 32 * 1024**3,
        },
    )

    same_json = _run_cli(
        "migrate-audit",
        "--source-hf",
        str(src_hf),
        "--target-hf",
        str(tgt_hf),
        "--device",
        str(dev_a),
        "--source-quant",
        "auto",
        "--target-quant",
        "nvfp4",
        "--kv-tokens",
        "4096",
    )
    assert same_json.returncode == 0, same_json.stderr
    audit_same = _strict_loads(same_json.stdout)
    assert audit_same["schema"] == 1
    assert audit_same["device_changed"] is False
    assert audit_same["hardware_id"] == "gpu_target"
    assert audit_same["coverage_summary"]["unseen_operator_family"] >= 1
    assert audit_same["risk_summary"]["high"] >= 1

    cross_json = _run_cli(
        "migrate-audit",
        "--source-hf",
        str(src_hf),
        "--target-hf",
        str(tgt_hf),
        "--source-device",
        str(dev_a),
        "--target-device",
        str(dev_b),
        "--source-name",
        "dense_src",
        "--target-name",
        "hybrid_tgt",
        "--source-quant",
        "bf16",
        "--target-quant",
        json.dumps({"weight": "nvfp4", "activation": "nvfp4", "kv_cache": "fp8"}),
        "--source-tp",
        "1",
        "--target-tp",
        "2",
        "--source-ep",
        "1",
        "--target-ep",
        "2",
        "--source-kv-tokens",
        "2048",
        "--target-kv-tokens",
        "8192",
    )
    assert cross_json.returncode == 0, cross_json.stderr
    audit_cross = _strict_loads(cross_json.stdout)
    assert audit_cross["schema"] == 1
    assert audit_cross["source_name"] == "dense_src"
    assert audit_cross["target_name"] == "hybrid_tgt"
    assert audit_cross["device_changed"] is True
    assert audit_cross["parallel_changed"] is True
    assert audit_cross["source_parallel"] == {"tp": 1, "ep": 1}
    assert audit_cross["target_parallel"] == {"tp": 2, "ep": 2}
    assert audit_cross["hardware_id"] == "npu_target"

    cross_md = _run_cli(
        "migrate-audit",
        "--source-hf",
        str(src_hf),
        "--target-hf",
        str(tgt_hf),
        "--source-device",
        str(dev_a),
        "--target-device",
        str(dev_b),
        "--target-quant",
        "nvfp4",
        "--format",
        "md",
    )
    assert cross_md.returncode == 0, cross_md.stderr
    assert "# Model Migration Audit" in cross_md.stdout
    assert "## Negative-Transfer Risks" in cross_md.stdout


def test_cli_probe_plan_with_and_without_observations(tmp_path: Path):
    spec = {
        "hypotheses": [
            {
                "hypothesis_id": "h1",
                "description": "Low overhead hypothesis",
                "prior_weight": 1.0,
                "predicted_decision": "opt_a",
            },
            {
                "hypothesis_id": "h2",
                "description": "High overhead hypothesis",
                "prior_weight": 1.0,
                "predicted_decision": "opt_b",
            },
            {
                "hypothesis_id": "h3",
                "description": "Already falsified hypothesis",
                "prior_weight": 1.0,
                "predicted_decision": "opt_c",
            },
        ],
        "observations": [
            {
                "anchor_id": "a1",
                "metric": "latency_ms",
                "observed_value": 100.0,
                "rel_tol": 0.1,
                "unit": "ms",
            }
        ],
        "anchor_predictions": {
            "h1": {"a1": 102.0},
            "h2": {"a1": 105.0},
            "h3": {"a1": 180.0},
        },
        "divergence_reports": {
            "h1": {"structural_delta_ns": 0, "step_service_delta_ns": 500, "exposed_wait_delta_ns": 0}
        },
        "probes": [
            {
                "probe_id": "p_weak",
                "description": "Weak separation probe",
                "cost": 2.0,
                "metrics": ["latency_ms"],
            },
            {
                "probe_id": "p_strong",
                "description": "Strong separation probe",
                "cost": 1.0,
                "metrics": ["latency_ms"],
            },
        ],
        "probe_predictions": {
            "h1": {"p_weak": {"latency_ms": 50.0}, "p_strong": {"latency_ms": 40.0}},
            "h2": {"p_weak": {"latency_ms": 52.0}, "p_strong": {"latency_ms": 120.0}},
            "h3": {"p_weak": {"latency_ms": 200.0}, "p_strong": {"latency_ms": 200.0}},
        },
        "decision_regret_span": 0.5,
        "decision_weight": 1.0,
        "noise_floor": 0.03,
    }
    spec_path = _write_json(tmp_path / "probe_spec.json", spec)

    proc_json = _run_cli("probe-plan", str(spec_path))
    assert proc_json.returncode == 0, proc_json.stderr
    out = _strict_loads(proc_json.stdout)
    assert out["schema"] == 1
    assert out["hypothesis_evaluation"]["falsified_hypothesis_ids"] == ["h3"]
    assert out["hypothesis_evaluation"]["live_hypothesis_ids"] == ["h1", "h2"]
    assert out["probe_plan"]["top_probe_id"] == "p_strong"
    assert [p["probe_id"] for p in out["probe_plan"]["ranked_probes"]] == ["p_strong", "p_weak"]

    proc_md = _run_cli("probe-plan", str(spec_path), "--format", "md")
    assert proc_md.returncode == 0, proc_md.stderr
    assert "# Discriminating Probe Plan" in proc_md.stdout
    assert "p_strong" in proc_md.stdout

    # Without observations section, hypothesis_evaluation is null.
    spec_no_obs = {k: v for k, v in spec.items() if k not in ("observations", "anchor_predictions", "divergence_reports")}
    no_obs_path = _write_json(tmp_path / "probe_no_obs.json", spec_no_obs)
    proc_no_obs = _run_cli("probe-plan", str(no_obs_path))
    assert proc_no_obs.returncode == 0, proc_no_obs.stderr
    out_no_obs = _strict_loads(proc_no_obs.stdout)
    assert out_no_obs["hypothesis_evaluation"] is None
    assert out_no_obs["probe_plan"]["live_hypothesis_ids"] == ["h1", "h2", "h3"]


def test_cli_render_report_md_svg_and_stdout(tmp_path: Path):
    objs = (
        ObjectiveSpec("ttft_ms", "lower", unit="ms", boundary="request"),
        ObjectiveSpec("goodput_rps", "higher", unit="rps", boundary="serving"),
    )
    recs = {
        "mixed": [
            EvaluationRecord(
                "base",
                "mixed",
                {},
                {"ttft_ms": 100.0, "goodput_rps": 10.0},
                {},
                "feasible",
            ),
            EvaluationRecord(
                "opt",
                "mixed",
                {},
                {"ttft_ms": 75.0, "goodput_rps": 14.0},
                {},
                "feasible",
            ),
        ]
    }
    report = build_research_report(
        baseline_id="base",
        objectives=objs,
        records_by_scenario=recs,
    )
    report_path = _write_json(tmp_path / "study_report.json", report)
    out_md = tmp_path / "out" / "review.md"
    out_svg = tmp_path / "out" / "tradeoff.svg"

    proc_files = _run_cli(
        "render-report",
        str(report_path),
        "--md",
        str(out_md),
        "--svg",
        str(out_svg),
        "--mode",
        "tradeoff",
    )
    assert proc_files.returncode == 0, proc_files.stderr
    md_text = out_md.read_text(encoding="utf-8")
    svg_text = out_svg.read_text(encoding="utf-8")
    assert "# InfraRig Research Review Report" in md_text
    assert "## 1. Summary & Review Gates" in md_text
    assert "<svg" in svg_text and "</svg>" in svg_text
    assert "Multi-Metric Relative Trade-Off" in svg_text

    # When neither --md nor --svg is given, Markdown is printed to stdout.
    proc_stdout = _run_cli("render-report", str(report_path))
    assert proc_stdout.returncode == 0, proc_stdout.stderr
    assert "# InfraRig Research Review Report" in proc_stdout.stdout


@pytest.mark.parametrize(
    "case",
    ["missing_device", "partial_device", "conflicting_device", "unknown_quant", "nan_spec"],
)
def test_cli_invalid_inputs_exit_nonzero(tmp_path: Path, case: str):
    src_hf = _write_json(tmp_path / "src.json", _dense_hf_config())
    tgt_hf = _write_json(tmp_path / "tgt.json", _hybrid_moe_hf_config())
    dev = _write_json(tmp_path / "dev.json", _gpu_device_dict())

    if case == "missing_device":
        proc = _run_cli("migrate-audit", "--source-hf", str(src_hf), "--target-hf", str(tgt_hf))
    elif case == "partial_device":
        proc = _run_cli(
            "migrate-audit",
            "--source-hf",
            str(src_hf),
            "--target-hf",
            str(tgt_hf),
            "--source-device",
            str(dev),
        )
    elif case == "conflicting_device":
        proc = _run_cli(
            "migrate-audit",
            "--source-hf",
            str(src_hf),
            "--target-hf",
            str(tgt_hf),
            "--device",
            str(dev),
            "--source-device",
            str(dev),
            "--target-device",
            str(dev),
        )
    elif case == "unknown_quant":
        proc = _run_cli(
            "migrate-audit",
            "--source-hf",
            str(src_hf),
            "--target-hf",
            str(tgt_hf),
            "--device",
            str(dev),
            "--target-quant",
            "foo_bar",
        )
    else:
        bad_spec = tmp_path / "nan_spec.json"
        bad_spec.write_text(
            '{"hypotheses": [], "probes": [], "probe_predictions": {}, "decision_weight": NaN}',
            encoding="utf-8",
        )
        proc = _run_cli("probe-plan", str(bad_spec))

    assert proc.returncode != 0
    assert proc.stderr.strip() != ""
