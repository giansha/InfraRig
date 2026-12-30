"""Machine-readable CLI for InfraRig v0.3B deterministic research workflows.

Subcommands:
    diff           Compute structural diff and 6-class risk audit for two Schema v1 models.
    migrate-audit  Audit cross-model/cross-hardware migration coverage, memory, and risks.
    probe-plan     Evaluate competing hypotheses and rank discriminating probes by VoI.
    render-report  Render a schema-1 research report as Markdown and/or pure SVG.
    headroom       Replay a Schema v1 Model JSON and compute overlap-aware critical-path headroom.
    whatif-report  Render a Schema v1 WhatIfLedger JSON as Markdown and/or pure SVG.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
    evaluate_hypotheses,
    export_research_markdown,
    export_research_svg,
    model_diff,
    plan_discriminating_probes,
)
from infrarig.analysis.whatif import (
    analyze_critical_path_headroom,
    export_whatif_markdown,
    export_whatif_svg,
)
from infrarig.assembly import Model
from infrarig.library.arch import ParallelSpec
from infrarig.library.research import (
    ModelProfile,
    audit_model_migration,
    device_from_dict,
    quant_policy_from_spec,
)
from infrarig.library.runner import replay_with_artifacts
from infrarig.library.whatif import extract_actor_stages

_EXPORT_MODES = ("pareto", "boundary1d", "phase2d", "tradeoff")
_WHATIF_SVG_MODES = ("headroom", "waterfall", "trajectory")
_OUTPUT_FORMATS = ("json", "md")


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"non-finite JSON constant {token!r} is not allowed")


def _load_json_text(text: str, label: str) -> Any:
    try:
        return json.loads(text, parse_constant=_reject_nonfinite_constant)
    except ValueError as exc:
        raise ValueError(f"invalid JSON in {label}: {exc}") from exc


def _load_json_object(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    raw = _load_json_text(path.read_text(encoding="utf-8"), f"{label} ({path})")
    if not isinstance(raw, dict):
        raise ValueError(f"{label} ({path}) must contain a JSON object, got {type(raw).__name__}")
    return raw


def _dump_json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True, allow_nan=False)


def _fmt_value(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object, got {type(value).__name__}")
    return value


def _require_list(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array, got {type(value).__name__}")
    return value


def _parse_quant_arg(raw: str, hf_config: Mapping[str, Any], label: str):
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"{label} must be non-empty")
    if stripped.startswith("{"):
        spec = _load_json_text(stripped, label)
        if not isinstance(spec, dict):
            raise ValueError(f"{label} JSON must be an object, got {type(spec).__name__}")
        return quant_policy_from_spec(spec, hf_config=hf_config)
    candidate_path = Path(stripped)
    if stripped.lower().endswith(".json") or candidate_path.is_file():
        spec = _load_json_object(candidate_path, label)
        return quant_policy_from_spec(spec, hf_config=hf_config)
    return quant_policy_from_spec(stripped, hf_config=hf_config)


def _parse_hypotheses(raw: Any) -> list[HypothesisSpec]:
    items = _require_list(raw, "spec.hypotheses")
    out: list[HypothesisSpec] = []
    for idx, entry in enumerate(items):
        obj = _require_mapping(entry, f"spec.hypotheses[{idx}]")
        if "hypothesis_id" not in obj:
            raise ValueError(f"spec.hypotheses[{idx}] is missing required field 'hypothesis_id'")
        assumptions_raw = obj.get("assumptions", ())
        if isinstance(assumptions_raw, str) or not isinstance(assumptions_raw, Sequence):
            raise ValueError(f"spec.hypotheses[{idx}].assumptions must be an array of strings")
        out.append(
            HypothesisSpec(
                hypothesis_id=obj["hypothesis_id"],
                description=obj.get("description", ""),
                prior_weight=obj.get("prior_weight", 1.0),
                assumptions=tuple(assumptions_raw),
                predicted_decision=obj.get("predicted_decision"),
            )
        )
    return out


def _parse_probes(raw: Any) -> list[ProbeCandidate]:
    items = _require_list(raw, "spec.probes")
    out: list[ProbeCandidate] = []
    for idx, entry in enumerate(items):
        obj = _require_mapping(entry, f"spec.probes[{idx}]")
        if "probe_id" not in obj:
            raise ValueError(f"spec.probes[{idx}] is missing required field 'probe_id'")
        metrics_raw = obj.get("metrics", ("primary",))
        if isinstance(metrics_raw, str) or not isinstance(metrics_raw, Sequence):
            raise ValueError(f"spec.probes[{idx}].metrics must be an array of strings")
        params_raw = obj.get("params", {})
        _require_mapping(params_raw, f"spec.probes[{idx}].params")
        out.append(
            ProbeCandidate(
                probe_id=obj["probe_id"],
                description=obj.get("description", ""),
                cost=obj.get("cost", 1.0),
                metrics=tuple(metrics_raw),
                params=dict(params_raw),
            )
        )
    return out


def _parse_observations(raw: Any) -> list[ObservationAnchor]:
    items = _require_list(raw, "spec.observations")
    out: list[ObservationAnchor] = []
    for idx, entry in enumerate(items):
        obj = _require_mapping(entry, f"spec.observations[{idx}]")
        for field in ("anchor_id", "metric", "observed_value"):
            if field not in obj:
                raise ValueError(f"spec.observations[{idx}] is missing required field {field!r}")
        out.append(
            ObservationAnchor(
                anchor_id=obj["anchor_id"],
                metric=obj["metric"],
                observed_value=obj["observed_value"],
                rel_tol=obj.get("rel_tol", 0.10),
                abs_tol=obj.get("abs_tol", 0.0),
                unit=obj.get("unit", ""),
            )
        )
    return out


def _format_diff_markdown(diff: Mapping[str, Any]) -> str:
    sc = diff.get("summary_counts") or {}
    lines = [
        "# Model Structural Diff",
        "",
        f"- **Base:** `{diff.get('base_label', '-')}` (`{diff.get('base_sha256', '-')}`)",
        f"- **Target:** `{diff.get('target_label', '-')}` (`{diff.get('target_sha256', '-')}`)",
        f"- **Identical:** `{diff.get('identical', False)}`",
        f"- **Inputs Changed:** `{diff.get('inputs_changed', False)}`",
        "",
        "| Metric | Count |",
        "| --- | --- |",
        f"| Components (+/-/~) | {sc.get('components_added', 0)}/{sc.get('components_removed', 0)}/{sc.get('components_changed', 0)} |",
        f"| Resources (+/-/~) | {sc.get('resources_added', 0)}/{sc.get('resources_removed', 0)}/{sc.get('resources_changed', 0)} |",
        f"| Links (+/-) | {sc.get('links_added', 0)}/{sc.get('links_removed', 0)} |",
        f"| Risk Flags (H/M/L) | {sc.get('risk_flags_high', 0)}/{sc.get('risk_flags_medium', 0)}/{sc.get('risk_flags_low', 0)} |",
        "",
    ]

    sub_summary = diff.get("subsystem_summary") or {}
    if sub_summary:
        lines.extend(
            [
                "## Subsystem Summary",
                "",
                "| Subsystem | Status | Exposed Changed | External Boundary Changed |",
                "| --- | --- | --- | --- |",
            ]
        )
        for sub, info in sorted(sub_summary.items()):
            lines.append(
                f"| `{sub}` | `{info.get('status', '-')}` | "
                f"`{info.get('exposed_changed', False)}` | "
                f"`{info.get('external_boundary_changed', False)}` |"
            )
        lines.append("")

    flags = diff.get("risk_flags") or []
    lines.extend(["## Risk Flags", ""])
    if flags:
        lines.extend(["| Severity | Code | Message |", "| --- | --- | --- |"])
        for flag in flags:
            lines.append(
                f"| `{flag.get('severity', '-')}` | `{flag.get('code', '-')}` | "
                f"{flag.get('message', '')} |"
            )
    else:
        lines.append("_None_")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_migration_markdown(audit: Mapping[str, Any]) -> str:
    mem = audit.get("memory_comparison") or {}
    src_mem = mem.get("source") or {}
    tgt_mem = mem.get("target") or {}
    delta_mem = mem.get("delta") or {}
    cov = audit.get("operator_coverage") or []
    tier_counts = Counter(str(item.get("tier", "unknown")) for item in cov)
    risks = audit.get("negative_transfer_risks") or []
    bench = audit.get("prioritized_bench_plan") or []
    sp = audit.get("source_parallel") or {}
    tp = audit.get("target_parallel") or {}

    lines = [
        "# Model Migration Audit",
        "",
        f"- **Source:** `{audit.get('source_name', '-')}` (TP={sp.get('tp', 1)}, EP={sp.get('ep', 1)})",
        f"- **Target:** `{audit.get('target_name', '-')}` (TP={tp.get('tp', 1)}, EP={tp.get('ep', 1)})",
        f"- **Hardware / Backend:** `{audit.get('hardware_id', '-')}` / `{audit.get('backend', '-')}`",
        f"- **Device Changed:** `{audit.get('device_changed', False)}`  "
        f"**Parallel Changed:** `{audit.get('parallel_changed', False)}`",
        f"- **Memory Regime Transition:** `{mem.get('regime_transition', '-')}`",
        "",
        "## Memory Footprint",
        "",
        "| Field | Source | Target | Delta |",
        "| --- | --- | --- | --- |",
    ]
    for field in (
        "total_weight_bytes",
        "kv_bytes_per_token",
        "linear_state_bytes_per_seq",
        "total_required_bytes",
        "headroom_bytes",
        "utilization_bps",
    ):
        lines.append(
            f"| `{field}` | {_fmt_value(src_mem.get(field))} | "
            f"{_fmt_value(tgt_mem.get(field))} | {_fmt_value(delta_mem.get(field))} |"
        )
    lines.append("")

    lines.extend(["## Operator Coverage", ""])
    if cov:
        lines.append(
            "- **Tiers:** " + ", ".join(f"`{k}={tier_counts[k]}`" for k in sorted(tier_counts))
        )
        lines.extend(
            [
                "",
                "| Role | Op Kind | Family | Tier | Max Roofline Share |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in cov:
            lines.append(
                f"| `{item.get('role', '-')}` | `{item.get('op_kind', '-')}` | "
                f"`{item.get('family_key', '-')}` | `{item.get('tier', '-')}` | "
                f"{_fmt_value(item.get('max_roofline_share'))} |"
            )
    else:
        lines.append("_None_")
    lines.append("")

    lines.extend(["## Negative-Transfer Risks", ""])
    if risks:
        lines.extend(["| Risk ID | Severity | Message |", "| --- | --- | --- |"])
        for risk in risks:
            lines.append(
                f"| `{risk.get('risk_id', '-')}` | `{risk.get('severity', '-')}` | "
                f"{risk.get('message', '')} |"
            )
    else:
        lines.append("_None_")
    lines.append("")

    lines.extend(["## Prioritized Microbenchmark Plan", ""])
    if bench:
        lines.extend(
            [
                "| Role | Op Kind | Tier | Max Roofline Share | Tasks |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for task in bench:
            lines.append(
                f"| `{task.get('role', '-')}` | `{task.get('op_kind', '-')}` | "
                f"`{task.get('tier', '-')}` | {_fmt_value(task.get('max_roofline_share'))} | "
                f"{task.get('task_count', 0)} |"
            )
    else:
        lines.append("_None_")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_probe_plan_markdown(result: Mapping[str, Any]) -> str:
    lines = ["# Discriminating Probe Plan", ""]
    heval = result.get("hypothesis_evaluation")
    if isinstance(heval, Mapping):
        lines.extend(
            [
                "## Hypothesis Evaluation",
                "",
                f"- **All Falsified:** `{heval.get('all_falsified', False)}`",
                f"- **Live Hypotheses:** `{', '.join(heval.get('live_hypothesis_ids', ())) or '-'}`",
                "",
                "| Hypothesis | Status | Posterior Weight | Decision | Max Rel Error |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for hid, item in sorted((heval.get("hypotheses") or {}).items()):
            lines.append(
                f"| `{hid}` | `{item.get('status', '-')}` | "
                f"{_fmt_value(item.get('posterior_weight'))} | "
                f"`{item.get('predicted_decision') or '-'}` | "
                f"{_fmt_value(item.get('max_rel_error'))} |"
            )
        lines.append("")

    plan = result.get("probe_plan") or {}
    lines.extend(
        [
            "## Ranked Probes",
            "",
            f"- **Already Resolved:** `{plan.get('already_resolved', False)}`",
            f"- **Decision Already Invariant:** `{plan.get('decision_already_invariant', False)}`",
            f"- **Top Probe:** `{plan.get('top_probe_id') or '-'}`",
            "",
        ]
    )
    ranked = plan.get("ranked_probes") or []
    if ranked:
        lines.extend(
            [
                "| Probe ID | VoI Score | Separation | Decision Flip | Cost |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in ranked:
            lines.append(
                f"| `{item.get('probe_id', '-')}` | {_fmt_value(item.get('score'))} | "
                f"{_fmt_value(item.get('separation'))} | "
                f"`{item.get('resolves_decision_flip', False)}` | "
                f"{_fmt_value(item.get('cost'))} |"
            )
        lines.append("")
    else:
        lines.append("_No probes ranked_")
        lines.append("")

    indist = plan.get("indistinguishable_pairs") or []
    if indist:
        lines.append(
            "- **Indistinguishable Pairs:** "
            + ", ".join(f"`{x['pair'][0]} vs {x['pair'][1]}`" for x in indist)
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cmd_diff(args: argparse.Namespace) -> int:
    base_doc = _load_json_object(args.base, "base model")
    target_doc = _load_json_object(args.target, "target model")
    result = model_diff(
        base_doc,
        target_doc,
        base_label=args.base_label,
        target_label=args.target_label,
    )
    if args.format == "md":
        sys.stdout.write(_format_diff_markdown(result))
    else:
        sys.stdout.write(_dump_json(result) + "\n")
    return 0


def _cmd_migrate_audit(args: argparse.Namespace) -> int:
    has_shared = args.device is not None
    has_src_dev = args.source_device is not None
    has_tgt_dev = args.target_device is not None
    if has_shared and (has_src_dev or has_tgt_dev):
        raise ValueError(
            "use either --device or both --source-device and --target-device, not both"
        )
    if not has_shared and not (has_src_dev and has_tgt_dev):
        raise ValueError(
            "missing device flags: specify --device <dev.json> or both "
            "--source-device <s.json> and --target-device <t.json>"
        )

    source_hf = _load_json_object(args.source_hf, "source-hf")
    target_hf = _load_json_object(args.target_hf, "target-hf")
    if has_shared:
        shared_dev = device_from_dict(_load_json_object(args.device, "device"))
        source_dev = shared_dev
        target_dev = shared_dev
    else:
        source_dev = device_from_dict(_load_json_object(args.source_device, "source-device"))
        target_dev = device_from_dict(_load_json_object(args.target_device, "target-device"))

    source_quant = _parse_quant_arg(args.source_quant, source_hf, "--source-quant")
    target_quant = _parse_quant_arg(args.target_quant, target_hf, "--target-quant")

    for flag, val in (
        ("--source-tp", args.source_tp),
        ("--target-tp", args.target_tp),
        ("--source-ep", args.source_ep),
        ("--target-ep", args.target_ep),
    ):
        if val < 1:
            raise ValueError(f"{flag} must be >= 1, got {val}")

    base_kv = args.kv_tokens if args.kv_tokens is not None else 0
    src_kv = args.source_kv_tokens if args.source_kv_tokens is not None else base_kv
    tgt_kv = args.target_kv_tokens if args.target_kv_tokens is not None else base_kv
    for flag, val in (
        ("--kv-tokens", args.kv_tokens),
        ("--source-kv-tokens", args.source_kv_tokens),
        ("--target-kv-tokens", args.target_kv_tokens),
    ):
        if val is not None and val < 0:
            raise ValueError(f"{flag} must be >= 0, got {val}")

    if args.calibration is not None and not args.calibration.is_file():
        raise FileNotFoundError(f"calibration file not found: {args.calibration}")

    source_name = args.source_name if args.source_name is not None else (args.source_hf.stem or "source")
    target_name = args.target_name if args.target_name is not None else (args.target_hf.stem or "target")

    source_profile = ModelProfile.from_hf_config(
        source_name,
        source_hf,
        source_dev,
        quant=source_quant,
        parallel=ParallelSpec(tp=args.source_tp, ep=args.source_ep),
        kv_total_tokens=src_kv,
    )
    target_profile = ModelProfile.from_hf_config(
        target_name,
        target_hf,
        target_dev,
        quant=target_quant,
        parallel=ParallelSpec(tp=args.target_tp, ep=args.target_ep),
        kv_total_tokens=tgt_kv,
    )

    audit = audit_model_migration(
        source_profile,
        target_profile,
        calibration=args.calibration,
        hardware_id=args.hardware_id,
        backend=args.backend,
    )
    if args.format == "md":
        sys.stdout.write(_format_migration_markdown(audit))
    else:
        sys.stdout.write(_dump_json(audit) + "\n")
    return 0


def _cmd_probe_plan(args: argparse.Namespace) -> int:
    spec = _load_json_object(args.spec, "probe-plan spec")
    for required in ("hypotheses", "probes", "probe_predictions"):
        if required not in spec:
            raise ValueError(f"probe-plan spec is missing required field {required!r}")

    hypotheses = _parse_hypotheses(spec["hypotheses"])
    probes = _parse_probes(spec["probes"])
    probe_predictions = _require_mapping(spec["probe_predictions"], "spec.probe_predictions")

    evaluation: dict[str, Any] | None = None
    if spec.get("observations") is not None:
        observations = _parse_observations(spec["observations"])
        anchor_predictions = _require_mapping(
            spec.get("anchor_predictions") or {}, "spec.anchor_predictions"
        )
        raw_div = spec.get("divergence_reports")
        if raw_div is not None:
            raw_div = _require_mapping(raw_div, "spec.divergence_reports")
        evaluation = evaluate_hypotheses(
            hypotheses,
            anchor_predictions,
            observations,
            divergence_reports=raw_div,
        )

    plan = plan_discriminating_probes(
        hypotheses,
        probe_predictions,
        probes,
        evaluation=evaluation,
        decision_regret_span=spec.get("decision_regret_span"),
        decision_weight=spec.get("decision_weight", 1.0),
        noise_floor=spec.get("noise_floor", 0.03),
    )

    result = {
        "schema": 1,
        "hypothesis_evaluation": evaluation,
        "probe_plan": plan,
    }
    if args.format == "md":
        sys.stdout.write(_format_probe_plan_markdown(result))
    else:
        sys.stdout.write(_dump_json(result) + "\n")
    return 0


def _write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _cmd_render_report(args: argparse.Namespace) -> int:
    report = _load_json_object(args.report, "study report")
    wrote_any = False
    if args.md is not None:
        _write_text_file(args.md, export_research_markdown(report))
        wrote_any = True
    if args.svg is not None:
        svg_text = export_research_svg(
            report,
            x_objective=args.x,
            y_objective=args.y,
            mode=args.mode,
        )
        _write_text_file(args.svg, svg_text)
        wrote_any = True
    if not wrote_any:
        sys.stdout.write(export_research_markdown(report))
    return 0


def _format_headroom_markdown(hr: Mapping[str, Any], model_label: str) -> str:
    lines = [
        f"# Critical-Path Headroom: `{model_label}`",
        "",
        f"- **Wall:** `{hr.get('sim_end_ns', 0.0):.2f} ns` | **Active Union:** `{hr.get('active_union_ns', 0.0):.2f} ns` | **Idle Gap:** `{hr.get('idle_gap_ns', 0.0):.2f} ns`",
        f"- **Dominant Group:** `{hr.get('dominant_group')}` | **Slack to Flip:** `{hr.get('slack_to_flip_ns', 0.0):.2f} ns`",
        "",
        "| Stage | Group | Busy (ns) | Eff Headroom (ns) | Hidden Ratio | Role |",
        "|---|---|---:|---:|---:|---|",
    ]
    for lev in hr.get("ranked_levers") or ():
        st = (hr.get("stages") or {}).get(lev["stage"]) or {}
        lines.append(
            f"| `{lev['stage']}` | `{lev['group']}` | {lev['busy_ns']:.1f} | "
            f"{lev['effective_headroom_ns']:.1f} | {st.get('hidden_ratio', 0.0):.2%} | `{lev['role']}` |"
        )
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _cmd_headroom(args: argparse.Namespace) -> int:
    doc = _load_json_object(args.model, "model")
    groups = _load_json_object(args.groups, "groups") if args.groups is not None else None
    model = Model(doc)
    art = replay_with_artifacts(model)
    hr = analyze_critical_path_headroom(
        art["result"].spans,
        sim_end_ns=art["result"].now,
        groups=groups,
        actor_stages=extract_actor_stages(model.document),
    )
    if args.format == "md":
        sys.stdout.write(_format_headroom_markdown(hr, args.model.name))
    else:
        sys.stdout.write(_dump_json(hr) + "\n")
    return 0


def _cmd_whatif_report(args: argparse.Namespace) -> int:
    ledger = _load_json_object(args.ledger, "whatif ledger")
    wrote_any = False
    if args.md is not None:
        _write_text_file(args.md, export_whatif_markdown(ledger))
        wrote_any = True
    if args.svg is not None:
        svg_text = export_whatif_svg(
            ledger,
            mode=args.mode,
            objective=args.objective,
            trial_id=args.trial,
        )
        _write_text_file(args.svg, svg_text)
        wrote_any = True
    if not wrote_any:
        sys.stdout.write(export_whatif_markdown(ledger))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m infrarig.research",
        description="Deterministic research toolkit CLI for diff, migration audit, probe planning, and report rendering.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_diff = sub.add_parser(
        "diff",
        help="Compute structural diff and risk flags for two Schema v1 Model JSON files.",
    )
    p_diff.add_argument("base", type=Path, help="Path to baseline Schema v1 Model JSON.")
    p_diff.add_argument("target", type=Path, help="Path to target Schema v1 Model JSON.")
    p_diff.add_argument("--base-label", default="baseline", help="Label for baseline model.")
    p_diff.add_argument("--target-label", default="candidate", help="Label for target model.")
    p_diff.add_argument("--format", choices=_OUTPUT_FORMATS, default="json", help="Output format.")
    p_diff.set_defaults(handler=_cmd_diff)

    p_mig = sub.add_parser(
        "migrate-audit",
        help="Audit cross-model/cross-hardware migration coverage, memory, and negative-transfer risks.",
    )
    p_mig.add_argument("--source-hf", type=Path, required=True, help="Source HF config.json path.")
    p_mig.add_argument("--target-hf", type=Path, required=True, help="Target HF config.json path.")
    p_mig.add_argument("--device", type=Path, default=None, help="Shared vendor-neutral device JSON path.")
    p_mig.add_argument("--source-device", type=Path, default=None, help="Source device JSON path.")
    p_mig.add_argument("--target-device", type=Path, default=None, help="Target device JSON path.")
    p_mig.add_argument("--source-name", default=None, help="Source profile display name.")
    p_mig.add_argument("--target-name", default=None, help="Target profile display name.")
    p_mig.add_argument(
        "--source-quant",
        default="auto",
        help="Source quant preset (auto|bf16|fp16|fp8|int8|nvfp4|mxfp4|w4a16_g128), JSON string, or JSON path.",
    )
    p_mig.add_argument(
        "--target-quant",
        default="auto",
        help="Target quant preset (auto|bf16|fp16|fp8|int8|nvfp4|mxfp4|w4a16_g128), JSON string, or JSON path.",
    )
    p_mig.add_argument("--source-tp", type=int, default=1, help="Source tensor-parallel degree.")
    p_mig.add_argument("--target-tp", type=int, default=1, help="Target tensor-parallel degree.")
    p_mig.add_argument("--source-ep", type=int, default=1, help="Source expert-parallel degree.")
    p_mig.add_argument("--target-ep", type=int, default=1, help="Target expert-parallel degree.")
    p_mig.add_argument("--kv-tokens", type=int, default=None, help="Shared KV pool token count.")
    p_mig.add_argument("--source-kv-tokens", type=int, default=None, help="Source KV pool token count.")
    p_mig.add_argument("--target-kv-tokens", type=int, default=None, help="Target KV pool token count.")
    p_mig.add_argument("--calibration", type=Path, default=None, help="CalibrationStore CSV path.")
    p_mig.add_argument("--hardware-id", default=None, help="Hardware identifier for CalibrationStore lookup.")
    p_mig.add_argument("--backend", default=None, help="Backend identifier for CalibrationStore lookup.")
    p_mig.add_argument("--format", choices=_OUTPUT_FORMATS, default="json", help="Output format.")
    p_mig.set_defaults(handler=_cmd_migrate_audit)

    p_probe = sub.add_parser(
        "probe-plan",
        help="Evaluate optional hypothesis observations and rank discriminating probes by VoI.",
    )
    p_probe.add_argument("spec", type=Path, help="Path to probe-plan JSON specification.")
    p_probe.add_argument("--format", choices=_OUTPUT_FORMATS, default="json", help="Output format.")
    p_probe.set_defaults(handler=_cmd_probe_plan)

    p_render = sub.add_parser(
        "render-report",
        help="Render a schema-1 research study report as Markdown and/or pure SVG.",
    )
    p_render.add_argument("report", type=Path, help="Path to schema-1 study report JSON.")
    p_render.add_argument("--md", type=Path, default=None, help="Output path for Markdown review report.")
    p_render.add_argument("--svg", type=Path, default=None, help="Output path for SVG chart.")
    p_render.add_argument("--mode", choices=_EXPORT_MODES, default="pareto", help="SVG export mode.")
    p_render.add_argument("--x", default=None, help="X-axis objective name (for pareto/boundary modes).")
    p_render.add_argument("--y", default=None, help="Y-axis objective name (for pareto/boundary modes).")
    p_render.set_defaults(handler=_cmd_render_report)

    p_hr = sub.add_parser(
        "headroom",
        help="Replay a Schema v1 Model JSON and report overlap-aware critical-path headroom.",
    )
    p_hr.add_argument("model", type=Path, help="Path to Schema v1 Model JSON.")
    p_hr.add_argument("--groups", type=Path, default=None, help="Optional JSON mapping group -> [stages].")
    p_hr.add_argument("--format", choices=_OUTPUT_FORMATS, default="json", help="Output format.")
    p_hr.set_defaults(handler=_cmd_headroom)

    p_wi = sub.add_parser(
        "whatif-report",
        help="Render a Schema v1 WhatIfLedger JSON as Markdown and/or pure SVG.",
    )
    p_wi.add_argument("ledger", type=Path, help="Path to Schema v1 WhatIfLedger JSON.")
    p_wi.add_argument("--md", type=Path, default=None, help="Output path for Markdown report.")
    p_wi.add_argument("--svg", type=Path, default=None, help="Output path for SVG chart.")
    p_wi.add_argument("--mode", choices=_WHATIF_SVG_MODES, default="headroom", help="SVG export mode.")
    p_wi.add_argument("--objective", default=None, help="Objective name for trajectory mode.")
    p_wi.add_argument("--trial", default=None, help="Target trial_id for headroom/waterfall mode.")
    p_wi.set_defaults(handler=_cmd_whatif_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``infrarig.research`` CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
