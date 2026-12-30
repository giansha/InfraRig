"""Layer 2 WhatIfSandbox and infrarig.research CLI (headroom, whatif-report) tests."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig.analysis.dse import ConstraintSpec, ObjectiveSpec
from infrarig.analysis.whatif import CalibrationAnchorSpec, CalibrationEnvelope
from infrarig.assembly import ComponentType, Port
from infrarig.core.events import Emit, Message
from infrarig.library import Workspace
from infrarig.library.blocks.comm import hier_collective
from infrarig.library.blocks.operators import (
    batch_fork,
    batch_join,
    elementwise_op,
    gemm_op,
    step_finish,
)
from infrarig.library.whatif import WhatIfSandbox, extract_actor_stages
from infrarig.library.workspace import Block
from infrarig.research.__main__ import main as research_cli_main


def _make_adapters(comm_bytes: int) -> dict[str, ComponentType]:
    bp_ext = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
        external=True,
    )
    bp = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    sd = Port("step_done@1", "batch_id,status")
    cp = Port("comm_op@1", "op_id,bytes")

    def drv(ctx):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "arrive":
                return state, (Emit("dispatch", event.payload),)
            if isinstance(event, Message) and event.port == "step_done":
                return None, ()
            raise RuntimeError(event)

        return react

    def b2c(ctx):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                bid = event.payload[0]
                p = dict(state or {})
                p[bid] = event.payload
                return p, (Emit("to_comm", (bid, comm_bytes)),)
            if isinstance(event, Message) and event.port == "comm_done":
                bid = event.payload[0]
                p = dict(state or {})
                pl = p.pop(bid)
                return (p or None), (Emit("next", pl),)
            raise RuntimeError(event)

        return react

    return {
        "test_drv@1": ComponentType(drv, {"arrive": bp_ext, "step_done": sd}, {"dispatch": bp}),
        "test_b2c@1": ComponentType(b2c, {"work": bp, "comm_done": cp}, {"to_comm": cp, "next": bp}),
    }


def _build_two_stream_model(cfg: dict, *, add_extra_ew: bool = False):
    extra = _make_adapters(cfg["comm_bytes"])
    w = Workspace(extra=extra)
    comp = w.flow("comp", "FLOP/ns", 100_000)
    mem = w.flow("mem", "B/ns", 1_000)
    nvl = w.flow("nvl", "B/ns", 200)
    ib = w.flow("ib", "B/ns", cfg["ib"])

    drv = w.add("drv", Block("test_drv@1"))
    fork = w.add("fork", batch_fork())
    gemm = w.add(
        "gemm",
        gemm_op(
            comp,
            mem,
            in_features=4096,
            out_features=4096,
            layers=cfg["layers"],
            weight_bits=cfg["weight_bits"],
            precision_mult=cfg["precision_mult"],
            mfu_bps=cfg["mfu"],
            mbu_bps=7500,
            stage="gemm_stage",
        ),
    )
    b2c = w.add("b2c", Block("test_b2c@1"))
    hc = w.add(
        "hc",
        hier_collective(
            nvl,
            ib,
            collective="all_to_all",
            intra_ranks=4,
            inter_ranks=2,
            chunks=2,
            alpha_intra_ns=100,
            alpha_inter_ns=500,
            stage="ep_dispatch",
        ),
    )
    join = w.add("join", batch_join(branches=2))
    fin = w.add("fin", step_finish(branches=1))

    w.connect(drv["dispatch"], fork["work"])
    w.connect(fork["next"], gemm["work"])
    if add_extra_ew:
        ew = w.add("ew", elementwise_op(mem, bytes_per_token=4096, layers=2, fixed_ns=500, stage="ew_extra"))
        w.connect(gemm["next"], ew["work"])
        w.connect(ew["next"], join["work"])
    else:
        w.connect(gemm["next"], join["work"])
    w.connect(fork["next"], b2c["work"])
    w.connect(b2c["to_comm"], hc["work"])
    w.connect(hc["done"], b2c["comm_done"])
    w.connect(b2c["next"], join["work"])
    w.connect(join["next"], fin["work"])
    w.connect(fin["done"], drv["step_done"])

    w.send(0, drv["arrive"], ("b0", 1024, 0, 0, 1, 1024))
    return w.compile(), extra


def _extract(art: dict, cfg: dict) -> dict[str, float]:
    wall_ms = float(art["result"].now) / 1e6
    return {"wall_ms": round(wall_ms, 6), "tps": round(1024.0 / (wall_ms / 1000.0), 3)}


def test_sandbox_baseline_branching_revert_and_simpy_parity():
    """Review Focus #2 & #3: revert lever clears cumulative_levers, SimPy parity, duplicate/unknown guards."""
    base_cfg = {"ib": 50, "mfu": 5000, "weight_bits": 8, "precision_mult": 2, "layers": 4, "comm_bytes": 1_000_000}
    sb = WhatIfSandbox(
        study_id="two_stream_test",
        build_fn=_build_two_stream_model,
        base_config=base_cfg,
        extract_metrics=_extract,
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "step")],
        constraints=[ConstraintSpec("wall_ms", "<=", 5.0, "ms")],
        groups={"compute": ["gemm_stage", "ew_extra"], "comm": ["ep_dispatch"]},
        calibration_envelope=CalibrationEnvelope("baseline", "calibrated"),
        verify_simpy=True,
    )
    b = sb.run_baseline()
    assert b["simpy_verified"] is True
    hr = sb.diagnose_headroom("baseline")
    assert "gemm_stage" in hr["stages"]
    assert "ep_dispatch" in hr["stages"]

    t1 = sb.try_changes("t1_ib", changes={"ib": 100}, hypothesis="Double IB")
    assert t1["simpy_verified"] is True
    assert t1["levers"] == {"ib": 100}
    assert t1["cumulative_levers"] == {"ib": 100}

    # Revert ib back to baseline 50 while changing mfu -> cumulative_levers must contain ONLY {"mfu": 8000}!
    t2 = sb.try_changes("t2_revert_ib", parent="t1_ib", changes={"ib": 50, "mfu": 8000})
    assert t2["levers"] == {"ib": 50, "mfu": 8000}
    assert t2["cumulative_levers"] == {"mfu": 8000}

    n_before = len(sb.ledger_dict()["trials"])
    with pytest.raises(ValueError, match="duplicate"):
        sb.try_changes("t1_ib", changes={"ib": 80})
    with pytest.raises(ValueError, match="unknown parent"):
        sb.try_changes("t_bad", parent="no_such_parent", changes={"ib": 80})
    assert len(sb.ledger_dict()["trials"]) == n_before


def test_sandbox_try_model_try_with_uncertainty_and_probe_sensitivities():
    """Verify try_model structural swap, try_with_uncertainty bands, and read-only probe_sensitivities."""
    base_cfg = {"ib": 50, "mfu": 5000, "weight_bits": 8, "precision_mult": 2, "layers": 4, "comm_bytes": 1_000_000}
    sb = WhatIfSandbox(
        study_id="adv_sandbox",
        build_fn=_build_two_stream_model,
        base_config=base_cfg,
        extract_metrics=_extract,
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "step")],
        groups={"compute": ["gemm_stage", "ew_extra"], "comm": ["ep_dispatch"]},
    )
    sb.run_baseline()

    # 1. try_model structural swap
    mod, extra = _build_two_stream_model(base_cfg, add_extra_ew=True)
    tm = sb.try_model(
        "t_struct",
        model=mod,
        extra=extra,
        levers={"add_ew": True},
        cumulative_levers={"add_ew": True},
        hypothesis="Add extra elementwise stage",
    )
    assert tm["drift_audit"]["overall_regime"] == "structural_extrapolation"
    assert "ew_extra" in tm["headroom"]["stages"]

    # 2. try_with_uncertainty
    tu = sb.try_with_uncertainty(
        "t_fp4_unc",
        changes={"weight_bits": 4, "precision_mult": 4, "mfu": 4500},
        uncertain_overrides=[
            ("low", {"mfu": 3500}),
            ("nominal", {"mfu": 4500}),
            ("high", {"mfu": 5500}),
        ],
        hypothesis="FP4 with MFU uncertainty band",
    )
    assert tu["drift_audit"]["overall_regime"] == "kernel_regime_break"
    band = tu["uncertainty_band"]["wall_ms"]
    assert band["min"] <= band["nominal"] <= band["max"]
    assert band["spread_pct"] > 0.0
    assert band["all_feasible"] is True
    assert len(sb.ledger_dict()["trials"]) == 3  # baseline, t_struct, t_fp4_unc (no stray band trials!)

    # 3. probe_sensitivities (non-mutating)
    probes = sb.probe_sensitivities(
        "baseline",
        probes={"double_ib": {"ib": 100}, "boost_mfu": {"mfu": 8000}},
    )
    assert len(probes) == 2
    assert len(sb.ledger_dict()["trials"]) == 3  # unchanged!


def test_try_with_uncertainty_includes_nominal_feasibility():
    """TDD regression for Important #5: infeasible nominal trial must set all_feasible=False."""
    base_cfg = {"ib": 50, "mfu": 5000, "weight_bits": 8, "precision_mult": 2, "layers": 4, "comm_bytes": 1_000_000}
    # Measure baseline wall first so we can place the constraint between high-mfu (feasible) and nominal (infeasible)
    probe_sb = WhatIfSandbox(
        study_id="probe_nom",
        build_fn=_build_two_stream_model,
        base_config=base_cfg,
        extract_metrics=_extract,
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "step")],
        groups={"compute": ["gemm_stage", "ew_extra"], "comm": ["ep_dispatch"]},
    )
    b = probe_sb.run_baseline()
    t_fast = probe_sb.try_changes("fast", changes={"mfu": 9500, "ib": 200})
    wall_nom = b["metrics"]["wall_ms"]
    wall_fast = t_fast["metrics"]["wall_ms"]
    assert wall_fast < wall_nom
    mid_cap = 0.5 * (wall_fast + wall_nom)

    sb = WhatIfSandbox(
        study_id="nom_infeas",
        build_fn=_build_two_stream_model,
        base_config=base_cfg,
        extract_metrics=_extract,
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "step")],
        constraints=[ConstraintSpec("wall_ms", "<=", mid_cap, "ms")],
        groups={"compute": ["gemm_stage", "ew_extra"], "comm": ["ep_dispatch"]},
    )
    sb.run_baseline()
    # Nominal stays at mfu=5000 (infeasible > mid_cap) while override is feasible (< mid_cap)
    tu = sb.try_with_uncertainty(
        "t_nom_bad",
        changes={"mfu": 5001},
        uncertain_overrides=[("optimistic", {"mfu": 9500, "ib": 200})],
    )
    assert tu["constraint_eval"]["status"] == "infeasible"
    assert tu["uncertainty_band"]["wall_ms"]["all_feasible"] is False


def test_cli_headroom_and_whatif_report_roundtrip(tmp_path: Path, capsys):
    """Review Focus #5: CLI headroom handles 6-part hier_collective + missing stage params cleanly."""
    from infrarig.library.blocks.workloads import comm_driver

    # Pure standard-catalog model with hier_collective@1 and comm_driver (no stage param!)
    w = Workspace()
    nvl = w.flow("nvl", "B/ns", 200)
    ib = w.flow("ib", "B/ns", 50)
    drv = w.add("drv", comm_driver())
    hc = w.add(
        "hc",
        hier_collective(
            nvl,
            ib,
            collective="all_to_all",
            intra_ranks=4,
            inter_ranks=2,
            chunks=2,
            alpha_intra_ns=100,
            alpha_inter_ns=500,
            stage="ep_dispatch",
        ),
    )
    w.connect(drv["send"], hc["work"])
    w.connect(hc["done"], drv["done"])
    w.send(0, drv["arrive"], ("op0", 1_000_000))
    model = w.compile()

    assert extract_actor_stages(model.document) == {"hc": "ep_dispatch"}
    model_path = tmp_path / "hc_model.json"
    model.save(model_path)

    rc = research_cli_main(["headroom", str(model_path), "--format", "json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["stages"]["ep_dispatch"]["busy_ns"] > 0.0

    rc_md = research_cli_main(["headroom", str(model_path), "--format", "md"])
    assert rc_md == 0
    assert "ep_dispatch" in capsys.readouterr().out

    # whatif-report CLI roundtrip
    base_cfg = {"ib": 50, "mfu": 5000, "weight_bits": 8, "precision_mult": 2, "layers": 4, "comm_bytes": 1_000_000}
    sb = WhatIfSandbox(
        study_id="cli_report_test",
        build_fn=_build_two_stream_model,
        base_config=base_cfg,
        extract_metrics=_extract,
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "step")],
        groups={"compute": ["gemm_stage"], "comm": ["ep_dispatch"]},
    )
    sb.run_baseline()
    sb.try_changes("t1", changes={"mfu": 8000})
    ledger_path = tmp_path / "ledger.json"
    sb.save_ledger(ledger_path)

    md_path = tmp_path / "report.md"
    for mode in ("headroom", "waterfall", "trajectory"):
        svg_path = tmp_path / f"{mode}.svg"
        rc_rep = research_cli_main(
            [
                "whatif-report",
                str(ledger_path),
                "--md",
                str(md_path),
                "--svg",
                str(svg_path),
                "--mode",
                mode,
                "--objective",
                "wall_ms",
                "--trial",
                "t1",
            ]
        )
        assert rc_rep == 0
        assert md_path.is_file()
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        assert root.tag.endswith("svg")
