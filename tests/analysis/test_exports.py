"""Tests for P2 observability exports: @subsystem hierarchy, Perfetto JSON, Mermaid/DOT and SVG."""

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from infragym import Model
from infragym.analysis import (
    export_dot,
    export_mermaid,
    export_perfetto_trace,
    export_profile_svg,
)
from infragym.library import GPU, Workspace, device, replay, subsystem
from infragym.library.blocks import host_thread, operator_source, roofline_op
from infragym.library.runner import replay_with_artifacts


def test_workspace_compile_preserves_nested_subsystem_hierarchy_and_exposed_ports():
    @subsystem
    def worker(w, host, dev):
        src = w.add("src", operator_source())
        cpu = w.add("cpu", host_thread(host, cycles=2), scope="host")
        op = w.add("op", roofline_op(dev.compute(), dev.memory()), scope="gpu0")
        w.connect(src["send"], cpu["work"])
        w.connect(cpu["submitted"], op["work"])
        w.connect(op["done"], src["result"])
        return {"in": src["arrive"]}

    @subsystem
    def node(w):
        host = w.flow("host", "cycle/ns", 2)
        dev = w.add("card", device(GPU(compute=4, memory=16)))
        return w.add("lane", worker(host, dev))

    w = Workspace()
    ports = w.add("n0", node())
    w.send(0, ports["in"], ["j0", 8, 4])
    doc = w.compile().document

    hier = doc["metadata"]["hierarchy"]
    assert set(hier) == {"n0", "n0/card", "n0/lane"}
    assert hier["n0"]["template"] == "node"
    assert hier["n0"]["parent"] is None
    assert hier["n0"]["subsystems"] == ["n0/card", "n0/lane"]
    assert hier["n0"]["resources"] == ["n0/host"]
    assert hier["n0/card"]["template"] == "device"
    assert hier["n0/card"]["parent"] == "n0"
    assert hier["n0/card"]["resources"] == ["n0/card/compute", "n0/card/memory"]
    assert hier["n0/lane"]["template"] == "worker"
    assert hier["n0/lane"]["components"] == ["n0/lane/cpu", "n0/lane/op", "n0/lane/src"]
    assert hier["n0/lane"]["exposed"] == {"in": "n0/lane/src.arrive"}


def test_perfetto_trace_export_has_spans_counters_causal_flows_and_is_non_interfering():
    # Use the staging example (has Prepare -> Transfer -> Publish/Visibility -> Compute causal chain).
    staging_path = Path(__file__).resolve().parents[2] / "examples/staging.json"
    model = Model.load(staging_path)

    plain = replay(model)
    traced = replay_with_artifacts(model, trace=True)
    # Non-interference (C9): enabling trace does not change any observable report value.
    assert traced["report"] == plain

    perfetto = export_perfetto_trace(
        traced["result"].spans,
        traced["scopes"],
        trace_records=traced["trace"],
        progress=traced["progress"],
    )
    assert perfetto["displayTimeUnit"] == "ns"
    events = perfetto["traceEvents"]
    phases = {e["ph"] for e in events}
    assert {"M", "X", "C", "i", "s", "f"} <= phases

    complete = [e for e in events if e["ph"] == "X"]
    assert len(complete) == len(traced["result"].spans)
    assert all(e["dur"] >= 0 and "start_ns" in e["args"] for e in complete)
    # Causal flow start/finish IDs must pair up cleanly.
    starts = {e["id"] for e in events if e["ph"] == "s"}
    finishes = {e["id"] for e in events if e["ph"] == "f"}
    assert starts and starts == finishes


def test_mermaid_and_dot_hierarchy_collapse_and_shared_resources():
    from examples.moe_ep import build

    doc = build("thread").document
    assert "dispatch" in doc["metadata"]["hierarchy"]
    assert "gpu2" in doc["metadata"]["hierarchy"]

    full_mmd = export_mermaid(doc)
    assert full_mmd.startswith("flowchart LR")
    assert 'subgraph sub_dispatch["dispatch · @exchange"]' in full_mmd
    assert 'subgraph sub_gpu2["gpu2 · @submitted_expert"]' in full_mmd
    assert "fabric" in full_mmd

    collapsed_mmd = export_mermaid(doc, collapse=("dispatch", "combine"))
    assert 'sub_dispatch["dispatch [exchange · 17 blocks]"]' in collapsed_mmd
    assert 'sub_combine["combine [exchange · 17 blocks]"]' in collapsed_mmd
    assert "dispatch/0-0" not in collapsed_mmd
    assert 'subgraph sub_gpu2["gpu2 · @submitted_expert"]' in collapsed_mmd

    collapsed_dot = export_dot(doc, collapse=("dispatch", "combine"))
    assert collapsed_dot.startswith("digraph infragym {")
    assert "cluster_sub_gpu2" in collapsed_dot
    assert "dispatch\\n@exchange (17 blocks)" in collapsed_dot
    assert "shape=cylinder, style=dashed" in collapsed_dot

    with pytest.raises(ValueError, match="unknown subsystem"):
        export_mermaid(doc, collapse=("does_not_exist",))


def test_svg_timeline_and_cli_all_export_flags(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/moe_ep.json"
    trace_file = tmp_path / "moe.perfetto.json"
    mmd_file = tmp_path / "moe.mmd"
    dot_file = tmp_path / "moe.dot"
    svg_file = tmp_path / "moe.svg"

    raw = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "infragym",
            str(example),
            "--export-trace",
            str(trace_file),
            "--export-mermaid",
            str(mmd_file),
            "--export-dot",
            str(dot_file),
            "--export-svg",
            str(svg_file),
            "--collapse",
            "dispatch",
            "--collapse",
            "combine",
        ],
        text=True,
    )
    report = json.loads(raw)
    assert report["actor_reports"]["router"]["batches"]["b0"]["assignments"] == 512

    trace_doc = json.loads(trace_file.read_text(encoding="utf-8"))
    assert trace_doc["displayTimeUnit"] == "ns"
    assert any(e["ph"] == "X" for e in trace_doc["traceEvents"])

    mmd_text = mmd_file.read_text(encoding="utf-8")
    assert 'sub_dispatch["dispatch [exchange · 17 blocks]"]' in mmd_text
    dot_text = dot_file.read_text(encoding="utf-8")
    assert "digraph infragym {" in dot_text

    # Verify SVG is well-formed XML containing swimlane rect bars and tooltips.
    svg_text = svg_file.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "<title>" in svg_text

    # Direct Python API smoke check for export_profile_svg.
    direct_svg = export_profile_svg((), title="Empty")
    assert ET.fromstring(direct_svg).tag.endswith("svg")
