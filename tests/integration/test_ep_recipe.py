"""A manifest exported by the example is sufficient for standalone replay."""

import json
import subprocess
import sys
from pathlib import Path

from infrarig import Model


def test_discovery_includes_recipes_and_expansion_requirements():
    out = subprocess.check_output([sys.executable, "-m", "infrarig.library", "--templates"])
    templates = json.loads(out)
    assert {"gpu_node@1", "gpu@1", "paired_windows@1"} <= templates.keys()
    assert "spec" in templates["gpu_node@1"]["required"]
    blocks = json.loads(subprocess.check_output([sys.executable, "-m", "infrarig.library"]))
    assert blocks["expert_stage@1"]["expansion"]["needs"] == ["host", "cycles"]
    assert blocks["barrier@1"]["inputs"]["ack"]["fanin"]
    assert blocks["topk_router@1"]["outputs"]["routed"]["fanout"]


def test_exported_four_gpu_layer_is_replayable_without_importing_example(tmp_path):
    from examples.moe_ep import build
    from infrarig.library import replay

    example = Path(__file__).resolve().parents[2] / "examples/moe_ep.json"
    graph = Model.load(example)
    assert graph.sha256 == build("degraded").sha256
    out = subprocess.check_output(
        [sys.executable, "-m", "infrarig", str(example)], cwd=tmp_path, env=_env()
    )
    result = json.loads(out)
    record = result["actor_reports"]["router"]["batches"]["b0"]
    assert record["assignments"] == 512
    assert sum(record["tokens_by_rank"]) == 512
    assert all(sum(row) == 128 for row in record["source_to_rank"])
    assert max(record["expert_load"]) <= 256
    assert max(record["tokens_by_rank"]) > 256
    assert result["global"]["overlap_ns"] == 0
    assert all(s["overlap_ns"] == 0 for s in result["by_scope"].values())
    assert (
        replay(build("balanced"))["simulation_end_ns"]
        < replay(build("hot"))["simulation_end_ns"]
        < replay(graph)["simulation_end_ns"]
    )


def _env():
    import os

    import infrarig

    return dict(os.environ, PYTHONPATH=str(Path(infrarig.__file__).resolve().parent.parent))


def test_workspace_can_assemble_a_detailed_rank_without_the_catalog_expansion():
    from examples.moe_ep import build
    from infrarig.library import replay

    graph = build("thread")
    report = replay(graph)
    assert report["simulation_end_ns"] == replay(build("hot"))["simulation_end_ns"] + 2000
    assert report["by_scope"]["n1/host"]["busy_ns"]["submit"] == 2000
    assert report["by_scope"]["gpu2"]["busy_ns"]["submit"] == 0
    assert graph.document["components"]["gpu2/thread"]["bind"] == {"host": "n1/host"}
