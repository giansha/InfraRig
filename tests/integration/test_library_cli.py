"""Replay ordinary catalog documents from the public CLI, including mixed graphs."""

import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from infrarig import Model
from infrarig.library import paired_windows, refine


def invoke(path, *options):
    return subprocess.run([sys.executable, "-m", "infrarig", path, *options], capture_output=True)


def pair():
    base = paired_windows(
        [[["upload", 7, 8, 0], ["prefetch", 9, 8, 6]]],
        workers=("inbox", "worker"),
        link="path",
        capacity=2,
    )
    return refine(base, "worker", {"launch_gaps"}, {"segments_ns": [[1, 1]] * 3})


def test_command_replays_and_saves_exact_library_graph(tmp_path):
    graph = pair()
    source = tmp_path / "source.json"
    target = tmp_path / "target.json"
    graph.save(source)
    first = invoke(source, "--save-model", target)
    assert first.returncode == 0, first.stderr
    report = json.loads(first.stdout)
    assert report["sha256"] == graph.sha256 == Model.load(target).sha256
    assert report["simulation_end_ns"] == 26
    assert report["actor_reports"]["driver"]["completed_jobs"] == 2
    assert report["global"]["overlap_ns"] == 2
    assert report["by_scope"]["inbox"]["overlap_ns"] == 0
    assert report["by_scope"]["worker"]["overlap_ns"] == 2
    second = invoke(target)
    assert second.returncode == 0 and first.stdout == second.stdout


def test_command_supports_stage_groups_and_physical_scope_overrides(tmp_path):
    doc = pair().document
    doc["inputs"][0]["at_ns"] = "1/3"
    doc["metadata"]["analysis"] = {
        "stages": ["gap", "transfer", "compute"],
        "overlap": [["gap", "compute"], ["transfer"]],
        "scopes": {"worker": "card", "inbox": "card", "driver": "card"},
    }
    path = tmp_path / "card.json"
    Model(doc).save(path)
    run = invoke(path)
    assert run.returncode == 0, run.stderr
    report = json.loads(run.stdout)
    assert report["simulation_end_ns"] == "79/3"
    assert report["metadata"] == doc["metadata"]
    assert report["by_scope"]["card"]["overlap_ns"] == 4
    assert report["global"]["busy_ns"] == {"gap": 3, "transfer": 8, "compute": 6}


def test_staging_report_is_still_available_and_supports_scope_override():
    from infrarig.library.runner import replay
    from infrarig.pipeline import replay as replay_staging

    graph = Model.load(Path(__file__).resolve().parents[2] / "examples/staging.json")
    assert replay(graph) == replay_staging(graph)
    doc = graph.document
    doc["metadata"]["analysis"] = {"scopes": {"gpu": "card", "stage": "host"}}
    report = replay(Model(doc))
    assert report["global"]["overlap_ns"] == report["overlap_ns"] == 5_000_000
    assert report["by_scope"]["host"]["overlap_ns"] == 0
    assert report["by_scope"]["card"]["overlap_ns"] == 0


def test_mixed_admission_window_does_not_require_a_staging_queue():
    from infrarig.library.runner import replay

    doc = pair().document
    del doc["components"]["driver"], doc["components"]["inbox"], doc["costs"]["inbox"]
    doc["components"]["admit"] = {"type": "admission@1", "scope": "worker", "params": {"window": 1}}
    doc["links"] = [["admit.dispatch", "worker.dispatch"], ["worker.credit", "admit.credit"]]
    doc["inputs"] = [{"at_ns": "1/3", "to": "admit.arrive", "payload": ["a", 9, 8, 6]}]
    report = replay(Model(doc))
    assert report["simulation_end_ns"] == Fraction(46, 3)
    assert report["actor_reports"]["admit"]["completed_ns"] == {"a": Fraction(46, 3)}


@pytest.mark.parametrize("case", ["unstarted", "stalled", "bad_scope", "bad_stage", "policy"])
def test_invalid_run_never_emits_or_saves_a_partial_result(tmp_path, case):
    doc = pair().document
    options = []
    if case == "unstarted":
        doc["inputs"] = []
    elif case == "stalled":
        doc["resources"]["path"]["capacity"] = 0
    elif case == "bad_scope":
        doc["metadata"]["analysis"] = {"scopes": {"typo": "device"}}
    elif case == "bad_stage":
        doc["metadata"]["analysis"] = {"stages": ["compute"], "overlap": ["compute", "gap"]}
    else:
        options = ["--policy", "shortest_compute"]
    source = tmp_path / "source.json"
    target = tmp_path / "partial.json"
    Model(doc).save(source)
    result = invoke(source, "--save-model", target, *options)
    assert result.returncode == 2 and not result.stdout
    assert b"Traceback" not in result.stderr and not target.exists()


def test_simpy_replays_exact_same_library_model(tmp_path):
    pytest.importorskip("simpy")
    source = tmp_path / "source.json"
    pair().save(source)
    heap = invoke(source)
    simpy = invoke(source, "--backend", "simpy")
    assert heap.returncode == simpy.returncode == 0
    assert heap.stdout == simpy.stdout
