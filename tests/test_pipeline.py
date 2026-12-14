"""End-to-end acceptance of the saved, replaceable component graph."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from infragym import HeapScheduler, SimPyScheduler
from infragym.assembly import Model

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "staging.json"
MS = 1_000_000


@pytest.fixture
def model():
    return Model.load(EXAMPLE)


@pytest.mark.parametrize("backend", [HeapScheduler, SimPyScheduler])
def test_fifo_shared_exit_and_acknowledged_slot_reuse(model, backend):
    from infragym.pipeline import components, replay

    if backend is SimPyScheduler:
        pytest.importorskip("simpy")
    out = replay(model, scheduler=backend)
    assert out["sha256"] == model.sha256
    assert out["dispatch"] == ["A", "B", "C", "D"]
    assert out["completed_ns"] == {"B": 5 * MS, "A": 14 * MS, "C": 15 * MS, "D": 19 * MS}
    assert out["mean_latency_ns"] == 13_250_000
    assert out["finish_ns"] == 19 * MS
    assert out["busy_ns"]["transfer"] == 9 * MS
    assert out["sum_ns"]["transfer"] == 11 * MS
    assert out["overlap_ns"] == 5 * MS
    assert out["jobs"]["A"]["transfer"] == (MS, 6 * MS)
    assert out["jobs"]["C"]["prepare"] == (5 * MS, 7 * MS)
    sim = model.build(components(), scheduler=backend, trace=True)
    result = sim.run()
    assert result == model.build(components(), local=False, defer_solve=False).run()
    assert all(pool.free == pool.capacity for _, pool, _ in result.capacity[0])
    assert not result.capacity[1] and not result.capacity[2]
    assert not result.waiting and not result.visible


def test_single_strategy_swap_and_registered_python_extension(model, tmp_path):
    from infragym.pipeline import replay, with_policy

    other = with_policy(model, "shortest_compute")
    original = replay(model)
    result = replay(other)
    assert other.sha256 != model.sha256
    assert result["dispatch"] == ["C", "B", "D", "A"]
    assert result["mean_latency_ns"] == 9 * MS
    assert result["finish_ns"] == 18 * MS
    assert result["overlap_ns"] == 6 * MS
    assert result["completed_ns"] == {"B": 4 * MS, "C": 5 * MS, "D": 9 * MS, "A": 18 * MS}
    assert original["dispatch"] == ["A", "B", "C", "D"]
    # A model stores the policy identity. A trusted caller supplies the code.
    custom = with_policy(model, "lifo@1")
    path = tmp_path / "custom.json"
    custom.save(path)
    with pytest.raises(ValueError):
        replay(Model.load(path))
    policies = {"lifo@1": lambda jobs: len(jobs) - 1}
    assert replay(Model.load(path), policies=policies)["dispatch"] == ["D", "C", "B", "A"]


def test_visibility_and_delayed_arrival_charged_once(model):
    from infragym.pipeline import replay

    doc = model.document
    doc["components"]["stage"]["params"] = {"visibility_ns": 3}
    doc["inputs"] = [{"at_ns": 9, "to": "queue.arrive", "payload": ["one", 1, 2, 5]}]
    out = replay(Model(doc))
    assert out["jobs"]["one"] == {"prepare": (9, 10), "transfer": (10, 12), "compute": (15, 20)}
    assert out["mean_latency_ns"] == 11
    assert out["finish_ns"] == 20


def test_fractional_arrival_and_fractional_credit_path(model):
    from fractions import Fraction

    from infragym.pipeline import replay

    doc = model.document
    doc["inputs"] = [{"at_ns": "1/3", "to": "queue.arrive", "payload": ["job", 1, 2, 3]}]
    doc["links"][-1].append("1/2")
    result = replay(Model(doc))
    assert result["completed_ns"] == {"job": Fraction(41, 6)}
    assert result["latency_ns"] == {"job": Fraction(13, 2)}


def test_binding_two_pipelines_to_same_physical_link_preserves_contention(model):
    from infragym.pipeline import replay

    doc = model.document
    doc["inputs"] = [
        {"at_ns": 0, "to": "queue.arrive", "payload": ["A", 0, 4, 0]},
        {"at_ns": 0, "to": "queue2.arrive", "payload": ["B", 0, 4, 0]},
    ]
    doc["costs"]["other"] = doc["costs"]["main"]
    for name, node in list(doc["components"].items()):
        doc["components"][name + "2"] = dict(node, scope="other", bind=dict(node.get("bind", {})))
    doc["links"] += [[p.replace(".", "2.") for p in link] for link in doc["links"]]
    shared = replay(Model(doc))
    assert shared["finish_ns"] == shared["busy_ns"]["transfer"] == 8
    doc["resources"]["second"] = dict(doc["resources"]["link"])
    doc["components"]["stage2"]["bind"]["link"] = "second"
    assert replay(Model(doc))["finish_ns"] == 4


@pytest.mark.parametrize("bad", ["credit", "engine", "config", "duplicate", "job", "scope", "zero"])
def test_no_partial_results_for_invalid_pipeline(model, bad):
    from infragym.pipeline import replay

    d = model.document
    if bad == "credit":
        d["links"].pop()
    elif bad == "engine":
        d["components"]["gpu"]["bind"]["engines"] = "ring"
    elif bad == "config":
        d["components"]["stage"]["params"] = {"delay": 1}
    elif bad == "duplicate":
        d["inputs"][1]["payload"][0] = "A"
    elif bad == "job":
        d["inputs"][0]["payload"][2] = -1
    elif bad == "scope":
        d["costs"]["main"].remove("compute")
    else:
        d["resources"]["ring"]["capacity"] = 0
    with pytest.raises((ValueError, RuntimeError)):
        replay(Model(d))


def test_cli_replaces_saves_and_replays_without_an_agent(model, tmp_path):
    file = tmp_path / "alternative.json"

    def launch(*args):
        return subprocess.run(
            [sys.executable, "-m", "infragym", *args],
            capture_output=True,
            text=True,
            encoding="utf8",
        )

    first = launch(EXAMPLE, "--policy", "shortest_compute", "--save-model", file)
    assert first.returncode == 0, first.stderr
    second = launch(file)
    assert second.returncode == 0, second.stderr
    assert first.stdout == second.stdout
    assert json.loads(first.stdout)["finish_ns"] == 18 * MS

    broken = tmp_path / "broken.json"
    broken.write_text('{"version": 73}', encoding="utf8")
    bad = launch(broken)
    assert bad.returncode != 0 and not bad.stdout and "Traceback" not in bad.stderr


def test_fractional_link_rate_never_rounds_cli_time(model, tmp_path):
    from fractions import Fraction

    from infragym.pipeline import replay

    doc = model.document
    doc["inputs"] = [{"at_ns": 0, "to": "queue.arrive", "payload": ["one", 0, 1, 0]}]
    doc["resources"]["link"]["capacity"] = "3/2"
    path = tmp_path / "fractional.json"
    Model(doc).save(path)
    assert replay(Model.load(path))["finish_ns"] == Fraction(2, 3)
    output = subprocess.check_output([sys.executable, "-m", "infragym", path])
    assert json.loads(output)["finish_ns"] == "2/3"


@pytest.mark.parametrize("invalid", ["1/0", "-1/3", "abc", True, 0.33])
def test_bad_rate(model, invalid):
    from infragym.pipeline import replay

    data = model.document
    data["resources"]["link"]["capacity"] = invalid
    with pytest.raises(ValueError):
        replay(Model(data))


def test_bounded_buffers_and_independent_activation_orders(model):
    from random import Random

    from infragym.pipeline import components

    rng = Random(1228)
    for _ in range(12):
        doc = model.document
        doc["resources"]["ring"]["capacity"] = rng.randrange(1, 5)
        doc["resources"]["cores"]["capacity"] = rng.randrange(1, 4)
        doc["components"]["queue"]["params"]["window"] = rng.randrange(1, 7)
        doc["components"]["stage"]["params"]["visibility_ns"] = rng.randrange(3)
        doc["inputs"] = [
            {
                "at_ns": rng.randrange(20),
                "to": "queue.arrive",
                "payload": [f"item-{i}", rng.randrange(4), rng.randrange(12), rng.randrange(10)],
            }
            for i in range(20)
        ]
        sim = Model(doc).build(components(), trace=True)
        out = sim.run()
        assert out.reason == "Completed"
        assert len(out.states["queue"].completed) == 20
        assert not out.capacity[1] and not out.capacity[2]
        assert out == Model(doc).build(components(), local=False, defer_solve=False).run()


def test_late_telemetry_does_not_change_workload_makespan(model):
    from infragym.pipeline import replay

    doc = model.document
    doc["components"]["queue"]["sources"] = ["telemetry"]
    doc["snapshots"] = [
        dict(
            source_id="telemetry",
            source_epoch=1,
            key="load",
            version=1,
            sampled_at=1,
            delivered_at=50 * MS,
            value=1,
        )
    ]
    report = replay(Model(doc))
    assert report["finish_ns"] == 19 * MS
    assert report["simulation_end_ns"] == 50 * MS
