"""A separate two-window application checks discovery, local replacement and resource use."""

from fractions import Fraction

import pytest

from infrarig import Model
from infrarig.analysis import summarize


def example():
    doc = {
        "version": 1,
        "metadata": {"scope": "two independent producers"},
        "resources": {"bus": {"kind": "flow", "unit": "B/ns", "capacity": 2}},
        "components": {},
        "costs": {},
        "links": [],
        "inputs": [],
    }
    for name in ("a", "b"):
        queue = f"q{name}"
        doc["costs"][name] = ["prepare", "transfer", "compute"]
        doc["components"][queue] = {"type": "admission@1", "scope": name, "params": {"window": 1}}
        doc["components"][name] = {"type": "fork_join@1", "scope": name, "bind": {"link": "bus"}}
        doc["links"] += [
            [f"{queue}.dispatch", f"{name}.dispatch"],
            [f"{name}.credit", f"{queue}.credit"],
        ]
        doc["inputs"].append({"at_ns": 0, "to": f"{queue}.arrive", "payload": [name, 10, 8, 7]})
    return Model(doc)


def test_shared_link_and_work_budgets_survive_local_expansion(tmp_path):
    from infrarig.library import components, refine

    parent = example()
    base = parent.build(components()).run()
    # Both 8-byte jobs share 2 B/ns for 8 ns. No compute survives to t=10.
    assert base.now == 18 and summarize(base.spans)["overlap_ns"] == 0
    child = refine(
        parent, "a", {"post_submit_compute"}, {"tail_ns": 5, "segments_ns": [[2, 2], [3, 3]]}
    )
    assert child.document["components"]["a"]["type"] == "submit_tail@1"
    unchanged = child.document
    unchanged["components"]["a"] = parent.document["components"]["a"]
    assert unchanged == parent.document
    path = tmp_path / "variant.json"
    child.save(path)
    out = Model.load(path).build(components()).run()
    assert out.now == 18 and summarize(out.spans)["overlap_ns"] == 5
    assert summarize(out.spans)["sum_ns"] == {"prepare": 20, "transfer": 16, "compute": 14}
    assert out.states["qa"].completed == (("a", 18),)


def test_segment_gaps_do_not_count_as_compute_or_make_work_vanish():
    from infrarig.library import components, refine

    child = refine(example(), "a", {"launch_gaps"}, {"segments_ns": [[2, 2], [3, 3]]})
    out = child.build(components()).run()
    # GPU [0,2) then [12,14) and [17,20), DMA [10,18).
    assert out.now == 20
    assert summarize(out.spans)["overlap_ns"] == 3
    assert summarize(out.spans)["sum_ns"]["compute"] == 14
    assert out.states["qb"].completed == (("b", 18),)
    assert out.states["qa"].completed == (("a", 20),)


def test_tail_waits_for_earlier_compute_and_supports_exact_ns():
    from infrarig.library import components, refine

    doc = example().document
    doc["inputs"] = [{"at_ns": 0, "to": "qa.arrive", "payload": ["c", 1, 8, 7]}]
    child = refine(Model(doc), "a", {"post_submit_compute"}, {"tail_ns": "3/2"})
    out = child.build(components()).run()
    seg = summarize(out.spans)["segments"]["c"]
    assert seg["compute"] == ((0, Fraction(11, 2)), (Fraction(11, 2), 7))
    assert out.now == 7


def test_registry_can_explain_missing_evidence_without_generating_code():
    import json

    from infrarig.library import describe, refine

    cards = json.loads(json.dumps(describe()))
    card = cards["submit_burst@1"]
    assert card["requires"] == {"link": ["flow", "B/ns"]}
    assert card["inputs"]["dispatch"]["schema"] == "job@1"
    assert card["needs"] == ["segments_ns"]
    with pytest.raises(ValueError, match="segments_ns"):
        refine(example(), "a", {"launch_gaps"}, {"tail_ns": 2})
    with pytest.raises(ValueError, match="unsupported"):
        refine(example(), "qa", {"post_submit_compute"}, {"tail_ns": 2})
    with pytest.raises(ValueError, match="unsupported"):
        refine(example(), "a", {"per_page_residency"}, {})


def test_no_copy_skips_tail_and_no_evidence_needed_to_keep_coarse_model():
    from infrarig.library import components, refine

    original = example()
    assert refine(original, "a", {"shared_link"}, {}).sha256 == original.sha256
    doc = original.document
    doc["inputs"][0]["payload"] = ["hit", 0, 0, 1]
    child = refine(Model(doc), "a", {"launch_gaps"}, {"segments_ns": [[8, 5]]})
    out = child.build(components()).run()
    assert out.states["qa"].completed == (("hit", 1),)


@pytest.mark.parametrize(
    "segments", [[], [[1, -2]], [[0, 0]], [[1, 2, 3]], [[False, 2]], [[0, "1/0"]], [[0, 0.1]]]
)
def test_reject_invalid_burst_before_simulation(segments):
    from infrarig.library import refine

    with pytest.raises(ValueError):
        refine(example(), "a", {"launch_gaps"}, {"segments_ns": segments})


def test_reject_overdrawn_compute_budget_at_dispatch():
    from infrarig.library import components, refine

    child = refine(example(), "a", {"post_submit_compute"}, {"tail_ns": 8})
    with pytest.raises(ValueError, match="compute"):
        child.build(components()).run()


def paired():
    graph = example().document
    del graph["components"]["qa"], graph["components"]["qb"]
    graph["components"]["source"] = {
        "type": "pair_sequence@1",
        "scope": "a",
        "params": {
            "pairs": [
                [["in-1", "1/2", 2, 0], ["out-1", 0, 0, 1]],
                [["in-2", 0, 0, 4], ["out-2", 1, 8, 1]],
            ]
        },
    }
    graph["links"] = [
        ["source.first", "a.dispatch"],
        ["a.credit", "source.first_done"],
        ["source.second", "b.dispatch"],
        ["b.credit", "source.second_done"],
    ]
    graph["inputs"] = [{"at_ns": 0, "to": "source.begin", "payload": None}]
    return Model(graph)


def test_serial_pairs_advance_on_credit_and_preserve_fractional_times():
    from infrarig.library import components

    result = paired().build(components()).run()
    assert result.now == Fraction(23, 2)
    assert result.states["source"] == 4
    finish = components()["pair_sequence@1"].finish
    params = paired().document["components"]["source"]["params"]
    assert finish(4, params) == {"completed_jobs": 4}
    with pytest.raises(RuntimeError):
        finish(3, params)
    assert summarize(result.spans)["segments"]["in-2"]["compute"] == (
        (Fraction(5, 2), Fraction(13, 2)),
    )


def test_sequence_rejects_crossed_feedback_and_duplicate_start():
    from infrarig.library import components

    doc = paired().document
    doc["links"][1][1], doc["links"][3][1] = doc["links"][3][1], doc["links"][1][1]
    with pytest.raises(ValueError, match="feedback"):
        Model(doc).build(components())
    doc = paired().document
    doc["inputs"] *= 2
    with pytest.raises(ValueError, match="already"):
        Model(doc).build(components()).run()


def test_pair_recipe_renders_an_equivalent_editable_graph():
    from infrarig.library import components, paired_windows

    jobs = paired().document["components"]["source"]["params"]["pairs"]
    graph = paired_windows(jobs, workers=("upload", "reduce"), link="nic", capacity=2)
    out = graph.build(components()).run()
    assert out.now == Fraction(23, 2)
    assert set(out.states) == {"driver", "upload", "reduce"}
    assert set(graph.document["resources"]) == {"nic"}
    with pytest.raises(ValueError):
        paired_windows(jobs, workers=("upload", "upload"), link="nic", capacity=2)


def test_local_custom_worker_cannot_override_or_be_rewritten_as_catalog_block():
    from infrarig.library import components, refine

    doc = example().document
    doc["components"]["b"]["type"] = "local@1"
    extra = {"local@1": components()["fork_join@1"]}
    updated = refine(Model(doc), "a", {"post_submit_compute"}, {"tail_ns": 5}, extra=extra)
    assert updated.document["components"]["b"] == doc["components"]["b"]
    with pytest.raises(ValueError, match="catalog"):
        refine(Model(doc), "b", {"post_submit_compute"}, {"tail_ns": 5}, extra=extra)
    with pytest.raises(ValueError, match="shadow"):
        refine(example(), "a", set(), {}, extra=components())


def test_second_unacknowledged_job_cannot_share_a_private_stream():
    from infrarig.library import components

    doc = example().document
    doc["components"]["qa"]["params"]["window"] = 2
    doc["inputs"].append({"at_ns": 0, "to": "qa.arrive", "payload": ["other", 2, 4, 1]})
    with pytest.raises(ValueError, match="one outstanding"):
        Model(doc).build(components()).run()
