"""Scope and stage identity must come from a declared mapping, not wall-clock coincidence."""

from fractions import Fraction

import pytest

from infrarig import Span, analysis


def test_global_concurrency_is_not_local_overlap():
    spans = [
        Span("copy0:j:transfer", 0, 3, "COMPLETED"),
        Span("gpu0:j:compute", 3, 7, "COMPLETED"),
        Span("copy1:j:transfer", 0, 6, "COMPLETED"),
        Span("gpu1:j:compute", 6, 8, "COMPLETED"),
    ]
    devices = {"copy0": "node0", "gpu0": "node0", "copy1": "node1", "gpu1": "node1"}
    assert analysis.summarize(spans)["overlap_ns"] == 3
    scoped = analysis.summarize_by_scope(iter(spans), devices)
    assert scoped["node0"]["overlap_ns"] == scoped["node1"]["overlap_ns"] == 0
    assert scoped["node0"]["jobs"]["j"] == {"transfer": (0, 3), "compute": (3, 7)}
    assert scoped["node1"]["jobs"]["j"] == {"transfer": (0, 6), "compute": (6, 8)}


def test_simultaneous_stages_are_unioned_on_each_side_before_intersection():
    spans = [
        Span("nic:j:dispatch", 1, 4, "COMPLETED"),
        Span("nic:k:dispatch", 2, 3, "COMPLETED"),
        Span("nic:l:combine", 3, 5, "COMPLETED"),
        Span("gemm:j:expert", Fraction(3, 2), 4, "COMPLETED"),
        Span("attn:k:attention", 2, 7, "COMPLETED"),
        Span("nic:r:combine", 6, 8, "COMPLETED"),
        Span("other:b:transfer", 1, 9, "COMPLETED"),
    ]
    config = dict(
        stages=["dispatch", "combine", "expert", "attention"],
        overlap=[["dispatch", "combine"], ["expert", "attention"]],
    )
    scopes = {"nic": "gpu", "gemm": "gpu", "attn": "gpu", "dma1": "idle"}
    report = analysis.summarize_by_scope(reversed(spans), scopes, **config)
    assert report["gpu"] == analysis.summarize(spans, **config)
    # Communication [1,5) + [6,8), computation [1.5,7).
    assert report["gpu"]["overlap_ns"] == Fraction(9, 2)
    assert report["gpu"]["sum_ns"]["dispatch"] == 4
    assert report["gpu"]["busy_ns"]["dispatch"] == 3
    assert report["idle"]["busy_ns"] == dict.fromkeys(config["stages"], 0)
    assert report["idle"]["jobs"] == {}


def test_single_stage_and_implicit_selection_from_custom_overlap():
    spans = [Span("a:x:send", 0, 4, "COMPLETED"), Span("b:y:restore", 2, 7, "COMPLETED")]
    assert analysis.summarize(spans, stages=["send"])["busy_ns"] == {"send": 4}
    assert analysis.summarize(spans, overlap=("send", "restore"))["overlap_ns"] == 2


@pytest.mark.parametrize("mapping", [{}, {"unmapped": ""}, {"unmapped": None}])
def test_missing_scope_never_defaults_to_an_implicit_device(mapping):
    with pytest.raises(ValueError, match="scope"):
        analysis.summarize_by_scope([Span("unmapped:j:compute", 0, 1, "COMPLETED")], mapping)


@pytest.mark.parametrize(
    "options",
    [
        {"stages": "compute"},
        {"stages": []},
        {"stages": ["compute", "compute"]},
        {"stages": ["bad:name"]},
        {"overlap": "ab"},
        {"overlap": ["dispatch"]},
        {"overlap": ["send", []]},
        {"overlap": [["transfer", "compute"], "compute"]},
        {"overlap": ["send", "compute"], "stages": ["combine", "compute"]},
    ],
)
def test_invalid_stage_selection_fails_even_with_no_work(options):
    with pytest.raises(ValueError):
        analysis.summarize_by_scope([], {}, **options)
