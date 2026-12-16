"""Hand-calculated pipeline summaries and integration with the reference kernel."""

from fractions import Fraction

import pytest

import infrarig as g
from infrarig.analysis import summarize


def test_nested_and_disjoint_work_is_counted_once_per_busy_stage():
    # Transfer union [0, 6) + [8, 10), compute union [3, 9).
    # Their intersection is [3, 6) + [8, 9), even at four-way concurrency.
    spans = [
        g.Span("gpu:a:compute", 3, 9, "COMPLETED"),
        g.Span("dma:c:transfer", 8, 10, "COMPLETED"),
        g.Span("cpu:b:prepare", 1, 2, "COMPLETED"),
        g.Span("gpu:d:compute", 4, 5, "COMPLETED"),
        g.Span("dma:b:transfer", 2, 6, "COMPLETED"),
        g.Span("cpu:c:prepare", 0, 2, "COMPLETED"),
        g.Span("dma:e:transfer", 0, 6, "COMPLETED"),
    ]
    expected = {
        "busy_ns": {"prepare": 2, "transfer": 8, "compute": 6},
        "sum_ns": {"prepare": 3, "transfer": 12, "compute": 7},
        "overlap_ns": 4,
        "jobs": {
            "a": {"compute": (3, 9)},
            "b": {"prepare": (1, 2), "transfer": (2, 6)},
            "c": {"prepare": (0, 2), "transfer": (8, 10)},
            "d": {"compute": (4, 5)},
            "e": {"transfer": (0, 6)},
        },
        "segments": {
            "a": {"compute": ((3, 9),)},
            "b": {"prepare": ((1, 2),), "transfer": ((2, 6),)},
            "c": {"prepare": ((0, 2),), "transfer": ((8, 10),)},
            "d": {"compute": ((4, 5),)},
            "e": {"transfer": ((0, 6),)},
        },
    }
    assert summarize(iter(spans)) == expected
    assert summarize(reversed(spans)) == expected


def test_kernel_spans_retain_fractional_ns_and_zero_length_stages():
    def react(state, event, view):
        if isinstance(event, g.Message):
            return state, (
                g.Start("gpu:a:compute", g.Fixed(Fraction(2, 3))),
                g.Start("cpu:b:prepare", g.Fixed(0)),
                g.Start("dma:b:transfer", g.Flow(1, (("link", 1),))),
            )
        return state, ()

    simulation = g.Simulation(flows={"link": 3})
    simulation.component("pipeline", react, flows=("link",))
    simulation.send(0, "pipeline", "go")
    report = summarize(simulation.run().spans)
    assert report["overlap_ns"] == Fraction(1, 3)
    assert report["busy_ns"] == {
        "prepare": 0,
        "transfer": Fraction(1, 3),
        "compute": Fraction(2, 3),
    }
    assert report["jobs"]["b"] == {"prepare": (0, 0), "transfer": (0, Fraction(1, 3))}
    assert report["segments"]["b"]["prepare"] == ((0, 0),)


def test_empty_and_unrelated_activities_do_not_create_jobs():
    expected = {
        "busy_ns": {"prepare": 0, "transfer": 0, "compute": 0},
        "sum_ns": {"prepare": 0, "transfer": 0, "compute": 0},
        "overlap_ns": 0,
        "jobs": {},
        "segments": {},
    }
    assert summarize([]) == expected
    unrelated = ["gate:dispatch:0", "compute", ":j:compute", "x::transfer", "y:z:k:prepare"]
    assert summarize(g.Span(name, 0, 1, "STOPPED") for name in unrelated) == expected


def test_repeated_external_activity_id_preserves_gaps_and_counts_overlap_once():
    # Compute union [0, 2) + [3, 4.5) includes a half-ns overlap and a 1 ns gap.
    spans = [
        g.Span("gpu:req1:compute", 3, Fraction(9, 2), "COMPLETED"),
        g.Span("gpu:req1:compute", 1, 2, "COMPLETED"),
        g.Span("link:req1:transfer", 0, 4, "COMPLETED"),
        g.Span("gpu:req1:compute", 0, Fraction(3, 2), "COMPLETED"),
    ]
    report = summarize(iter(spans))
    assert report == summarize(reversed(spans))
    assert report["sum_ns"]["compute"] == 4
    assert report["busy_ns"]["compute"] == Fraction(7, 2)
    assert report["overlap_ns"] == 3
    expected = [(0, Fraction(3, 2)), (1, 2), (3, Fraction(9, 2))]
    assert report["jobs"]["req1"] == {"compute": expected, "transfer": (0, 4)}
    assert report["segments"]["req1"] == {"compute": tuple(expected), "transfer": ((0, 4),)}


def test_kernel_layer_prefetch_preserves_the_compute_gap():
    # One request. Start the next layer's transfer while computing layer 0.
    def react(state, event, view):
        if isinstance(event, g.Message):
            return state, (g.Start("cpu:r:prepare", g.Fixed(1)),)
        match event.activity_id:
            case "cpu:r:prepare":
                effects = (g.Start("dma:r:transfer:L0", g.Flow(3, (("link", 1),))),)
            case "dma:r:transfer:L0":
                effects = (
                    g.Start("gpu:r:compute:L0", g.Fixed(2)),
                    g.Start("dma:r:transfer:L1", g.Flow(4, (("link", 1),))),
                )
            case "dma:r:transfer:L1":
                effects = (g.Start("gpu:r:compute:L1", g.Fixed(2)),)
            case _:
                effects = ()
        return state, effects

    sim = g.Simulation(flows={"link": 1})
    sim.component("pipeline", react, flows=("link",))
    sim.send(0, "pipeline", "go")
    report = summarize(sim.run().spans)
    assert report["segments"]["r"] == {
        "prepare": ((0, 1),),
        "transfer": ((1, 4), (4, 8)),
        "compute": ((4, 6), (8, 10)),
    }
    assert report["busy_ns"] == report["sum_ns"] == {"prepare": 1, "transfer": 7, "compute": 4}
    assert report["overlap_ns"] == 2


def test_distinct_actors_and_segments_with_same_bounds_count_as_separate_work():
    ids = ("gpu0:job9:compute:L0", "gpu1:job9:compute:L0", "gpu1:job9:compute:L1")
    report = summarize(g.Span(name, 0, 2, "COMPLETED") for name in ids)
    assert report["segments"]["job9"]["compute"] == ((0, 2), (0, 2), (0, 2))
    assert report["sum_ns"]["compute"] == 6
    assert report["busy_ns"]["compute"] == 2


@pytest.mark.parametrize("name", ["gpu:req1:compute", "gpu:req1:compute:L1"])
def test_exact_duplicate_activity_and_bounds_are_rejected_even_if_out_of_order(name):
    with pytest.raises(ValueError, match=f"duplicate.*{name}"):
        summarize(
            [
                g.Span(name, 1, 3, "COMPLETED"),
                g.Span(name, 0, 1, "COMPLETED"),
                g.Span(name, Fraction(1), Fraction(3), "COMPLETED"),
            ]
        )


@pytest.mark.parametrize("outcome", ["DRAINED", "STOPPED"])
@pytest.mark.parametrize("name", ["dma:j:transfer", "dma:j:transfer:L1"])
def test_unsuccessful_work_cannot_be_silently_charged_as_success(outcome, name):
    with pytest.raises(ValueError, match=f"{name}.*{outcome}"):
        summarize([g.Span(name, 0, 1, outcome)])


@pytest.mark.parametrize("start,end", [(1, 0), (-1, 2), (0, 0.2)])
def test_invalid_intervals_are_rejected(start, end):
    with pytest.raises(ValueError):
        summarize([g.Span("cpu:j:prepare", start, end, "COMPLETED")])
