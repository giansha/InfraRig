from copy import deepcopy
from statistics import mean

from experiments.evoengine.graph import Costs, run
from experiments.evoengine.study import boundaries, evaluate, load_observations


def test_boot_capture_versus_cold_hit_and_unused_bucket():
    costs = Costs(100, 80, 55)
    arrivals = [(0, False), (200, True), (400, True)]

    preload = run("pre_capture", costs, arrivals)
    demand = run("on_demand", costs, arrivals)
    assert preload["ttft_ns"] == [155, 80, 80]
    assert demand["ttft_ns"] == [100, 135, 80]
    assert demand["busy_ns"] == preload["busy_ns"] == 315
    assert preload["capture_end_ns"] == 55
    assert demand["capture_end_ns"] == 255
    assert run("on_demand", costs, [(0, False)])["capture_count"] == 0
    assert run("pre_capture", costs, [(0, False)])["capture_count"] == 1


def test_busy_and_mean_ttft_cross_at_different_cold_burst_sizes():
    costs = Costs(100, 80, 60)
    limits = boundaries(costs)
    assert limits["strict_busy_hits"] == 4  # At three hits, busy time ties.
    assert limits["strict_boot_burst_mean_hits"] == 6  # At five hits, mean TTFT ties.
    for count in (3, 4, 5, 6):
        requests = [(0, True)] * count
        eager = run("eager", costs, requests)
        graph = run("on_demand", costs, requests)
        assert graph["capture_count"] == 1
        assert (graph["busy_ns"] < eager["busy_ns"]) == (count >= 4)
        assert (mean(graph["ttft_ns"]) < mean(eager["ttft_ns"])) == (count >= 6)


def test_screen_projection_excludes_service_candidate_measurements():
    observations = load_observations()
    updated = deepcopy(observations)
    updated["rtx4090"]["service"]["replay_ns"] += 100_000_000
    updated["rtx4090"]["service"]["capture_ns"] += 100_000_000
    updated["rtx4090"]["profile"]["after_graph_gap_ns"] += 10_000_000

    before, after = evaluate(observations), evaluate(updated)
    assert before["screen_to_service"] == after["screen_to_service"]
    assert before["forecast_example"] == after["forecast_example"]
    assert before["service_anchored"] != after["service_anchored"]
