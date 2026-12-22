import pytest

from experiments.evoengine.bucket_graph import Bucket, Policy, run
from experiments.evoengine.campaign_plan import build_plan
from experiments.evoengine.campaign_study import evaluate
from experiments.evoengine.qwen_campaign_round import score
from infrarig import SimPyScheduler


@pytest.fixture(scope="module")
def long_burst():
    return evaluate("burst_1536", "limited")


def test_capture_is_charged_once_and_delays_requests_in_fifo_order():
    costs = {"s": Bucket(80, 50, 70, 50, 200), "l": Bucket(100, 60, 90, 60, 300)}
    arrivals = [(0, "s"), (0, "l"), (10, "s")]
    preloaded = run(Policy("startup", ("s",)), costs, arrivals, 300)
    demand = run(Policy("demand", ("s",)), costs, arrivals, 300)
    assert (preloaded["busy_ms"], preloaded["mean_ttft_ms"]) == (270, (120 + 220 + 260) / 3)
    assert (preloaded["ready_increment_ms"], preloaded["capture_end_ms"]) == (70, {"s": 70})
    assert (demand["busy_ms"], demand["mean_ttft_ms"]) == (250, (100 + 200 + 240) / 3)
    assert (demand["ready_increment_ms"], demand["capture_end_ms"]) == (0, {"s": 50})
    with pytest.raises(ValueError, match="memory envelope"):
        run(Policy("startup", ("s", "l")), costs, arrivals, 300)


def test_arrival_order_changes_timeline_choice_but_not_profile_choice(long_burst):
    short_burst = evaluate("burst_1024", "limited")
    assert short_burst["profile_choice"] == long_burst["profile_choice"] == "demand-1024"
    assert short_burst["timeline_choice"] == "startup-1024"
    assert long_burst["timeline_choice"] == "startup-1536"
    assert long_burst["excluded"]["demand-1024-1536"]["required_mib"] == 880
    assert long_burst["excluded"]["startup-1024-1536"]["required_ready_increment_ms"] == 2670


def test_plan_preserves_reference_and_abstention(long_burst):
    inputs = {
        "task_slug": "fixture",
        "direction_id": "graph",
        "base_commit": "a" * 40,
        "evidence_path": "reports/study.json",
        "costs": (10, 20),
    }
    plan = build_plan(long_burst, **inputs)
    assert plan["purpose"] == "diagnostic"
    assert plan["alternatives"][0]["option"] == "demand-1024"
    assert plan["expected_gain_percent"][0] > 0
    assert plan["evidence_paths"] == ["reports/study.json"]
    assert build_plan(long_burst, **inputs, task_path="tasks/fix.md")["schema_version"] == 2
    cold = evaluate("cold_burst_1536", "limited")
    assert cold["timeline_choice"] is None
    with pytest.raises(ValueError, match="no unique disagreement"):
        build_plan(cold, **inputs)


def test_bucket_timeline_matches_simpy(long_burst):
    pytest.importorskip("simpy")
    assert evaluate("burst_1536", "limited", scheduler=SimPyScheduler) == long_burst


def test_live_score_keeps_latency_and_startup_feasibility_separate():
    forecast = {
        "arrivals": [[0, 1536]],
        "run_order": [["eager", "startup-1536", "demand-1024"]],
        "reference": "demand-1024",
        "candidate": "startup-1536",
        "gain_percent_interval": [30, 36],
        "budget": {"graph_mib": 500, "incremental_ready_ms": 1800},
    }
    rows = [
        {
            "arm": arm,
            "block": 0,
            "position": i,
            "forecast_sha256": "fixture",
            "ttft_ns": [ttft],
            "service_ns": [ttft],
            "first_token_ids": [62],
            "graph_replay_segments": [55 if i == 1 else 0],
            "prompt_sha256": "shared prompt",
            "peak_board_mib": 24000,
            "start_to_ready_ns": 4_000_000_000,
            "capture_ns": 2_000_000_000 if i == 1 else None,
        }
        for i, (arm, ttft) in enumerate(
            zip(forecast["run_order"][0], (100_000_000, 66_000_000, 100_000_000), strict=True)
        )
    ]
    result = score(forecast, "fixture", rows)
    assert result["blocks_inside_forecast_interval"] == 1
    assert result["blocks"][0]["beats_eager"]
    assert not result["candidate_supported"]
    with pytest.raises(ValueError, match="different forecast"):
        score(forecast, "changed", rows)
