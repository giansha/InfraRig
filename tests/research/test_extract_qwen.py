"""Evidence extraction uses tiny synthetic logs, never a live server or a model."""

import json
from pathlib import Path

import pytest

from experiments.qwen.extract import observations


@pytest.fixture
def logs():
    def batch(new, cached, pending):
        return (
            f"Prefill batch, #new-seq: 1, #new-token: {new}, #cached-token: {cached}, "
            f"#running-req: 0, #queue-req: 0, #pending-token: {pending}, "
            "cuda graph: False, input throughput (token/s): 37.07"
        )

    server = [
        "Setting page size to 4 for compressed QSA",
        "server_args={'model_path': 'Qwen4-35B-A3B', 'page_size': 4}",
        "chunked_prefill_size=8, context_len=100",
        "x\ry\rz",  # LF physical lines, progress output uses internal carriage returns.
        batch(1, 0, 0),  # health check
        batch(8, 0, 5),
        batch(5, 0, 0),
        batch(1, 12, 0),
        batch(2, 0, 0),  # unrelated short probe
    ]
    client = [
        {"stage": "candidate-ready", "mode": "exact_v", "settings": {"context_length": 100}},
        {"test": "exact_v-90K", "ttft_s": 1.002, "seconds": 1.018, "cache_delta": {}},
        {
            "test": "exact_v-90K-restored",
            "ttft_s": 0.145,
            "seconds": 0.234,
            "cache_delta": {"host": 12},
        },
    ]
    for row in client[1:]:
        row.update(prompt_tokens=13, completion_tokens=4, answer="DO NOT COPY", logprobs=["secret"])
    return client, server


def parse(logs):
    client, server = logs
    return observations("pv", "exact_v", ("90K", "90K-restored"), client, server)


def test_align_client_and_server_by_sequence_and_lengths_without_copying_content(logs):
    cold, hit = parse(logs)
    assert (cold["ttft_ms"], cold["elapsed_ms"], hit["ttft_ms"]) == (1002, 1018, 145)
    assert cold["chunk_tokens"] == [8, 5]
    assert cold["server_lines"] == [6, 7]
    assert hit["server_lines"] == [8, 8] and hit["client_line"] == 3
    assert hit["host_tokens"] == hit["cached_tokens"] == 12
    assert hit["new_tokens"] == 1 and hit["prompt_tokens"] == 13
    assert hit["host_read_ms"] is None and hit["page_size"] == 4
    assert hit["cuda_graph"] is False
    assert (cold["split"], hit["split"]) == ("calibration", "diagnostic")
    assert "DO NOT COPY" not in json.dumps(cold)
    assert "secret" not in json.dumps(hit)


@pytest.mark.parametrize(
    "problem", ["order", "count", "cache", "pending", "missing", "extra", "busy"]
)
def test_mismatched_requests_cannot_be_silently_paired(logs, problem):
    client, server = logs
    if problem == "order":
        client[1:] = reversed(client[1:])
    elif problem == "count":
        client[1]["prompt_tokens"] += 1
    elif problem == "cache":
        client[2]["cache_delta"]["host"] = 8
    elif problem == "pending":
        server[5] = server[5].replace("pending-token: 5", "pending-token: 6")
    elif problem == "missing":
        server.pop(7)
    elif problem == "extra":
        server.append(server[7])
    else:
        server[7] = server[7].replace("running-req: 0", "running-req: 1")
    with pytest.raises(ValueError):
        parse(logs)


def test_missing_or_out_of_order_timestamps_are_not_durations(logs):
    client, _ = logs
    client[1]["ttft_s"] = 3.2
    with pytest.raises(ValueError):
        parse(logs)
    client[1]["ttft_s"] = None
    with pytest.raises(ValueError):
        parse(logs)


def test_repeated_mode_is_ambiguous(logs):
    client, _ = logs
    client.insert(1, client[0])
    with pytest.raises(ValueError):
        parse(logs)


def test_frozen_data_separates_lengths_and_builds():
    path = Path(__file__).resolve().parents[2] / "experiments/qwen/data/observations.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["requests"]
    assert len(rows) == 22
    assert [
        (r["mode"], r["ttft_ms"], r["server_lines"]) for r in rows if r["split"] == "diagnostic"
    ] == [("exact_v", 166, [541, 541]), ("fp4_pv", 145, [543, 543])]
    assert [r["ttft_ms"] for r in rows if r["split"] == "holdout"] == [29165, 32608]
    for r in rows:
        assert (r["split"] == "transfer_holdout") == (r["group"] == "indexer")
        assert r["cached_tokens"] + sum(r["chunk_tokens"]) == r["prompt_tokens"]
        assert r["host_tokens"] == r["cached_tokens"]
        assert r["page_size"] == 64 and r["chunk_size"] == 2048
        assert r["host_read_ms"] is None
        if r["case"] == "90K-restored":
            assert r["chunk_tokens"] == [23 if r["group"] == "pv" else 24]
            assert r["host_tokens"] == 90496
    for source in data["sources"].values():
        assert len(source["sha256"]) == 64 and source["lines"]
        assert not Path(source["path"]).is_absolute()
