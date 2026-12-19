"""Keep the post-reveal evidence separate from the frozen evaluation."""

from hashlib import sha256
import csv
import json
from statistics import median

import pytest

from experiments.grouped.diagnosis import ROOT, interleaved, phases, prepare, report


def test_frozen_baseline_sources_and_paired_controls(tmp_path):
    data = json.loads((ROOT / "diagnosis.json").read_text())
    old = json.loads((ROOT / "observed.json").read_text())
    assert data["sha256"]["t6.exe"] == old["binary_sha256"]
    for phase in (False, True):
        name = "phase.cu" if phase else "diagnostic.cu"
        path = tmp_path / name
        prepare(path, phase)
        # Captured with a Windows compiler using CRLF source.
        text = path.read_text()
        assert sha256(text.replace("\n", "\r\n").encode()).hexdigest() == data["sha256"][name]
        assert text.count("int main(") == 1
    rows = report(data)
    assert len(rows) == 6
    for i, r in enumerate(rows):
        assert r["trace"]["gap"] < 100 and r["trace"]["body"] > 20000
        assert r["last_warp_load_cycles"] > r["predicted_cycles"]
        assert r["waves_per_warp_tile"] == 24
        assert r["span_cycles"] > 3 * r["predicted_cycles"]
        assert r["shared_floor_ns"] + 1000 < r["original_ns"]
        assert r["effective_ghz_if_same_work"] == pytest.approx(2 if i < 3 else 2.45, abs=0.02)
        assert data["local_phases"][str(i + 6)]["sms"] == 36
        for variants in r["variants"].values():
            assert variants[2] < variants[0]
    assert data["remote_ncu"]["diag2"]["product/616"]["long_pct"] > 75
    assert data["remote_ncu"]["diag2"]["staged/616"]["long_pct"] < 35
    assert data["remote_ncu"]["even"]["product/616"]["l2_hit_pct"] > 100


def test_private_ir_requires_explicit_delays():
    pytest.importorskip("tilesight")
    from experiments.grouped.tile_probe import pipeline_probe, probe

    base, delayed = probe(), probe(10)
    for name in ("main/sync1", "main/sync2"):
        assert base["ops"][name]["ns"] == 0
        assert delayed["ops"][name]["ns"] == pytest.approx(10)
    assert base["ops"]["main/load"]["extra_source"] == "default_zero"
    assert delayed["body_ns"] - base["body_ns"] == pytest.approx(30)
    serial, overlap = pipeline_probe(1), pipeline_probe(2)
    assert serial["body_ns"] == pytest.approx(1600)
    assert overlap["body_ns"] == pytest.approx(810)
    assert serial["ops"] == overlap["ops"] == {"main/k/load": 16, "main/k/compute": 16}


def test_published_samples_reproduce_diagnostic_slice():
    data = json.loads((ROOT / "diagnosis.json").read_text(encoding="utf8"))
    published = ROOT / "data"
    assert interleaved(published / "interleaved_4070.csv") == data["interleaved"]["4070"]
    assert interleaved(published / "interleaved_5090d.csv") == data["interleaved"]["5090D"]
    assert phases(published / "phase_4070.csv") == data["local_phases"]
    with (published / "graph_4070.csv").open(encoding="utf8", newline="") as file:
        rows = list(csv.DictReader(file))
    for case in ("even", "skew"):
        for tile in (4, 8, 16):
            group = [row for row in rows if row["case"] == case and int(row["m"]) == tile]
            assert len(group) == 21
            for field, expected in data["local_trace"][case][str(tile)].items():
                assert median(float(row[field]) for row in group) == expected
