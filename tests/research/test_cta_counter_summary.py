"""Check counter extraction and archived configuration identity."""

import csv
import json
from pathlib import Path

from review.ncu_cta_summary import METRICS, summarize


def test_ncu_extraction_reads_unicode_and_retains_repeats(tmp_path):
    files = []
    for sample in (1, 2):
        target = tmp_path / f"capture-{sample}.csv"
        headers = ["ID", "Kernel Name", "Grid Size", *METRICS.values()]
        with target.open("w", encoding="utf-16", newline="") as output:
            output.write("==PROF== Connected\n")
            writer = csv.writer(output, quoting=csv.QUOTE_ALL)
            writer.writerow(headers)
            writer.writerow(["", "", "", *(["unit"] * len(METRICS))])
            writer.writerow([0, "void staged<4, 1>()", "(616, 1, 1)", *([sample] * len(METRICS))])
        files.append(target)
    result = summarize(files)
    timing = result["configurations"]["m4_ahead1_grid616"]["duration_ns"]
    assert timing == {"median": 1.5, "samples": [1.0, 2.0]}
    assert len(result["source_sha256"]) == 2


def test_archived_wavefronts_and_source_signatures():
    path = Path("experiments/grouped/data/cta_ncu_repeat.json")
    data = json.loads(path.read_text(encoding="utf8"))
    assert len(data["source_sha256"]) == 3
    for tile, grid in ((4, 616), (8, 312), (16, 160)):
        entry = data["configurations"][f"m{tile}_ahead1_grid{grid}"]
        count = entry["shared_load_wavefronts"]["median"]
        assert count / (grid * (tile / 2) * 16) == 24


def test_archived_placement_keeps_per_sm_extremes():
    path = Path("experiments/grouped/data/cta_ncu_placement.json")
    data = json.loads(path.read_text(encoding="utf8"))["configurations"]
    for tile, grid, minimum, maximum in ((4, 616, 3, 4), (8, 312, 1, 2), (16, 160, 0, 1)):
        row = data[f"m{tile}_ahead1_grid{grid}"]
        assert row["cta_min"]["samples"] == [minimum] * 3
        assert row["cta_max"]["samples"] == [maximum] * 3
        assert row["cta_total"]["samples"] == [grid] * 3
