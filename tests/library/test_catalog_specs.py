"""Contract tests for catalog param_specs completeness and single-block CLI lookup."""

import json
import subprocess
import sys

from infragym.library import describe
from infragym.library.definitions import LAYERS


def test_every_needed_parameter_has_param_spec_and_valid_layer():
    catalog = describe()
    for name, card in catalog.items():
        assert card["layer"] in LAYERS, f"{name}: invalid layer {card['layer']!r}"
        specs = card["param_specs"]
        assert isinstance(specs, dict), f"{name}: param_specs must be a dict"
        missing = [p for p in card["needs"] if p not in specs]
        assert not missing, f"{name}: missing param_specs for {missing}"
        for param, desc in specs.items():
            assert isinstance(desc, str) and desc.strip(), f"{name}.{param}: empty param_spec"


def test_library_cli_single_block_and_layer_filter():
    raw = subprocess.check_output(
        [sys.executable, "-m", "infragym.library", "curve_op@1"], text=True
    )
    doc = json.loads(raw)
    assert list(doc) == ["curve_op@1"]
    assert doc["curve_op@1"]["layer"] == "operator"
    assert "prefill_points" in doc["curve_op@1"]["param_specs"]
    assert "x=0" in doc["curve_op@1"]["param_specs"]["prefill_points"]

    # Shorthand without @1 resolves to @1.
    short_raw = subprocess.check_output(
        [sys.executable, "-m", "infragym.library", "open_workload"], text=True
    )
    short_doc = json.loads(short_raw)
    assert list(short_doc) == ["open_workload@1"]
    assert "weight>=1" in short_doc["open_workload@1"]["param_specs"]["profiles"]

    # --layer filters cleanly by structural scale.
    ops_raw = subprocess.check_output(
        [sys.executable, "-m", "infragym.library", "--layer", "operator"], text=True
    )
    ops_doc = json.loads(ops_raw)
    assert {"gemm_op@1", "gqa_attention_op@1", "linear_attn_op@1", "grouped_moe_op@1"} <= set(
        ops_doc
    )
    assert all(card["layer"] == "operator" for card in ops_doc.values())
