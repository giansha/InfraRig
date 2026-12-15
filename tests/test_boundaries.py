"""Check package direction and the stable API against source and installed wheels."""

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest

import infragym as g


def test_runtime_is_self_contained():
    root = Path(g.__file__).parent
    forbidden = {"experiments", "review", "examples", "tests", "benchmarks"}
    for filename in root.rglob("*.py"):
        path = filename.relative_to(root).with_suffix("")
        assert path.stem not in {"strata", "qwen", "extract"}, path
        package = ".".join(("infragym", *path.parts[:-1]))
        for node in ast.walk(ast.parse(filename.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [resolve_name("." * node.level + (node.module or ""), package)]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in forbidden, (path, name)
                if path.parts[0] == "core" and name.startswith("infragym"):
                    assert name.startswith("infragym.core"), (path, name)
                if path.parts[0] in {"assembly", "components", "pipeline", "analysis"}:
                    assert not name.startswith("infragym.library"), (path, name)


def test_public_api_and_component_packages():
    from infragym.analysis import summarize
    from infragym.assembly import Model
    from infragym.components import SlotCache, StreamQueue
    from infragym.core.kernel import Simulation
    from infragym.library import components as library
    from infragym.library import describe
    from infragym.pipeline import components

    assert Simulation is g.Simulation and Model is g.Model
    assert StreamQueue().idle and not SlotCache().entries
    assert "staging@1" in components() and summarize([])["overlap_ns"] == 0
    assert components().keys() <= library().keys() == describe().keys()


@pytest.mark.parametrize("experiment", ["strata", "qwen"])
def test_research_entrypoints_are_separate_from_runtime(experiment):
    from importlib import import_module

    prefix = f"experiments.{experiment}."
    assert callable(import_module(prefix + "extract").extract)
    assert callable(import_module(prefix + "study").study)
    assert callable(import_module(prefix + "model").simulate)
