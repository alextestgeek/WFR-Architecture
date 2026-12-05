"""The reasoning diagram is drawn from the map, and its counts match the JSON."""
import importlib
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODULE = "render_reasoning_" + "hour" + "glass"
ASSET = "reasoning_" + "hour" + "glass"


@pytest.fixture(scope="module")
def diagram():
    return importlib.import_module(MODULE)


@pytest.fixture(scope="module")
def summary(diagram, data):
    return diagram.summarize(data)


@pytest.fixture(scope="module")
def data():
    import json
    with open(os.path.join(ROOT, "data", "photonic_map.json"), encoding="utf-8") as f:
        return json.load(f)


def test_counts_match_the_map(data, summary):
    ideas = [n for n in data["nodes"] if n["line"] in ("compute", "memory", "noise")]
    assert summary["n_ideas"] == len(ideas) == 38
    expected = {s: sum(1 for n in ideas if n["status"] == s) for s in summary["by_status"]}
    assert summary["by_status"] == expected
    assert summary["by_status"] == {"alive": 11, "tech": 4, "check": 12, "theory": 1, "pruned": 10}
    assert sum(summary["by_status"].values()) == 38
    assert [line["title"] for line in summary["lines"]] == ["Short computations", "Memory in phase", "Noise as a resource"]
    assert [len(line["ideas"]) for line in summary["lines"]] == [5, 26, 7]
    assert len(summary["limits"]) == 3
    assert [s["id"] for s in summary["syntheses"]] == ["S1", "S2", "S3"]
    assert [s["n_inputs"] for s in summary["syntheses"]] == [len(s["inputs"]) for s in data["syntheses"]]
    assert summary["hypothesis"] == data["theory"]["title"]


def test_script_writes_both_figures(diagram, summary):
    before = dict(summary["by_status"])
    diagram.main()
    # Rendering must not invent a second set of counts.
    again = diagram.summarize(diagram.load_map())
    assert again["by_status"] == before
    assert again["n_ideas"] == 38
    for ext in (".png", ".svg"):
        path = os.path.join(ROOT, "docs", "assets", ASSET + ext)
        assert os.path.getsize(path) > 1000, path
