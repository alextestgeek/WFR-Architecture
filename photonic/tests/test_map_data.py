"""Consistency of the map data, the generated docs, and repository hygiene."""
import json
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(ROOT)
STATUSES = {"alive", "check", "theory", "tech", "pruned", "limit"}


@pytest.fixture(scope="module")
def data():
    with open(os.path.join(ROOT, "data", "photonic_map.json"), encoding="utf-8") as f:
        return json.load(f)


def test_node_counts_and_statuses(data):
    nodes = data["nodes"]
    assert len(nodes) == 45
    assert all(n["status"] in STATUSES for n in nodes)
    ideas = [n for n in nodes if n["line"] in ("compute", "memory", "noise")]
    assert len(ideas) == 39
    count = {s: sum(1 for n in ideas if n["status"] == s) for s in STATUSES}
    assert count == {"alive": 11, "check": 12, "tech": 6, "theory": 1, "pruned": 9, "limit": 0}  # test 1 moved one node, test 2 added one
    assert sum(1 for n in nodes if n["status"] == "limit") == 3


def test_ids_unique_and_evidence_range(data):
    ids = [n["id"] for n in data["nodes"]]
    assert len(ids) == len(set(ids))
    rated = [n for n in data["nodes"] if n.get("evidence") is not None]
    assert len(rated) == 7
    assert all(1 <= n["evidence"] <= 5 for n in rated)


def test_three_syntheses(data):
    assert [s["id"] for s in data["syntheses"]] == ["S1", "S2", "S3"]


def test_six_tests_two_run(data):
    assert len(data["plan"]) == 6
    assert [p["n"] for p in data["plan"]] == [1, 2, 3, 4, 5, 6]
    text = open(os.path.join(ROOT, "docs", "threshold-tests.md"), encoding="utf-8").read()
    assert text.count("Status: planned, not run.") == 4
    assert text.count("**Status: run") == 2


def test_source_links_resolve():
    sources = open(os.path.join(ROOT, "docs", "sources.md"), encoding="utf-8").read()
    anchors = set(re.findall(r'<a id="([^"]+)"', sources))
    assert len(anchors) > 80
    for name in os.listdir(os.path.join(ROOT, "docs")):
        if not name.endswith(".md"):
            continue
        text = open(os.path.join(ROOT, "docs", name), encoding="utf-8").read()
        for key in re.findall(r"sources\.md#([A-Za-z0-9_]+)", text):
            assert key in anchors, f"{name} links to missing source key {key}"
    readme = open(os.path.join(ROOT, "README.md"), encoding="utf-8").read()
    for key in re.findall(r"sources\.md#([A-Za-z0-9_]+)", readme):
        assert key in anchors, key


def test_relative_links_resolve():
    for base, names in (
        (ROOT, ["README.md"]),
        (os.path.join(ROOT, "docs"), [n for n in os.listdir(os.path.join(ROOT, "docs")) if n.endswith(".md")]),
        (os.path.join(ROOT, "experiments"), ["README.md"]),
    ):
        for name in names:
            text = open(os.path.join(base, name), encoding="utf-8").read()
            for target in re.findall(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", text):
                path = target.split("#")[0]
                if path and not path.startswith("photonic/"):  # those are written for the main README
                    assert os.path.exists(os.path.normpath(os.path.join(base, path))), f"{name}: {target}"


def test_required_files_exist():
    diagram = "reasoning_" + "hour" + "glass"
    for rel in ("README.md", "docs/assumptions.md", "docs/theory.md", "docs/hypotheses.md", "docs/history.md", "docs/methodology.md",
                "docs/map.md", "docs/map.png", "docs/map.svg", "docs/excluded.md", "docs/sources.md",
                "docs/threshold-tests.md", "docs/assets/hero_phase_diffusion.png",
                "docs/assets/" + diagram + ".png", "docs/assets/" + diagram + ".svg",
                "scripts/render_" + diagram + ".py"):
        assert os.path.exists(os.path.join(ROOT, rel)), rel


def test_no_internal_nicknames_or_personal_paths():
    # words kept out of the public text; built from fragments so this file does not match itself
    banned = [("lo" + "om"), ("wea" + "ver"), ("Тка" + "ч"), ("тка" + "ч"), ("hour" + "glass"), ("ство" + "л")]
    pat = re.compile("|".join(banned), re.IGNORECASE)
    # The diagram's file names are the public paths. They are not used as wording in the prose.
    diagram = "reasoning_" + "hour" + "glass"
    allowed_names = (
        "render_" + diagram + ".py",
        diagram + ".png",
        diagram + ".svg",
    )
    personal = re.compile("/Users/|/home/box|/workspace/")
    for top in (ROOT, os.path.join(REPO, "legacy")):
        for base, dirs, files in os.walk(top):
            dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "venv", "tests")]
            for name in files:
                if not name.endswith((".md", ".py", ".json", ".txt", ".out", ".log", ".svg", ".ini")):
                    continue
                path = os.path.join(base, name)
                text = open(path, encoding="utf-8", errors="ignore").read()
                for allowed in allowed_names:
                    text = text.replace(allowed, "")
                assert not pat.search(text), f"banned word in {path}: {pat.search(text).group(0)}"
                assert not personal.search(text), f"personal path in {path}: {personal.search(text).group(0)}"
