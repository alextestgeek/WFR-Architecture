#!/usr/bin/env python3
"""Generate docs/map.md, docs/excluded.md, docs/threshold-tests.md and docs/sources.md from data/*.json."""
import json
import os

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
DOCS = os.path.join(HERE, "..", "docs")
d = json.load(open(os.path.join(DATA, "photonic_map.json"), encoding="utf-8"))
rec = json.load(open(os.path.join(DATA, "reference_records.json"), encoding="utf-8"))
nodes = d["nodes"]
by = {n["id"]: n for n in nodes}
LINE_TITLE = {"lines": "Lines", "compute": "Line 1: short computations", "memory": "Line 2: memory in phase", "noise": "Line 3: noise as a resource", "limits": "Fundamental limits"}


def ref_cite(key):
    r = d["refs"][key]
    if r["kind"] == "doi" and r["id"] in rec["crossref"]:
        c = rec["crossref"][r["id"]]
        return f"{c['author']} et al., \u201c{c['title']}\u201d, {c['journal']} ({c['year']}). <https://doi.org/{r['id']}>", "Crossref record found"
    if r["kind"] == "arxiv" and r["id"] in rec["arxiv"]:
        a = rec["arxiv"][r["id"]]
        return f"{a['first']} et al., \u201c{a['title']}\u201d, arXiv:{r['id']} ({a['date'][:4]}). <https://arxiv.org/abs/{r['id']}>", "arXiv record found"
    if r["kind"] == "none" and r["id"].startswith("http"):
        return f"{r['label']}. <{r['id']}>", "URL recorded, page not re-opened for this section"
    return f"{r['label']}.", "no identifier: UNVERIFIED"


def refs_inline(keys):
    return ", ".join(f"[{k}](sources.md#{k})" for k in keys)


def cell(s):
    return (s or "").replace("|", "/").replace("\n", " ")


def ev(n):
    return f"{n['evidence']}/5" if "evidence" in n else "not rated"


# ---------- map.md
out = ["# Research map: all nodes", "",
       "Status legend: **alive**; **needs check**; **needs new theory**; **waiting for technology** (blocked only by immature technology, gap named); "
       "**pruned** (fundamental physics or math ban only; one exception is flagged); **limit**. "
       "Evidence (n/5) is assigned only to the seven nodes that come from the unconventional-physics literature pass (three of them marked 'exotic tier', four pruned ideas) (5 established, 4 shown in the lab, 3 theory with partial evidence, 2 speculation, 1 fringe); other nodes are *not rated*. "
       "Synthesis tags S1-S3 show which synthesis a node feeds. A threshold test states what is swept, the value needed, and the current state of the art; values marked *estimate* are our own planning figures. "
       "Source keys link to [sources.md](sources.md).", "", "![map](map.png)", ""]
for line in ["lines", "compute", "memory", "noise", "limits"]:
    items = [n for n in nodes if n["line"] == line]
    out += [f"## {LINE_TITLE[line]}", "", "| Node | Status | Evidence | Reason | Threshold test: sweep / needed / current | Supports / weakens | Feeds | Sources |", "|---|---|---|---|---|---|---|---|"]
    for n in items:
        t = n.get("threshold")
        thr = f"**sweep:** {cell(t['sweep'])}<br>**needed:** {cell(t['needed'])}<br>**now:** {cell(t['current'])}" if t else "\u2014"
        sw = ""
        if n.get("supports"):
            sw += "**+** " + "; ".join(cell(x) for x in n["supports"])
        if n.get("weakens"):
            sw += ("<br>" if sw else "") + "**\u2212** " + "; ".join(cell(x) for x in n["weakens"])
        reason = cell(n["reason"]) + (f" *Note: {cell(n['note'])}*" if n.get("note") else "")
        if n.get("evidence_note"):
            reason += f" *Evidence: {cell(n['evidence_note'])}.*"
        ex = " (exotic tier)" if n.get("exotic") else ""
        out.append(f"| **{cell(n['title'])}**{ex} | {n['status_label']} | {ev(n)} | {reason} | {thr} | {sw or chr(8212)} | {n.get('feeds') or chr(8212)} | {refs_inline(n['refs'])} |")
    out.append("")
out += ["## Syntheses", ""]
for s in d["syntheses"]:
    out += [f"**{s['id']} {s['title']}.** {s['summary']} Inputs: " + ", ".join(by[i]["short"] for i in s["inputs"]) + ".", ""]
out += [f"**Working hypothesis v0.1 (draft).** {d['theory']['text']}", ""]
open(os.path.join(DOCS, "map.md"), "w", encoding="utf-8").write("\n".join(out))

# ---------- excluded.md
out = ["# Excluded: ideas not used", "",
       "Fringe ideas that violate a known law. They are kept out of the synthesis and are listed so that the reason is explicit. "
       "(Ideas that are merely immature or expensive are *not* here: they stay on the map as 'waiting for technology'.)", "",
       "| Idea | Law it violates | Note | Sources |", "|---|---|---|---|"]
for f in d["excluded"]:
    out.append(f"| {cell(f['title'])} | {cell(f['law'])} | {cell(f['note'])} | {refs_inline(f['refs']) or chr(8212)} |")
out += ["", "Not listed here on purpose: claims that topology or exceptional points cancel phase diffusion (kept on the map as pruned nodes with their reasons) "
        "and 'super-unity resonators' (called fringe in the source notes, but no violated law was identified).", ""]
open(os.path.join(DOCS, "excluded.md"), "w", encoding="utf-8").write("\n".join(out))

# ---------- threshold-tests.md
out = ["# Threshold tests", "", "A threshold test sweeps a technology parameter (laser power, linewidth, loss, squeezing, ...) to find where an idea starts to work. "
       "If an idea fails even with ideal technology it is a real prune; if it works beyond some value, that value becomes the concrete *needed vs now* number.", "",
       "> **Status: tests 1 and 2 have been run (simulations, 2026-12-05 and 2026-12-11); tests 3-6 are planned, not run.** No result in this section is a measurement. "
       "The other simulations that have been executed are the audit simulations described in [../experiments/README.md](../experiments/README.md).", ""]
for p in d["plan"]:
    res = os.path.join(DATA, f"threshold_test{p['n']}_result.md")
    status = [] if os.path.exists(res) else ["**Status: planned, not run.**", ""]
    out += [f"## Test {p['n']}: {p['title']}", ""] + status + [
            f"- **Sweep:** {p['sweep']}", f"- **Question:** {p['question']}", f"- **Pass/fail rule:** {p['outcome']}",
            "- **Map nodes:** " + ", ".join(by[i]["short"] if i in by else i for i in p["nodes"]), ""]
    if os.path.exists(res):
        out += [open(res, encoding="utf-8").read().strip(), ""]
open(os.path.join(DOCS, "threshold-tests.md"), "w", encoding="utf-8").write("\n".join(out))

# ---------- sources.md
used = []
for n in nodes + d["excluded"]:
    for k in n.get("refs", []):
        if k not in used:
            used.append(k)
extra = ["hardwareaware"]
out = ["# Sources", "",
       "Each entry shows what was checked on 2026-12-04 (entries added for threshold test 2: 2026-12-12): a Crossref or arXiv record exists for the identifier (title, first author, year shown), "
       "which does **not** mean every number attributed to the paper was re-read. The *Caveat* column states the claim-level status. "
       "Entries marked **UNVERIFIED** have no identifier recorded in the working notes or were not opened; do not rely on them without checking.", "",
       "| Key | Reference | Record check | Caveat |", "|---|---|---|---|"]
for k in sorted(used):
    c, v = ref_cite(k)
    note = d["refs"][k]["note"] or "\u2014"
    out.append(f'| <a id="{k}"></a>`{k}` | {cell(c)} | {v} | {cell(note)} |')
out += ["", "## Internal audits used as sources", "",
        "- Test audit of the E1-E3 designs and kill-test formulas (2026-12-04): formulas re-derived numerically; scripts and outputs are in [../experiments/audit_sims](../experiments/audit_sims) and [../experiments/results](../experiments/results).",
        "- Audit of the legacy repository claims (2026-12-04): scripts in [../experiments/legacy_audit](../experiments/legacy_audit), outputs recorded there.",
        "- Literature summaries produced with an AI search tool and then spot-checked: 72 of 74 DOIs and all 39 arXiv identifiers in the exotic-physics summary resolved; "
        "two DOIs failed (one truncated, one 404) and are not used here. Arithmetic in those summaries was recomputed with no discrepancy.", ""]
open(os.path.join(DOCS, "sources.md"), "w", encoding="utf-8").write("\n".join(out))
print("built; refs used:", len(used))
