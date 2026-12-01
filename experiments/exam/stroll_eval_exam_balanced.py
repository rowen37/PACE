"""Recommendation-quality exam v2: walkable-universe recall + full origin grid.

Changes vs v1 (both requested):
1. Recall denominator fixed. The v1 denominator (straight-line envelope)
   rewarded non-walkable coverage: a same-center circle "covered" blocks across
   barriers nobody can cross in the budget. v2 defines the universe per query
   as the labeled blocks whose nearest NYCWalks segment is reachable from the
   origin within the demo's own out-and-back limit (Dijkstra, budget*75/2 m).
   All three methods (demo area / footprint-matched circle / envelope circle)
   are scored against this same walkable universe, and a method only "captures"
   a block that is inside its footprint AND walkable. The envelope circle's
   nominal full coverage is therefore no longer free.
2. Full deterministic origin grid: every strict-consensus block in each window
   is one origin (42 + 60 = 102 queries), theme cycled over six themes by
   sorted-block index, 30-minute budget, fixed weekday-afternoon departure.
   No sampling, no selection.

Scoring stays two-pole only (A browse vs E non-commercial); B/C/D blocks are
excluded from scores and kept for stratification. Results are written to a new
output directory; the v1 run is preserved untouched.
"""
import sys as _sys, pathlib as _pl
_HERE=_pl.Path(__file__).resolve().parent
_REPO=_HERE.parents[1]
for _p in (str(_REPO/"experiments"/"annotation"), str(_REPO/"demo"/"engine"), str(_REPO/"demo"/"data_prep")):
    if _p not in _sys.path: _sys.path.insert(0,_p)


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import sys

from pyproj import Transformer
from shapely.geometry import shape, Point

from streetview_common import ROOT

sys.path.insert(0, str(ROOT / "demo"))

TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform
EVAL_AREAS = ("upper_west", "east_village", "carnegie_hill")
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
CONS = ROOT / "data/annotations/demo_stroll_exam_merged_v1.json"
THEMES = ("shopping", "food", "coffee", "dessert", "art", "books")
BUDGET_MIN = 30
DEPART_AT = "2026-12-01T14:00"


def load_exam():
    cons = json.loads(CONS.read_bytes())
    labels = {}
    for row in cons["blocks"]:
        if row["consensus"]:
            labels[(row["area"], row["block"])] = row["consensus"]
    geoms = {}
    for area in EVAL_AREAS:
        for f in json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]:
            g = shape(f["geometry"])
            p = g.representative_point()
            x, y = TO_M(p.x, p.y)
            geoms[(area, f["properties"]["block_id"])] = {"x": x, "y": y, "area_m2": g.area}
    return cons, labels, geoms


def build_queries(labels, geoms):
    """Every consensus block is one origin; themes cycle deterministically."""
    queries = []
    for area in EVAL_AREAS:
        keys = sorted(k for k in labels if k[0] == area)
        for i, key in enumerate(keys):
            g = geoms[key]
            queries.append({"area": area, "origin_block": key[1],
                            "origin_label": labels[key],
                            "x": g["x"], "y": g["y"],
                            "theme": THEMES[i % len(THEMES)],
                            "budget": BUDGET_MIN, "depart_at": DEPART_AT})
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/demo_stroll_exam_balanced_v1"))
    args = parser.parse_args()
    import pathlib

    import networkx as nx
    from area_engine import AreaEngine
    engine = AreaEngine()

    cons, labels, geoms = load_exam()
    queries = build_queries(labels, geoms)
    limit_m = BUDGET_MIN * 75 / 2

    # nearest walk segment per labeled block (stable across queries)
    block_segment = {}
    for key, g in geoms.items():
        point = Point(g["x"], g["y"])
        block_segment[key] = int(engine.tree.nearest(point))

    rows = []
    for q in queries:
        row = {**q, "status": "ok"}
        try:
            snap = engine.snap(q["x"], q["y"])
            root = snap["edge"]
            distances = nx.single_source_dijkstra(engine.graph, root, cutoff=limit_m, weight="weight")[0]
            result = engine.recommend(q["x"], q["y"], q["theme"], q["budget"],
                                      depart_at=q["depart_at"], enrich=False)
        except ValueError as error:
            rows.append({**row, "status": f"unavailable: {error}"})
            continue
        area_geom = shape(result["geometry"])
        footprint_m2 = area_geom.area
        matched_radius = math.sqrt(footprint_m2 / math.pi)

        universe_a = universe_e = 0
        cap = Counter()  # method -> (A/E) counts of walkable captured blocks
        for key, label in labels.items():
            if label not in ("A", "E") or key[0] != q["area"]:
                continue
            g = geoms[key]
            walkable = block_segment[key] in distances
            if not walkable:
                continue
            if label == "A":
                universe_a += 1
            else:
                universe_e += 1
            dist = math.hypot(g["x"] - q["x"], g["y"] - q["y"])
            if area_geom.covers(Point(g["x"], g["y"])):
                cap[("demo", label)] += 1
            if dist <= matched_radius:
                cap[("matched", label)] += 1
            if dist <= limit_m:
                cap[("circle", label)] += 1

        def prec(method):
            a, e = cap[(method, "A")], cap[(method, "E")]
            return round(a / (a + e), 3) if a + e else None

        def rec(method):
            return round(cap[(method, "A")] / universe_a, 3) if universe_a else None

        row.update({
            "walk_minutes_upper": result["walk_minutes_upper"],
            "n_cells": len(result["cells"]),
            "footprint_m2": round(footprint_m2),
            "matched_radius_m": round(matched_radius, 1),
            "theme_count": result["theme_count"],
            "universe_A": universe_a, "universe_E": universe_e,
            "captured_demo_A": cap[("demo", "A")], "captured_demo_E": cap[("demo", "E")],
            "captured_matched_A": cap[("matched", "A")], "captured_matched_E": cap[("matched", "E")],
            "captured_circle_A": cap[("circle", "A")], "captured_circle_E": cap[("circle", "E")],
            "precision_demo": prec("demo"), "precision_matched": prec("matched"),
            "precision_circle": prec("circle"),
            "recall_demo": rec("demo"), "recall_matched": rec("matched"),
            "recall_circle": rec("circle"),
        })
        rows.append(row)

    def aggregate(rows):
        out = {}
        for method in ("demo", "matched", "circle"):
            precs = [r[f"precision_{method}"] for r in rows if r.get(f"precision_{method}") is not None]
            recs = [r[f"recall_{method}"] for r in rows if r.get(f"recall_{method}") is not None]
            out[method] = {"precision_mean": round(sum(precs) / len(precs), 3) if precs else None,
                           "recall_mean": round(sum(recs) / len(recs), 3) if recs else None,
                           "n_precision": len(precs), "n_recall": len(recs)}
        return out

    ok_rows = [r for r in rows if r["status"] == "ok"]
    payload = {
        "exam": "demo stroll-eval v2 (walkable-universe recall, full origin grid)",
        "rule": ("universe = labeled blocks whose nearest NYCWalks segment is within "
                 f"out-and-back Dijkstra distance {limit_m:.0f} m of the snapped origin "
                 "(the demo's own reachability rule); captured = inside footprint AND walkable; "
                 "two-pole scoring only (A vs E), B/C/D unscored"),
        "query_grid": {"n_queries": len(queries), "origin_rule": "every strict-consensus block in each window",
                       "themes": THEMES, "budget_min": BUDGET_MIN, "depart_at": DEPART_AT},
        "baseline_notes": {
            "matched_circle": "same-center circle with area equal to the demo footprint",
            "envelope_circle": f"same-center circle of the {limit_m:.0f} m straight-line envelope; "
                               "v1 counted it as full coverage, v2 scores it against the walkable universe",
            "bid": "impossible in these windows: local BID layer is a two-district pilot covering zero exam blocks",
            "gcn": "not run in this round; requires training on old labels first",
        },
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {"stroll_consensus_v1.json": sha256(CONS.read_bytes()).hexdigest()},
        "aggregate_all": aggregate(ok_rows),
        "aggregate_by_area": {area: aggregate([r for r in ok_rows if r["area"] == area])
                              for area in EVAL_AREAS},
        "aggregate_by_theme": {theme: aggregate([r for r in ok_rows if r["theme"] == theme])
                               for theme in THEMES},
        "unavailable_queries": sum(1 for r in rows if r["status"] != "ok"),
        "queries": rows,
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    agg = payload["aggregate_all"]
    print(f"scored {len(ok_rows)}/{len(queries)} queries ({payload['unavailable_queries']} unavailable)")
    for method in ("demo", "matched", "circle"):
        m = agg[method]
        print(f"{method:8s}: precision={m['precision_mean']} recall={m['recall_mean']}")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
