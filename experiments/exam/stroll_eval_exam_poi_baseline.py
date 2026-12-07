"""POI-buffer baseline exam: the top-N "points, not areas" paradigm enters the
same exam as the formula and the learned head.

Why this run exists: no BID polygon covers the three exam windows, and the
SoHo BID arm proved structurally incomparable (static fence vs query-aware
growth). The pre-registered baseline list (docs/RESEARCH_TOPIC_2026-11-19.md:
BID fence / top-N POI buffer / KDD-style functional grid) names the top-N POI
buffer as the next candidate — the paradigm the demo's thesis argues against
("not shops as points, but areas"). This exam scores it against the same
frozen labels in the original three windows, where the base rate (~66%) has
real headroom, unlike the near-saturated SoHo window.

Rules (pre-declared, identical to demo_stroll_exam_balanced_v1):
- grid: every strict-consensus block of upper_west / east_village /
  carnegie_hill is one origin (122 queries), theme cycled over six themes by
  sorted-block index, 30-minute budget, fixed weekday-afternoon departure;
- walkable universe: labeled blocks whose nearest NYCWalks segment is
  reachable from the snapped origin within the out-and-back Dijkstra limit
  (budget*75/2 m); captured = block representative point inside footprint
  AND walkable; two-pole scoring only (A vs E), B/C/D unscored;
- precision None when a method captures no two-pole block, recall None when
  the universe holds no A block.

Arms (all scored identically, one grid):
- demo: hand-crafted formula as served. Validation target: this run must
  reproduce the balanced exam's demo numbers (0.732 precision) — if not, the
  engine drifted and the run stops being comparable.
- gcn: ordinal-GCN head inside the same growth machine (v3 wiring, frozen
  ladder scores from gcn_stroll_ordinal_v1, weight 1.0). Cells outside the
  two GCN exam windows (all of carnegie_hill) keep the declared neutral 0, so
  the gcn arm equals the demo arm there — the learned head was never
  available in the negative window. Aggregate also reported restricted to
  the positive windows for the v3-comparable view.
- topn: the new baseline. Per query: take the N=10 nearest open theme POIs
  (Euclidean distance from the query origin, no quality signal, no
  walkability filter — the plain "coffee near me" list), buffer each into a
  disc, calibrate the single shared radius by bisection so the buffered
  union matches the demo footprint area (same area budget as the matched
  circle). No connectivity, no growth, no refusal — that is the paradigm.
  Fewer than 10 POIs exist -> buffer those; zero -> arm unavailable for
  that query (reported, not dropped for other arms).
- matched: same-center circle with area equal to the demo footprint.
- circle: same-center circle of the 1125 m straight-line envelope.
- base_rate: A share of each query's walkable two-pole universe.

Queries where the demo cannot produce an area stay unavailable for every arm
(footprint parity is undefined without the demo footprint).
"""
import sys as _sys, pathlib as _pl
_HERE = _pl.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO / "experiments" / "annotation"), str(_REPO / "experiments" / "exam"),
           str(_REPO / "demo" / "engine"), str(_REPO / "demo" / "data_prep")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import pathlib
import sys

from pyproj import Transformer
from shapely.geometry import shape, Point
from shapely.ops import unary_union

from streetview_common import ROOT

sys.path.insert(0, str(ROOT / "demo"))
from stroll_eval_exam_v3 import build_cell_gcn, recommend_with_gcn

TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform
EVAL_AREAS = ("upper_west", "east_village", "carnegie_hill")
POSITIVE_AREAS = ("upper_west", "east_village")
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
CONS = ROOT / "data/annotations/demo_stroll_exam_merged_v1.json"
THEMES = ("shopping", "food", "coffee", "dessert", "art", "books")
BUDGET_MIN = 30
DEPART_AT = "2026-12-01T14:00"
TOP_N = 10
ARMS = ("demo", "gcn", "topn", "matched", "circle")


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
            geoms[(area, f["properties"]["block_id"])] = {"x": x, "y": y}
    return cons, labels, geoms


def build_queries(labels, geoms):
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


def topn_geometry(engine, theme, x, y, footprint_m2):
    """Top-N nearest open theme POIs, buffered to the demo's area budget.

    One shared radius, calibrated by bisection on the union area (monotone in
    r, bounded above by the single-disc radius sqrt(A/pi)). Returns None when
    the window holds no open theme POI at all.
    """
    from business_hours import evaluate, visit_window
    start, end = visit_window(DEPART_AT, BUDGET_MIN)
    origin = Point(x, y)
    picked = []
    for p in engine.area["pois"]:
        if theme not in p["themes"]:
            continue
        if evaluate(p, start, end)["status"] == "closed":
            continue
        dist = origin.distance(Point(p["xy"]))
        picked.append((dist, p["xy"]))
    picked.sort()
    picked = picked[:TOP_N]
    if not picked:
        return None
    points = [Point(xy) for _, xy in picked]

    def union_area(r):
        return unary_union([pt.buffer(r) for pt in points]).area

    lo, hi = 0.0, math.sqrt(footprint_m2 / math.pi) * 1.001
    for _ in range(40):
        mid = (lo + hi) / 2
        if union_area(mid) < footprint_m2:
            lo = mid
        else:
            hi = mid
    r = (lo + hi) / 2
    geometry = unary_union([pt.buffer(r) for pt in points])
    components = 1 if geometry.geom_type == "Polygon" else len(geometry.geoms)
    return {"geometry": geometry, "radius_m": round(r, 1), "n_pois": len(picked),
            "nearest_m": round(picked[0][0], 1), "farthest_m": round(picked[-1][0], 1),
            "components": components}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/demo_stroll_exam_poibuf_v1"))
    args = parser.parse_args()

    import networkx as nx
    from area_engine import AreaEngine
    engine = AreaEngine()

    cons, labels, geoms = load_exam()
    queries = build_queries(labels, geoms)
    limit_m = BUDGET_MIN * 75 / 2

    cell_gcn = build_cell_gcn(engine)
    print(f"cells with GCN score: {len(cell_gcn)} of {len(engine.cells)} "
          f"(neutral 0 elsewhere, incl. all of carnegie_hill)", flush=True)

    block_segment = {key: int(engine.tree.nearest(Point(g["x"], g["y"])))
                     for key, g in geoms.items()}

    rows = []
    gcn_unavailable = 0
    for q in queries:
        row = {**q, "status": "ok"}
        try:
            snap = engine.snap(q["x"], q["y"])
            root = snap["edge"]
            distances = nx.single_source_dijkstra(engine.graph, root, cutoff=limit_m, weight="weight")[0]
            demo = engine.recommend(q["x"], q["y"], q["theme"], q["budget"],
                                    depart_at=q["depart_at"], enrich=False)
        except ValueError as error:
            rows.append({**row, "status": f"unavailable: {error}"})
            continue
        # arm-level availability: a gcn growth failure must not sink the whole
        # query (demo/matched/circle/topn still scored); the failed arm reads None.
        gcn_result = None
        try:
            gcn_result = recommend_with_gcn(engine, cell_gcn, q["x"], q["y"],
                                            q["theme"], q["budget"], q["depart_at"])
        except ValueError as error:
            row["gcn_unavailable"] = str(error)
            gcn_unavailable += 1
        demo_geom = shape(demo["geometry"])
        gcn_geom = gcn_result["geometry"] if gcn_result else None
        footprint_demo = demo_geom.area
        matched_radius = math.sqrt(footprint_demo / math.pi)
        topn = topn_geometry(engine, q["theme"], q["x"], q["y"], footprint_demo)

        universe_a = universe_e = 0
        cap = Counter()
        for key, label in labels.items():
            if label not in ("A", "E"):
                continue
            g = geoms[key]
            if block_segment[key] not in distances:
                continue
            if label == "A":
                universe_a += 1
            else:
                universe_e += 1
            dist = math.hypot(g["x"] - q["x"], g["y"] - q["y"])
            point = Point(g["x"], g["y"])
            if demo_geom.covers(point):
                cap[("demo", label)] += 1
            if gcn_geom is not None and gcn_geom.covers(point):
                cap[("gcn", label)] += 1
            if topn and topn["geometry"].covers(point):
                cap[("topn", label)] += 1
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
            "walk_minutes_upper": demo["walk_minutes_upper"],
            "n_cells": len(demo["cells"]),
            "footprint_demo_m2": round(footprint_demo),
            "footprint_gcn_m2": round(gcn_result["footprint_m2"]) if gcn_result else None,
            "matched_radius_m": round(matched_radius, 1),
            "theme_count": demo["theme_count"],
            "universe_A": universe_a, "universe_E": universe_e,
            "captured_demo_A": cap[("demo", "A")], "captured_demo_E": cap[("demo", "E")],
            "captured_gcn_A": cap[("gcn", "A")], "captured_gcn_E": cap[("gcn", "E")],
            "captured_topn_A": cap[("topn", "A")], "captured_topn_E": cap[("topn", "E")],
            "captured_matched_A": cap[("matched", "A")], "captured_matched_E": cap[("matched", "E")],
            "captured_circle_A": cap[("circle", "A")], "captured_circle_E": cap[("circle", "E")],
            "precision_demo": prec("demo"), "precision_gcn": prec("gcn"),
            "precision_topn": prec("topn"), "precision_matched": prec("matched"),
            "precision_circle": prec("circle"),
            "recall_demo": rec("demo"), "recall_gcn": rec("gcn"), "recall_topn": rec("topn"),
            "recall_matched": rec("matched"), "recall_circle": rec("circle"),
            "base_rate": round(universe_a / (universe_a + universe_e), 3)
                         if universe_a + universe_e else None,
        })
        if topn:
            row.update({"topn_radius_m": topn["radius_m"], "topn_n_pois": topn["n_pois"],
                        "topn_nearest_m": topn["nearest_m"], "topn_farthest_m": topn["farthest_m"],
                        "topn_footprint_m2": round(topn["geometry"].area),
                        "topn_components": topn["components"]})
        else:
            row["topn_unavailable"] = "no open theme POI in the window"
        rows.append(row)
        if len(rows) % 20 == 0:
            print(f"  {len(rows)}/{len(queries)} queries scored", flush=True)

    def aggregate(selected):
        out = {}
        ok = [r for r in selected if r["status"] == "ok"]
        for method in ARMS:
            precs = [r[f"precision_{method}"] for r in ok if r.get(f"precision_{method}") is not None]
            recs = [r[f"recall_{method}"] for r in ok if r.get(f"recall_{method}") is not None]
            out[method] = {"precision_mean": round(sum(precs) / len(precs), 3) if precs else None,
                           "recall_mean": round(sum(recs) / len(recs), 3) if recs else None,
                           "n_precision": len(precs), "n_recall": len(recs)}
        rates = [r["base_rate"] for r in ok if r.get("base_rate") is not None]
        out["base_rate"] = {"mean": round(sum(rates) / len(rates), 3) if rates else None, "n": len(rates)}
        return out

    def pooled(selected):
        """Unconditional view: total captured A vs captured two-pole over all ok
        queries (queries with zero captures included as the zeros they are),
        recall over the pooled universe. Immune to the per-query 'precision
        undefined' selection effect."""
        ok = [r for r in selected if r["status"] == "ok"]
        out = {}
        universe = sum(r["universe_A"] for r in ok)
        for method in ARMS:
            a = sum(r.get(f"captured_{method}_A", 0) for r in ok)
            e = sum(r.get(f"captured_{method}_E", 0) for r in ok)
            out[method] = {"captured_A_total": a, "captured_E_total": e,
                           "precision_pooled": round(a / (a + e), 3) if a + e else None,
                           "recall_pooled": round(a / universe, 3) if universe else None}
        return out

    ok_rows = [r for r in rows if r["status"] == "ok"]
    payload = {
        "exam": "poi-buffer baseline exam (balanced grid, top-N arm added)",
        "rule": ("identical to demo_stroll_exam_balanced_v1: universe = labeled blocks "
                 f"whose nearest NYCWalks segment is within out-and-back Dijkstra distance "
                 f"{limit_m:.0f} m of the snapped origin; captured = inside footprint AND "
                 "walkable; two-pole scoring only (A vs E), B/C/D unscored"),
        "query_grid": {"n_queries": len(queries),
                       "origin_rule": "every strict-consensus block in each of the three windows",
                       "themes": THEMES, "budget_min": BUDGET_MIN, "depart_at": DEPART_AT},
        "arms": {
            "demo": "hand-crafted formula as served",
            "gcn": ("ordinal-GCN head in the same growth machine (v3 wiring, frozen ladder "
                    "scores, weight 1.0); cells without scores stay neutral 0, so the gcn "
                    "arm equals demo in carnegie_hill (the learned head never covered it)"),
            "topn": (f"top-{TOP_N} nearest open theme POIs (Euclidean from origin, no quality "
                     "or walkability signal), one shared buffer radius calibrated per query "
                     "so the union matches the demo footprint (same area budget); no "
                     "connectivity, no growth, no refusal"),
            "matched": "same-center circle with area equal to the demo footprint",
            "circle": f"same-center circle of the {limit_m:.0f} m straight-line envelope",
            "base_rate": "A share of each query's walkable two-pole universe (random-placement reference)",
        },
        "gcn_source": "outputs/gcn_stroll_ordinal_v1/results.json (frozen; no training in this run)",
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {
            "demo_stroll_exam_merged_v1.json": sha256(CONS.read_bytes()).hexdigest(),
            "gcn_stroll_ordinal_v1/results.json": sha256(
                (ROOT / "outputs/gcn_stroll_ordinal_v1/results.json").read_bytes()).hexdigest()},
        "aggregate_all": aggregate(rows),
        "aggregate_by_area": {area: aggregate([r for r in rows if r["area"] == area])
                              for area in EVAL_AREAS},
        "aggregate_positive_windows": aggregate([r for r in rows if r["area"] in POSITIVE_AREAS]),
        "aggregate_by_theme": {theme: aggregate([r for r in rows if r["theme"] == theme])
                               for theme in THEMES},
        "pooled_all": pooled(rows),
        "pooled_positive_windows": pooled([r for r in rows if r["area"] in POSITIVE_AREAS]),
        "unavailable_queries": sum(1 for r in rows if r["status"] != "ok"),
        "gcn_unavailable_queries": gcn_unavailable,
        "topn_unavailable_queries": sum(1 for r in ok_rows if "topn_unavailable" in r),
        "queries": rows,
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    agg = payload["aggregate_all"]
    print(f"scored {len(ok_rows)}/{len(queries)} queries ({payload['unavailable_queries']} unavailable; "
          f"{payload['gcn_unavailable_queries']} gcn-unavailable; "
          f"{payload['topn_unavailable_queries']} topn-unavailable)")
    print(f"base_rate: {agg['base_rate']['mean']}")
    for method in ARMS:
        m = agg[method]
        print(f"{method:8s}: precision={m['precision_mean']} recall={m['recall_mean']} "
              f"(n_prec={m['n_precision']}, n_rec={m['n_recall']})")
    for method in ARMS:
        p = payload["pooled_all"][method]
        print(f"{method:8s}: pooled precision={p['precision_pooled']} pooled recall={p['recall_pooled']} "
              f"(A={p['captured_A_total']}, E={p['captured_E_total']})")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
