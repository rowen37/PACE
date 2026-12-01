"""Three-way exam: demo hand-crafted scorer vs ordinal-GCN scorer in the same
growth machine, plus the footprint-matched circle — same 102 queries, same
frozen consensus, same scoring rules (v2 rules).

GCN wiring (declared before running): each demo area cell receives the mean
ordinal-GCN browse score of research blocks whose representative point falls
inside it (EPSG:6538); cells with no research block keep a neutral 0.
In the growth machine, describe() adds +w * gcn_score * (log-scaled) to the
cell-accumulated score, replacing nothing — theme terms stay. The GCN weight
w is fixed a priori at 1.0 (score in [0,1], same order as the other
log1p-scale terms). No tuning on the exam.

Footprint-parity guard: per query, if the GCN-arm footprint is smaller than
the demo-arm footprint by >20%, the query is flagged (reported, not dropped).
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
EVAL_AREAS = ("upper_west", "east_village")
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
CONS = ROOT / "data/annotations/demo_stroll_eval_v1/stroll_consensus_v1.json"
GCN = ROOT / "outputs/gcn_stroll_ordinal_v1/results.json"
THEMES = ("shopping", "food", "coffee", "dessert", "art", "books")
BUDGET_MIN = 30
DEPART_AT = "2026-12-01T14:00"
GCN_WEIGHT = 1.0
MAPPING = "ladder"  # primary declared mapping


def build_cell_gcn(engine):
    """Research blocks -> ordinal GCN score -> mean per demo area cell."""
    gcn = json.loads(GCN.read_bytes())["runs"][MAPPING]["exam_block_scores"]
    points, scores = [], []
    for area in EVAL_AREAS:
        for f in json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]:
            g = shape(f["geometry"])
            bid = f["properties"]["block_id"]
            if bid not in gcn.get(area, {}):
                continue
            p = g.representative_point()
            x, y = TO_M(p.x, p.y)
            points.append(Point(x, y))
            scores.append(gcn[area][bid])
    cell_score = defaultdict(list)
    for point, score in zip(points, scores):
        hits = engine.ctree.query(point, predicate="intersects")
        for h in hits:
            cell_score[int(h)].append(score)
    return {cell: sum(v) / len(v) for cell, v in cell_score.items()}


def recommend_with_gcn(engine, cell_gcn, x, y, theme, budget, depart_at):
    """Same growth machine, describe() score augmented by the GCN term.

    Minimal, surgical: copy of area_engine.recommend with one changed line —
    the growth score gains + GCN_WEIGHT * sum(gcn per cell) / len(cells).
    Selection tie-breaks and all feasibility logic untouched.
    """
    from shapely.ops import unary_union
    from shapely.geometry import mapping
    import networkx as nx

    budget = float(budget)
    canonical = theme
    start, end = __import__("business_hours").visit_window(depart_at, budget)
    snap = engine.snap(float(x), float(y))
    root = snap["edge"]
    start_cell = int(engine.walk_cell[root])
    origin = snap["xy"]
    limit = budget * 75 / 2
    distances = nx.single_source_dijkstra(engine.graph, root, cutoff=limit, weight="weight")[0]
    eligible = {int(engine.walk_cell[e]) for e in distances if engine.walk_cell[e] >= 0}
    eligible = {c for c in eligible if c in engine.anchor and engine.anchor[c] in distances}
    eligible = {c for c in eligible
                if all(Point(v).distance(Point(origin)) <= limit for v in engine.cgeom[c].exterior.coords)}
    eligible.add(start_cell)
    local_graph = engine.cgraph.subgraph(eligible)
    eligible = set(nx.node_connected_component(local_graph, start_cell))
    local_graph = engine.cgraph.subgraph(eligible)
    available_pois = defaultdict(list)
    for cell, ps in engine.cell_pois.items():
        if cell not in eligible:
            continue
        for p in ps:
            hours = {**__import__("business_hours").evaluate(p, start, end), "source": "osm"}
            if hours["status"] == "closed":
                continue
            available_pois[cell].append({**p, "hours": hours, "hours_source": "osm"})
    primary = __import__("area_engine").THEME_FUNCTION[canonical]
    chosen = {start_cell}; walk = {root}; length = float(engine.lengths[root]); best = None

    def describe(cells):
        pois = [p for c in cells for p in available_pois.get(c, [])]
        funcs = Counter(p["function"] for p in pois)
        count = sum(canonical in p["themes"] for p in pois)
        area = sum(engine.cells[c]["area_m2"] for c in cells)
        geometry = unary_union([engine.cgeom[c] for c in sorted(cells)])
        entropy = -sum((n / max(1, len(pois))) * math.log(n / max(1, len(pois)))
                        for n in funcs.values()) / math.log(len(engine.area["function_names"]))
        compactness = 4 * math.pi * area / max(1, geometry.length ** 2)
        base = (math.log1p(count) + math.log1p(count / max(area / 10000, .001))
                + entropy + compactness)
        gcn_term = GCN_WEIGHT * sum(cell_gcn.get(c, 0.0) for c in cells) / len(cells)
        return pois, funcs, count, base + gcn_term, geometry

    while True:
        current = describe(chosen)
        pois, funcs, count, score, geometry = current
        others = set(funcs) - {primary}
        if len(chosen) >= 2 and count > 0 and len(others) >= 3:
            key = (score, count, -length)
            if best is None or key > best[0]:
                best = (key, set(chosen), set(walk), length, current)
        frontier = {n for c in chosen for n in local_graph.neighbors(c)} - chosen
        if not frontier:
            break
        routes, pathmap = nx.multi_source_dijkstra(
            engine.graph, walk,
            cutoff=max(0, limit - length) + float(engine.lengths[list(walk)].max()) / 2,
            weight="weight")
        candidates = []
        for cell in frontier:
            anchor = engine.anchor.get(cell)
            if anchor not in pathmap:
                continue
            new_walk = set(pathmap[anchor]) - walk
            new_length = length + float(engine.lengths[list(new_walk)].sum())
            if new_length > limit:
                continue
            add_cells = {cell}
            for edge in new_walk:
                c = int(engine.walk_cell[edge])
                if c < 0:
                    continue
                if c not in eligible:
                    break
                if c not in chosen:
                    path = nx.shortest_path(local_graph, cell, c)
                    add_cells.update(path)
            else:
                proposal = chosen | add_cells
                details = describe(proposal)
                added_functions = set(details[1]) - set(funcs)
                gain = details[3] - score + len(added_functions)
                cost = new_length - length
                candidates.append(((gain / (1 + cost / 75), details[3], -cost, -cell),
                                   proposal, new_walk, new_length))
        if not candidates:
            break
        candidate = max(candidates, key=lambda v: v[0])
        _, chosen, extra, length = candidate
        walk.update(extra)
    if best is None:
        raise ValueError("no feasible area under the mixed-use requirement")
    _, chosen, walk, length, details = best
    return {"geometry": details[4], "n_cells": len(chosen),
            "footprint_m2": details[4].area, "cells": chosen,
            "walk_minutes_upper": round(length * 2 / 75, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/demo_stroll_exam_v3_threeway"))
    args = parser.parse_args()
    import pathlib

    import networkx as nx
    from area_engine import AreaEngine
    engine = AreaEngine()

    cons = json.loads(CONS.read_bytes())
    labels = {(r["area"], r["block"]): r["consensus"] for r in cons["blocks"] if r["consensus"]}
    geoms = {}
    for area in EVAL_AREAS:
        for f in json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]:
            g = shape(f["geometry"])
            p = g.representative_point()
            x, y = TO_M(p.x, p.y)
            geoms[(area, f["properties"]["block_id"])] = {"x": x, "y": y}

    cell_gcn = build_cell_gcn(engine)
    print(f"cells with GCN score: {len(cell_gcn)} of {len(engine.cells)}")

    queries = []
    for area in EVAL_AREAS:
        keys = sorted(k for k in labels if k[0] == area)
        for i, key in enumerate(keys):
            g = geoms[key]
            queries.append({"area": area, "origin_block": key[1], "origin_label": labels[key],
                            "x": g["x"], "y": g["y"],
                            "theme": THEMES[i % len(THEMES)],
                            "budget": BUDGET_MIN, "depart_at": DEPART_AT})

    limit_m = BUDGET_MIN * 75 / 2
    block_segment = {key: int(engine.tree.nearest(Point(g["x"], g["y"])))
                     for key, g in geoms.items() if key[0] in EVAL_AREAS}

    rows = []
    parity_flags = 0
    for q in queries:
        row = {**q, "status": "ok"}
        try:
            snap = engine.snap(q["x"], q["y"])
            root = snap["edge"]
            distances = nx.single_source_dijkstra(engine.graph, root, cutoff=limit_m, weight="weight")[0]
            demo = engine.recommend(q["x"], q["y"], q["theme"], q["budget"],
                                    depart_at=q["depart_at"], enrich=False)
            gcn_result = recommend_with_gcn(engine, cell_gcn, q["x"], q["y"],
                                            q["theme"], q["budget"], q["depart_at"])
        except ValueError as error:
            rows.append({**row, "status": f"unavailable: {error}"})
            continue
        demo_footprint = shape(demo["geometry"]).area
        gcn_footprint = gcn_result["footprint_m2"]
        if gcn_footprint < 0.8 * demo_footprint:
            row["footprint_parity_flag"] = True
            parity_flags += 1

        results = {"demo": shape(demo["geometry"]), "gcn": shape(gcn_result["geometry"])}
        matched_radius = {name: math.sqrt(g.area / math.pi) for name, g in results.items()}
        cap = defaultdict(Counter)
        universe_a = 0
        for key, label in labels.items():
            if label not in ("A", "E") or key[0] != q["area"]:
                continue
            g = geoms[key]
            if block_segment[key] not in distances:
                continue
            if label == "A":
                universe_a += 1
            dist = math.hypot(g["x"] - q["x"], g["y"] - q["y"])
            if results["demo"].covers(Point(g["x"], g["y"])):
                cap["demo"][label] += 1
            if results["gcn"].covers(Point(g["x"], g["y"])):
                cap["gcn"][label] += 1
            if dist <= matched_radius["gcn"]:
                cap["matched"][label] += 1
            if dist <= limit_m:
                cap["circle"][label] += 1

        def prec(method):
            a, e = cap[method]["A"], cap[method]["E"]
            return round(a / (a + e), 3) if a + e else None

        def rec(method):
            return round(cap[method]["A"] / universe_a, 3) if universe_a else None

        row.update({
            "footprint_demo_m2": round(shape(demo["geometry"]).area),
            "footprint_gcn_m2": round(gcn_result["footprint_m2"]),
            "universe_A": universe_a,
            "precision_demo": prec("demo"), "precision_gcn": prec("gcn"),
            "precision_matched": prec("matched"), "precision_circle": prec("circle"),
            "recall_demo": rec("demo"), "recall_gcn": rec("gcn"),
            "recall_matched": rec("matched"), "recall_circle": rec("circle"),
        })
        rows.append(row)

    def aggregate(methods):
        out = {}
        ok = [r for r in rows if r["status"] == "ok"]
        for m in methods:
            precs = [r[f"precision_{m}"] for r in ok if r.get(f"precision_{m}") is not None]
            recs = [r[f"recall_{m}"] for r in ok if r.get(f"recall_{m}") is not None]
            out[m] = {"precision_mean": round(sum(precs) / len(precs), 3) if precs else None,
                      "recall_mean": round(sum(recs) / len(recs), 3) if recs else None,
                      "n": len(recs)}
        return out

    ok_rows = [r for r in rows if r["status"] == "ok"]
    aggregate_by_area = {}
    for area in EVAL_AREAS:
        aggregate_by_area[area] = {}
        for m in ("demo", "gcn"):
            precs = [r[f"precision_{m}"] for r in ok_rows
                     if r["area"] == area and r.get(f"precision_{m}") is not None]
            aggregate_by_area[area][m] = {
                "precision_mean": round(sum(precs) / len(precs), 3) if precs else None,
                "n": len(precs)}
    payload = {
        "exam": "v3 three-way: demo vs ordinal-GCN-in-growth-machine vs matched circle",
        "rule": ("v2 walkable-universe rules unchanged; GCN arm = same growth machine, "
                 "describe() score + 1.0 * mean cell GCN score (a priori weight, no tuning); "
                 "two-pole scoring only"),
        "gcn_wiring": {"mapping": MAPPING, "weight": GCN_WEIGHT,
                       "cells_with_score": len(cell_gcn),
                       "parity_flag_rule": "flagged (not dropped) if gcn footprint < 80% of demo footprint",
                       "n_flagged": parity_flags},
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {
            "stroll_consensus_v1.json": sha256(CONS.read_bytes()).hexdigest(),
            "gcn_stroll_ordinal_v1/results.json": sha256(GCN.read_bytes()).hexdigest()},
        "aggregate": aggregate(("demo", "gcn", "matched", "circle")),
        "aggregate_by_area": aggregate_by_area,
        "unavailable_queries": sum(1 for r in rows if r["status"] != "ok"),
        "queries": rows,
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    agg = payload["aggregate"]
    print(f"scored {len(ok_rows)}/{len(queries)} ({payload['unavailable_queries']} unavailable, {parity_flags} parity-flagged)")
    for m in ("demo", "gcn", "matched", "circle"):
        print(f"{m:8s}: precision={agg[m]['precision_mean']} recall={agg[m]['recall_mean']} (n={agg[m]['n']})")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
