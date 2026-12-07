"""SoHo-window stroll exam: the v2 walkable-universe rules, now with a BID arm.

Why this run exists: no BID polygon covers the three exam windows
(upper_west / east_village / carnegie_hill), so the official-fence candidate
could never be scored there ("0 eligible polygons" in the C1 deck) and the
three candidate heads had no single-window horizontal comparison. The SoHo
research window has strict two-annotator stroll consensus (42 blocks,
nyc_streetview_v1) AND the SoHo Broadway BID inside it, so all three heads
are scored here under one exam.

Rules (pre-declared, identical to demo_stroll_exam_balanced_v1):
- origins: every strict-consensus SoHo block is one origin (42 queries),
  theme cycled over six themes by sorted-block index, 30-minute budget,
  fixed weekday-afternoon departure; no sampling, no selection;
- walkable universe: labeled blocks whose nearest NYCWalks segment is
  reachable from the snapped origin within the out-and-back Dijkstra limit
  (budget*75/2 m); captured = block center inside footprint AND walkable;
- two-pole scoring only (A browse vs E non-commercial), B/C/D unscored;
  precision None when a method captures no two-pole block, recall None when
  the universe holds no A block.

Arms (all scored identically):
- demo: the hand-crafted formula, as served. Out-of-sample: the formula is
  fixed a priori and no SoHo label ever touched it.
- gcn: the ordinal-GCN head inside the same growth machine (v3 wiring:
  describe() gains +1.0 * mean cell GCN score, ladder mapping). Constants are
  the frozen CV selection from gcn_stroll_ordinal_v1 (no re-tuning); the
  refit is verified to reproduce the frozen exam-window scores before SoHo
  is scored. FLAG: SoHo is a GCN training area, so this arm is IN-SAMPLE —
  an upper bound on the learned head, not a transfer test (the geographic
  transfer failure stays recorded from the exam windows).
- bid: the official SoHo Broadway BID fence recommended whole, regardless of
  origin (the pre-registered "BID 围栏整块推荐" baseline); reachability still
  applies per block through the same walkable-universe rule.
- matched: same-center circle with area equal to the demo footprint.
- circle: same-center circle of the 1125 m straight-line envelope.
- base_rate: A share of each query's walkable two-pole universe — the
  random-placement reference the circle arm realizes.

Footprint-parity guard (v3 rule, kept): per query, flag (not drop) the gcn
arm if its footprint falls below 80% of the demo footprint.
"""
import sys as _sys, pathlib as _pl
_HERE = _pl.Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO / "experiments" / "annotation"), str(_REPO / "experiments" / "baselines"),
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
from shapely.ops import transform as geom_transform

from streetview_common import ROOT

sys.path.insert(0, str(ROOT / "demo"))

TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform
EVAL_AREA = "soho"
RESPONSES = ROOT / "data/annotations/nyc_streetview_v1/responses"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
BIDS = ROOT / "data/annotations/nyc_boundary_pilot/commercial_bids.geojson"
BID_NAME = "SoHo Broadway"
GCN = ROOT / "outputs/gcn_stroll_ordinal_v1/results.json"
THEMES = ("shopping", "food", "coffee", "dessert", "art", "books")
BUDGET_MIN = 30
DEPART_AT = "2026-12-01T14:00"
GCN_WEIGHT = 1.0
MAPPING = "ladder"
ARMS = ("demo", "gcn", "bid", "matched", "circle")


def load_labels():
    """Strict two-annotator stroll consensus for the SoHo window (X excluded)."""
    votes = defaultdict(dict)
    for annotator in ("001", "002"):
        for line in (RESPONSES / f"{annotator}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if (row.get("area") == EVAL_AREA and row.get("field") == "stroll"
                    and row.get("kind") == "rating"):
                votes[row["block"]][row["annotator"]] = row["value"]
    return {b: both["001"] for b, both in votes.items()
            if "001" in both and "002" in both
            and both["001"] == both["002"] and both["001"] != "X"}


def load_geoms():
    geoms = {}
    for f in json.loads((INPUTS / EVAL_AREA / "blocks.geojson").read_bytes())["features"]:
        g = shape(f["geometry"])
        p = g.representative_point()
        x, y = TO_M(p.x, p.y)
        geoms[f["properties"]["block_id"]] = {"x": x, "y": y, "area_m2": g.area}
    return geoms


def load_bid():
    features = json.loads(BIDS.read_bytes())["features"]
    feature = next(f for f in features if f["properties"].get("f_all_bi_2") == BID_NAME)
    return geom_transform(TO_M, shape(feature["geometry"]))


def gcn_soho_scores():
    """Frozen ordinal-GCN refit, verified against its own frozen outputs, then
    applied to SoHo — in-sample by construction (SoHo is a training area)."""
    import numpy as np
    from gcn_stroll_baseline import (SNAPSHOT, TRAIN_AREAS, EXAM_AREAS,
                                     featurize_area, normalize_adjacency)
    from gcn_stroll_ordinal import MAPPINGS, load_strict_labels

    frozen = json.loads(GCN.read_bytes())
    best = frozen["runs"][MAPPING]["selected_constants"]
    strict = load_strict_labels()
    mapping = MAPPINGS[MAPPING]

    vocabulary = {}
    for area in TRAIN_AREAS:
        for item in json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]:
            hierarchy = (item.get("properties") or {}).get("taxonomy", {}).get("hierarchy") or []
            if len(hierarchy) >= 2:
                vocabulary.setdefault("/".join(hierarchy[:2]), len(vocabulary))
    areas = {a: featurize_area(a, vocabulary) for a in TRAIN_AREAS + EXAM_AREAS}
    stack = np.vstack([areas[a]["features"] for a in TRAIN_AREAS])
    mean, std = stack.mean(0), np.maximum(stack.std(0), 1e-9)

    H = np.vstack([np.linalg.matrix_power(normalize_adjacency(areas[a]["adjacency"]), best["k"])
                   @ ((areas[a]["features"] - mean) / std) for a in TRAIN_AREAS])
    y = np.concatenate([np.array([mapping.get(strict.get((a, b)), np.nan) for b in areas[a]["order"]])
                        for a in TRAIN_AREAS])
    mask = ~np.isnan(y)
    weights = np.linalg.solve(H[mask].T @ H[mask] + best["alpha"] * np.eye(H.shape[1]),
                              H[mask].T @ y[mask])

    def score(area):
        h = np.linalg.matrix_power(normalize_adjacency(areas[area]["adjacency"]), best["k"]) \
            @ ((areas[area]["features"] - mean) / std)
        return {b: float(np.clip(p, 0, 1)) for b, p in zip(areas[area]["order"], h @ weights)}

    frozen_scores = frozen["runs"][MAPPING]["exam_block_scores"]
    max_diff = 0.0
    for a in EXAM_AREAS:
        mine = score(a)
        for b, value in mine.items():
            if b in frozen_scores[a]:
                max_diff = max(max_diff, abs(value - frozen_scores[a][b]))
    if max_diff > 5e-5:
        raise SystemExit(f"refit does not reproduce frozen exam scores (max diff {max_diff:.2e})")
    print(f"refit check: reproduces frozen {MAPPING} exam-window scores "
          f"(max diff {max_diff:.2e}); SoHo scores are IN-SAMPLE")
    return {b: round(p, 4) for b, p in score(EVAL_AREA).items()}, best, max_diff


def build_cell_gcn(engine, block_scores):
    """Research blocks -> mean GCN score per demo area cell (v3 wiring)."""
    points, scores = [], []
    for f in json.loads((INPUTS / EVAL_AREA / "blocks.geojson").read_bytes())["features"]:
        bid = f["properties"]["block_id"]
        if bid not in block_scores:
            continue
        p = shape(f["geometry"]).representative_point()
        points.append(Point(*TO_M(p.x, p.y)))
        scores.append(block_scores[bid])
    cell_score = defaultdict(list)
    for point, score in zip(points, scores):
        for h in engine.ctree.query(point, predicate="intersects"):
            cell_score[int(h)].append(score)
    return {cell: sum(v) / len(v) for cell, v in cell_score.items()}


def recommend_with_gcn(engine, cell_gcn, x, y, theme, budget, depart_at):
    """Same growth machine, describe() score augmented by the GCN term.

    Minimal, surgical copy of area_engine.recommend with one changed line —
    the growth score gains + GCN_WEIGHT * mean(gcn per cell); atmosphere stays
    off (mood defaults to 'balanced' in the exam). Selection tie-breaks and
    all feasibility logic untouched.
    """
    from shapely.ops import unary_union
    import networkx as nx
    from area_engine import THEME_FUNCTION
    from business_hours import evaluate, visit_window

    budget = float(budget)
    canonical = theme
    start, end = visit_window(depart_at, budget)
    snap = engine.snap(float(x), float(y))
    root = snap["edge"]
    start_cell = int(engine.walk_cell[root])
    if start_cell < 0:
        raise ValueError("Move the starting pin slightly to a mapped walkable block.")
    origin = snap["xy"]
    limit = budget * 75 / 2
    distances = nx.single_source_dijkstra(engine.graph, root, cutoff=limit, weight="weight")[0]
    eligible = {int(engine.walk_cell[e]) for e in distances if engine.walk_cell[e] >= 0}
    eligible = {c for c in eligible if c in engine.anchor and engine.anchor[c] in distances}
    eligible = {c for c in eligible
                if all(Point(v).distance(Point(origin)) <= limit for v in engine.cgeom[c].exterior.coords)}
    eligible.add(start_cell)
    local_graph = engine.cgraph.subgraph(eligible)
    if start_cell not in local_graph:
        raise ValueError("No walkable area is available near this point.")
    eligible = set(nx.node_connected_component(local_graph, start_cell))
    local_graph = engine.cgraph.subgraph(eligible)
    available_pois = defaultdict(list)
    for cell, ps in engine.cell_pois.items():
        if cell not in eligible:
            continue
        for p in ps:
            hours = {**evaluate(p, start, end), "source": "osm"}
            if hours["status"] == "closed":
                continue
            available_pois[cell].append({**p, "hours": hours, "hours_source": "osm"})
    primary = THEME_FUNCTION[canonical]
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


def build_queries(labels, geoms):
    queries = []
    keys = sorted(labels)
    for i, key in enumerate(keys):
        g = geoms[key]
        queries.append({"area": EVAL_AREA, "origin_block": key,
                        "origin_label": labels[key],
                        "x": g["x"], "y": g["y"],
                        "theme": THEMES[i % len(THEMES)],
                        "budget": BUDGET_MIN, "depart_at": DEPART_AT})
    return queries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/soho_stroll_exam_v1"))
    args = parser.parse_args()

    import networkx as nx
    from area_engine import AreaEngine
    engine = AreaEngine()

    labels = load_labels()
    geoms = load_geoms()
    bid_geom = load_bid()
    queries = build_queries(labels, geoms)
    limit_m = BUDGET_MIN * 75 / 2

    block_scores, gcn_constants, refit_diff = gcn_soho_scores()
    cell_gcn = build_cell_gcn(engine, block_scores)
    print(f"cells with GCN score: {len(cell_gcn)} of {len(engine.cells)}")

    block_segment = {key: int(engine.tree.nearest(Point(g["x"], g["y"])))
                     for key, g in geoms.items()}

    bid_stats = Counter()
    for key, g in geoms.items():
        if bid_geom.covers(Point(g["x"], g["y"])) and key in labels:
            bid_stats[labels[key]] += 1
    bid_window_blocks = sum(1 for g in geoms.values() if bid_geom.covers(Point(g["x"], g["y"])))
    print(f"BID {BID_NAME}: {bid_geom.area / 1e4:.2f} ha, covers {bid_window_blocks} window blocks, "
          f"consensus inside: {dict(sorted(bid_stats.items()))}")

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
        demo_geom = shape(demo["geometry"])
        gcn_geom = gcn_result["geometry"]
        footprint_demo = demo_geom.area
        footprint_gcn = gcn_geom.area
        matched_radius = math.sqrt(footprint_demo / math.pi)
        if footprint_gcn < 0.8 * footprint_demo:
            row["footprint_parity_flag"] = True
            parity_flags += 1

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
            if gcn_geom.covers(point):
                cap[("gcn", label)] += 1
            if bid_geom.covers(point):
                cap[("bid", label)] += 1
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
            "footprint_gcn_m2": round(footprint_gcn),
            "matched_radius_m": round(matched_radius, 1),
            "theme_count": demo["theme_count"],
            "universe_A": universe_a, "universe_E": universe_e,
            "captured_demo_A": cap[("demo", "A")], "captured_demo_E": cap[("demo", "E")],
            "captured_gcn_A": cap[("gcn", "A")], "captured_gcn_E": cap[("gcn", "E")],
            "captured_bid_A": cap[("bid", "A")], "captured_bid_E": cap[("bid", "E")],
            "captured_matched_A": cap[("matched", "A")], "captured_matched_E": cap[("matched", "E")],
            "captured_circle_A": cap[("circle", "A")], "captured_circle_E": cap[("circle", "E")],
            "precision_demo": prec("demo"), "precision_gcn": prec("gcn"),
            "precision_bid": prec("bid"), "precision_matched": prec("matched"),
            "precision_circle": prec("circle"),
            "recall_demo": rec("demo"), "recall_gcn": rec("gcn"), "recall_bid": rec("bid"),
            "recall_matched": rec("matched"), "recall_circle": rec("circle"),
            "base_rate": round(universe_a / (universe_a + universe_e), 3)
                         if universe_a + universe_e else None,
        })
        rows.append(row)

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

    ok_rows = [r for r in rows if r["status"] == "ok"]
    label_mix = Counter(labels.values())
    payload = {
        "exam": "soho-window stroll exam (v2 walkable-universe rules, bid arm added)",
        "rule": ("universe = labeled blocks whose nearest NYCWalks segment is within "
                 f"out-and-back Dijkstra distance {limit_m:.0f} m of the snapped origin "
                 "(the demo's own reachability rule); captured = inside footprint AND walkable; "
                 "two-pole scoring only (A vs E), B/C/D unscored"),
        "query_grid": {"n_queries": len(queries),
                       "origin_rule": "every strict-consensus block in the soho window",
                       "themes": THEMES, "budget_min": BUDGET_MIN, "depart_at": DEPART_AT},
        "arms": {
            "demo": "hand-crafted formula as served (out-of-sample: fixed a priori, no SoHo label used)",
            "gcn": ("ordinal-GCN head in the same growth machine, v3 wiring "
                    f"(+{GCN_WEIGHT} * mean cell score, {MAPPING} mapping); IN-SAMPLE: "
                    "soho is one of the GCN training areas — upper bound, not a transfer test"),
            "bid": (f"official {BID_NAME} fence recommended whole regardless of origin; "
                    "reachability still applied per block through the walkable-universe rule"),
            "matched": "same-center circle with area equal to the demo footprint",
            "circle": f"same-center circle of the {limit_m:.0f} m straight-line envelope",
            "base_rate": "A share of each query's walkable two-pole universe (random-placement reference)",
        },
        "labels": {"source": "data/annotations/nyc_streetview_v1/responses (stroll field, strict two-annotator consensus)",
                   "strict_consensus_blocks": len(labels),
                   "mix": dict(sorted(label_mix.items())),
                   "caveat": ("the soho window holds a single E block, so two-pole precision "
                              "is near-saturated for every arm; recall and footprint parity "
                              "carry the horizontal comparison")},
        "bid_layer": {"name": BID_NAME, "source": str(BIDS.relative_to(ROOT)),
                       "area_ha": round(bid_geom.area / 1e4, 2),
                       "window_blocks_inside": bid_window_blocks,
                       "consensus_inside": dict(sorted(bid_stats.items()))},
        "gcn_wiring": {"mapping": MAPPING, "weight": GCN_WEIGHT,
                       "frozen_constants": gcn_constants,
                       "refit_check_max_diff": refit_diff,
                       "in_sample": True,
                       "cells_with_score": len(cell_gcn),
                       "parity_flag_rule": "flagged (not dropped) if gcn footprint < 80% of demo footprint",
                       "n_flagged": parity_flags},
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {
            "responses/001.jsonl": sha256((RESPONSES / "001.jsonl").read_bytes()).hexdigest(),
            "responses/002.jsonl": sha256((RESPONSES / "002.jsonl").read_bytes()).hexdigest(),
            "commercial_bids.geojson": sha256(BIDS.read_bytes()).hexdigest(),
            "soho/blocks.geojson": sha256((INPUTS / EVAL_AREA / "blocks.geojson").read_bytes()).hexdigest(),
            "gcn_stroll_ordinal_v1/results.json": sha256(GCN.read_bytes()).hexdigest()},
        "aggregate_all": aggregate(rows),
        "aggregate_by_theme": {theme: aggregate([r for r in rows if r["theme"] == theme])
                               for theme in THEMES},
        "unavailable_queries": sum(1 for r in rows if r["status"] != "ok"),
        "queries": rows,
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    agg = payload["aggregate_all"]
    print(f"scored {len(ok_rows)}/{len(queries)} queries ({payload['unavailable_queries']} unavailable, "
          f"{parity_flags} parity-flagged); label mix {dict(sorted(label_mix.items()))}")
    print(f"base_rate: {agg['base_rate']['mean']}")
    for method in ARMS:
        m = agg[method]
        print(f"{method:8s}: precision={m['precision_mean']} recall={m['recall_mean']} "
              f"(n_prec={m['n_precision']}, n_rec={m['n_recall']})")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
