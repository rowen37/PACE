"""Budget-completion axis for the POI-buffer exam — the measure the SOP
pre-registered as task-metric (b) (docs/RESEARCH_TOPIC_2026-11-19.md M7:
查准/查全 + 预算内完成率 + 边界F1, 分项报告, 不合成单一分数).

Diagnosis this run quantifies: the exam's two-pole precision is a
block-SELECTION metric — capture is set membership per block (point inside
footprint AND individually reachable within the out-and-back limit). It is
shape-blind (no connectivity requirement) and trip-blind (each block judged
on its own reachability, never jointly). A scattered point-list maximizes
exactly that: it points at blocks selectively and never pays the
"in-between territory" cost a contiguous area must pay. So top-10's high
precision is real as selection accuracy and hollow as district delivery.

This script adds the missing axis, conservatively in topn's favor:
- demo arm: its own reported internal stroll bound, walk_minutes_upper
  (length of the chosen walk segments * 2 / 75 — an upper bound);
- topn arm: a LOWER bound on any stroll that covers the whole delivery —
  2 x network MST over {origin segment} U {the 10 POI segments}, / 75.
  Any closed walk visiting all discs is at least twice the MST, so if even
  this bound exceeds the 30-minute budget, the delivery is infeasible by
  construction — no implementation could stroll it.

Also prints, for the max-fragmentation example query (upper_west b009
books), which disc captures which labeled block — checking the honest
sideshow that far unreachable discs already score zero under the current
walkable-universe rule.

Reads the frozen exam grid (no re-growth for the demo arm; the top-10 POI
selection is recomputed deterministically, same sort as the exam).
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
for _p in (str(_REPO / "experiments" / "annotation"), str(_REPO / "demo" / "engine"),
           str(_REPO / "demo" / "data_prep")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import networkx as nx
from pyproj import Transformer
from shapely.geometry import shape, Point

from streetview_common import ROOT
from business_hours import evaluate, visit_window

sys.path.insert(0, str(ROOT / "demo"))

TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform
RESULTS = ROOT / "outputs/demo_stroll_exam_poibuf_v1/results.json"
CONS = ROOT / "data/annotations/demo_stroll_exam_merged_v1.json"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
BUDGET_MIN = 30
DEPART_AT = "2026-12-01T14:00"
TOP_N = 10
CUTOFF_M = 6000.0
EXAMPLE = ("upper_west", "b009", "books")
OUT = ROOT / "outputs/demo_stroll_exam_poibuf_v1/budget_completion.json"


def mst_length(nodes, dist_fn):
    """Prim over a tiny complete graph; None if any pair is unreachable."""
    nodes = list(nodes)
    seen = [nodes[0]]
    rest = set(nodes[1:])
    total = 0.0
    while rest:
        best = None
        for a in seen:
            for b in rest:
                d = dist_fn(a, b)
                if d is None:
                    return None
                if best is None or d < best[0]:
                    best = (d, b)
        total += best[0]
        seen.append(best[1]); rest.remove(best[1])
    return total


def main():
    from area_engine import AreaEngine
    engine = AreaEngine()

    rows = [r for r in json.loads(RESULTS.read_bytes())["queries"] if r["status"] == "ok"]
    labels = {(b["area"], b["block"]): b["consensus"]
              for b in json.loads(CONS.read_bytes())["blocks"] if b["consensus"]}
    geoms = {}
    for f in json.loads((INPUTS / "upper_west" / "blocks.geojson").read_bytes())["features"]:
        p = shape(f["geometry"]).representative_point()
        geoms[f["properties"]["block_id"]] = TO_M(p.x, p.y)

    start, end = visit_window(DEPART_AT, BUDGET_MIN)
    per_query = []
    demo_minutes = []
    for row in rows:
        x, y, theme = row["x"], row["y"], row["theme"]
        snap = engine.snap(x, y)
        origin_edge = snap["edge"]
        picked = []
        for p in engine.area["pois"]:
            if theme not in p["themes"]:
                continue
            if evaluate(p, start, end)["status"] == "closed":
                continue
            picked.append((Point(x, y).distance(Point(p["xy"])), p["xy"], p["edge"], p["name"]))
        picked.sort(key=lambda v: (v[0], v[1]))
        picked = picked[:TOP_N]

        nodes = [origin_edge] + [e for _, _, e, _ in picked]
        unique = list(dict.fromkeys(nodes))
        dist_maps = {}
        for n in unique:
            dist_maps[n] = nx.single_source_dijkstra(engine.graph, n, cutoff=CUTOFF_M,
                                                     weight="weight")[0]
        def dist_fn(a, b):
            if a == b:
                return 0.0
            return dist_maps[a].get(b)

        mst = mst_length(unique, dist_fn)
        minutes_lower = round(2 * mst / 75, 1) if mst is not None else None
        per_query.append({
            "area": row["area"], "origin_block": row["origin_block"], "theme": theme,
            "topn_components": row.get("topn_components"),
            "topn_farthest_m": row.get("topn_farthest_m"),
            "demo_walk_minutes_upper": row["walk_minutes_upper"],
            "topn_stroll_minutes_lower": minutes_lower,
            "topn_feasible_at_budget": bool(minutes_lower is not None and minutes_lower <= BUDGET_MIN),
        })
        demo_minutes.append(row["walk_minutes_upper"])

    feasible = [q for q in per_query if q["topn_feasible_at_budget"]]
    bounds = [q["topn_stroll_minutes_lower"] for q in per_query
              if q["topn_stroll_minutes_lower"] is not None]
    bounds.sort()
    summary = {
        "measure": ("budget completion, SOP M7 (b): demo = its own internal stroll upper bound; "
                    "topn = 2 x network MST over origin + the 10 buffered POI segments, / 75 "
                    "(lower bound of ANY stroll covering the delivery; biased in topn's favor)"),
        "n_queries": len(per_query),
        "demo": {"minutes_mean": round(sum(demo_minutes) / len(demo_minutes), 1),
                 "minutes_max": max(demo_minutes),
                 "share_within_budget": round(sum(m <= BUDGET_MIN for m in demo_minutes) / len(demo_minutes), 3)},
        "topn": {"minutes_lower_median": bounds[len(bounds) // 2],
                 "minutes_lower_mean": round(sum(bounds) / len(bounds), 1),
                 "minutes_lower_min": min(bounds), "minutes_lower_max": max(bounds),
                 "share_feasible": round(len(feasible) / len(per_query), 3),
                 "n_unreachable_pairs": sum(1 for q in per_query if q["topn_stroll_minutes_lower"] is None)},
        "per_query": per_query,
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(f"demo : mean {summary['demo']['minutes_mean']} min, max {summary['demo']['minutes_max']} "
          f"min, within-budget share {summary['demo']['share_within_budget']}")
    print(f"topn : stroll LOWER bound median {summary['topn']['minutes_lower_median']} min, "
          f"mean {summary['topn']['minutes_lower_mean']} min, range "
          f"[{summary['topn']['minutes_lower_min']}, {summary['topn']['minutes_lower_max']}], "
          f"feasible share {summary['topn']['share_feasible']} "
          f"({summary['topn']['n_unreachable_pairs']} queries with unreachable pairs)")
    print(f"written: {OUT}")

    # example: which disc captures which labeled block (b009 books)
    ex = next(q for q in per_query if (q["area"], q["origin_block"], q["theme"]) == EXAMPLE)
    row = next(r for r in rows if (r["area"], r["origin_block"], r["theme"]) == EXAMPLE)
    x, y = row["x"], row["y"]
    radius = row["topn_radius_m"]
    root = engine.snap(x, y)["edge"]
    distances = nx.single_source_dijkstra(engine.graph, root, cutoff=BUDGET_MIN * 75 / 2,
                                          weight="weight")[0]
    picked = []
    for p in engine.area["pois"]:
        if "books" not in p["themes"]:
            continue
        if evaluate(p, start, end)["status"] == "closed":
            continue
        picked.append((Point(x, y).distance(Point(p["xy"])), p["xy"], p["name"]))
    picked.sort(key=lambda v: (v[0], v[1]))
    picked = picked[:TOP_N]
    segment_of = {}
    for bid, (bx, by) in geoms.items():
        if (row["area"], bid) in labels and labels[(row["area"], bid)] in ("A", "E"):
            segment_of[(bid, labels[(row["area"], bid)])] = int(engine.tree.nearest(Point(bx, by)))
    print(f"\nexample {EXAMPLE}: radius {radius:.0f} m, "
          f"stroll lower bound {ex['topn_stroll_minutes_lower']} min")
    for i, (d, xy, name) in enumerate(picked):
        disc = Point(xy).buffer(radius)
        hits = []
        for (bid, label), seg in segment_of.items():
            bx, by = geoms[bid]
            if disc.covers(Point(bx, by)) and seg in distances:
                hits.append(f"{bid}:{label}@{math.hypot(bx-x, by-y):.0f}m")
            elif disc.covers(Point(bx, by)):
                hits.append(f"{bid}:{label}@{math.hypot(bx-x, by-y):.0f}m[NOT-WALKABLE]")
        print(f"  disc {i+1:2d} @ {d:6.0f} m  {' '.join(hits) if hits else '—'}  ({name[:30]})")


if __name__ == "__main__":
    main()
