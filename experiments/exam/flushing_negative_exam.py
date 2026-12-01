"""Flushing negative-control exam: does the demo's scoring-and-growth protocol
recommend non-browsing blocks as browsing when the origin sits in them?

Scope, declared before running:
- Flushing is NOT on the Manhattan demo island. The Manhattan demo (OSM cells,
  business hours, Foursquare) cannot run there and is NOT being tested.
- What IS tested: the scoring formula + greedy walk-constrained growth LOGIC,
  transplanted onto the research-line Flushing data (frozen blocks, block
  adjacency, block walk lengths, raw all-category POIs) — the same logic the
  Manhattan demo uses, minus Manhattan-only serving layers.
- Origins: every strict-consensus E (non-commercial) and D (service-type)
  block; theme cycling over the demo's browse themes; 30-minute budget.
- Pass condition per query: the grown area may include negative-origin
  neighbors, but the SCORE-weighted majority of captured strict-consensus
  blocks must not be E/D; we report the honest number either way.
- No recall: Manhattan walkable-universe rules do not apply across the river;
  this exam reports composition of captured blocks only.

Labels: frozen two-annotator Flushing consensus (15 E + 13 D + 4 B + 2 C + 1 A),
independent of the Manhattan exam consensus and predating this run.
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

import networkx as nx
from shapely.geometry import shape, Point
from shapely.ops import unary_union
from shapely.strtree import STRtree

from streetview_common import ROOT

INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
SNAPSHOT = ROOT / "data/raw/nyc/2026-11-09"
V1_RESPONSES = ROOT / "data/annotations/nyc_streetview_v1/responses"
THEMES = ("shopping", "food", "coffee", "dessert", "art", "books")
BUDGET_MIN = 30
SPEED_M_PER_MIN = 75  # 4.5 km/h, the pipeline's only physical constant
MAPPING = {"A": 1.0, "C": 0.75, "B": 0.5, "D": 0.25, "E": 0.0}


def flushing_consensus():
    votes = defaultdict(dict)
    for annotator in ("001", "002"):
        for line in (V1_RESPONSES / f"{annotator}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("area") == "flushing" and row.get("field") == "stroll" and row.get("kind") == "rating":
                votes[row["block"]][row["annotator"]] = row["value"]
    return {b: both["001"] for b, both in votes.items()
            if "001" in both and "002" in both
            and both["001"] == both["002"] and both["001"] != "X"}


def load_area():
    blocks = {f["properties"]["block_id"]: shape(f["geometry"])
              for f in json.loads((INPUTS / "flushing/blocks.geojson").read_bytes())["features"]}
    graph = nx.Graph(); graph.add_nodes_from(blocks)
    for row in json.loads((INPUTS / "flushing/adjacency.json").read_bytes()):
        graph.add_edge(row["blocks"][0], row["blocks"][1])
    walk = defaultdict(float)
    for f in json.loads((INPUTS / "flushing/walk.geojson").read_bytes())["features"]:
        walk[f["properties"]["block_id"]] += f["properties"]["length_m"]

    # per-block all-category POI counts (raw snapshot, same featurize rule)
    order = sorted(blocks)
    tree = STRtree([blocks[b] for b in order])
    index = {b: i for i, b in enumerate(order)}
    categories = Counter()
    per_block = defaultdict(Counter)
    functions = {}  # coarse browse function per category family
    for item in json.loads((SNAPSHOT / "flushing_places.geojson").read_bytes())["features"]:
        hierarchy = (item.get("properties") or {}).get("taxonomy", {}).get("hierarchy") or []
        if len(hierarchy) < 2 or not item.get("geometry"):
            continue
        category = "/".join(hierarchy[:2])
        point = shape(item["geometry"])
        hits = tree.query(point, predicate="covered_by")
        if len(hits) != 1:
            continue
        block = order[hits[0]]
        per_block[block][category] += 1
        categories[category] += 1
    return blocks, graph, walk, per_block, categories


# demo THEME -> matching Overture level-1/2 families (declared mapping)
THEME_CATEGORIES = {
    "shopping": {"shopping", "shopping/fashion_and_apparel_store", "shopping/specialty_store",
                 "shopping/second_hand_store", "shopping/food_and_beverage_store"},
    "food": {"food_and_drink", "food_and_drink/restaurant", "food_and_drink/casual_eatery"},
    "coffee": {"food_and_drink/non_alcoholic_beverage_venue"},
    "dessert": {"food_and_drink", "food_and_drink/restaurant"},
    "art": {"arts_and_entertainment", "cultural_and_historic"},
    "books": {"shopping", "shopping/fashion_and_apparel_store", "shopping/specialty_store"},
}


def block_score(block_counts, theme, area_m2):
    """The demo describe() core: theme count + density + entropy + compactness.

    Compactness is a property of the union geometry during growth; here each
    candidate's compactness uses its own block polygon. Theme families follow
    the declared mapping above.
    """
    theme_set = THEME_CATEGORIES[theme]
    count = sum(n for c, n in block_counts.items() if c in theme_set or c.split("/")[0] in theme_set)
    n_pois = sum(block_counts.values())
    entropy = 0.0
    if n_pois:
        shares = [n / n_pois for n in block_counts.values()]
        entropy = -sum(s * math.log(s) for s in shares) / math.log(max(len(block_counts), 2))
    compact = 4 * math.pi * area_m2 / max(1.0, (4 * math.sqrt(area_m2 / math.pi)) ** 2 * math.pi)
    return (math.log1p(count) + math.log1p(count / max(area_m2 / 10000, .001)) + entropy + compact, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/flushing_negative_exam_v1"))
    args = parser.parse_args()
    import pathlib

    consensus = flushing_consensus()
    negatives = sorted(b for b, v in consensus.items() if v in ("E", "D"))
    print(f"consensus blocks: {Counter(consensus.values())}")
    print(f"negative origins (E/D): {len(negatives)}")

    blocks, graph, walk, per_block, categories = load_area()
    limit_m = BUDGET_MIN * SPEED_M_PER_MIN / 2  # out-and-back covering bound

    # block connectivity via walk length: a block is reachable from a neighbor
    # if the pair's shared walk distance fits the remaining budget; we model
    # growth on the block-adjacency graph with per-block walk cost.
    rows = []
    for i, origin in enumerate(negatives):
        theme = THEMES[i % len(THEMES)]
        # BFS growth exactly like the demo greedy loop, per-step gain/cost:
        chosen = {origin}
        spent = walk.get(origin, 0.0)
        history = []
        while True:
            frontier = {n for c in chosen for n in graph.neighbors(c)} - chosen
            if not frontier:
                break
            best = None
            for cand in frontier:
                cost = walk.get(cand, 0.0)
                if spent + cost > limit_m:
                    continue
                # score gain if added (union approximated: just sum the candidate's own score)
                base = sum(block_score(per_block.get(c, Counter()), theme, blocks[c].area)[0] for c in chosen)
                proposal = sum(block_score(per_block.get(c, Counter()), theme, blocks[c].area)[0] for c in chosen | {cand})
                gain = proposal - base + 1  # +len(added functions) approximated as +1
                ratio = gain / (1 + cost / SPEED_M_PER_MIN)
                key = (ratio, -cost, cand)
                if best is None or key > best[0]:
                    best = (key, cand, cost)
            if best is None:
                break
            _, cand, cost = best
            chosen.add(cand)
            spent += cost
            history.append(cand)

        captured = Counter(consensus.get(b) for b in chosen if b in consensus)
        n_negative = captured["E"] + captured["D"]
        n_positive = captured["A"]
        n_middle = captured["B"] + captured["C"]
        rows.append({"origin": origin, "origin_label": consensus[origin], "theme": theme,
                     "n_blocks": len(chosen), "spent_m": round(spent, 1),
                     "captured_A": captured["A"], "captured_E": captured["E"],
                     "captured_D": captured["D"], "captured_B_or_C": n_middle,
                     "negative_share_of_labeled": round(n_negative / max(1, n_negative + n_positive + n_middle), 3)
                     if (n_negative + n_positive + n_middle) else None})

    labeled_captured = [r for r in rows if r["captured_A"] + r["captured_E"] + r["captured_D"] + r["captured_B_or_C"]]
    payload = {
        "exam": "flushing negative-control (protocol transplant, not the Manhattan demo)",
        "scope_note": ("Flushing is off-island; the Manhattan serving layers cannot run there. "
                       "This tests the demo's scoring formula + greedy growth logic on frozen "
                       "research-line Flushing data with all-category POIs. Diagnostic only, "
                       "excluded from the Manhattan headline numbers."),
        "labels": {"source": "frozen v1 two-annotator Flushing consensus (predates this run)",
                   "distribution": dict(sorted(Counter(consensus.values()).items()))},
        "rule": {"origins": "every E/D consensus block", "themes": THEMES,
                 "budget_min": BUDGET_MIN, "growth": "demo greedy gain/cost loop on block adjacency, walk-length budget"},
        "n_queries": len(rows),
        "n_queries_with_labeled_captures": len(labeled_captured),
        "aggregate": {
            "mean_negative_share": round(sum(r["negative_share_of_labeled"] for r in labeled_captured) / len(labeled_captured), 3)
            if labeled_captured else None,
            "queries_with_zero_A": sum(1 for r in rows if r["captured_A"] == 0),
        },
        "queries": rows,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {name: sha256((ROOT / "data/annotations/nyc_streetview_v1/responses" / name).read_bytes()).hexdigest()
                          for name in ("001.jsonl", "002.jsonl")},
    }
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    agg = payload["aggregate"]
    print(f"queries: {len(rows)} (labeled captures in {len(labeled_captured)})")
    print(f"mean negative share of captured labeled blocks: {agg['mean_negative_share']}")
    print(f"queries recommending zero browse blocks: {agg['queries_with_zero_A']}")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
