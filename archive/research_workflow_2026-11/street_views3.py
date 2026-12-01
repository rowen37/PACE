"""Three-view stroll representations: POI + walk + official street attributes.

Views per street (each unit-normalized, training-area standardized scalars):
  poi     the existing 96-d W1-P street view (unchanged)
  walk    existing 5 walk columns (log length, cos2t, sin2t, degree, walk ratio)
  street  NEW official attributes joined from the LION-based multi-scalar
          dataset + VZV speed limits (st_width, sidewalk_width, H/W ratio,
          lanes, one-way, log1p AADT, log1p ped volume, tree coverage,
          speed limit with missing indicator)

Arms, all decoded identically (cosine + street-graph CL tree + modularity
cut) and scored with the frozen 002-profile harness (degeneracy co-reported):
  stat-poi      statistical, POI view only (the previous baseline)
  stat-3view    statistical fixed-slot fusion unit(v1)++unit(v2)++unit(v3) /sqrt(3)
  gat-poi       frozen street_gat MAE on POI view (previous run, re-scored)
  gat-3view     same MAE recipe (frozen constants) trained on the fused input
Reference rows: frozen block-level W1-P (0.200/0.225 published).
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/workflow_benchmark"))
from block_boundary_benchmark import predict
from select_block_partition import select_cut
from street_attr_coverage import load_lion
from street_cl_baseline import project_to_blocks
from street_gat import SEEDS
from street_gat_variants import DEGENERATE_FLAG, harness, score_blocks, train as train_seed
import street_unit_graph as sug
from shapely import STRtree
from shapely.geometry import LineString, shape
from shapely.ops import transform

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
CONFIG = REPO / "configs/workflow_benchmark_2026-11-16.json"
AREAS = ("soho", "nomad", "hudson_yards", "flushing")
SPEED_WINDOW_M = 30.0  # declared: same-street match window (same as coverage check)


def street_view_columns(area, window):
    """Join the eight official LION attributes to street segments (nearest)."""
    feats = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
    lines = [transform(sug.pbi.TO_METRES, LineString(f["geometry"]["coordinates"])) for f in feats]
    lion_rows = load_lion(window)
    lion = [transform(sug.pbi.TO_METRES, g) for g, _ in lion_rows]
    tree = STRtree(lion)

    columns = []
    for line in lines:
        index = tree.query_nearest(line, return_distance=True)[0]
        row = lion_rows[int(index[0])][1]
        columns.append([float(row["st_width"]), float(row["sidewalk_width"]),
                        float(row["height_width_ratio"]), float(row["number_lane"]),
                        1.0 if row["trafdir"] != "TW" else 0.0,
                        np.log1p(float(row["AADT_all"] or 0)),
                        np.log1p(float(row["number_ped"] or 0)),
                        float(row["tree_coverage"] or 0.0)])
    return np.array(columns, dtype=float)


def speed_values(area):
    tag = "mn" if area != "flushing" else "fl"
    feats = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
    lines = [transform(sug.pbi.TO_METRES, LineString(f["geometry"]["coordinates"])) for f in feats]
    rows = json.loads((REPO / f"data/raw/nyc-street-attrs-2026-11-18/speed_limits_{tag}.geojson").read_text())["features"]
    speed = [transform(sug.pbi.TO_METRES, shape(f["geometry"])) for f in rows]
    out, missing = [], []
    for line in lines:
        best = None
        for geom, row in zip(speed, rows):
            d = line.distance(geom)
            if d <= SPEED_WINDOW_M and (best is None or d < best[0]):
                best = (d, row["properties"].get("postvz_sl"))
        out.append(float(best[1]) if best else 0.0)
        missing.append(0.0 if best else 1.0)
    return np.array(out), np.array(missing)


def unit(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms > 0, norms, 1.0)


def build_views():
    config = json.loads((REPO / "configs/areas.json").read_text())
    training = list(json.loads(CONFIG.read_text())["areas"]["training"])
    union = None
    for area in AREAS:
        west, south, east, north = config[area]["bounds"]
        union = [min(union[0], west), min(union[1], south), max(union[2], east), max(union[3], north)] \
            if union else [west, south, east, north]
    views = {}
    for area in AREAS:
        window = config[area]["bounds"]
        feats = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
        keys = [f["properties"]["street_id"] for f in feats]
        bundle = np.load(UNITS / area / "street_vectors.npz")
        assert list(bundle["street_ids"]) == keys
        walk = bundle["walk_columns"].astype(float)
        street = street_view_columns(area, window)
        speed, speed_missing = speed_values(area)
        street = np.column_stack([street, speed, speed_missing])
        views[area] = {"keys": keys, "poi": bundle["poi_view"],
                       "walk": walk, "street": street}
    # training-area scalers for walk + street (population std; zero-var -> 0)
    scalers = {}
    for name in ("walk", "street"):
        train = np.vstack([views[a][name] for a in training])
        mean, std = train.mean(0), train.std(0)
        scalers[name] = (mean, np.where(std == 0, 1.0, std))
    for area in AREAS:
        for name in ("walk", "street"):
            mean, std = scalers[name]
            views[area][name] = (views[area][name] - mean) / std
    for area in AREAS:
        v = views[area]
        v["fused3"] = np.concatenate([unit(v["poi"]), unit(v["walk"]), unit(v["street"])],
                                     axis=1) / np.sqrt(3)
    return views, training


def partition_and_score(vectors, keys, adjacency, area, cache):
    tree_ = predict(keys, vectors, adjacency)
    cut = select_cut(keys, adjacency, tree_["edge_scores"], tree_["candidates"])
    groups = cut["partition"]
    streets_geo = json.loads((UNITS / area / "streets.geojson").read_text())
    membership = project_to_blocks({s: i for i, g in enumerate(groups) for s in g}, streets_geo)
    row = score_blocks(area, membership, cache[area])
    row.update({"n_groups": len(groups)})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_views3_{stamp}"
    output.mkdir(parents=True)

    views, training = build_views()
    cache = harness()
    results = {}

    def record(name, per_area):
        results[name] = per_area
        print(name, json.dumps(per_area, ensure_ascii=False, default=float))

    for area in ("soho", "nomad"):
        v = views[area]
        graph = json.loads((UNITS / area / "street_graph.json").read_text())
        adjacency = [tuple(e) for e in graph["edges"]]
        record(f"stat-poi[{area}]", partition_and_score(v["poi"], v["keys"], adjacency, area, cache))
        record(f"stat-3view[{area}]", partition_and_score(v["fused3"], v["keys"], adjacency, area, cache))

    # GAT arms
    def graphs_for(feature_name):
        out = {}
        for area in AREAS:
            graph = json.loads((UNITS / area / "street_graph.json").read_text())
            lookup = {k: i for i, k in enumerate(views[area]["keys"])}
            edges = [(lookup[a], lookup[b]) for a, b in graph["edges"] if a in lookup and b in lookup]
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            out[area] = (views[area]["keys"],
                         torch.tensor(views[area][feature_name], dtype=torch.float32),
                         edge_index)
        return out

    for arm, feature in (("gat-poi", "poi"), ("gat-3view", "fused3")):
        graphs = graphs_for(feature)
        per_area = {}
        for area in ("soho", "nomad"):
            rows = []
            graph = json.loads((UNITS / area / "street_graph.json").read_text())
            adjacency = [tuple(e) for e in graph["edges"]]
            in_dim = graphs[training[0]][1].shape[1]
            for seed in SEEDS:
                embed = train_seed("mae", seed, [graphs[a] for a in training], in_dim)
                keys, features, edge_index = graphs[area]
                with torch.no_grad():
                    hidden = embed(features, edge_index).numpy()
                hidden = hidden / np.where(np.linalg.norm(hidden, axis=1, keepdims=True) > 0,
                                           np.linalg.norm(hidden, axis=1, keepdims=True), 1.0)
                rows.append(partition_and_score(hidden, keys, adjacency, area, cache))
            per_area[area] = {k: float(np.mean([r[k] for r in rows]))
                              for k in ("gap", "largest_share", "n_groups")}
            per_area[area]["degenerate_flag"] = any(r["largest_share"] > DEGENERATE_FLAG for r in rows)
        record(arm, per_area)

    (output / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, default=float))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
