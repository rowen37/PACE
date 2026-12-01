"""Explicit-feature view ablation: content / envelope / traversal / rhythm, concat + LOO 1-NN."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics

import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform as geom_transform

from streetview_common import DATA_AREAS, ROOT, dataset_root, write_json, response_paths
from streetview_evaluate import load_responses, consensus_ratings

TO_METRES = Transformer.from_crs(4326, 6538, always_xy=True).transform
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
COMPOSITION = ROOT / "data/processed/nyc-2026-11-09-composition"
NO_POI_DISTANCE_M = 1000  # declared: a block without POIs reads as farther than any frontage

ARMS = {"纯POI": ("poi",),
        "POI+建筑": ("poi", "building"),
        "POI+步行": ("poi", "walk", "rhythm"),
        "POI+建筑+步行": ("poi", "building", "walk", "rhythm")}


def elongation(rect):
    coords = rect.exterior.coords
    sides = [math.dist(coords[0], coords[1]), math.dist(coords[1], coords[2])]
    return min(sides) / max(sides)


def load_area(area):
    buildings = json.loads((INPUTS / area / "buildings.geojson").read_bytes())["features"]
    walk = json.loads((INPUTS / area / "walk.geojson").read_bytes())["features"]
    places = json.loads((INPUTS / area / "places.geojson").read_bytes())["features"]
    blocks = json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]
    return ({f["properties"]["building_id"]: (geom_transform(TO_METRES, shape(f["geometry"])),
                                              f["properties"]["blocks"],
                                              f["properties"]["area_m2"]) for f in buildings},
            {bid: [(geom_transform(TO_METRES, shape(f["geometry"])), f["properties"]["length_m"],
                    f["properties"]["u"], f["properties"]["v"])
                   for f in walk if f["properties"]["block_id"] == bid]
             for bid in {f["properties"]["block_id"] for f in walk}},
            {bid: [geom_transform(TO_METRES, shape(f["geometry"])) for f in places
                   if f["properties"]["block_id"] == bid]
             for bid in {f["properties"]["block_id"] for f in places}},
            {f["properties"]["block_id"]: f["properties"]["area_m2"] for f in blocks})


def block_features(area, block, data):
    buildings, walk_by_block, places_by_block, blocks_area = data
    area_m2 = blocks_area[block]

    composition = json.loads((COMPOSITION / f"{area}_composition.json").read_bytes())[block]
    poi = {f"share:{c}": v / composition["total"] for c, v in composition["categories"].items()}
    poi["log_count"] = math.log1p(composition["total"])

    rows = [(g, blocks, a) for g, blocks, a in buildings.values() if block in blocks]
    if rows:
        footprints = [a for _, _, a in rows]
        building = {"log_building_count": math.log1p(len(rows)),
                    "log_mean_footprint": math.log1p(statistics.mean(footprints)),
                    "coverage": sum(footprints) / area_m2,
                    "largest_share": max(footprints) / area_m2,
                    "mean_elongation": statistics.mean(
                        elongation(g.minimum_rotated_rectangle) for g, _, _ in rows)}
    else:
        building = {"log_building_count": 0.0, "log_mean_footprint": 0.0, "coverage": 0.0,
                    "largest_share": 0.0, "mean_elongation": 0.0}

    segments = walk_by_block.get(block, [])
    pois = places_by_block.get(block, [])
    total_walk = sum(length for _, length, _, _ in segments)
    cx = cy = 0.0
    nodes = set()
    for line, length, u, v in segments:
        (x1, y1), (x2, y2) = line.coords[0], line.coords[-1]
        angle = math.atan2(y2 - y1, x2 - x1)
        cx += length * math.cos(2 * angle)
        cy += length * math.sin(2 * angle)
        nodes.update((u, v))
    walk = {"log_walk_length": math.log1p(total_walk), "segments": float(len(segments)),
            "mean_segment": (total_walk / len(segments)) if segments else 0.0,
            "path_density": total_walk / area_m2,
            "orient_x": cx / (math.hypot(cx, cy) or 1.0),
            "orient_y": cy / (math.hypot(cx, cy) or 1.0),
            "nodes": float(len(nodes))}

    if segments and pois:
        distances = [min(p.distance(line) for p in pois) for line, _, _, _ in segments]
        rhythm = {"log_frontage_density": math.log1p(len(pois) / total_walk * 100),
                  "log_segment_poi_distance": math.log1p(statistics.median(distances))}
    else:
        rhythm = {"log_frontage_density": 0.0,
                  "log_segment_poi_distance": math.log1p(NO_POI_DISTANCE_M)}
    return {"poi": poi, "building": building, "walk": walk, "rhythm": rhythm}


def deduped_consensus(dataset):
    return consensus_ratings(load_responses(dataset))


def loo_accuracy(rows, truth, names):
    hits = []
    for i in range(len(rows)):
        train = [j for j in range(len(rows)) if j != i]
        matrix = np.array([[rows[j].get(n, 0.0) for n in names] for j in train])
        mu, sigma = matrix.mean(0), matrix.std(0)
        sigma[sigma == 0] = 1
        zt = (matrix - mu) / sigma
        zt /= np.clip(np.linalg.norm(zt, axis=1, keepdims=True), 1e-9, None)
        z = (np.array([rows[i].get(n, 0.0) for n in names]) - mu) / sigma
        z /= np.linalg.norm(z) or 1
        winner = train[int((zt @ z).argmax())]
        hits.append(truth[winner] == truth[i])
    return statistics.mean(hits)


def loo_ridge(rows, truth, names, lam=1.0):
    classes = sorted(set(truth))
    Y = np.zeros((len(truth), len(classes)))
    for i, c in enumerate(classes):
        Y[:, i] = (np.array(truth) == c)
    X = np.hstack([np.array([[r.get(n, 0.0) for n in names] for r in rows]),
                   np.ones((len(rows), 1))])
    hits = []
    for i in range(len(rows)):
        train = [j for j in range(len(rows)) if j != i]
        W = np.linalg.solve(X[train].T @ X[train] + lam * np.eye(X.shape[1]),
                            X[train].T @ Y[train])
        hits.append(classes[int((X[i] @ W).argmax())] == truth[i])
    return statistics.mean(hits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=dataset_root())
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/feature_views_ablation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    features = {}
    for area in DATA_AREAS:
        data = load_area(area)
        for block in data[3]:
            features[(area, block)] = block_features(area, block, data)

    labels = deduped_consensus(args.dataset)
    report = {"arms": {}, "labels_n": {f: len(v) for f, v in labels.items()}}
    for arm, views in ARMS.items():
        merged = {}
        for k in features:
            row = {}
            for v in views:
                row |= features[k][v]
            merged[k] = row
        names = sorted(set().union(*[r.keys() for r in merged.values()]))
        report["arms"][arm] = {"views": list(views), "dimensions": len(names), "fields": {}}
        for field, field_labels in labels.items():
            keys = [k for k in sorted(features) if k in field_labels]
            rows = [merged[k] for k in keys]
            truth = [field_labels[k] for k in keys]
            nn = loo_accuracy(rows, truth, names)
            ridge = loo_ridge(rows, truth, names)
            base = max(Counter(truth).values()) / len(truth)
            report["arms"][arm]["fields"][field] = {"nn": nn, "ridge": ridge,
                                                    "baseline": base, "n": len(keys)}
            print(f"{arm:12s} {field:13s} 1NN {nn:.0%} | 岭回归 {ridge:.0%} (基线 {base:.0%}, n={len(keys)})")
    report["inputs"] = {"inputs_sha256": {a: {p.name: sha256(p.read_bytes()).hexdigest()
                                              for p in (INPUTS / a / "walk.geojson",
                                                        INPUTS / a / "blocks.geojson")}
                        for a in DATA_AREAS}}
    write_json(args.output / "ablation.json", report)
    print(f"\nwritten: {args.output / 'ablation.json'}")
