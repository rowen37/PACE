"""Simplest possible GCN baseline for the stroll exam: linear graph convolution
(smoothing over the block-adjacency graph) + ridge regression on browse vs
non-commercial.

Deliberately minimal per project convention and the user's instruction:
- features rebuilt from the raw 2026-11-09 Overture snapshot with the SAME
  rule for all five areas (full taxonomy, level-2 category, point-in-block),
  avoiding the frozen-pipeline vocabulary mismatch (23 filtered categories in
  old areas vs 99+ in new ones);
- block features: log1p category counts over a training-areas vocabulary
  (exam-only categories collapse into one 'other' bucket), walk and building
  summaries, standardized on training blocks only;
- model: X smoothed by A_hat^k (k in {0,1,2}, no hidden layer, no nonlinearity
  — the Kipf-Welling simplification with the GCN layer collapsed to linear),
  then ridge regression predicting P(browse) on the two-pole labels
  (A=1, E=0; middle classes excluded);
- constants (k, alpha) selected ONLY by leave-one-training-area-out CV;
  the two exam windows are never touched before scoring.

Outputs block scores for the exam windows plus a full training/CV report.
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

import numpy as np
from shapely import STRtree
from shapely.geometry import shape

from streetview_common import ROOT, write_json

SNAPSHOT = ROOT / "data/raw/nyc/2026-11-09"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
TRAIN_AREAS = ("soho", "hudson_yards", "nomad")
EXAM_AREAS = ("upper_west", "east_village")
LABELS = ROOT / "data/annotations/demo_stroll_eval_v1/manhattan_stroll_labels_v1.json"


def load_block_geometry(area):
    blocks = {}
    for f in json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]:
        blocks[f["properties"]["block_id"]] = shape(f["geometry"])
    return blocks


def load_adjacency(area, n_blocks):
    """Symmetric adjacency with self-loops over research blocks."""
    rows = json.loads((INPUTS / area / "adjacency.json").read_bytes())
    index = {f"b{i + 1:03d}": i for i in range(n_blocks)}
    adjacency = np.zeros((n_blocks, n_blocks), dtype=float)
    for row in rows:
        a, b = index.get(row["blocks"][0]), index.get(row["blocks"][1])
        if a is not None and b is not None:
            adjacency[a, b] = adjacency[b, a] = 1.0
    np.fill_diagonal(adjacency, 1.0)
    return adjacency


def normalize_adjacency(adjacency):
    degree = adjacency.sum(axis=1)
    inverse_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-12))
    return adjacency * inverse_sqrt[:, None] * inverse_sqrt[None, :]


def featurize_area(area, vocabulary):
    """Same rule everywhere: raw snapshot, level-2 category, point-in-block."""
    blocks = load_block_geometry(area)
    order = sorted(blocks)
    index = {b: i for i, b in enumerate(order)}
    tree = STRtree([blocks[b] for b in order])

    counts = np.zeros((len(order), len(vocabulary) + 1))  # + 'other' bucket
    places = json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]
    for item in places:
        hierarchy = (item.get("properties") or {}).get("taxonomy", {}).get("hierarchy") or []
        if len(hierarchy) < 2 or not item.get("geometry"):
            continue
        category = "/".join(hierarchy[:2])
        point = shape(item["geometry"])
        hits = tree.query(point, predicate="covered_by")
        if len(hits) != 1:
            continue
        column = vocabulary.get(category, len(vocabulary))  # unseen -> 'other'
        counts[index[order[hits[0]]], column] += 1

    walk = defaultdict(float)
    n_segments = Counter()
    for f in json.loads((INPUTS / area / "walk.geojson").read_bytes())["features"]:
        p = f["properties"]
        walk[p["block_id"]] += p["length_m"]
        n_segments[p["block_id"]] += 1
    buildings = defaultdict(lambda: [0, 0.0])
    for f in json.loads((INPUTS / area / "buildings.geojson").read_bytes())["features"]:
        for b in f["properties"]["blocks"]:
            buildings[b][0] += 1
            buildings[b][1] += f["properties"]["area_m2"]

    metrics = np.zeros((len(order), 7))
    for i, b in enumerate(order):
        n_pois = counts[i].sum()
        metrics[i] = [np.log1p(n_pois),
                      np.log1p(walk[b]), np.log1p(n_segments[b]),
                      np.log1p(buildings[b][0]), np.log1p(buildings[b][1]),
                      np.log1p(blocks[b].area),
                      buildings[b][1] / max(blocks[b].area, 1e-9)]
    features = np.hstack([np.log1p(counts), metrics])
    return {"order": order, "features": features,
            "adjacency": load_adjacency(area, len(order))}


def load_pole_labels():
    raw = json.loads(LABELS.read_bytes())["records"]
    votes = defaultdict(dict)
    for row in raw:
        votes[(row["area"], row["block"])][row["annotator"]] = row["value"]
    poles = {}
    for key, both in votes.items():
        if "001" in both and "002" in both and both["001"] == both["002"] and both["001"] in ("A", "E"):
            poles[key] = 1.0 if both["001"] == "A" else 0.0
    return poles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/gcn_stroll_baseline_v1"))
    args = parser.parse_args()
    import pathlib
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # vocabulary from TRAINING areas only
    vocabulary = {}
    for area in TRAIN_AREAS:
        places = json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]
        for item in places:
            hierarchy = (item.get("properties") or {}).get("taxonomy", {}).get("hierarchy") or []
            if len(hierarchy) >= 2:
                vocabulary.setdefault("/".join(hierarchy[:2]), len(vocabulary))

    areas = {area: featurize_area(area, vocabulary)
             for area in TRAIN_AREAS + EXAM_AREAS}
    poles = load_pole_labels()
    print(f"vocabulary: {len(vocabulary)} categories; pole labels: {len(poles)} blocks "
          f"({sum(poles.values()):.0f} browse / {len(poles) - sum(poles.values()):.0f} non-commercial)")

    # standardization statistics from training areas only
    train_stack = np.vstack([areas[a]["features"] for a in TRAIN_AREAS])
    mean, std = train_stack.mean(0), np.maximum(train_stack.std(0), 1e-9)

    # training matrix: concat training areas, standardize on training stats
    def area_xy(area):
        data = areas[area]
        keys = [(area, b) for b in data["order"]]
        y = np.array([poles.get(k, np.nan) for k in keys])
        return data["features"], y, data["adjacency"]

    train_y = np.concatenate([area_xy(a)[1] for a in TRAIN_AREAS])

    # leave-one-training-area-out CV over k and alpha
    def cv_scores(k, alpha):
        predictions, truth = [], []
        for held in TRAIN_AREAS:
            inner = [a for a in TRAIN_AREAS if a != held]
            inner_stack = np.vstack([areas[i]["features"] for i in inner])
            inner_mean = inner_stack.mean(0)
            inner_std = np.maximum(inner_stack.std(0), 1e-9)
            H = np.vstack([
                np.linalg.matrix_power(normalize_adjacency(areas[a]["adjacency"]), k)
                @ ((areas[a]["features"] - inner_mean) / inner_std)
                for a in inner])
            yv = np.concatenate([area_xy(a)[1] for a in inner])
            mask = ~np.isnan(yv)
            ridge = np.linalg.solve(H[mask].T @ H[mask] + alpha * np.eye(H.shape[1]),
                                    H[mask].T @ yv[mask])
            h_held = np.linalg.matrix_power(normalize_adjacency(areas[held]["adjacency"]), k) \
                @ ((areas[held]["features"] - inner_mean) / inner_std)
            pred = h_held @ ridge
            y_held = area_xy(held)[1]
            for p, t in zip(pred, y_held):
                if not np.isnan(t):
                    predictions.append(p); truth.append(t)
        predictions = np.array(predictions); truth = np.array(truth)
        positives = truth == 1
        auc = float((predictions[positives][:, None] > predictions[~positives][None, :]).mean())
        return auc, predictions, truth

    grid = []
    for k in (0, 1, 2):
        for alpha in (1.0, 10.0, 100.0):
            auc = cv_scores(k, alpha)[0]
            grid.append({"k": k, "alpha": alpha, "auc": round(auc, 3)})
            print(f"CV k={k} alpha={alpha}: AUC={auc:.3f}", flush=True)
    best = max(grid, key=lambda g: g["auc"])
    print("selected:", best)

    # refit on all training areas with the selected constants
    X_all, H_all = [], []
    for area in TRAIN_AREAS:
        H_all.append(np.linalg.matrix_power(normalize_adjacency(areas[area]["adjacency"]), best["k"])
                     @ (areas[area]["features"] - mean) / std)
    H = np.vstack(H_all)
    y_all = train_y
    mask = ~np.isnan(y_all)
    weights = np.linalg.solve(H[mask].T @ H[mask] + best["alpha"] * np.eye(H.shape[1]),
                              H[mask].T @ y_all[mask])

    # held-out sanity: CV predictions of the selected constants
    _, predictions, truth = cv_scores(best["k"], best["alpha"])
    accuracy = float(((predictions > 0.5) == (truth == 1)).mean())

    # scores for the exam areas
    scores = {}
    for area in EXAM_AREAS:
        h = np.linalg.matrix_power(normalize_adjacency(areas[area]["adjacency"]), best["k"]) \
            @ (areas[area]["features"] - mean) / std
        pred = np.clip(h @ weights, 0, 1)
        scores[area] = {b: round(float(p), 4) for b, p in zip(areas[area]["order"], pred)}

    payload = {
        "model": "linear graph convolution (A_hat^k smoothing) + ridge on P(browse)",
        "training": {"areas": list(TRAIN_AREAS), "pole_blocks": int(mask.sum()),
                     "browse": int(y_all[mask].sum()), "non_commercial": int(mask.sum() - y_all[mask].sum()),
                     "labels_source": "manhattan_stroll_labels_v1.json (strict two-pole subset)"},
        "selection": {"rule": "leave-one-training-area-out CV by AUC", "grid": grid, "selected": best,
                      "cv_accuracy_at_0.5": round(accuracy, 3)},
        "features": {"rule": "raw 2026-11-09 snapshot, level-2 Overture categories, point-in-block; "
                             "same pipeline for all areas",
                     "vocabulary_size": len(vocabulary),
                     "dims": int(areas["soho"]["features"].shape[1])},
        "exam_block_scores": scores,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {
            "manhattan_stroll_labels_v1.json": sha256(LABELS.read_bytes()).hexdigest()},
    }
    write_json(out / "results.json", payload)
    print(f"exam-area block scores written: {out / 'results.json'}")
    for area in EXAM_AREAS:
        values = np.array(list(scores[area].values()))
        print(f"{area}: {len(values)} blocks, score mean={values.mean():.3f} "
              f"P25/50/75={np.percentile(values,[25,50,75]).round(3)}")


if __name__ == "__main__":
    main()
