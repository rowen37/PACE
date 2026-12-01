"""Ordinal-label variant of the GCN stroll baseline (user proposal, 2026-11-30).

Change vs v1: the browse-worthiness target is an ordinal ladder over all five
stroll classes instead of the two-pole subset:

  primary   "ladder":    A=1.0  C=0.75  B=0.5  D=0.25  E=0.0
  variant   "collapsed":  A=1.0  C=2/3   B=D=1/3         E=0.0
                          (B vs D order is debatable -> collapse as sensitivity)

Discipline guards declared before running:
- both mappings are reported; the verdict must agree in direction across them;
- constants (k smoothing, ridge alpha) selected ONLY by leave-one-training-area-out
  CV, selection metric = Spearman rank correlation on pooled held-out predictions;
- exam evaluation uses the frozen 102-block consensus, now with all classes:
  per-window Spearman over every block (the stronger test this variant enables),
  plus the v1 two-pole AUC for comparability;
- wiring decision rule (pre-declared): the learned scorer is only considered
  usable if per-window Spearman is positive in BOTH windows under BOTH mappings.

Training blocks: 93 strict-consensus old-Manhattan blocks (was 69 in v1).
Features, graph, training areas and exam windows are identical to v1.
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
import sys

import numpy as np

from streetview_common import ROOT, write_json
from gcn_stroll_baseline import (SNAPSHOT, TRAIN_AREAS, EXAM_AREAS, LABELS,
                                 featurize_area, normalize_adjacency)

MAPPINGS = {
    "ladder": {"A": 1.0, "C": 0.75, "B": 0.5, "D": 0.25, "E": 0.0},
    "collapsed": {"A": 1.0, "C": 2 / 3, "B": 1 / 3, "D": 1 / 3, "E": 0.0},
}


def ranks(values):
    order = np.argsort(values)
    ordered = values[order]
    result = np.empty(len(values), dtype=float)
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and ordered[j + 1] == ordered[i]:
            j += 1
        result[order[i:j + 1]] = (i + 1 + j + 1) / 2.0  # average rank over ties
        i = j + 1
    return result


def spearman(x, y):
    rx, ry = ranks(np.asarray(x, float)), ranks(np.asarray(y, float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denominator) if denominator else 0.0


def load_strict_labels():
    """All five classes, strict two-annotator consensus, X excluded."""
    raw = json.loads(LABELS.read_bytes())["records"]
    votes = defaultdict(dict)
    for row in raw:
        votes[(row["area"], row["block"])][row["annotator"]] = row["value"]
    return {key: both["001"] for key, both in votes.items()
            if "001" in both and "002" in both
            and both["001"] == both["002"] and both["001"] != "X"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default=str(ROOT / "outputs/gcn_stroll_ordinal_v1"))
    args = parser.parse_args()
    import pathlib
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    vocabulary = {}
    for area in TRAIN_AREAS:
        for item in json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]:
            hierarchy = (item.get("properties") or {}).get("taxonomy", {}).get("hierarchy") or []
            if len(hierarchy) >= 2:
                vocabulary.setdefault("/".join(hierarchy[:2]), len(vocabulary))
    areas = {area: featurize_area(area, vocabulary) for area in TRAIN_AREAS + EXAM_AREAS}
    strict = load_strict_labels()
    print(f"strict consensus training blocks: {len(strict)} "
          f"({dict(sorted(Counter(strict.values()).items()))})")

    train_stack = np.vstack([areas[a]["features"] for a in TRAIN_AREAS])
    mean, std = train_stack.mean(0), np.maximum(train_stack.std(0), 1e-9)

    def area_xy(area, mapping):
        keys = [(area, b) for b in areas[area]["order"]]
        y = np.array([mapping.get(strict.get(k), np.nan) for k in keys])
        return areas[area]["features"], y

    def cv(k, alpha, mapping):
        predictions, truth = [], []
        for held in TRAIN_AREAS:
            inner = [a for a in TRAIN_AREAS if a != held]
            inner_stack = np.vstack([areas[a]["features"] for a in inner])
            inner_mean = inner_stack.mean(0)
            inner_std = np.maximum(inner_stack.std(0), 1e-9)
            H = np.vstack([
                np.linalg.matrix_power(normalize_adjacency(areas[a]["adjacency"]), k)
                @ ((areas[a]["features"] - inner_mean) / inner_std)
                for a in inner])
            yv = np.concatenate([area_xy(a, mapping)[1] for a in inner])
            mask = ~np.isnan(yv)
            weights = np.linalg.solve(H[mask].T @ H[mask] + alpha * np.eye(H.shape[1]),
                                     H[mask].T @ yv[mask])
            h_held = np.linalg.matrix_power(normalize_adjacency(areas[held]["adjacency"]), k) \
                @ ((areas[held]["features"] - inner_mean) / inner_std)
            pred = h_held @ weights
            for p, t in zip(pred, area_xy(held, mapping)[1]):
                if not np.isnan(t):
                    predictions.append(p); truth.append(t)
        return spearman(predictions, truth), predictions, truth

    grid = {name: [] for name in MAPPINGS}
    selected = {}
    for name, mapping in MAPPINGS.items():
        for k in (0, 1, 2):
            for alpha in (1.0, 10.0, 100.0):
                rho = cv(k, alpha, mapping)[0]
                grid[name].append({"k": k, "alpha": alpha, "spearman": round(rho, 3)})
                print(f"{name} CV k={k} alpha={alpha}: rho={rho:.3f}", flush=True)
        selected[name] = max(grid[name], key=lambda g: g["spearman"])
        print(f"{name} selected: {selected[name]}", flush=True)

    # refit on all training areas per mapping; score the exam windows
    exam_consensus = json.loads(
        (ROOT / "data/annotations/demo_stroll_eval_v1/stroll_consensus_v1.json").read_bytes())
    exam_labels = {(r["area"], r["block"]): r["consensus"] for r in exam_consensus["blocks"]
                   if r["consensus"]}

    report = {}
    for name, mapping in MAPPINGS.items():
        best = selected[name]
        H = np.vstack([
            np.linalg.matrix_power(normalize_adjacency(areas[a]["adjacency"]), best["k"])
            @ ((areas[a]["features"] - mean) / std)
            for a in TRAIN_AREAS])
        y = np.concatenate([area_xy(a, mapping)[1] for a in TRAIN_AREAS])
        mask = ~np.isnan(y)
        weights = np.linalg.solve(H[mask].T @ H[mask] + best["alpha"] * np.eye(H.shape[1]),
                                 H[mask].T @ y[mask])
        scores = {}
        for area in EXAM_AREAS:
            h = np.linalg.matrix_power(normalize_adjacency(areas[area]["adjacency"]), best["k"]) \
                @ ((areas[area]["features"] - mean) / std)
            scores[area] = {b: round(float(np.clip(p, 0, 1)), 4)
                            for b, p in zip(areas[area]["order"], h @ weights)}

        per_window = {}
        all_pred, all_truth, pole_pos, pole_neg = [], [], [], []
        for area in EXAM_AREAS:
            preds, truth, by_class = [], [], defaultdict(list)
            for (a, b), label in exam_labels.items():
                if a != area or b not in scores[area]:
                    continue
                preds.append(scores[area][b]); truth.append(mapping[label]); by_class[label].append(scores[area][b])
            per_window[area] = {
                "n": len(preds), "spearman": round(spearman(preds, truth), 3),
                "mean_score_by_class": {c: round(float(np.mean(v)), 3) for c, v in sorted(by_class.items())},
            }
            all_pred += preds; all_truth += truth
            pole_pos += [scores[area][b] for (a, b), l in exam_labels.items()
                         if a == area and l == "A" and b in scores[area]]
            pole_neg += [scores[area][b] for (a, b), l in exam_labels.items()
                         if a == area and l == "E" and b in scores[area]]
        pos, neg = np.array(pole_pos), np.array(pole_neg)
        pole_auc = float((pos[:, None] > neg[None, :]).mean()
                         + 0.5 * (pos[:, None] == neg[None, :]).mean())
        report[name] = {
            "selected_constants": best, "cv_grid": grid[name],
            "pooled_spearman_all_102": round(spearman(all_pred, all_truth), 3),
            "per_window": per_window,
            "two_pole_auc_v1_comparability": round(pole_auc, 3),
            "exam_block_scores": scores,
        }
        print(f"{name}: pooled rho={report[name]['pooled_spearman_all_102']}, "
              f"windows={ {a: per_window[a]['spearman'] for a in EXAM_AREAS} }, "
              f"two-pole AUC={pole_auc:.3f}")

    # pre-declared decision rule
    rule_pass = all(
        report[name]["per_window"][area]["spearman"] > 0
        for name in MAPPINGS for area in EXAM_AREAS)
    payload = {
        "model": "ordinal variant of the linear-convolution ridge baseline",
        "mappings": {name: dict(m) for name, m in MAPPINGS.items()},
        "training": {"areas": list(TRAIN_AREAS), "blocks": len(strict)},
        "selection_rule": "leave-one-training-area-out CV, pooled Spearman",
        "decision_rule_predeclared": ("usable only if per-window Spearman is positive "
                                      "in BOTH exam windows under BOTH mappings"),
        "decision_rule_passed": bool(rule_pass),
        "runs": report,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs_sha256": {"manhattan_stroll_labels_v1.json": sha256(LABELS.read_bytes()).hexdigest()},
    }
    write_json(out / "results.json", payload)
    print(f"decision rule passed: {rule_pass}")
    print(f"written: {out / 'results.json'}")


if __name__ == "__main__":
    main()
