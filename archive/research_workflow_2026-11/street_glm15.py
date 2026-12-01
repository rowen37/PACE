"""Combo 1+5: composition x geometry GLM, with/without learned GAT context.

Combo 1 (data-native, 6 features per adjacent street pair):
  bhattacharyya   dot(sqrt-share_i, sqrt-share_j)      (compositional overlap)
  d_log_density   |log1p(poi_per_m_i) - log1p(poi_per_m_j)|
  d_entropy       |entropy_i - entropy_j|
  d_asymmetry     |side_asym_i - side_asym_j|          (left-right balance)
  continuation    cos(2(theta_i - theta_j))            (collinear vs corner)
  d_log_length    |log(len_i) - log(len_j)|
Combo 5 add-on (+1 feature):
  gat_cos         dot(unit(h_i), unit(h_j)) from the frozen street_gat MAE
                  embeddings (the only learned-context input)

Head: L2 logistic regression (sklearn defaults, convention provenance —
parameter count ~7, honest against ~850 training pairs).  Partition via
graph-triangle multicut.  Labels: --synthetic (statistical-baseline groups)
— plumbing only, never a result.  The scientifically meaningful readout is
the DELTA between the two arms, and even that is weak under synthetic
labels since combo-1 features are the ingredients of the label generator.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from street_relation_head import multicut_graph_triangles

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
SEEDS = (13, 29, 53)


def asymmetry(n_left, n_right):
    total = n_left + n_right
    return (n_left - n_right) / total if total else 0.0


def build_features(area, seed=None):
    vectors = np.load(UNITS / area / "street_vectors.npz")
    keys = [str(s) for s in vectors["street_ids"]]
    index = {k: i for i, k in enumerate(keys)}
    counts = vectors["counts"].astype(float)
    totals = counts.sum(axis=1)
    shares = np.divide(counts, np.where(totals[:, None] > 0, totals[:, None], 1))
    sqrt_share = np.sqrt(shares)
    props = {f["properties"]["street_id"]: f["properties"]
             for f in json.loads((UNITS / area / "streets.geojson").read_text())["features"]}
    graph = json.loads((UNITS / area / "street_graph.json").read_text())
    gat = None
    if seed is not None:
        gat_dir = next(p for p in sorted((REPO / "outputs").glob("street_gat_*"), reverse=True)
                       if (p / f"{area}_seed{seed}.npz").exists())
        gat = np.load(gat_dir / f"{area}_seed{seed}.npz")["embedding"]

    rows = []
    for a, b in graph["edges"]:
        pa, pb = props[a], props[b]
        base = [
            float(sqrt_share[index[a]] @ sqrt_share[index[b]]),
            abs(np.log1p(pa["poi_per_m"]) - np.log1p(pb["poi_per_m"])),
            abs(pa["entropy_over_logvocab"] - pb["entropy_over_logvocab"]),
            abs(asymmetry(pa["n_left"], pa["n_right"])
                - asymmetry(pb["n_left"], pb["n_right"])),
            pa["cos2t"] * pb["cos2t"] + pa["sin2t"] * pb["sin2t"],
            abs(np.log(pa["length_m"]) - np.log(pb["length_m"])),
        ]
        if gat is not None:
            base.append(float(gat[index[a]] @ gat[index[b]]))
        rows.append(base)
    return keys, [tuple(e) for e in graph["edges"]], np.array(rows)


def synthetic_membership(area):
    cut_dir = sorted(p for p in (REPO / "outputs").glob("street_cl_baseline_*") if p.is_dir())[-1]
    groups = json.loads((cut_dir / f"{area}_cut.json").read_text())["groups"]
    return {s: i for i, g in enumerate(groups) for s in g}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_glm15_{stamp}"
    output.mkdir(parents=True)

    from sklearn.linear_model import LogisticRegression

    def arm(name, seed):
        keys_tr, pairs_tr, x_tr = build_features("hudson_yards", seed)
        keys_fl, pairs_fl, x_fl = build_features("flushing", seed)
        x_train = np.vstack([x_tr, x_fl])
        pairs_train = pairs_tr + pairs_fl
        y_train = np.array([synthetic_membership("hudson_yards").get(a)
                            == synthetic_membership("hudson_yards").get(b)
                            for a, b in pairs_tr]
                           + [synthetic_membership("flushing").get(a)
                              == synthetic_membership("flushing").get(b)
                              for a, b in pairs_fl])
        model = LogisticRegression(penalty="l2")  # sklearn defaults, convention provenance
        model.fit(x_train, y_train)

        rows = []
        for area in ("soho", "nomad"):
            keys, pairs, x = build_features(area, seed)
            gold = synthetic_membership(area)
            y_gold = np.array([gold.get(a) == gold.get(b) for a, b in pairs], dtype=bool)
            probs = model.predict_proba(x)[:, 1]
            cut = probs > 0.5
            tp = int((cut & ~y_gold).sum())
            precision = tp / max(int(cut.sum()), 1)
            recall = tp / max(int((~y_gold).sum()), 1)
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            costs = {pair: float(np.log(p / (1 - p))) if 0 < p < 1 else 0.0
                     for pair, p in zip(pairs, probs)}
            result = multicut_graph_triangles(keys, pairs, costs)
            sizes = sorted((len(g) for g in result["groups"]), reverse=True)
            rows.append({"area": area, "boundary_p": round(precision, 3),
                         "boundary_r": round(recall, 3), "boundary_f1": round(f1, 3),
                         "n_groups": len(result["groups"]),
                         "largest_share": round(sizes[0] / len(keys), 3),
                         "covers_once": result["covers_once"]})
        row = {"arm": name, "seed": seed, "n_features": x_train.shape[1],
               "train_acc": round(float(model.score(x_train, y_train)), 3),
               "coefs": [round(float(c), 3) for c in model.coef_[0]],
               "label_source": "synthetic", "rows": rows}
        print(json.dumps(row, ensure_ascii=False))
        return row

    log = [arm("combo1", None)]
    for seed in SEEDS:
        log.append(arm("combo1+gat", seed))
    (output / "attempts.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in log))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
