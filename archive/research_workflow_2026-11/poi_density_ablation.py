"""Paired A/B: append standardized POI density to the frozen POI view (no retraining)."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np

from block_boundary_benchmark import ROOT, predict
from streetview_common import AREAS, dataset_root, write_json, response_paths
from streetview_evaluate import load_responses, consensus_ratings
from streetview_profile_levels import (FIELDS, SEEDS, annotator_profiles, edge_split,
                                       purity, rebuild_layers, welch_t)
from view_ablation import select_layer

PARTNER = {"soho": "hudson_yards", "hudson_yards": "soho"}  # frozen training partner
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"


def block_densities(area):
    """POI per hectare and per metre of internal walk length, from frozen inputs."""
    places = json.loads((INPUTS / area / "places.geojson").read_bytes())["features"]
    counts = Counter(f["properties"]["block_id"] for f in places)
    walk = Counter()
    for f in json.loads((INPUTS / area / "walk.geojson").read_bytes())["features"]:
        walk[f["properties"]["block_id"]] += f["properties"]["length_m"]
    blocks = json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]
    out = {}
    for f in blocks:
        block = f["properties"]["block_id"]
        area_m2 = f["properties"]["area_m2"]
        if not area_m2 or area_m2 <= 0:
            raise ValueError(f"non-positive or missing area for {area}/{block}: {area_m2}")
        poi = counts.get(block, 0)
        front = walk.get(block, 0.0)
        if poi and front <= 0:
            raise ValueError(f"block {area}/{block} has POIs but no walk length")
        out[block] = {"poi_count": poi, "area_ha": area_m2 / 10_000,
                      "area_density": poi / (area_m2 / 10_000),
                      "frontage_density": (poi / front) if front else 0.0,
                      "walk_length_m": front}
    return out


def standardizer(densities, train_area, feature):
    values = [d[feature] for d in densities[train_area].values()]
    logged = [float(np.log1p(v)) for v in values]
    mu = statistics.mean(logged)
    sigma = statistics.pstdev(logged) or 1.0
    return mu, sigma


def arm_vectors(data, seed, densities, mu, sigma, feature, alpha):
    """Equal-weight POI(+scaled density)+walk fusion; missing views stay missing."""
    keys = list(data["keys"])
    avail = {k: np.array(a) for k, a in zip(keys, data["available_views"])}
    embs = np.array(data["runs"][seed]["view_embeddings"])
    width = embs.shape[2]
    extra = 0 if feature is None else 1
    vectors = np.zeros((len(keys), (width + extra) + width))
    for i, k in enumerate(keys):
        active = [j for j in (0, 2) if avail[k][j]]
        if not active:
            continue
        parts = []
        if avail[k][0]:
            poi = embs[i, 0]
            if feature is not None:
                z = (float(np.log1p(densities[k][feature])) - mu) / sigma
                poi = np.concatenate([poi, [alpha * z]])
                poi = poi / np.linalg.norm(poi)
            parts.append(((0, 0), poi))
        if avail[k][2]:
            parts.append(((0, 1), embs[i, 2]))
        scale = np.sqrt(1.0 / len(active))
        for (row, col), vec in parts:
            vectors[i, col * (width + extra):col * (width + extra) + len(vec)] = vec * scale
    nonzero = {k: vectors[i] for i, k in enumerate(keys) if np.linalg.norm(vectors[i]) > 0}
    return vectors, nonzero


def deduped_consensus(dataset):
    """One vote per annotator per (block, field); repeat questions excluded."""
    labels = consensus_ratings(load_responses(dataset))
    return {f: labels.get(f, {}) for f in FIELDS}


def loo_metrics(vectors, labels):
    """Within-area LOO 1-NN: accuracy, balanced accuracy, majority baseline, n."""
    keys = [k for k in vectors if k in labels]
    if len(keys) < 5:
        return None
    accs, baccs, bases = [], [], []
    M = np.stack([vectors[k] for k in keys])
    M = M / np.linalg.norm(M, axis=1, keepdims=True)
    truth = [labels[k] for k in keys]
    sim = M @ M.T
    np.fill_diagonal(sim, -np.inf)
    pred = [truth[sim[r].argmax()] for r in range(len(keys))]
    accs = sum(p == t for p, t in zip(pred, truth)) / len(truth)
    classes = sorted(set(truth))
    recalls = [sum(p == c and t == c for p, t in zip(pred, truth)) / max(1, sum(t == c for t in truth))
               for c in classes]
    return {"accuracy": accs, "balanced_accuracy": sum(recalls) / len(classes),
            "majority_baseline": max(Counter(truth).values()) / len(truth), "n": len(truth)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=dataset_root())
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/fusion_partition_topology_v2")
    parser.add_argument("--feature", choices=("area_density", "frontage_density"), default="area_density")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="density coefficient; use 1/sqrt(64)=0.125 for one-dimension scale")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.output is None:
        args.output = ROOT / f"outputs/poi_density_{args.feature}_a{args.alpha:g}"
    args.output.mkdir(parents=True, exist_ok=False)

    selector = annotator_profiles(args.dataset, "001")
    auditor = annotator_profiles(args.dataset, "002")
    consensus = deduped_consensus(args.dataset)

    densities = {area: block_densities(area) for area in AREAS}
    params = {}
    for test_area in AREAS:
        mu, sigma = standardizer(densities, PARTNER[test_area], args.feature)
        params[test_area] = {"train_area": PARTNER[test_area], "mu_log1p": mu,
                             "sigma_log1p": sigma, "feature": args.feature, "alpha": args.alpha}

    report = {"arms": ["A: POI+walk (frozen equal fusion)",
                       f"B: POI+log1p({args.feature})*{args.alpha:g}+walk"],
              "standardization": params, "areas": {}, "loo": {}}
    for area in AREAS:
        mu, sigma = params[area]["mu_log1p"], params[area]["sigma_log1p"]
        shares = [(args.alpha * (np.log1p(d[args.feature]) - mu) / sigma) ** 2 /
                  (1 + (args.alpha * (np.log1p(d[args.feature]) - mu) / sigma) ** 2)
                  for d in densities[area].values()]
        report.setdefault("density_norm_share", {})[area] = {
            "median": float(np.median(shares)), "max": float(max(shares))}
    partitions = {}
    for area in AREAS:
        data = json.loads((args.source / f"{area}_predictions.json").read_bytes())
        keys = list(data["keys"])
        adjacency = [tuple(e) for e in data["adjacency"]]
        mu, sigma = params[area]["mu_log1p"], params[area]["sigma_log1p"]
        rows = {}
        for arm, feature in (("A", None), ("B", args.feature)):
            per_seed = {}
            for seed in SEEDS:
                matrix, nonzero = arm_vectors(data, seed, densities[area], mu, sigma,
                                              feature, args.alpha if feature else None)
                vectors = {(area, k): v for k, v in nonzero.items()}
                layers = rebuild_layers(keys, adjacency, matrix)
                index = select_layer(layers, adjacency, selector, area)
                chosen = layers[index]
                within, across = edge_split(chosen, adjacency, auditor, area)
                contrast = (sum(within) / len(within) - sum(across) / len(across)) \
                    if within and across else None
                per_seed[seed] = {"layer": index, "groups": len(chosen), "contrast": contrast,
                                  "purity": purity(chosen, auditor, area)}
                partitions[(area, arm, seed)] = chosen
                # within-area LOO on consensus labels (same samples both arms)
                for field in ("door_density", "continuity"):
                    metrics = loo_metrics(vectors, consensus[field])
                    if metrics:
                        report["loo"].setdefault(arm, {}).setdefault(area, {}) \
                            .setdefault(field, {}).setdefault(seed, metrics)
            rows[arm] = per_seed
        report["areas"][area] = rows

        print(f"\n[{area}] 组内-跨组画像一致率差 (002 审计)")
        for seed in SEEDS:
            a, b = rows["A"][seed], rows["B"][seed]
            delta = (b["contrast"] - a["contrast"]) if a["contrast"] is not None and b["contrast"] is not None else None
            print(f"  seed {seed}: A {a['contrast']:+.3f} ({a['groups']}组) | "
                  f"B {b['contrast']:+.3f} ({b['groups']}组) | Δ {delta:+.3f}")

    changed_examples = {}
    for seed in SEEDS:
        pa, pb = partitions[("soho", "A", seed)], partitions[("soho", "B", seed)]
        member_a = {b: i for i, g in enumerate(pa) for b in g}
        member_b = {b: i for i, g in enumerate(pb) for b in g}
        moved = [b for b in member_a if member_a.get(b) != member_b.get(b)]
        rows = []
        for block in moved[:8]:
            def modal(groups, gi):
                out = {}
                for f in FIELDS:
                    vals = [consensus[f][("soho", b)] for b in groups[gi]
                            if ("soho", b) in consensus[f]]
                    if vals:
                        out[f] = Counter(vals).most_common(1)[0][0]
                return out
            prof = {f: consensus[f].get(('soho', block)) for f in FIELDS}
            agree = lambda m: sum(prof[f] == m.get(f) for f in FIELDS if prof[f]) / \
                max(1, sum(1 for f in FIELDS if prof[f]))
            rows.append({"block": block,
                         "density": round(densities["soho"][block][args.feature], 2),
                         "poi": densities["soho"][block]["poi_count"],
                         "group_size_A": len(pa[member_a[block]]), "group_size_B": len(pb[member_b[block]]),
                         "profile_agree_A": agree(modal(pa, member_a[block])),
                         "profile_agree_B": agree(modal(pb, member_b[block]))})
        changed_examples[seed] = {"moved": len(moved), "examples": rows}
    report["soho_changed"] = changed_examples
    print("\n[soho] 分组变化的块 (示例)")
    for seed, row in changed_examples.items():
        print(f"  seed {seed}: {row['moved']} 块移动")
        for e in row["examples"][:4]:
            print(f"    {e['block']}: D={e['density']}/ha ({e['poi']} POI), "
                  f"组 {e['group_size_A']}→{e['group_size_B']}, 画像吻合 {e['profile_agree_A']:.0%}→{e['profile_agree_B']:.0%}")

    print("\n[辅助] 区内 LOO-1NN (共识标签, 逐种子平均)")
    for arm in ("A", "B"):
        for area in AREAS:
            for field in ("door_density", "continuity"):
                per = report["loo"].get(arm, {}).get(area, {}).get(field, {})
                if not per:
                    continue
                acc = statistics.mean(m["accuracy"] for m in per.values())
                bal = statistics.mean(m["balanced_accuracy"] for m in per.values())
                base = statistics.mean(m["majority_baseline"] for m in per.values())
                print(f"  {arm} {area:13s} {field:13s} acc {acc:.0%} | balanced {bal:.0%} "
                      f"(基线 {base:.0%}, n={per[SEEDS[0]]['n']})")

    report["inputs"] = {
        "densities": {a: {b: d for b, d in rows.items()} for a, rows in densities.items()},
        "hashes": {"predictions": {a: sha256((args.source / f"{a}_predictions.json").read_bytes()).hexdigest() for a in AREAS},
                   "inputs": {a: {n: sha256((INPUTS / a / f"{n}.geojson").read_bytes()).hexdigest()
                                  for n in ("places", "blocks")} for a in AREAS},
                   "responses": {p.name: sha256(p.read_bytes()).hexdigest()
                                 for p in sorted((args.dataset / "responses").glob("*.jsonl"))}}}
    write_json(args.output / "ab.json", report)
    print(f"\nwritten: {args.output / 'ab.json'}")


if __name__ == "__main__":
    main()
