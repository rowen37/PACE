"""Read-only diagnosis of frozen similarities, merge trees, cuts and training loss."""

import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch
from torch.nn import functional as F

import poi_encoder_ablation as model
from streetview_common import ANNOTATORS, ROOT, write_json
from streetview_evaluate import load_responses, rating_profiles
from streetview_profile_levels import FIELDS, edge_split, welch_t
from view_ablation import select_layer


def read(path):
    return json.loads(path.read_bytes())


def rank(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        result[order[start:end]] = (start + end - 1) / 2
        start = end
    return result


def correlation(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1]) if np.std(a) and np.std(b) else None


def layer_scores(layer, adjacency, profiles):
    out = {}
    for person in ANNOTATORS:
        within, across = edge_split(layer, adjacency, profiles[person], "nomad")
        out[person] = {"within_n": len(within), "cross_n": len(across),
                       "gap": statistics.mean(within) - statistics.mean(across) if within and across else None,
                       "t": welch_t(within, across)}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = ROOT / "outputs/annotation_recheck_2026-11-16"
    comparison = ROOT / "outputs/nomad_composition_comparison_2026-11-16_v2"
    inputs = ROOT / "data/processed/nyc-full-taxonomy-nomad-2026-11-16/nomad"
    keys = sorted(f["properties"]["block_id"] for f in read(inputs / "blocks.geojson")["features"])
    adjacency = [tuple(r["blocks"]) for r in read(inputs / "adjacency.json")]
    responses = load_responses(reference / "labels")
    profiles = {p: rating_profiles(responses, p) for p in ANNOTATORS}
    vectors = {"shares": {b: np.asarray(v) for b, v in read(comparison / "category_shares.json").items()}}
    for seed in ("13", "29", "53"):
        vectors[seed] = {b: np.asarray(v, dtype=np.float32) for b, v in read(reference / "nomad_inference" / f"seed_{seed}_embeddings.json").items()}
    common = sorted(set.intersection(*(set(v) for v in vectors.values())))
    observed = set(common)
    observed_adjacency = [(a, b) for a, b in adjacency if a in observed and b in observed]
    edge_labels = {}
    for person in ANNOTATORS:
        rows = []
        for a, b in adjacency:
            if a not in common or b not in common:
                continue
            pa, pb = profiles[person].get(("nomad", a), {}), profiles[person].get(("nomad", b), {})
            fields = [f for f in FIELDS if f in pa and f in pb]
            if fields:
                rows.append(((a, b), sum(pa[f] == pb[f] for f in fields) / len(fields)))
        edge_labels[person] = rows
    result = {"protocol": "diagnostics only; no training, no auditor-selected method or deployment cut",
              "methods": {}}
    matrices = {}
    for method, vecs in vectors.items():
        matrix = np.stack([vecs[b] for b in common])
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
        sim = matrix @ matrix.T
        matrices[method] = sim
        lookup = {b: i for i, b in enumerate(common)}
        pairs = sim[np.triu_indices(len(common), 1)]
        rows = {b: vecs.get(b, np.zeros(matrix.shape[1])) for b in keys}
        layers = model.merge_tree(keys, rows, adjacency)
        selected = select_layer(layers, adjacency, profiles["001"], "nomad")
        observed_selected = select_layer(layers, observed_adjacency, profiles["001"], "nomad")
        # Thirteen is the cut selected by 001 on the composition baseline,
        # not a new deployment target or an auditor-tuned count.
        matched = next(i for i, layer in enumerate(layers) if len(layer) == 13)
        result["methods"][method] = {
            "cosine_quantiles": dict(zip(("min", "p25", "median", "p75", "max"), np.quantile(pairs, [0, .25, .5, .75, 1]).tolist())),
            "edge_rank_agreement": {p: correlation([sim[lookup[a], lookup[b]] for (a, b), _ in rows],
                                                       [label for _, label in rows]) for p, rows in edge_labels.items()},
            "selected": {"layer": selected, "groups": len(layers[selected]),
                         "sizes": sorted(map(len, layers[selected]), reverse=True),
                         "empty_only_groups": [list(group) for group in layers[selected] if not observed.intersection(group)],
                         "cross_edges_touching_missing": sum(a not in observed or b not in observed for a, b in adjacency
                             if next(i for i, g in enumerate(layers[selected]) if a in g) !=
                                next(i for i, g in enumerate(layers[selected]) if b in g)),
                         "scores": layer_scores(layers[selected], adjacency, profiles)},
            "observed_edges_only_selection_diagnostic": {
                "note": "same tree and 001 selector; exclude edges lacking POI evidence at either end; no deployment change",
                "layer": observed_selected,
                "observed_group_sizes": sorted([len(observed.intersection(g)) for g in layers[observed_selected]
                                                if observed.intersection(g)], reverse=True),
                "scores_on_observed_edges": layer_scores(layers[observed_selected], observed_adjacency, profiles)},
            "composition_matched_scale_13_groups": {"layer": matched, "scores": layer_scores(layers[matched], adjacency, profiles)},
            "composition_similarity_rank_correlation": correlation(pairs, matrices["shares"][np.triu_indices(len(common), 1)])}
    vocab, train_graphs = {}, {}
    data = {}
    for area in ("hudson_yards", "flushing"):
        pois, walks, _ = model.read_pois(model.FULL_INPUTS, area)
        data[area] = (pois, walks)
        for info in pois.values():
            for category in info["cats"]:
                if category not in vocab:
                    vocab[category] = len(vocab)
    vocab[None] = len(vocab)
    for area, (pois, walks) in data.items():
        train_graphs.update({f"{area}/{b}": g for b, g in model.build_graphs(pois, walks, vocab, False, True).items()})
    torch.set_num_threads(1)
    result["frozen_training_objective"] = {}
    for seed in (13, 29, 53):
        encoder = model.Encoder(len(vocab), 1, 2)
        path = ROOT / f"outputs/poi_no_node_walk_distance_2026-11-15/without_node_distance/seed_{seed}_encoder.pt"
        encoder.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        encoder.eval()
        with torch.no_grad():
            a = F.normalize(torch.stack([model.readout(encoder, g, False) for g in train_graphs.values()]), dim=-1)
            b = F.normalize(torch.stack([model.readout(encoder, g, True) for g in train_graphs.values()]), dim=-1)
            logits = a @ b.T
            n = len(a)
            mask = ~torch.eye(n, dtype=torch.bool)
            result["frozen_training_objective"][str(seed)] = {
                "blocks": n, "cross_entropy": float(model.paired_loss(a, b)), "constant_logits_loss": math.log(n),
                "same_block_cosine_mean": float(logits.diag().mean()),
                "different_block_cosine_mean": float(logits[mask].mean()),
                "correct_cross_branch_retrieval_fraction": float((logits.argmax(1) == torch.arange(n)).float().mean())}
    write_json(args.output / "diagnosis.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
