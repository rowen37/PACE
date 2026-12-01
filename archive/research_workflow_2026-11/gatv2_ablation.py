"""Swap the frozen encoder's backbone to GATv2 and rerun the four concat arms."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GATv2Conv

from block_boundary_benchmark import ROOT, predict
from fusion_partition_benchmark import DEFAULT_INPUT, fit_views, graph_for, observed, read_area
from pedestrian_rgscl import AREAS, HEADS, WIDTH, baseline, batch, observed_views
from streetview_common import dataset_root, write_json
from streetview_evaluate import consensus_ratings, knn_loo, load_responses
from streetview_profile_levels import annotator_profiles, edge_split, rebuild_layers, welch_t
from view_ablation import select_layer

ARMS = {"纯POI": ("poi",), "POI+建筑": ("poi", "building"),
        "POI+步行": ("poi", "walk"), "POI+建筑+步行": ("poi", "building", "walk")}
ORDER = ("poi", "building", "walk")


class GATv2Encoder(nn.Module):
    """Author encoder structure, backbone swapped to GATv2 (heads=4, concat=False)."""

    def __init__(self, in_dim, h_dim, lyr_num, backbone, attn_heads, act_fn):
        super().__init__()
        assert act_fn == "prelu"
        self.act_fn, self.lyr_num = nn.PReLU(), lyr_num
        self.fc = nn.Linear(in_dim, h_dim)
        self.bn, self.bn2 = nn.BatchNorm1d(h_dim), nn.BatchNorm1d(h_dim)
        self.conv = nn.ModuleList([GATv2Conv(h_dim, h_dim, heads=attn_heads, concat=False)])
        self.auger = GATv2Conv(h_dim, h_dim, heads=1)

    def forward(self, x, edge_index, auger=False):
        x = self.act_fn(self.fc(x))
        x = self.bn(x)
        res = x
        if not auger:
            for layer in self.conv:
                x = self.act_fn(layer(x, edge_index))
        else:
            x = self.auger(x, edge_index)
        x = x + res
        return self.bn2(x)


def fused(embeddings, avail, subset):
    vectors = {}
    for key, views in embeddings.items():
        active = [j for j, name in enumerate(ORDER) if name in subset and avail[key][j]]
        if not active:
            continue
        row = np.zeros(len(ORDER) * WIDTH)
        for j in active:
            row[j * WIDTH:(j + 1) * WIDTH] = views[j] * np.sqrt(1.0 / len(active))
        vectors[key] = row
    return vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--dataset", type=Path, default=dataset_root())
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/fusion_partition_topology_v2")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/gatv2_ablation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    data = {area: read_area(args.inputs, area) for area in AREAS}
    embeddings, availability, adjacency = {}, {}, {}
    for train_area, test_area in (AREAS, AREAS[::-1]):
        train, train_geometry, _, _ = data[train_area]
        test, test_geometry, edges, _ = data[test_area]
        pairs, dim = baseline.make_graphs(observed_views(train), observed_views(test),
                                          train_geometry | test_geometry)
        train_graph = batch(pairs[:len(train)], train)
        test_graph = batch(pairs[len(train):], test)
        from torch import stack
        present = stack([observed(g, k) for k, g in enumerate(test_graph)], dim=1)
        availability[test_area] = {k: present[i].tolist() for i, k in enumerate(
            [b.key for b in test])}
        adjacency[test_area] = [tuple(e) for e in edges]
        for seed in (13, 29, 53):
            z, _, z_test = fit_views(train_graph, test_graph, dim, GATv2Encoder, seed)
            for i, block in enumerate([b.key for b in test]):
                embeddings.setdefault((test_area, block), {})[str(seed)] = z_test[i].numpy()
        print(f"{train_area} -> {test_area}: embedded", flush=True)

    labels = consensus_ratings(load_responses(args.dataset))
    selector = annotator_profiles(args.dataset, "001")
    auditor = annotator_profiles(args.dataset, "002")
    report = {"arms": {}}
    for arm, subset in ARMS.items():
        loo_rows, contrast_rows = {}, {}
        for seed in (13, 29, 53):
            for area in AREAS:
                keys = [k for (a, k) in embeddings if a == area]
                vectors = fused({k: embeddings[(area, k)][str(seed)] for k in keys},
                                {k: availability[area][k] for k in keys}, subset)
                matrix = np.stack([vectors.get(k, np.zeros(len(ORDER) * WIDTH)) for k in keys])
                layers = rebuild_layers(keys, adjacency[area], matrix)
                index = select_layer(layers, adjacency[area], selector, area)
                chosen = layers[index]
                within, across = edge_split(chosen, adjacency[area], auditor, area)
                contrast_rows.setdefault(area, []).append(
                    (sum(within) / len(within) - sum(across) / len(across)) if within and across else None)
                for field in ("door_density", "continuity"):
                    model = {(area, k): {str(seed): v} for k, v in vectors.items()}
                    hit = knn_loo(model, labels[field]).get(str(seed))
                    if hit:
                        loo_rows.setdefault(field, []).append(hit)
        report["arms"][arm] = {
            "loo": {f: {"accuracy": statistics.mean(h["accuracy"] for h in rows),
                        "baseline": statistics.mean(h["majority_baseline"] for h in rows),
                        "n": rows[0]["n"]} for f, rows in loo_rows.items()},
            "partition_contrast": {a: [round(c, 3) for c in rows if c is not None]
                                   for a, rows in contrast_rows.items()}}
        loo = report["arms"][arm]["loo"]
        contrast = report["arms"][arm]["partition_contrast"]
        print(f"{arm:10s} 密度 {loo['door_density']['accuracy']:.0%} 连续 {loo['continuity']['accuracy']:.0%} "
              f"| 分区 contrast soho {contrast.get('soho')} hy {contrast.get('hudson_yards')}")

    report["inputs"] = {"source_sha256": {a: sha256((args.source / f"{a}_predictions.json").read_bytes()).hexdigest() for a in AREAS},
                        "note": "GATv2 encoder, structure and self-supervised protocol identical to the frozen GAT run"}
    write_json(args.output / "ablation.json", report)
    print(f"\nwritten: {args.output / 'ablation.json'}")


if __name__ == "__main__":
    main()
