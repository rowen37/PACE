"""POI encoder ablation: taxonomy, joint training, graph features, depth (Exp 1-3)."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np
from pyproj import Transformer
from shapely import delaunay_triangles
from shapely.geometry import MultiPoint, shape
import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATConv, GATv2Conv, global_mean_pool

from block_boundary_benchmark import ROOT, predict
from fusion_partition_benchmark import graph_for, partition
from streetview_common import dataset_root, write_json
from streetview_evaluate import consensus_ratings, knn_loo, load_responses
from streetview_profile_levels import annotator_profiles, edge_split, purity, welch_t
from view_ablation import select_layer

SNAPSHOT = ROOT / "data/raw/nyc/2026-11-09"
FULL_INPUTS = ROOT / "data/processed/nyc-full-taxonomy"
FILTERED_INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
TO_METRES = Transformer.from_crs(4326, 6538, always_xy=True).transform
SEEDS = (13, 29, 53)
WIDTH, HEADS, LR, WD, EPOCHS = 64, 4, 2e-4, 2e-5, 50
EXP_NAME = Path(__file__).stem


def read_pois(inputs, area):
    places = json.loads((inputs / area / "places.geojson").read_bytes())["features"]
    blocks = json.loads((inputs / area / "blocks.geojson").read_bytes())["features"]
    walk = json.loads((inputs / area / "walk.geojson").read_bytes())["features"]
    walk_by_block = defaultdict(list)
    for f in walk:
        line = TO_METRES(*(shape(f["geometry"]).coords[0][::-1] if False
                          else shape(f["geometry"]).coords[0])),
        walk_by_block[f["properties"]["block_id"]].append(
            (shape(f["geometry"]), f["properties"]["length_m"]))
    from shapely.ops import transform as geom_transform
    walk_lines = defaultdict(list)
    for f in walk:
        walk_lines[f["properties"]["block_id"]].append(geom_transform(TO_METRES, shape(f["geometry"])))
    per_block = defaultdict(lambda: {"cats": [], "coords": []})
    for f in places:
        p = f["properties"]
        per_block[p["block_id"]]["cats"].append(p["category"])
        per_block[p["block_id"]]["coords"].append(
            geom_transform(TO_METRES, shape(f["geometry"])))
    return per_block, walk_lines, {f["properties"]["block_id"] for f in blocks}


def build_graphs(blocks_pois, walk_lines, vocab, node_walk_dist=False, edge_dist=False):
    """Build POI graphs per block: Delaunay edges, one-hot nodes (+ optional extras)."""
    eyes = np.eye(len(vocab))
    graphs = {}
    for block_id, data in blocks_pois.items():
        cats, coords = data["cats"], data["coords"]
        if not coords:
            graphs[block_id] = None
            continue
        features = [eyes[vocab.get(c, vocab.get(None, 0))] for c in cats]
        if node_walk_dist:
            lines = walk_lines.get(block_id, [])
            for i, pt in enumerate(coords):
                d = min((pt.distance(l) for l in lines), default=500.0)
                features[i] = np.append(features[i], math.log1p(min(d, 500)) / 5)
        features = np.array(features)
        # Only real POIs are encoded and pooled. An isolated auxiliary mean
        # node must not determine the graph representation or normalization.
        x = torch.tensor(features, dtype=torch.float32)
        pts = [tuple(c.coords[0]) if hasattr(c, "coords") else (c.x, c.y) for c in coords]
        by_point = defaultdict(list)
        for i, p in enumerate(pts):
            by_point[p].append(i)
        edges = set()
        triangles = delaunay_triangles(MultiPoint(list(by_point)), only_edges=True)
        for edge in triangles.geoms:
            a, b = map(tuple, edge.coords)
            edges.add(tuple(sorted((by_point[a][0], by_point[b][0]))))
        if not edges:
            # Two distinct points or collinear points have no triangles.
            ordered = [by_point[p][0] for p in sorted(by_point)]
            edges.update(zip(ordered, ordered[1:]))
        # Multiple POIs at the same coordinate still represent distinct places.
        edges.update((indices[0], i) for indices in by_point.values() for i in indices[1:])
        # Delaunay adjacency is undirected. Build attributes from the final edge
        # order so every distance describes the edge in the same tensor row.
        directed = sorted(edges | {(b, a) for a, b in edges})
        ei = torch.tensor(directed, dtype=torch.long).T.contiguous() if directed else \
            torch.zeros(2, 0, dtype=torch.long)
        ea = (torch.tensor([[math.dist(pts[a], pts[b])] for a, b in directed],
                           dtype=torch.float32).reshape(-1, 1)
              if edge_dist else None)
        graphs[block_id] = Data(x=x, edge_index=ei, edge_attr=ea)
    return graphs


class Encoder(nn.Module):
    def __init__(self, in_dim, edge_dim=0, layers=1, act_fn="prelu"):
        super().__init__()
        self.act = nn.PReLU()
        self.fc = nn.Linear(in_dim, WIDTH)
        # Normalize channels within each POI, not nodes within each block.
        # Per-block BatchNorm followed by node averaging cancels the signal
        # during training and uses different running statistics at inference.
        self.bn, self.bn2 = nn.LayerNorm(WIDTH), nn.LayerNorm(WIDTH)
        convs = [GATConv(WIDTH, WIDTH, heads=HEADS, concat=False, edge_dim=edge_dim)
                 for _ in range(layers)]
        self.conv = nn.ModuleList(convs)
        self.auger = GATConv(WIDTH, WIDTH, heads=1, edge_dim=edge_dim)

    def forward(self, x, edge_index, edge_attr=None, auger=False):
        x = self.act(self.fc(x))
        x = self.bn(x)
        res = x
        kwargs = {"edge_attr": edge_attr} if edge_attr is not None else {}
        if not auger:
            for layer in self.conv:
                x = self.act(layer(x, edge_index, **kwargs))
        else:
            x = self.auger(x, edge_index, **kwargs)
        x = x + res
        return self.bn2(x)


def train_encoder(train_graphs, in_dim, edge_dim, layers, seed):
    """Self-supervised paired contrastive (same protocol as frozen run)."""
    torch.manual_seed(seed)
    encoder = Encoder(in_dim, edge_dim, layers)
    optim = torch.optim.Adam(encoder.parameters(), lr=LR, weight_decay=WD)
    valid = [g for g in train_graphs.values() if g is not None and g.num_nodes > 0]
    if len(valid) < 2:
        raise ValueError("Need at least 2 observed training blocks")
    encoder.train()
    for _ in range(EPOCHS):
        optim.zero_grad()
        left = torch.stack([readout(encoder, g, False) for g in valid])
        right = torch.stack([readout(encoder, g, True) for g in valid])
        loss = paired_loss(left, right)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss")
        loss.backward()
        optim.step()
    encoder.eval()
    return encoder


def readout(encoder, graph, auger):
    kwargs = {"edge_attr": graph.edge_attr} if graph.edge_attr is not None else {}
    h = encoder(graph.x, graph.edge_index, auger=auger, **kwargs)
    return h.mean(dim=0)


def paired_loss(left, right):
    labels = torch.arange(len(left))
    logits = F.normalize(left, dim=-1) @ F.normalize(right, dim=-1).T
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def embed(encoder, graphs):
    out = {}
    with torch.no_grad():
        for bid, g in graphs.items():
            if g is None or g.num_nodes == 0:
                out[bid] = np.zeros(WIDTH)
                continue
            out[bid] = readout(encoder, g, False).numpy()
    return out


def merge_tree(keys, vectors, adjacency):
    from fusion_partition_benchmark import canonical
    matrix = np.stack([vectors.get(k, np.zeros(WIDTH)) for k in keys])
    tree = predict(keys, matrix, adjacency)
    active = {(k,) for k in keys}
    lookup = {k: (k,) for k in keys}
    layers = [canonical(active)]
    for merged in tree["candidates"][len(keys):]:
        children = {lookup[k] for k in merged}
        active.difference_update(children)
        active.add(merged)
        lookup.update(dict.fromkeys(merged, merged))
        layers.append(canonical(active))
    return layers


def run_variant(name, train_areas, test_area, taxonomy, node_dist, edge_dist, layers,
                output_dir):
    inputs = FULL_INPUTS if taxonomy == "full" else FILTERED_INPUTS
    all_areas = list(dict.fromkeys([*train_areas, test_area]))
    data = {}
    for area in all_areas:
        pois, walks, block_ids = read_pois(inputs, area)
        data[area] = (pois, walks, block_ids)

    # vocabulary from training areas only
    vocab = {}
    for area in train_areas:
        for info in data[area][0].values():
            for c in info["cats"]:
                if c not in vocab:
                    vocab[c] = len(vocab)
    vocab[None] = len(vocab)

    in_dim = len(vocab) + (1 if node_dist else 0)
    edge_dim = 1 if edge_dist else 0

    # build graphs for all areas
    all_graphs = {}
    for area in all_areas:
        pois, walks, _ = data[area]
        all_graphs[area] = build_graphs(pois, walks, vocab, node_dist, edge_dist)

    # combine training graphs
    train_graphs = {}
    for area in train_areas:
        train_graphs.update({f"{area}/{k}": v for k, v in all_graphs[area].items()})

    test_graphs = all_graphs[test_area]
    keys = sorted(data[test_area][2])
    adj_path = FILTERED_INPUTS / test_area / "adjacency.json"
    adjacency = [tuple(r["blocks"]) for r in json.loads(adj_path.read_bytes())]

    selector = annotator_profiles(dataset_root(), "001")
    auditor = annotator_profiles(dataset_root(), "002")
    consensus = consensus_ratings(load_responses(dataset_root()))

    per_seed = {}
    for seed in SEEDS:
        encoder = train_encoder(train_graphs, in_dim, edge_dim, layers, seed)
        vectors = embed(encoder, test_graphs)
        layers_list = merge_tree(keys, vectors, adjacency)
        idx = select_layer(layers_list, adjacency, selector, test_area)
        chosen = layers_list[idx]
        within, across = edge_split(chosen, adjacency, auditor, test_area)
        w = sum(within) / len(within) if within else None
        c = sum(across) / len(across) if across else None
        # LOO
        model = {(test_area, k): {str(seed): v / (np.linalg.norm(v) or 1)}
                 for k, v in vectors.items() if np.linalg.norm(v) > 0}
        loo = {}
        for field in ("door_density", "continuity"):
            hit = knn_loo(model, consensus[field]).get(str(seed))
            loo[field] = hit
        per_seed[seed] = {
            "layer": idx, "groups": len(chosen),
            "within": round(w, 3) if w else None,
            "cross": round(c, 3) if c else None,
            "gap": round(w - c, 3) if w is not None and c is not None else None,
            "loo_density": round(hit["accuracy"], 3) if (hit := loo.get("door_density")) else None,
            "loo_continuity": round(hit["accuracy"], 3) if (hit := loo.get("continuity")) else None,
        }
        print(f"  seed {seed}: within {w:.0%} cross {c:.0%} gap {w-c:+.3f} "
              f"groups {len(chosen)} density {per_seed[seed]['loo_density']} "
              f"continuity {per_seed[seed]['loo_continuity']}", flush=True)
    write_json(output_dir / f"{name}.json",
               {"variant": name, "train": list(train_areas), "test": test_area,
                "taxonomy": taxonomy, "node_dist": node_dist, "edge_dist": edge_dist,
                "layers": layers, "vocab_size": in_dim, "per_seed": per_seed})
    return per_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/poi_encoder_ablation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    variants = [
        ("baseline_filtered", ("hudson_yards",), "soho", "filtered", False, False, 1),
        ("exp1_full_tax", ("hudson_yards",), "soho", "full", False, False, 1),
        ("exp2_full_joint", ("hudson_yards", "flushing"), "soho", "full", False, False, 1),
        ("exp3a_edge_dist", ("hudson_yards", "flushing"), "soho", "full", False, True, 1),
        ("exp3b_node_dist", ("hudson_yards", "flushing"), "soho", "full", True, True, 1),
        ("exp3c_2layer_no_node_dist", ("hudson_yards", "flushing"), "soho", "full", False, True, 2),
    ]
    results = {}
    for name, train, test, tax, ndist, edist, lyr in variants:
        print(f"\n=== {name} (train={train}, taxonomy={tax}, "
              f"node_dist={ndist}, edge_dist={edist}, layers={lyr}) ===", flush=True)
        try:
            results[name] = run_variant(name, train, test, tax, ndist, edist, lyr, args.output)
        except Exception as e:
            print(f"  FAILED: {e}")
            results[name] = {"error": str(e)}
    write_json(args.output / "summary.json", results)
    print(f"\nwritten: {args.output / 'summary.json'}")


if __name__ == "__main__":
    main()
