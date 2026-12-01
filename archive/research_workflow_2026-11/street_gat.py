"""Self-supervised GAT on the street graph (stroll units), decoder held fixed.

Isolates the representation: node features = poi_view (96-d W1-P street
recipe), edges = street_graph; the decoder is IDENTICAL to the statistical
street baseline (cosine + adjacency-constrained complete-link tree +
modularity cut), so any partition difference on the map comes from the
embedding alone.

Model (GraphMAE-style masked reconstruction, per the frozen benchmark's
W4 recipe): encoder mirrors W3 ViewEncoder (Linear->64, LayerNorm, 2x
GATConv(width 64, 4 heads, concat=False), PReLU, residual+LayerNorm);
masked nodes' inputs are zeroed, re-masked after encoding with one
learnable 64-d token, decoded by a 1-layer GATConv back to 96; loss =
0.5*SCE(alpha=2) + 0.5*MSE on masked nodes only.

Every constant is inherited from configs/workflow_benchmark_2026-11-16.json
parameter_provenance (existing_baseline: width 64, heads 4, layers 2,
Adam lr 2e-4 wd 2e-5, epochs 50, seeds 13/29/53; paper_or_official:
GraphMAE mask 0.3, replace 0, drop_edge 0, SCE alpha 2).  Nothing new is
hand-set here.

Training: the two TRAINING areas' street graphs (roles from the frozen
config); inference for all four areas.  Training-area embeddings are
in-sample, evaluation areas (soho, nomad) are out-of-sample.
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from block_boundary_benchmark import predict
from select_block_partition import select_cut
from street_cl_baseline import ari

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
CONFIG = REPO / "configs/workflow_benchmark_2026-11-16.json"
FROZEN = REPO / "outputs/workflow_benchmark_2026-11-16T23-13-43Z"
# provenance: frozen config (existing_baseline + paper_or_official); see docstring
WIDTH, HEADS, LAYERS = 64, 4, 2
LR, WD, EPOCHS = 2e-4, 2e-5, 50
MASK_RATE, REPLACE_RATE, DROP_EDGE, SCE_ALPHA = 0.3, 0.0, 0.0, 2.0
SEEDS = (13, 29, 53)


class StreetEncoder(nn.Module):
    """W3 ViewEncoder structure on the street graph."""

    def __init__(self, in_dim, width=WIDTH, heads=HEADS):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width))
        self.conv1 = GATConv(width, width, heads=heads, concat=False)
        self.conv2 = GATConv(width, width, heads=heads, concat=False)
        self.act = nn.PReLU()
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x, edge_index):
        h = self.input(x)
        h = self.norm1(h + self.act(self.conv1(h, edge_index)))
        h = self.norm2(h + self.act(self.conv2(h, edge_index)))
        return h


class StreetMAE(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.encoder = StreetEncoder(in_dim)
        self.mask_token = nn.Parameter(torch.zeros(WIDTH))
        self.decoder = GATConv(WIDTH, in_dim, heads=1)

    def forward(self, x, edge_index, mask):
        corrupted = x.clone()
        corrupted[mask] = 0.0  # GraphMAE replace_rate 0
        hidden = self.encoder(corrupted, edge_index)
        hidden = hidden.clone()
        hidden[mask] = self.mask_token  # re-mask decoding
        return self.decoder(hidden, edge_index)


def sce_loss(prediction, target, alpha=SCE_ALPHA):
    cosine = F.cosine_similarity(prediction, target, dim=1)
    return ((1 - cosine.pow(alpha)).mean())


def load_graph(area):
    bundle = np.load(UNITS / area / "street_vectors.npz")
    keys = [str(s) for s in bundle["street_ids"]]
    features = torch.tensor(bundle["poi_view"], dtype=torch.float32)
    graph = json.loads((UNITS / area / "street_graph.json").read_text())
    lookup = {k: i for i, k in enumerate(keys)}
    edges = [(lookup[a], lookup[b]) for a, b in graph["edges"] if a in lookup and b in lookup]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return keys, features, edge_index


def train_one_seed(seed, train_graphs):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = StreetMAE(train_graphs[0][1].shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    model.train()
    for _ in range(EPOCHS):
        for keys, features, edge_index in train_graphs:
            mask = torch.rand(features.shape[0], generator=generator) < MASK_RATE
            if not mask.any():
                continue
            prediction = model(features, edge_index, mask)
            target = features[mask]
            loss = 0.5 * sce_loss(prediction[mask], target) + 0.5 * F.mse_loss(prediction[mask], target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def partition(keys, vectors, adjacency):
    tree = predict(keys, vectors, adjacency)
    cut = select_cut(keys, adjacency, tree["edge_scores"], tree["candidates"])
    return cut, tree


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_gat_{stamp}"
    output.mkdir(parents=True)
    if any(output.iterdir()):
        raise SystemExit(f"refusing to write into non-empty directory: {output}")

    config = json.loads(CONFIG.read_text())["areas"]
    training = list(config["training"])
    areas = sorted({*training, *config["evaluation"]})
    graphs = {area: load_graph(area) for area in areas}

    stat_cut_dir = sorted(p for p in (REPO / "outputs").glob("street_cl_baseline_*") if p.is_dir())[-1]
    summary = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "training_areas": training, "seeds": list(SEEDS),
               "constants_provenance": "frozen workflow_benchmark_2026-11-16.json "
               "(existing_baseline + paper_or_official); nothing hand-set here",
               "areas": {}}
    for seed in SEEDS:
        model = train_one_seed(seed, [graphs[area] for area in training])
        for area in areas:
            keys, features, edge_index = graphs[area]
            with torch.no_grad():
                hidden = model.encoder(features, edge_index).numpy()
            norms = np.linalg.norm(hidden, axis=1, keepdims=True)
            hidden = hidden / np.where(norms > 0, norms, 1.0)
            np.savez(output / f"{area}_seed{seed}.npz",
                     street_ids=np.array(keys), embedding=hidden)
    for area in areas:
        keys, _, _ = graphs[area]
        graph = json.loads((UNITS / area / "street_graph.json").read_text())
        adjacency = [tuple(edge) for edge in graph["edges"]]
        per_seed, membership_rows = [], []
        for seed in SEEDS:
            hidden = np.load(output / f"{area}_seed{seed}.npz")["embedding"]
            cut, _ = partition(keys, hidden, adjacency)
            groups = cut["partition"]
            membership = {street: i for i, g in enumerate(groups) for street in g}
            membership_rows.append(membership)
            (output / f"{area}_cut_seed{seed}.json").write_text(json.dumps(
                {"groups": [list(g) for g in groups], "modularity": cut["modularity"],
                 "n_groups": len(groups)}, ensure_ascii=False))
            sizes = sorted((len(g) for g in groups), reverse=True)
            per_seed.append({"seed": seed, "n_groups": len(groups),
                             "modularity": round(cut["modularity"], 4),
                             "largest_group_share": round(sizes[0] / len(keys), 3)})
        # agreement across seeds (stability) and vs statistical baseline
        def pairwise_agreement(rows):
            values = []
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    edges = [(a, b) for a, b in adjacency
                             if a in rows[i] and b in rows[i]]
                    cut_i = [rows[i][a] != rows[i][b] for a, b in edges]
                    cut_j = [rows[j][a] != rows[j][b] for a, b in edges]
                    values.append(np.mean([x == y for x, y in zip(cut_i, cut_j)]))
            return float(np.mean(values)) if values else None

        stat_cut = json.loads((stat_cut_dir / f"{area}_cut.json").read_text())
        stat_membership = {street: i for i, g in enumerate(stat_cut["groups"]) for street in g}
        stat_vs_gat = []
        for membership in membership_rows:
            common = sorted(set(membership) & set(stat_membership))
            stat_vs_gat.append(ari([membership[b] for b in common],
                                   [stat_membership[b] for b in common]))
        summary["areas"][area] = {
            "n_streets": len(keys), "per_seed": per_seed,
            "seed_boundary_agreement": round(pairwise_agreement(membership_rows), 3),
            "ari_vs_statistical_baseline": [round(v, 3) for v in stat_vs_gat]}
        print(area, json.dumps(summary["areas"][area], ensure_ascii=False))
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
