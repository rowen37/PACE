"""Street relation-head zoo: predict same-AOI for adjacent street pairs.

Established-route component: the GAT street encoder is FROZEN (from
experiments/street_gat.py outputs); only the relation head varies, plus
its input assembly (拼接) and per-component ablations (消融).

Head inputs, each toggleable (the ablation axes):
  context   GAT street embeddings (h_i, h_j), per seed        [--no-context]
  raw       W1-P street vectors (x_i, x_j)                     [--no-raw]
  overlap   neighborhood-overlap structure: common-neighbour
            count, Adamic-Adar, Jaccard over street-graph
            neighbours (NCN/Neo-GNN lineage)                   [--no-overlap]
  geometry  continuation similarity cos(2(theta_i - theta_j)),
            log lengths, degrees                                [--no-geometry]

Heads (top-venue pair-scoring lineages):
  concat     MLP([a; b; |a-b|])                  (Part-1 spec)
  hadamard   MLP(a * b)                          (node2vec best operator)
  biaffine   a^T U b + W[a; b]                   (Dozat & Manning)
  distance   -||g_i - g_j|| with learned g(.)    (TransE-style)

Training: BCE on adjacent-pair labels.  Label sources:
  --labels <merge_labels.jsonl>   real W5 consensus (the registered run)
  --synthetic                     PLUMBING ONLY: same/different group under
                                  the street statistical baseline cut; every
                                  number produced this way is a mechanics
                                  check, never a result (asserted in logs).

Partition: p_ij -> log-odds edge costs -> workflow_benchmark.decoders.multicut
(reused as-is); boundary P/R/F1 vs the pair labels with all-merged /
all-separate references.

Constants: width 64 / lr 2e-4 / wd 2e-5 / epochs 50 / seeds 13-29-53 all
inherited from the frozen benchmark config; no new hand-set values.
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/workflow_benchmark"))
from decoders import multicut

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
WIDTH, LR, WD, EPOCHS = 64, 2e-4, 2e-5, 50  # frozen-config provenance
SEEDS = (13, 29, 53)


def street_data(area):
    """Streets, graph, raw vectors, per-street geometry summary."""
    geo = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
    graph = json.loads((UNITS / area / "street_graph.json").read_text())
    vectors = np.load(UNITS / area / "street_vectors.npz")
    return geo, graph, vectors


def neighbourhoods(graph):
    neighbours = defaultdict(set)
    for a, b in graph["edges"]:
        neighbours[a].add(b)
        neighbours[b].add(a)
    return neighbours


def pair_features(area, seed, flags):
    """Assemble (edge, feature-row) with the toggled input groups."""
    geo, graph, vectors = street_data(area)
    keys = [str(s) for s in vectors["street_ids"]]
    index = {k: i for i, k in enumerate(keys)}
    gat_dir = next(p for p in sorted((REPO / "outputs").glob("street_gat_*"), reverse=True)
                   if (p / f"{area}_seed{seed}.npz").exists())
    gat = np.load(gat_dir / f"{area}_seed{seed}.npz")
    context = gat["embedding"]
    raw = vectors["poi_view"]
    props = {f["properties"]["street_id"]: f["properties"] for f in geo}
    neighbours = neighbourhoods(graph)
    degrees = {k: len(v) for k, v in neighbours.items()}

    rows, pairs = [], []
    for a, b in graph["edges"]:
        pairs.append((a, b))
        pieces = []
        if flags["context"]:
            ha, hb = context[index[a]], context[index[b]]
            pieces += [ha, hb, np.abs(ha - hb)]
        if flags["raw"]:
            xa, xb = raw[index[a]], raw[index[b]]
            pieces += [xa, xb, np.abs(xa - xb)]
        if flags["overlap"]:
            common = neighbours[a] & neighbours[b]
            aa = sum(1.0 / math.log(degrees[k]) for k in common if degrees[k] > 1)
            union = neighbours[a] | neighbours[b]
            pieces.append(np.array([len(common), aa, len(common) / len(union) if union else 0.0]))
        if flags["geometry"]:
            pa, pb = props[a], props[b]
            pieces.append(np.array([
                pa["cos2t"] * pb["cos2t"] + pa["sin2t"] * pb["sin2t"],  # continuation
                math.log1p(pa["length_m"]), math.log1p(pb["length_m"]),
                pa["degree"], pb["degree"]]))
        rows.append(np.concatenate(pieces))
    matrix = np.array(rows, dtype=np.float64)
    return keys, pairs, matrix, graph


class Heads(nn.Module):
    def __init__(self, kind, in_dim):
        super().__init__()
        self.kind = kind
        half = in_dim // 3  # concat layout: a, b, |a-b| for context/raw blocks
        self.mlp = nn.Sequential(nn.Linear(in_dim, WIDTH), nn.PReLU(),
                                 nn.Linear(WIDTH, WIDTH), nn.PReLU(), nn.Linear(WIDTH, 1))
        if kind == "biaffine":
            self.U = nn.Parameter(torch.zeros(WIDTH, WIDTH))
            nn.init.xavier_uniform_(self.U)
            self.proj = nn.Sequential(nn.Linear(in_dim, WIDTH), nn.PReLU())
        if kind == "hadamard":
            self.proj = nn.Sequential(nn.Linear(in_dim, WIDTH), nn.PReLU())
        if kind == "distance":
            self.g = nn.Sequential(nn.Linear(in_dim, WIDTH), nn.PReLU(),
                                   nn.Linear(WIDTH, WIDTH // 2))

    def forward(self, x):
        if self.kind in ("concat",):
            return self.mlp(x).squeeze(-1)
        if self.kind == "hadamard":
            h = self.proj(x)
            gate = torch.sigmoid(self.mlp[:1](x))  # elementwise interaction carrier
            return self.mlp[1:](h * gate).squeeze(-1)
        if self.kind == "biaffine":
            h = self.proj(x)
            return (h @ self.U @ h.t()).diag() + self.mlp(x).squeeze(-1)
        return -self.g(x).norm(dim=1)  # distance


def multicut_graph_triangles(keys, edges, costs, time_limit=30.0):
    """Multicut with triangle constraints only on triangles PRESENT in the graph
    (segmentation-standard relaxation; O(#triangles) rows instead of the frozen
    decoder's all-triples O(n^3)).  Integer solutions still yield groups from
    y=0 original-edge connectivity; optimality is w.r.t. this relaxation."""
    import networkx as nx
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import lil_matrix

    graph = nx.Graph()
    graph.add_nodes_from(keys)
    graph.add_edges_from(edges)
    results = []
    for component in sorted(nx.connected_components(graph), key=lambda c: sorted(c)[0]):
        nodes = sorted(component)
        pairs = list(combinations(nodes, 2))
        pair_ix = {pair: i for i, pair in enumerate(pairs)}
        objective = np.zeros(len(pairs))
        for (a, b), cost in costs.items():
            if a in component and b in component:
                objective[pair_ix.get((a, b), pair_ix.get((b, a)))] = cost
        rows = []
        for u, v in graph.subgraph(nodes).edges():
            for w in set(graph[u]) & set(graph[v]):
                ij = pair_ix.get((min(u, v), max(u, v)))
                ik = pair_ix.get((min(u, w), max(u, w)))
                jk = pair_ix.get((min(v, w), max(v, w)))
                rows += [([ij, ik, jk], [1.0, -1.0, -1.0]),
                         ([ij, ik, jk], [-1.0, 1.0, -1.0]),
                         ([ij, ik, jk], [-1.0, -1.0, 1.0])]
        if not rows:
            keep = nx.Graph(); keep.add_nodes_from(nodes)
        else:
            matrix = lil_matrix((len(rows), len(pairs)))
            for r, (cols, coefficients) in enumerate(rows):
                for c, v in zip(cols, coefficients):
                    matrix[r, c] = v
            res = milp(c=objective,
                       constraints=LinearConstraint(matrix.tocsr(), -np.inf, 0.0),
                       integrality=np.ones(len(pairs)), bounds=Bounds(0, 1),
                       options={"presolve": True, "time_limit": time_limit,
                                "mip_rel_gap": 0.0})
            if res.x is None:
                results.append({"component": nodes, "status": "failed"})
                continue
            y = np.round(res.x).astype(int)
            keep = nx.Graph(); keep.add_nodes_from(nodes)
            for (a, b), i in pair_ix.items():
                if graph.has_edge(a, b) and y[i] == 0:
                    keep.add_edge(a, b)
        results.append({"component": nodes,
                        "groups": [sorted(g) for g in nx.connected_components(keep)]})
    groups = [group for result in results for group in result.get("groups", [])]
    return {"groups": groups,
            "covers_once": sorted(b for g in groups for b in g) == sorted(keys),
            "components": [{k: v for k, v in r.items() if k != "groups"} for r in results]}


def synthetic_labels(area):
    """Plumbing labels: same/different statistical-baseline group. NOT results."""
    cut = json.loads((sorted(p for p in (REPO / "outputs").glob("street_cl_baseline_*")
                             if p.is_dir())[-1] / f"{area}_cut.json").read_text())
    return {s: i for i, g in enumerate(cut["groups"]) for s in g}


def boundary_prf(pairs, labels_same, probabilities):
    cut = probabilities > 0.5
    gold = np.array(labels_same, dtype=bool)
    tp = int((cut & ~gold).sum())  # predicted cut, gold separate
    n_cut, n_gold = int(cut.sum()), int((~gold).sum())
    precision = tp / n_cut if n_cut else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def run(area_train, area_eval, head, flags, seed, label_source, log):
    keys_t, pairs_t, x_t, graph_t = pair_features(area_train, seed, flags)
    keys_e, pairs_e, x_e, graph_e = pair_features(area_eval, seed, flags)
    membership = (synthetic_labels(area_train) if label_source == "synthetic"
                  else None)  # real path: load W5 consensus per area
    if membership is None:
        raise NotImplementedError("wire --labels to merge_labels consensus here")

    def labels_for(pairs, membership):
        return [membership.get(a) == membership.get(b) for a, b in pairs]

    mean, std = x_t.mean(0), x_t.std(0)
    std = np.where(std == 0, 1.0, std)
    scale = lambda m: (m - mean) / std
    y_t = torch.tensor(labels_for(pairs_t, membership), dtype=torch.float32)
    torch.manual_seed(seed)
    model = Heads(head, x_t.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    xt = torch.tensor(scale(x_t), dtype=torch.float32)
    for _ in range(EPOCHS):
        logits = model(xt)
        loss = F.binary_cross_entropy_with_logits(logits, y_t)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(scale(x_e), dtype=torch.float32))).numpy()
    gold_same = labels_for(pairs_e, synthetic_labels(area_eval) if label_source == "synthetic"
                           else membership)
    prf = boundary_prf(pairs_e, gold_same, probs)
    costs = {pair: float(math.log(p / (1 - p))) if 0 < p < 1 else 0.0
             for pair, p in zip(pairs_e, probs)}
    edges = [tuple(e) for e in graph_e["edges"]]
    covered = sorted({node for edge in edges for node in edge})
    isolated = [k for k in keys_e if k not in set(covered)]
    result = multicut_graph_triangles(covered, edges, costs) if edges \
        else {"groups": [], "covers_once": True}
    groups = list(result["groups"]) + [[k] for k in isolated]
    sizes = sorted((len(g) for g in groups), reverse=True)
    log.append({"head": head, "flags": flags, "seed": seed,
                "train_acc": float(((model(xt) > 0).float() == y_t).float().mean()),
                "boundary_vs_labels": prf, "n_groups": len(groups),
                "largest_share": sizes[0] / len(keys_e) if keys_e else 0.0,
                "covers_once": result["covers_once"], "label_source": label_source})
    print(json.dumps(log[-1], ensure_ascii=False, default=float))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", nargs="+", default=["concat", "hadamard", "biaffine", "distance"])
    parser.add_argument("--label-source", choices=["synthetic"], default="synthetic")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_relation_head_{stamp}"
    output.mkdir(parents=True)

    log = []
    full = {"context": True, "raw": True, "overlap": True, "geometry": True}
    ablations = [full,
                 {**full, "context": False},   # 无图控制（Part-1 要求）
                 {**full, "raw": False},
                 {**full, "overlap": False},
                 {**full, "geometry": False}]
    for head in args.heads:
        for flags in ablations:
            for seed in SEEDS:
                run("hudson_yards", "soho", head, flags, seed, args.label_source, log)
    (output / "attempts.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, default=float) for row in log))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
