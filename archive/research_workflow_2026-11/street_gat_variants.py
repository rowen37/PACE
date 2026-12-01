"""Frozen-target sweep: self-supervised objectives on the street GAT.

Iteration protocol (fixed 2026-11-18, before any variant ran):
  target metric   = annotator-002 profile gap (within minus cross edge
                    agreement, primary POI-observed edges) of the
                    block-projected partition, averaged over seeds,
                    reported per area (soho, nomad) — the ONLY upgrade
                    criterion.  Group count and largest-group share are
                    mandatory co-reports; a gain that rides a degenerate
                    partition (>60% largest share at block level) is
                    flagged, not celebrated.
  controls        = frozen block-level W1-P selected partitions (the
                    harness must reproduce their published 0.200/0.225),
                    and the street statistical baseline (same decoder).
  protocol        = same encoder/training areas/decoder/seeds for every
                    objective; every attempt logged to attempts.jsonl,
                    failures kept.

Objectives (provenance = official repos):
  mae  GraphMAE-style masked reconstruction (current street_gat baseline;
       WWW'22 recipe, frozen-config constants)
  bgrl BGRL, ICLR 2022 (nerdslab/bgrl): online+EMA-target BYOL-style,
       no negatives; momentum 0.99, edge-drop 0.3 / feature-mask 0.3
       (repo small-graph defaults)
  cca  CCA-SSG, NeurIPS 2021 (hengruizhang98/CCA-SSG): stop-gradient
       invariance + feature decorrelation, lambda 1e-3 (repo default);
       augmentations edge-drop 0.3 / feature-mask 0.3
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/workflow_benchmark"))
from block_boundary_benchmark import predict
from select_block_partition import select_cut
from street_cl_baseline import project_to_blocks
from street_gat import SEEDS, StreetEncoder, load_graph
from streetview_profile_levels import edge_split
import inputs as wb_inputs

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
FROZEN = REPO / "outputs/workflow_benchmark_2026-11-16T23-13-43Z"
CONFIG = REPO / "configs/workflow_benchmark_2026-11-16.json"
DEGENERATE_FLAG = 0.60  # review lesson: co-report; flag only, never filter
# provenance: official repos (see module docstring)
BGRL_MOMENTUM, AUG_DROP, AUG_MASK = 0.99, 0.3, 0.3
CCA_LAMBDA = 1e-3


def augment(features, edge_index, generator):
    n = features.shape[0]
    mask = torch.rand(n, generator=generator) < AUG_MASK
    corrupted = features.clone()
    corrupted[mask] = 0.0
    keep = torch.rand(edge_index.shape[1], generator=generator) > AUG_DROP
    edges = edge_index[:, keep]
    if edges.shape[1] == 0:
        edges = edge_index
    return corrupted, edges


class BGRL(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.online = StreetEncoder(in_dim)
        self.predictor = nn.Sequential(nn.Linear(64, 64), nn.PReLU(), nn.Linear(64, 64))
        self.target = StreetEncoder(in_dim)
        for parameter in self.target.parameters():
            parameter.requires_grad = False

    def trainable(self):
        return self.online, self.predictor

    @torch.no_grad()
    def update_target(self):
        for online, target in zip(self.online.parameters(), self.target.parameters()):
            target.mul_(BGRL_MOMENTUM).add_(online.detach(), alpha=1 - BGRL_MOMENTUM)

    def embed(self, features, edge_index):
        return self.online(features, edge_index)


class CCA(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.online = StreetEncoder(in_dim)

    def embed(self, features, edge_index):
        return self.online(features, edge_index)


def train(objective, seed, train_graphs, in_dim):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 1000)
    model = {"bgrl": lambda: BGRL(in_dim), "cca": lambda: CCA(in_dim),
             "mae": lambda: None}[objective]()
    if objective == "mae":
        from street_gat import StreetMAE, EPOCHS, LR, WD, MASK_RATE
        model = StreetMAE(in_dim)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
        model.train()
        for _ in range(EPOCHS):
            for _, features, edge_index in train_graphs:
                mask = torch.rand(features.shape[0], generator=generator) < MASK_RATE
                if not mask.any():
                    continue
                prediction = model(features, edge_index, mask)
                target = features[mask]
                loss = 0.5 * F.mse_loss(prediction[mask], target) + 0.5 * (
                    (1 - F.cosine_similarity(prediction[mask], target, dim=1).pow(2)).mean())
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        model.eval()
        return lambda x, ei: model.encoder(x, ei)

    encoder = model.online
    predictor = getattr(model, "predictor", None)
    optimizer = torch.optim.Adam(
        (list(encoder.parameters()) + list(predictor.parameters())) if predictor
        is not None else encoder.parameters(), lr=2e-4, weight_decay=2e-5)
    model.train()
    for _ in range(50):
        for _, features, edge_index in train_graphs:
            if objective == "bgrl":
                x1, e1 = augment(features, edge_index, generator)
                x2, e2 = augment(features, edge_index, generator)
                z1 = predictor(model.online(x1, e1))
                with torch.no_grad():
                    z2 = model.target(x2, e2)
                loss = F.mse_loss(z1, z2)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
                model.update_target()
            else:  # cca
                x1, e1 = augment(features, edge_index, generator)
                z1 = model.online(x1, e1)
                with torch.no_grad():
                    x2, e2 = augment(features, edge_index, generator)
                    z2 = model.online(x2, e2)
                n = z1.shape[0]
                z1_ = z1 - z1.mean(0, keepdim=True)
                cov = (z1_.T @ z1_) / (n - 1)
                decorrelation = ((cov - torch.eye(cov.shape[0])).pow(2)).sum() / 4
                loss = F.mse_loss(z1, z2) + CCA_LAMBDA * decorrelation
                optimizer.zero_grad(); loss.backward(); optimizer.step()
    model.eval()
    return lambda x, ei: model.online(x, ei)


def harness():
    """Frozen audit labels + primary edges, per area."""
    labels = FROZEN / "labels"
    profiles = wb_inputs.profiles_for(labels, "002")
    cache = {}
    for area in ("soho", "nomad"):
        inputs = wb_inputs.area_inputs(area)
        observed = wb_inputs.observed_blocks(inputs)
        cache[area] = {
            "edges": wb_inputs.valid_edges(inputs["adjacency"], observed),
            "profiles": profiles, "observed": observed,
            "n_blocks": len(inputs["keys"])}
    return cache


def score_blocks(area, membership, cache):
    """Gap on audit edges for a block-membership dict + degeneracy co-reports."""
    grouped = {}
    for block, group in membership.items():
        grouped.setdefault(group, []).append(block)
    groups = [sorted(v) for v in grouped.values()]
    within, across = edge_split(groups, cache["edges"],
                                cache["profiles"], area)
    gap = (sum(within) / len(within) - sum(across) / len(across)) \
        if len(within) and len(across) else 0.0
    largest = max(len(g) for g in groups) / len(membership) if membership else 0.0
    return {"gap": gap, "n_groups": len(groups), "largest_share": largest,
            "n_blocks": len(membership), "degenerate_flag": largest > DEGENERATE_FLAG}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objectives", nargs="+", default=["mae", "bgrl", "cca"])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = args.output or REPO / f"outputs/street_gat_sweep_{stamp}"
    output.mkdir(parents=True)

    config = json.loads(CONFIG.read_text())["areas"]
    training = list(config["training"])
    graphs = {area: load_graph(area) for area in ("soho", "nomad", *training)}
    cache = harness()

    attempts = []

    def record(label, per_area, note=""):
        row = {"attempt": label, "per_area": per_area,
               "mean_gap_eval": float(np.mean([per_area[a]["gap"] for a in ("soho", "nomad")])),
               "note": note, "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        attempts.append(row)
        print(json.dumps(row, ensure_ascii=False, default=float))

    # control 1: harness validation against published frozen numbers
    for area in ("soho", "nomad"):
        groups = json.loads((FROZEN / "selected_partitions" / f"W1-P_{area}.json").read_text())["primary_groups"]
        membership = {b: i for i, g in enumerate(groups) for b in g}
        print("harness check", area, json.dumps(score_blocks(area, membership, cache[area]), default=float))

    # control 2: street statistical baseline
    stat_dir = sorted(p for p in (REPO / "outputs").glob("street_cl_baseline_*") if p.is_dir())[-1]
    stat_rows = {}
    for area in ("soho", "nomad"):
        groups = json.loads((stat_dir / f"{area}_cut.json").read_text())["groups"]
        streets_geo = json.loads((UNITS / area / "streets.geojson").read_text())
        membership = project_to_blocks({s: i for i, g in enumerate(groups) for s in g}, streets_geo)
        stat_rows[area] = score_blocks(area, membership, cache[area])
    record("street-statistical-W1P", stat_rows, "control: same decoder, no learning")

    # variants
    for objective in args.objectives:
        for fused in (False, True):
            per_seed = {area: [] for area in ("soho", "nomad")}
            for seed in SEEDS:
                embed = train(objective, seed, [graphs[a] for a in training], graphs["soho"][1].shape[1])
                for area in ("soho", "nomad"):
                    keys, features, edge_index = graphs[area]
                    with torch.no_grad():
                        hidden = embed(features, edge_index).numpy()
                    norms = np.linalg.norm(hidden, axis=1, keepdims=True)
                    hidden = hidden / np.where(norms > 0, norms, 1.0)
                    if fused:  # W4-STAT+GNN fixed-slot fusion: unit(x) ++ unit(h) / sqrt(2)
                        base = features.numpy()
                        base = base / np.where(np.linalg.norm(base, axis=1, keepdims=True) > 0,
                                               np.linalg.norm(base, axis=1, keepdims=True), 1.0)
                        hidden = np.concatenate([base, hidden], axis=1) / np.sqrt(2)
                    adjacency = [tuple(e) for e in json.loads(
                        (UNITS / area / "street_graph.json").read_text())["edges"]]
                    tree = predict(keys, hidden, adjacency)
                    cut = select_cut(keys, adjacency, tree["edge_scores"], tree["candidates"])
                    groups = cut["partition"]
                    streets_geo = json.loads((UNITS / area / "streets.geojson").read_text())
                    membership = project_to_blocks(
                        {s: i for i, g in enumerate(groups) for s in g}, streets_geo)
                    per_seed[area].append(score_blocks(area, membership, cache[area]))
            mean_rows = {area: {k: float(np.mean([row[k] for row in per_seed[area]]))
                                for k in ("gap", "n_groups", "largest_share")}
                         | {"degenerate_flag": any(row["degenerate_flag"] for row in per_seed[area])}
                         for area in ("soho", "nomad")}
            record(f"street-gat-{objective}{'-fuse' if fused else ''}", mean_rows, "3 seeds mean")

    (output / "attempts.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False, default=float) for row in attempts))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
