"""Paired rerun of the existing two-layer pipeline after normalization/readout repair."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import statistics

import numpy as np
import torch

from streetview_common import ROOT, dataset_root, write_json


def load_code(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def check_information_flow(module):
    from shapely.geometry import LineString, Point

    coords = [Point(0, 0), Point(3, 0), Point(1, 5), Point(12, 8)]
    graphs = module.build_graphs(
        {"probe": {"cats": ["a", "b", "a", "c"], "coords": coords}},
        {"probe": [LineString([(-1, -2), (14, -2)])]},
        {"a": 0, "b": 1, "c": 2, None: 3}, True, True)
    graph = graphs["probe"]
    edges = list(map(tuple, graph.edge_index.T.tolist()))
    assert set(edges) == {(b, a) for a, b in edges}
    expected = torch.tensor([[coords[a].distance(coords[b])] for a, b in edges])
    torch.testing.assert_close(graph.edge_attr, expected)
    assert graph.num_nodes == len(coords)
    torch.manual_seed(13)
    encoder = module.Encoder(graph.x.shape[1], 1, 2).eval()
    original = module.readout(encoder, graph, False)
    encoder.train()
    training_output = module.readout(encoder, graph, False)
    torch.testing.assert_close(training_output, original)
    encoder.eval()
    # Reordering POIs must not change a block representation.
    order = torch.tensor([2, 0, 3, 1])
    inverse = torch.argsort(order)
    permuted = graph.clone()
    permuted.x = graph.x[order]
    permuted.edge_index = inverse[graph.edge_index]
    torch.testing.assert_close(module.readout(encoder, permuted, False), original)
    empty = graph.clone()
    empty.edge_index = torch.empty((2, 0), dtype=torch.long)
    empty.edge_attr = torch.empty((0, 1))
    changed = graph.clone()
    changed.edge_attr = graph.edge_attr * 100
    removed_delta = float((original - module.readout(encoder, empty, False)).abs().max().detach())
    distance_delta = float((original - module.readout(encoder, changed, False)).abs().max().detach())
    assert removed_delta > 0 and distance_delta > 0
    original.square().mean().backward()
    gradients = [float(conv.lin.weight.grad.norm()) for conv in encoder.conv]
    assert all(np.isfinite(g) and g > 0 for g in gradients)
    # A one-POI block must remain a valid, category-sensitive observation in
    # both training and inference, including when there are no Delaunay edges.
    single = module.build_graphs(
        {"a": {"cats": ["a"], "coords": [Point(0, 0)]},
         "b": {"cats": ["b"], "coords": [Point(0, 0)]}},
        {}, {"a": 0, "b": 1, "c": 2, None: 3}, True, True)
    encoder.train()
    one_a = module.readout(encoder, single["a"], False)
    one_b = module.readout(encoder, single["b"], False)
    assert torch.isfinite(one_a).all() and torch.isfinite(one_b).all()
    category_delta = float((one_a - one_b).abs().max().detach())
    assert category_delta > 0
    encoder.eval()
    torch.testing.assert_close(one_a, module.readout(encoder, single["a"], False))
    # Repeated-coordinate and collinear POIs must all participate in the graph.
    line_graph = module.build_graphs(
        {"line": {"cats": ["a", "b", "a", "c"],
                  "coords": [Point(0, 0), Point(0, 0), Point(2, 0), Point(5, 0)]}},
        {}, {"a": 0, "b": 1, "c": 2, None: 3}, True, True)["line"]
    import networkx as nx
    topology = nx.Graph(line_graph.edge_index.T.tolist())
    topology.add_nodes_from(range(4))
    assert nx.is_connected(topology)
    return {"undirected_edges": True, "edge_distances_aligned": True,
            "delete_edges_max_abs_delta": removed_delta,
            "multiply_distances_max_abs_delta": distance_delta,
            "convolution_gradient_norms": gradients,
            "train_eval_same_parameters_max_abs_delta": float(
                (training_output - original).abs().max().detach()),
            "node_permutation_invariant": True,
            "one_POI_category_max_abs_delta": category_delta,
            "collinear_and_repeated_coordinate_nodes_connected": True}


def run_arm(module, tag, output, labels, resume=False, *, node_dist=True,
            variant_name="exp3c_2layer"):
    folder = output / tag
    folder.mkdir(exist_ok=resume)
    module.dataset_root = lambda: labels
    train_original, embed_original = module.train_encoder, module.embed
    captured = {}
    state = {}

    def train(*args, **kwargs):
        seed = kwargs.get("seed", args[-1] if args else None)
        state["seed"] = seed
        encoder = train_original(*args, **kwargs)
        state["encoder"] = encoder
        torch.save(encoder.state_dict(), folder / f"seed_{seed}_encoder.pt")
        return encoder

    def embed(encoder, graphs):
        vectors = embed_original(encoder, graphs)
        captured[state["seed"]] = vectors
        write_json(folder / f"seed_{state['seed']}_embeddings.json",
                   {key: vector.tolist() for key, vector in vectors.items()})
        return vectors

    module.train_encoder, module.embed = train, embed
    completed = folder / f"{variant_name}.json"
    if resume and completed.exists():
        rows = {int(k): v for k, v in json.loads(completed.read_bytes())["per_seed"].items()}
        captured = {seed: {k: np.asarray(v) for k, v in json.loads(
            (folder / f"seed_{seed}_embeddings.json").read_bytes()).items()}
                    for seed in module.SEEDS}
        print(f"Reusing completed {tag} training from this run", flush=True)
    else:
        rows = module.run_variant(variant_name, ("hudson_yards", "flushing"),
                                  "soho", "full", node_dist, True, 2, folder)
    keys = sorted(json.loads((module.FULL_INPUTS / "soho/blocks.geojson").read_bytes())
                  ["features"], key=lambda f: f["properties"]["block_id"])
    keys = [f["properties"]["block_id"] for f in keys]
    adjacency = [tuple(r["blocks"]) for r in json.loads(
        (module.FILTERED_INPUTS / "soho/adjacency.json").read_bytes())]
    auditor = module.annotator_profiles(labels, "002")
    detailed = {}
    for seed, vectors in captured.items():
        layers = module.merge_tree(keys, vectors, adjacency)
        chosen = layers[rows[seed]["layer"]]
        assert sorted(b for group in chosen for b in group) == keys
        within, across = module.edge_split(chosen, adjacency, auditor, "soho")
        detailed[str(seed)] = {
            **rows[seed], "gap_exact": statistics.mean(within) - statistics.mean(across),
            "n_within": len(within), "n_cross": len(across),
            "selected_groups": chosen, "all_layers": layers,
            "nonzero_embeddings": int(sum(np.linalg.norm(v) > 0 for v in vectors.values()))}
    write_json(folder / "details.json", detailed)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-code", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=dataset_root(),
                        help="source annotations to freeze; can reuse an earlier run's labels")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed arms and the original frozen labels after an interrupted export")
    args = parser.parse_args()
    if args.resume:
        protocol = json.loads((args.output / "protocol.json").read_bytes())
        assert protocol["input_sha256"] == {name: digest(ROOT / name)
                                            for name in protocol["input_sha256"]}
        assert digest(ROOT / "experiments/poi_encoder_ablation.py") == protocol["source_sha256"]["after.py"]
        source = args.output / "source"
        before_path, after_path = source / "before.py", source / "after.py"
        labels = args.output / "labels"
        assert protocol["label_sha256"] == {str(p.relative_to(labels)): digest(p)
                                            for p in sorted(labels.rglob("*")) if p.is_file()}
        shutil.copyfile(Path(__file__), source / "poi_embedding_fix_resume.py")
        torch.set_num_threads(1)
        before = load_code(before_path, "pace_poi_before")
        after = load_code(after_path, "pace_poi_after")
        a = run_arm(before, "before", args.output, labels, resume=True)
        b = run_arm(after, "after", args.output, labels, resume=True)
        finish_comparison(args.output, a, b, before.SEEDS)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "source"
    source.mkdir()
    before_path = source / "before.py"
    after_path = source / "after.py"
    shutil.copyfile(args.before_code, before_path)
    shutil.copyfile(ROOT / "experiments/poi_encoder_ablation.py", after_path)
    shutil.copyfile(Path(__file__), source / Path(__file__).name)
    dependencies = (
        "experiments/streetview_evaluate.py", "experiments/streetview_profile_levels.py",
        "experiments/view_ablation.py", "experiments/block_boundary_benchmark.py",
        "experiments/fusion_partition_benchmark.py", "experiments/streetview_common.py")
    for name in dependencies:
        shutil.copyfile(ROOT / name, source / Path(name).name)
    labels = args.output / "labels"
    labels.mkdir()
    shutil.copytree(args.labels / "responses", labels / "responses")
    shutil.copyfile(args.labels / "ratings.json", labels / "ratings.json")
    inputs = [ROOT / f"data/processed/nyc-full-taxonomy/{area}/{name}"
              for area in ("hudson_yards", "flushing", "soho")
              for name in ("places.geojson", "blocks.geojson", "walk.geojson")]
    inputs.append(ROOT / "data/processed/nyc-2026-11-09-block-inputs/soho/adjacency.json")
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in inputs}
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "train": ["hudson_yards", "flushing"], "test": "soho",
        "taxonomy": "full", "node_walk_distance": True, "edge_distance": True,
        "layers": 2, "epochs": 50, "seeds": [13, 29, 53], "threads": 1,
        "changes": ["per-node LayerNorm instead of per-block BatchNorm",
                    "remove isolated auxiliary node; mean readout of real POIs",
                    "connect repeated/collinear coordinates; retain single-POI blocks"],
        "unchanged": ["POI/node-distance features, learning rate, depth, width, epochs and loss",
                      "bidirectional Delaunay edges with aligned physical distances",
                      "complete-link merge, walking adjacency, 001 selection and 002 audit",
                      "existing consensus and LOO scoring; no label-protocol corrections"],
        "input_sha256": hashes,
        "label_sha256": {str(p.relative_to(labels)): digest(p)
                         for p in sorted(labels.rglob("*")) if p.is_file()},
        "source_sha256": {p.name: digest(p) for p in source.iterdir()},
        "python": platform.python_version(), "torch": torch.__version__,
    }
    write_json(args.output / "protocol.json", protocol)
    torch.set_num_threads(1)
    before = load_code(before_path, "pace_poi_before")
    after = load_code(after_path, "pace_poi_after")
    checks = check_information_flow(after)
    write_json(args.output / "information_flow_checks.json", checks)
    print("Information-flow checks passed", checks, flush=True)
    print("\n=== BEFORE: unchanged implementation ===", flush=True)
    a = run_arm(before, "before", args.output, labels)
    print("\n=== AFTER: embedding fixes only ===", flush=True)
    b = run_arm(after, "after", args.output, labels)
    assert hashes == {str(p.relative_to(ROOT)): digest(p) for p in inputs}, "Inputs changed during run"
    finish_comparison(args.output, a, b, before.SEEDS)


def finish_comparison(output, a, b, seeds):
    metrics = ("gap", "loo_density", "loo_continuity", "groups")
    comparison = {
        "per_seed": {str(seed): {metric: {"before": a[seed][metric], "after": b[seed][metric],
                                          "delta": b[seed][metric] - a[seed][metric]}
                                  for metric in metrics} for seed in seeds},
        "mean": {metric: {"before": statistics.mean(r[metric] for r in a.values()),
                          "after": statistics.mean(r[metric] for r in b.values())}
                 for metric in metrics}}
    for metric, values in comparison["mean"].items():
        values["delta"] = values["after"] - values["before"]
    write_json(output / "comparison.json", comparison)
    print(json.dumps(comparison["mean"], indent=2), flush=True)


if __name__ == "__main__":
    main()
