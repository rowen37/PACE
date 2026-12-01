"""Drop the node-to-walk feature only; compare quality and seed stability."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import shutil
import statistics

import networkx as nx
import numpy as np
import torch

from poi_embedding_fix import digest, load_code, run_arm
from streetview_common import ROOT, write_json


def stability(details):
    groups_by_seed = {seed: row["selected_groups"] for seed, row in details.items()}
    pairs = {}
    for a, b in combinations(sorted(groups_by_seed), 2):
        left = {x: i for i, g in enumerate(groups_by_seed[a]) for x in g}
        right = {x: i for i, g in enumerate(groups_by_seed[b]) for x in g}
        assert left.keys() == right.keys()
        choose_two = lambda n: n * (n - 1) // 2
        total = choose_two(len(left))
        shared = sum(choose_two(n) for n in Counter((left[k], right[k]) for k in left).values())
        lp = sum(choose_two(n) for n in Counter(left.values()).values())
        rp = sum(choose_two(n) for n in Counter(right.values()).values())
        expected = lp * rp / total if total else 0
        denominator = (lp + rp) / 2 - expected
        ari = (shared - expected) / denominator if denominator else 1.0
        pairs[f"{a}:{b}"] = {"adjusted_rand_index": ari,
                              "coassignment_jaccard": shared / (lp + rp - shared) if lp + rp - shared else 1.0}
    return {"seed_pairs": pairs,
            "mean_ARI": statistics.mean(r["adjusted_rand_index"] for r in pairs.values()),
            "mean_coassignment_jaccard": statistics.mean(r["coassignment_jaccard"] for r in pairs.values()),
            "gap_mean": statistics.mean(r["gap_exact"] for r in details.values()),
            "gap_population_sd": statistics.pstdev(r["gap_exact"] for r in details.values()),
            "groups": {s: r["groups"] for s, r in details.items()},
            "group_count_population_sd": statistics.pstdev(r["groups"] for r in details.values()),
            "density_mean": statistics.mean(r["loo_density"] for r in details.values()),
            "continuity_mean": statistics.mean(r["loo_continuity"] for r in details.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "outputs/poi_embedding_norm_fix_2026-11-15")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline_protocol = json.loads((args.baseline / "protocol.json").read_bytes())
    current_code = ROOT / "experiments/poi_encoder_ablation.py"
    baseline_code = args.baseline / "source/after.py"
    # Only the default final ablation tuple changed; model/build/train/evaluate
    # function definitions must match the frozen baseline exactly.
    assert current_code.read_text().split("def main():")[0] == baseline_code.read_text().split("def main():")[0]
    for path, expected in baseline_protocol["input_sha256"].items():
        assert digest(ROOT / path) == expected, path
    for name in ("streetview_evaluate.py", "streetview_profile_levels.py", "view_ablation.py",
                 "block_boundary_benchmark.py", "fusion_partition_benchmark.py", "streetview_common.py"):
        assert digest(ROOT / "experiments" / name) == baseline_protocol["source_sha256"][name], name
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / "source"
    source.mkdir()
    for path in (current_code, Path(__file__), ROOT / "experiments/poi_embedding_fix.py"):
        shutil.copyfile(path, source / path.name)
    labels = args.output / "labels"
    shutil.copytree(args.baseline / "labels", labels)
    for name, expected in baseline_protocol["label_sha256"].items():
        assert digest(labels / name) == expected
    shutil.copytree(args.baseline / "after", args.output / "baseline")
    shutil.copyfile(args.baseline / "protocol.json", args.output / "baseline_protocol.json")
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline": str(args.baseline), "change": "node_walk_distance: True -> False; node width 91 -> 90",
        "train": ["hudson_yards", "flushing"], "test": "soho", "seeds": [13, 29, 53],
        "epochs": 50, "layers": 2, "edge_distance": True, "node_walk_distance": False,
        "unchanged": ["POI rows, block geometry and walking adjacency", "LayerNorm and real-POI mean readout",
                      "optimizer, loss, width and heads", "complete-link merging, 001 cut selection, 002 scoring",
                      "legacy annotation protocol and missing-POI treatment"],
        "baseline_reuse": "saved trained baseline reused after code/input/dependency/label identity checks",
        "input_sha256": baseline_protocol["input_sha256"],
        "label_sha256": baseline_protocol["label_sha256"],
        "source_sha256": {p.name: digest(p) for p in source.iterdir()},
        "stability": "all three pairwise ARIs and coassignment Jaccards; score and group-count population SD"}
    write_json(args.output / "protocol.json", protocol)
    module = load_code(source / current_code.name, "pace_poi_no_node_walk")
    torch.set_num_threads(1)
    run_arm(module, "without_node_distance", args.output, labels,
            node_dist=False, variant_name="no_node_walk_distance")
    old = json.loads((args.output / "baseline/details.json").read_bytes())
    new = json.loads((args.output / "without_node_distance/details.json").read_bytes())
    comparison = {"with_node_distance": stability(old), "without_node_distance": stability(new),
                  "per_seed": {seed: {metric: {"with": old[seed][metric], "without": new[seed][metric],
                                                "delta": new[seed][metric] - old[seed][metric]}
                                       for metric in ("gap_exact", "groups", "loo_density", "loo_continuity")}
                               for seed in old}}
    keys = {f["properties"]["block_id"] for f in json.loads(
        (module.FULL_INPUTS / "soho/blocks.geojson").read_bytes())["features"]}
    adjacency = [r["blocks"] for r in json.loads(
        (module.FILTERED_INPUTS / "soho/adjacency.json").read_bytes())]
    graph = nx.Graph(adjacency)
    graph.add_nodes_from(keys)
    for seed, row in new.items():
        members = [b for g in row["selected_groups"] for b in g]
        assert len(members) == len(set(members)) == len(keys) and set(members) == keys
        assert all(nx.is_connected(graph.subgraph(g)) for g in row["selected_groups"])
        vecs = json.loads((args.output / "without_node_distance" / f"seed_{seed}_embeddings.json").read_bytes())
        assert all(len(v) == 64 and np.isfinite(v).all() and np.linalg.norm(v) > 0 for v in vecs.values())
    for path, expected in protocol["input_sha256"].items():
        assert digest(ROOT / path) == expected
    for name, expected in protocol["label_sha256"].items():
        assert digest(labels / name) == expected
    write_json(args.output / "comparison.json", comparison)
    print(json.dumps({k: v for k, v in comparison.items() if k != "per_seed"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
