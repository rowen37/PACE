"""Frozen comparison of walk-accessibility Infomap, old edge rules and baselines.

prepare never reads human answers. score reads them after partitions/trees freeze.
The revised graph is a specified accessibility model, not observed pedestrian flow.
"""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
import math
from pathlib import Path
import shutil
import statistics

import networkx as nx
import numpy as np
from infomap import Network, Options
from shapely.geometry import shape
from shapely.ops import transform
from shapely.strtree import STRtree
import torch

import poi_encoder_ablation as model
from fusion_partition_benchmark import canonical
from nomad_composition_comparison import category_shares
from streetview_common import ROOT, write_json
from streetview_evaluate import load_responses, rating_profiles
from streetview_profile_levels import edge_split, welch_t
from view_ablation import select_layer


SEEDS = (13, 29, 53)
REFERENCE = ROOT / "outputs/annotation_recheck_2026-11-16"
HISTORICAL = ROOT / "outputs/infomap_partition_pilot"
HISTORICAL_SOURCE = ROOT / "outputs/fusion_partition_topology_v2"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def folder(area):
    name = "nyc-full-taxonomy-nomad-2026-11-16" if area == "nomad" else "nyc-full-taxonomy"
    return ROOT / "data/processed" / name / area


def projected_features(path):
    return [(f["properties"], transform(model.TO_METRES, shape(f["geometry"])))
            for f in read(path)["features"]]


def block_access(walks, places, connections):
    """Nearest in-block segment; along-network shortest access to each interface.

    Perpendicular POI-to-segment distance is an access proxy, not a mapped entrance.
    Disconnected access is infinity. No imputed distance or distance cutoff.
    """
    if not places:
        return {}, [], {"pois": 0, "walk_segments": len(walks)}
    if not walks:
        return {c: np.full(len(places), np.inf) for c in connections}, [], {
            "pois": len(places), "walk_segments": 0, "unmapped_pois": len(places)}
    walks = sorted(walks, key=lambda row: row[0]["edge_id"])
    lines = [line for _, line in walks]
    tree = STRtree(lines)
    graph = nx.Graph()
    for p, line in walks:
        length = float(p["length_m"])
        if length <= 0 or line.length <= 0 or not math.isfinite(length):
            raise ValueError("Non-positive or non-finite segment length")
        u, v = p["u"], p["v"]
        if not graph.has_edge(u, v) or length < graph[u][v]["length"]:
            graph.add_edge(u, v, length=length)
    starts, ends, to_start, to_end, assignments = [], [], [], [], []
    for p, point in places:
        # All exact ties are resolved by stable edge_id order, not query order.
        i = min(map(int, np.atleast_1d(tree.query_nearest(point, all_matches=True))))
        wp, line = walks[i]
        offset = float(point.distance(line))
        along = float(line.project(point) / line.length * wp["length_m"])
        starts.append(wp["u"])
        ends.append(wp["v"])
        to_start.append(offset + along)
        to_end.append(offset + wp["length_m"] - along)
        assignments.append({"place_id": p["place_id"], "edge_id": wp["edge_id"],
                            "off_network_access_m": offset, "along_segment_m": along})
    to_start, to_end = np.asarray(to_start), np.asarray(to_end)
    access = {}
    for c in sorted(connections):
        if c not in graph:
            raise ValueError(f"Declared block interface {c} not on walking graph")
        distances = nx.single_source_dijkstra_path_length(graph, c, weight="length")
        a = np.asarray([distances.get(u, np.inf) for u in starts]) + to_start
        b = np.asarray([distances.get(v, np.inf) for v in ends]) + to_end
        access[c] = np.minimum(a, b)
    offsets = [r["off_network_access_m"] for r in assignments]
    return access, assignments, {"pois": len(places), "walk_segments": len(walks),
        "walk_components": nx.number_connected_components(graph),
        "off_network_access_median": statistics.median(offsets),
        "off_network_access_max": max(offsets),
        "pois_unreachable_from_all_interfaces": sum(all(not np.isfinite(access[c][i]) for c in access)
                                                    for i in range(len(places)))}


def accessibility_weights(inputs):
    walks, places, connections = defaultdict(list), defaultdict(list), defaultdict(set)
    rows = read(inputs / "adjacency.json")
    for row in rows:
        for b in row["blocks"]:
            connections[b].update(row["connection_nodes"])
    for p, geom in projected_features(inputs / "walk.geojson"):
        walks[p["block_id"]].append((p, geom))
    for p, geom in projected_features(inputs / "places.geojson"):
        places[p["block_id"]].append((p, geom))
    keys = sorted(f["properties"]["block_id"] for f in read(inputs / "blocks.geojson")["features"])
    access, assignments, diagnostics = {}, {}, {}
    for b in keys:
        access[b], assignments[b], diagnostics[b] = block_access(walks[b], places[b], connections[b])
    edges = []
    for row in rows:
        a, b = row["blocks"]
        n, m = len(places[a]), len(places[b])
        if n and m:
            distances = np.full((n, m), np.inf)
            for c in sorted(set(row["connection_nodes"])):
                np.minimum(distances, access[a][c][:, None] + access[b][c][None, :], out=distances)
            if np.any(distances <= 0):
                raise ValueError("Zero POI-pair distance: cannot take inverse without an arbitrary epsilon")
            finite = np.isfinite(distances)
            weight = float(np.sum(1.0 / distances[finite]))
            reachable_pairs = int(finite.sum())
        else:
            weight, reachable_pairs = 0.0, 0
        edges.append({"blocks": [a, b], "connection_nodes": row["connection_nodes"],
                      "weight": weight, "poi_pairs": n * m, "reachable_poi_pairs": reachable_pairs})
    return edges, diagnostics, assignments


def infomap_partition(keys, edges, seed):
    index = {b: i for i, b in enumerate(keys)}
    graph = nx.Graph()
    graph.add_nodes_from(keys)
    network = Network()
    for i in range(len(keys)):
        network.add_node(i)
    for row in edges:
        a, b = row["blocks"]
        w = float(row["weight"])
        if not math.isfinite(w) or w < 0:
            raise ValueError("Invalid edge weight")
        if w > 0:
            graph.add_edge(a, b, weight=w)
            network.add_link(index[a], index[b], w)
    result = network.run(options=Options(flow_model="undirected", two_level=True, seed=seed, silent=True))
    modules = defaultdict(list)
    assigned = result.modules()
    for i, module in assigned.items():
        modules[module].append(keys[i])
    missing = set(range(len(keys))) - assigned.keys()
    if any(graph.degree(keys[i]) for i in missing):
        raise ValueError("Infomap omitted non-isolated node")
    # Infomap may put isolated nodes in one module: each component is separate.
    groups = canonical([tuple(component) for group in modules.values()
                        for component in nx.connected_components(graph.subgraph(group))] +
                       [(keys[i],) for i in missing])
    assert sorted(b for g in groups for b in g) == sorted(keys)
    assert all(nx.is_connected(graph.subgraph(g)) for g in groups)
    return {"groups": groups, "codelength": result.codelength,
            "one_level_codelength": result.one_level_codelength,
            "positive_weight_edges": graph.number_of_edges()}


def old_edges(keys, adjacency, vectors):
    x = np.stack([vectors.get(b, np.zeros(64)) for b in keys])
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms == 0, 1.0, norms)
    lookup = {b: i for i, b in enumerate(keys)}
    return [{"blocks": [a, b], "weight": (1 + float(np.clip(x[lookup[a]] @ x[lookup[b]], -1, 1))) / 2}
            for a, b in adjacency]


def prepare(output, areas):
    output.mkdir(parents=True, exist_ok=False)
    reference = read(REFERENCE / "evaluation.json")
    vocabulary = read(REFERENCE / "nomad_inference/vocabulary.json")
    inputs = [REFERENCE / "evaluation.json", REFERENCE / "nomad_inference/vocabulary.json"]
    for name, expected in reference["inputs"]["labels"].items():
        p = REFERENCE / "labels" / name
        assert digest(p) == expected, p
        inputs.append(p)
    for s in SEEDS:
        p = Path(reference["nomad_inference"]["checkpoints"][str(s)]["path"])
        assert digest(p) == reference["nomad_inference"]["checkpoints"][str(s)]["sha256"]
        inputs.append(p)
    for area in areas:
        inputs.extend(folder(area) / n for n in ("blocks.geojson", "places.geojson", "walk.geojson", "adjacency.json"))
        if area in ("soho", "hudson_yards"):
            inputs.extend([HISTORICAL / f"{area}_partitions.json", HISTORICAL_SOURCE / f"{area}_predictions.json"])
        if area in ("soho", "nomad"):
            for s in SEEDS:
                base = REFERENCE / "nomad_inference" if area == "nomad" else ROOT / "outputs/poi_no_node_walk_distance_2026-11-15/without_node_distance"
                inputs.append(base / f"seed_{s}_embeddings.json")
    source = output / "source"
    source.mkdir()
    for name in (Path(__file__).name, "poi_encoder_ablation.py", "fusion_partition_benchmark.py",
                 "block_boundary_benchmark.py", "streetview_evaluate.py", "streetview_profile_levels.py",
                 "view_ablation.py", "streetview_common.py", "nomad_composition_comparison.py"):
        p = ROOT / "experiments" / name
        inputs.append(p)
        shutil.copyfile(p, source / name)
    protocol = {
        "areas": areas, "infomap_version": version("infomap"), "seeds": SEEDS,
        "revised_weight": "sum_{i in POI(a), j in POI(b)} 1 / min_{shared walking interface c}(access_a(i,c)+access_b(j,c)); unreachable pairs contribute zero",
        "access": "nearest in-block walk segment, perpendicular distance plus along-segment and graph shortest-path metres; minimum over exact nearest ties by edge_id",
        "model_assumptions": ["all taxonomy POIs have equal activity mass; no category-similarity penalty",
            "inverse-distance impedance is fixed before labels, with no fitted decay exponent or epsilon",
            "only original walking-adjacent block pairs are linked; one boundary crossing per modelled POI pair",
            "specified accessibility model, not observed pedestrian flow or verified storefront entrances",
            "no POI / no reachable path yields zero commercial evidence, not a judgement of real-world commercial absence"],
        "infomap_options": {"flow_model": "undirected", "two_level": True, "Markov_time": 1, "num_trials": 1},
        "arms": {"revised_infomap": "accessibility weights, three optimizer seeds, no labels",
                 "old_rule_infomap": "(1+cosine)/2 on CURRENT frozen POI GAT; 3 model x 3 optimizer seeds",
                 "walk_only_infomap": "number of declared interface nodes per original adjacency, no POI features",
                 "gat_complete_link": "unchanged current GAT tree; 001 cut selection",
                 "shares_complete_link": "same frozen training vocabulary category proportions; same tree and cut selector",
                 "historical_infomap": "exact historical saved partitions; older POI+building+walk equal-concat representations, historical scope"},
        "primary_evaluation": "same edges with POIs at both ends for ALL arms; three profile fields; 001 selects complete-link cuts, 002 audits",
        "secondary_evaluation": "original all-edge selection/audit, for continuity with historical reports",
        "interpretation": "profile-boundary diagnostic only, not proof of good mixed-use recommendation; no audit-selected seed or method",
        "input_sha256": {str(p.relative_to(ROOT)): digest(p) for p in inputs}}
    write_json(output / "protocol.json", protocol)
    shutil.copytree(REFERENCE / "labels", output / "labels")
    torch.set_num_threads(1)
    frozen = {}
    for area in areas:
        print(f"Preparing {area}", flush=True)
        path = folder(area)
        keys = sorted(f["properties"]["block_id"] for f in read(path / "blocks.geojson")["features"])
        adjacency_rows = read(path / "adjacency.json")
        adjacency = [r["blocks"] for r in adjacency_rows]
        shares = category_shares(read(path / "places.geojson")["features"], vocabulary["categories"], vocabulary["unknown_index"])
        observed = sorted(shares)
        if area == "hudson_yards":
            vocab = {**vocabulary["categories"], None: vocabulary["unknown_index"]}
            pois, walks, _ = model.read_pois(path.parent, area)
            graphs = model.build_graphs(pois, walks, vocab, False, True)
            vectors = {}
            for s in SEEDS:
                encoder = model.Encoder(len(vocab), 1, 2)
                encoder.load_state_dict(torch.load(reference["nomad_inference"]["checkpoints"][str(s)]["path"], weights_only=True))
                encoder.eval()
                vectors[str(s)] = model.embed(encoder, graphs)
        else:
            base = REFERENCE / "nomad_inference" if area == "nomad" else ROOT / "outputs/poi_no_node_walk_distance_2026-11-15/without_node_distance"
            vectors = {str(s): {b: np.asarray(v, dtype=np.float32) for b, v in read(base / f"seed_{s}_embeddings.json").items()} for s in SEEDS}
        assert all({b for b, v in vs.items() if np.linalg.norm(v)} == set(observed) for vs in vectors.values())
        edges, diagnostics, assignments = accessibility_weights(path)
        write_json(output / f"{area}_walk_accessibility.json", {"edges": edges, "blocks": diagnostics, "poi_associations": assignments})
        control = [{"blocks": r["blocks"], "weight": len(set(r["connection_nodes"]))} for r in adjacency_rows]
        runs = {"revised_infomap": {}, "walk_only_infomap": {}, "old_rule_infomap": {},
                "gat_complete_link": {}, "shares_complete_link": {}}
        for s in SEEDS:
            runs["revised_infomap"][str(s)] = infomap_partition(keys, edges, s)
            runs["walk_only_infomap"][str(s)] = infomap_partition(keys, control, s)
        for s, vs in vectors.items():
            runs["gat_complete_link"][s] = {"layers": model.merge_tree(keys, vs, adjacency)}
            weighted = old_edges(keys, adjacency, vs)
            for opt in SEEDS:
                runs["old_rule_infomap"][f"model{s}_opt{opt}"] = infomap_partition(keys, weighted, opt)
        width = len(vocabulary["categories"]) + 1
        runs["shares_complete_link"]["deterministic"] = {"layers": model.merge_tree(keys, {b: shares.get(b, np.zeros(width)) for b in keys}, adjacency)}
        if area in ("soho", "hudson_yards"):
            runs["historical_infomap"] = {}
            historical = read(HISTORICAL / f"{area}_partitions.json")["runs"]
            previous = read(HISTORICAL_SOURCE / f"{area}_predictions.json")
            assert set(keys) == set(previous["keys"]) and {tuple(e) for e in adjacency} == {tuple(e) for e in previous["adjacency"]}
            for s, row in historical.items():
                scores = previous["runs"][s]["fusion"]["equal_concat"]["edge_scores"]
                old = [{"blocks": pair, "weight": (1 + max(-1, min(1, score))) / 2}
                       for pair, score in zip(previous["adjacency"], scores, strict=True)]
                replay = infomap_partition(previous["keys"], old, int(s))
                assert replay["groups"] == canonical(row["infomap"]), (area, s, "historical Infomap did not reproduce")
                runs["historical_infomap"][s] = {"groups": canonical(row["infomap"]), "replayed_exactly": True}
        frozen[area] = {"keys": keys, "adjacency": adjacency, "observed": observed, "runs": runs}
        write_json(output / "frozen_partitions.json", frozen)
    assert all(digest(ROOT / name) == expected for name, expected in protocol["input_sha256"].items())
    write_json(output / "prepared.json", {"frozen_partitions_sha256": digest(output / "frozen_partitions.json"),
                                           "note": "partitions and trees frozen before scoring; no human answers opened"})


def audit(groups, adjacency, profiles, area):
    within, across = edge_split(groups, adjacency, profiles, area)
    return {"within_n": len(within), "cross_n": len(across),
            "within": statistics.mean(within) if within else None,
            "cross": statistics.mean(across) if across else None,
            "gap": statistics.mean(within) - statistics.mean(across) if within and across else None,
            "t": welch_t(within, across) if len(within) > 1 and len(across) > 1 else None}


def ari(a, b, keys):
    pa = {k: i for i, g in enumerate(a) for k in g}
    pb = {k: i for i, g in enumerate(b) for k in g}
    choose = lambda n: n * (n - 1) / 2
    total = choose(len(keys))
    shared = sum(choose(n) for n in Counter((pa[k], pb[k]) for k in keys).values())
    left = sum(choose(n) for n in Counter(pa[k] for k in keys).values())
    right = sum(choose(n) for n in Counter(pb[k] for k in keys).values())
    expected = left * right / total if total else 0
    denominator = (left + right) / 2 - expected
    return (shared - expected) / denominator if denominator else 1.0


def score(output):
    if (output / "comparison.json").exists():
        raise FileExistsError("Refusing to overwrite scored comparison")
    protocol = read(output / "protocol.json")
    prepared = read(output / "prepared.json")
    assert digest(output / "frozen_partitions.json") == prepared["frozen_partitions_sha256"]
    for name, expected in protocol["input_sha256"].items():
        assert digest(ROOT / name) == expected, name
    responses = load_responses(output / "labels")
    profiles = {p: rating_profiles(responses, p) for p in ("001", "002")}
    frozen = read(output / "frozen_partitions.json")
    report = {"protocol_sha256": digest(output / "protocol.json"), "areas": {}}
    for area, data in frozen.items():
        keys, adjacency, observed = data["keys"], data["adjacency"], set(data["observed"])
        valid_edges = [e for e in adjacency if all(b in observed for b in e)]
        graph = nx.Graph(adjacency)
        graph.add_nodes_from(keys)
        area_result = {}
        for arm, runs in data["runs"].items():
            scored = {}
            for seed, row in runs.items():
                if "layers" in row:
                    index = select_layer(row["layers"], valid_edges, profiles["001"], area)
                    selected = row["layers"][index]
                    legacy_index = select_layer(row["layers"], adjacency, profiles["001"], area)
                    legacy = row["layers"][legacy_index]
                else:
                    index, selected, legacy_index, legacy = None, row["groups"], None, row["groups"]
                assert sorted(b for g in selected for b in g) == sorted(keys)
                assert all(nx.is_connected(graph.subgraph(g)) for g in selected)
                sizes = sorted([len(set(g) & observed) for g in selected if set(g) & observed], reverse=True)
                scored[seed] = {"selected_groups": selected, "layer": index, "groups": len(selected),
                    "observed_groups": len(sizes), "observed_group_sizes": sizes,
                    "largest_observed_group_share": max(sizes) / len(observed),
                    "audit": audit(selected, valid_edges, profiles["002"], area),
                    "selector": audit(selected, valid_edges, profiles["001"], area),
                    "legacy_all_edges": {"layer": legacy_index, "groups": len(legacy),
                        "audit": audit(legacy, adjacency, profiles["002"], area)}}
            pairs = {f"{a}:{b}": ari(scored[a]["selected_groups"], scored[b]["selected_groups"], data["observed"])
                     for a, b in combinations(scored, 2)}
            gaps = [r["audit"]["gap"] for r in scored.values() if r["audit"]["gap"] is not None]
            area_result[arm] = {"runs": scored, "summary": {
                "observed_group_counts": [r["observed_groups"] for r in scored.values()],
                "mean_gap": statistics.mean(gaps) if gaps else None,
                "gap_population_sd": statistics.pstdev(gaps) if gaps else None,
                "mean_largest_group_share": statistics.mean(r["largest_observed_group_share"] for r in scored.values()),
                "pairwise_ARI": pairs, "mean_ARI": statistics.mean(pairs.values()) if pairs else None,
                "valid_gap_runs": len(gaps), "runs": len(scored)}}
        report["areas"][area] = {"blocks": len(keys), "observed_blocks": len(observed),
                                  "evaluation_edges": len(valid_edges), "methods": area_result}
    # Reproduce previously published baselines under the legacy scoring policy.
    reference = read(REFERENCE / "evaluation.json")
    for area in ("soho", "nomad"):
        if area not in report["areas"]:
            continue
        for s, row in report["areas"][area]["methods"]["gat_complete_link"]["runs"].items():
            expected = reference["areas"][area]["without_node_distance"]["per_seed"][s]
            assert canonical(row["legacy_all_edges"].get("selected_groups", frozen[area]["runs"]["gat_complete_link"][s]["layers"][row["legacy_all_edges"]["layer"]])) == canonical(expected["selected_groups"])
            assert math.isclose(row["legacy_all_edges"]["audit"]["gap"], expected["gap"], abs_tol=1e-12)
    report["checks"] = {"frozen_inputs_unchanged": True, "legacy_gat_results_reproduced": True,
                          "all_groups_cover_once_and_walk_connected": True,
                          "legacy_historical_infomap_exact_replay": True,
                          "no_training_or_audit_selected_parameters": True}
    assert all(digest(ROOT / name) == expected for name, expected in protocol["input_sha256"].items())
    write_json(output / "comparison.json", report)
    print(json.dumps({area: {name: row["summary"] for name, row in info["methods"].items()}
                      for area, info in report["areas"].items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "score"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--areas", nargs="+", default=["nomad", "soho", "hudson_yards"])
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.output, args.areas)
    else:
        score(args.output)
