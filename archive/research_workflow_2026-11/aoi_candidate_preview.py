"""Statistical, overlapping, street-informed AOI candidates for human review.

No neural model or human answers are loaded. Road-frontage POI evidence
weights the frozen WALKING block adjacency. Personalized PageRank around
every block and every adjacent block pair provides connected local sweeps.
All local-minimum-conductance proper sets from each sweep are retained, with exact
set deduplication only. Candidates from independent seeds can overlap and
cross; they are not a single mutually exclusive partition or a merge tree.

Run: .venv/bin/python experiments/aoi_candidate_preview.py
Then: .venv/bin/python experiments/aoi_candidate_server.py --port 8794
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
from pyproj import Transformer
from shapely.geometry import Point, mapping, shape
from shapely.ops import transform, unary_union

REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "outputs/soho_aoi_candidates_v1"
BLOCKS = REPO / "data/processed/nyc-2026-11-09-block-inputs/soho"
STREETS = REPO / "data/processed/nyc-street-units-2026-11-18/soho"
PLACES = REPO / "data/processed/nyc-full-taxonomy/soho/places.geojson"
ALPHAS = (.70, .85, .95)  # search-scale grid, frozen before human review
GEOMETRY_TOLERANCE_M = .10  # only associates numerically coincident road lines


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_graph():
    to_m = Transformer.from_crs(4326, 6538, always_xy=True).transform
    block_features = read(BLOCKS / "blocks.geojson")["features"]
    blocks = {f["properties"]["block_id"]: transform(to_m, shape(f["geometry"])) for f in block_features}
    street_features = read(STREETS / "streets.geojson")["features"]
    streets = [transform(to_m, shape(f["geometry"])) for f in street_features]
    adjacency = read(BLOCKS / "adjacency.json")
    pois = read(PLACES)["features"]
    # Exact point-to-full-polyline nearest association, not point-to-midpoint.
    # This is a geometric proxy, not a verified business entrance assignment.
    import shapely
    points = np.array([transform(to_m, shape(f["geometry"])) for f in pois], dtype=object)
    distances = shapely.distance(points[:, None], np.array(streets, dtype=object)[None, :])
    nearest = distances.argmin(axis=1)
    frontage = defaultdict(Counter)
    block_counts = defaultdict(Counter)
    block_poi = Counter()
    assigned = []
    for f, street_index in zip(pois, nearest):
        props = f["properties"]
        block_id = props["block_id"]
        if block_id not in blocks:
            raise ValueError(f"POI has unknown block {block_id}")
        category = props["category"]
        frontage[(block_id, int(street_index))][category] += 1
        block_counts[block_id][category] += 1
        block_poi[block_id] += 1
        assigned.append({"coords": f["geometry"]["coordinates"], "block": block_id,
                         "category": category, "street_id": street_features[int(street_index)]["properties"]["street_id"]})
    edge_rows = []
    for row in adjacency:
        a, b = sorted(row["blocks"])
        shared = blocks[a].boundary.intersection(blocks[b].boundary)
        if shared.length <= 0:
            raise ValueError(f"Walking adjacency lacks a shared boundary: {a}, {b}")
        corridor = shared.buffer(GEOMETRY_TOLERANCE_M)
        matched = [i for i, line in enumerate(streets)
                   if corridor.intersection(line).length > 2 * GEOMETRY_TOLERANCE_M]
        if not matched:
            raise ValueError(f"No sourced street on boundary: {a}, {b}")
        ca, cb = Counter(), Counter()
        for i in matched:
            ca.update(frontage[(a, i)])
            cb.update(frontage[(b, i)])
        na, nb = sum(ca.values()), sum(cb.values())
        overlap = (sum(np.sqrt(ca[k] / na * cb[k] / nb) for k in sorted(ca.keys() & cb.keys()))
                   if na and nb else None)
        edge_rows.append({"blocks": [a, b], "street_ids": [street_features[i]["properties"]["street_id"] for i in matched],
                          "street_names": sorted({street_features[i]["properties"]["name"] for i in matched}),
                          "shared_length_m": float(shared.length), "frontage_poi_a": na, "frontage_poi_b": nb,
                          "poi_per_shared_m": (na + nb) / shared.length,
                          "category_overlap": overlap})
    positive_density = [r["poi_per_shared_m"] for r in edge_rows if r["poi_per_shared_m"] > 0]
    if not positive_density:
        raise ValueError("No frontage POI support; cannot build this statistical arm")
    density_scale = float(np.median(positive_density))
    graph = nx.Graph()
    graph.add_nodes_from(sorted(blocks))
    for row in edge_rows:
        # Baseline choice, not a learned probability: actual walking adjacency
        # supplies base support 1; observed commercial continuity adds support;
        # category overlap is extra evidence, never a hard veto of mixed uses.
        overlap = row["category_overlap"]
        row["weight"] = float((1 + np.log1p(row["poi_per_shared_m"] / density_scale))
                              * (1 + (overlap if overlap is not None else 0)))
        graph.add_edge(*row["blocks"], weight=row["weight"])
    return graph, blocks, block_features, street_features, edge_rows, assigned, block_poi, density_scale


def connected_sweep(graph, seeds, scores):
    """Grow one connected prefix, maximizing PPR/degree on the frontier.

    Evaluate all proper prefixes, keeping local weighted-conductance minima.
    No node-count target, distance budget, category purity threshold or
    all-subset enumeration. Full connected components have no observable
    exterior and are recorded as unsupported rather than proposed as AOIs.
    """
    component = set(nx.node_connected_component(graph, seeds[0]))
    if len(component) <= len(seeds):
        return []
    degree = dict(graph.degree(weight="weight"))
    total_volume = sum(degree[k] for k in component)
    chosen = set(seeds)
    frontier = set().union(*(set(graph[k]) for k in chosen)) - chosen
    volume = sum(degree[k] for k in chosen)
    cut = sum(d["weight"] for a in chosen for b, d in graph[a].items() if b not in chosen)
    rows = []
    while len(chosen) < len(component):
        if len(chosen) >= 2 and 0 < volume < total_volume:
            conductance = cut / min(volume, total_volume - volume)
            rows.append({"blocks": sorted(chosen), "conductance": float(conductance),
                         "cut_weight": float(cut), "internal_weight": float((volume - cut) / 2)})
        if not frontier:
            break
        node = min(frontier, key=lambda k: (-scores[k] / degree[k], k))
        cut += degree[node] - 2 * sum(graph[node][k]["weight"] for k in graph[node] if k in chosen)
        volume += degree[node]
        chosen.add(node)
        frontier.remove(node)
        frontier.update(set(graph[node]) - chosen)
    minima = []
    for i, row in enumerate(rows):
        value = round(row["conductance"], 12)
        previous = round(rows[i-1]["conductance"], 12) if i else float("inf")
        following = round(rows[i+1]["conductance"], 12) if i+1 < len(rows) else float("inf")
        if value <= previous and value <= following and (value < previous or value < following):
            minima.append(row)
    return minima


def search(graph):
    keys = sorted(graph)
    index = {k: i for i, k in enumerate(keys)}
    adjacency = nx.to_numpy_array(graph, nodelist=keys, weight="weight")
    degree = adjacency.sum(axis=1)
    transition = np.divide(adjacency, degree[:, None], out=np.zeros_like(adjacency), where=degree[:, None] > 0)
    seeds = [(k,) for k in keys if graph.degree(k)] + sorted(tuple(sorted(e)) for e in graph.edges())
    personalization = np.zeros((len(keys), len(seeds)))
    for i, seed in enumerate(seeds):
        for k in seed:
            personalization[index[k], i] = 1 / len(seed)
    unique = {}
    runs = []
    for alpha in ALPHAS:
        # Solve all seed diffusions together; no iterative convergence fallback.
        ppr = np.linalg.solve(np.eye(len(keys)) - alpha * transition.T, (1-alpha) * personalization)
        residual = float(np.abs(ppr - alpha * transition.T @ ppr - (1-alpha)*personalization).max())
        for i, seed in enumerate(seeds):
            results = connected_sweep(graph, seed, {k: ppr[index[k], i] for k in keys})
            for result in results:
                membership = tuple(result["blocks"])
                record = unique.setdefault(membership, {**result, "origins": []})
                record["origins"].append({"seeds": list(seed), "alpha": alpha})
        runs.append({"alpha": alpha, "seeds": len(seeds), "max_linear_system_residual": residual})
    candidates = sorted(unique.values(), key=lambda r: (round(r["conductance"], 12), len(r["blocks"]), r["blocks"]))
    for i, candidate in enumerate(candidates, 1):
        candidate["id"] = f"C{i:03d}"
    return candidates, runs


def build(output=OUTPUT):
    graph, blocks, block_features, streets, edges, pois, block_poi, density_scale = build_graph()
    candidates, runs = search(graph)
    to_wgs = Transformer.from_crs(6538, 4326, always_xy=True).transform
    features = []
    for candidate in candidates:
        members = set(candidate["blocks"])
        geom = unary_union([blocks[k] for k in candidate["blocks"]])
        if not geom.is_valid or geom.is_empty or not nx.is_connected(graph.subgraph(members)):
            raise ValueError(f"Invalid candidate {candidate['id']}")
        inner = [r for r in edges if set(r["blocks"]) <= members]
        boundary = [r for r in edges if len(set(r["blocks"]) & members) == 1]
        names = Counter()
        for row in inner:
            for name in row["street_names"]:
                names[name] += row["shared_length_m"]
        candidate.update({"n_blocks": len(members), "area_m2": float(geom.area),
                          "poi_count": sum(block_poi[k] for k in members),
                          "location": " / ".join(name for name, _ in names.most_common(2)),
                          "internal_edge_count": len(inner), "boundary_edge_count": len(boundary),
                          "n_origins": len(candidate["origins"]),
                          "internal_streets": sorted({k for r in inner for k in r["street_ids"]}),
                          "boundary_streets": sorted({k for r in boundary for k in r["street_ids"]}),
                          "geometry": mapping(transform(to_wgs, geom))})
        features.append({"type": "Feature", "geometry": candidate["geometry"],
                         "properties": {k: v for k,v in candidate.items() if k not in ("geometry", "origins")}})
    overlap_count = crossing_count = 0
    for i, a in enumerate(candidates):
        sa = set(a["blocks"])
        for b in candidates[i+1:]:
            sb = set(b["blocks"])
            if sa & sb:
                overlap_count += 1
                if sa-sb and sb-sa:
                    crossing_count += 1
    inputs = [BLOCKS / "blocks.geojson", BLOCKS / "adjacency.json", STREETS / "streets.geojson", PLACES]
    protocol = {"version": "street_frontage_seeded_aoi_v1", "area": "soho", "kind": "untrained statistical candidate-search preview",
                "alphas": list(ALPHAS), "density_scale": density_scale,
                "geometry_tolerance_m": GEOMETRY_TOLERANCE_M,
                "edge_weight": "(1+log1p(shared_frontage_POI_per_m / positive_edge_density_median)) * (1+frontage_category_Bhattacharyya_overlap)",
                "missing_composition": "no category-overlap bonus; not an invented category distribution",
                "base_edge": "1 only for actual frozen walking adjacency",
                "search": "all block seeds and walking-adjacent block-pair seeds; exact PPR; connected frontier sweep; all local-minimum proper-set weighted conductance candidates per seed/alpha; exact set deduplication",
                "geometry": "exact union of member block polygons; no rectangle, convex hull or fill of unselected blocks",
                "model_scores": "conductance is a graph-search objective, not confidence or human preference probability",
                "human_labels_used": False, "external_posts_or_trajectories_used": False,
                "input_sha256": {str(p.relative_to(REPO)): sha(p) for p in inputs},
                "source_sha256": sha(Path(__file__)), "search_runs": runs,
                "limitations": ["POI-to-street mapping is nearest-line geometry, not verified entrance/visibility", "whole-block geometric resolution", "frontage POI counts are inherited from frozen POI coverage", "no learned perception features or road-width matching", "research-window clipping may truncate AOIs", "local minima of seeded sweeps, not exhaustive AOI search"],
                "summary": {"blocks": len(blocks), "walking_edges": graph.number_of_edges(), "candidates": len(candidates),
                            "overlapping_candidate_pairs": overlap_count, "crossing_non_nested_candidate_pairs": crossing_count}}
    run_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    payload = {"run_id": run_id, "area": "soho", "candidates": candidates,
               "blocks": block_features, "streets": streets, "pois": pois, "summary": protocol["summary"]}
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists() and read(output / "protocol.json")["input_sha256"] != protocol["input_sha256"]:
        raise ValueError("Inputs changed; choose a new --output directory")
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2)+"\n")
    (output / "candidates.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False)+"\n")
    (output / "edges.json").write_text(json.dumps(edges, ensure_ascii=False, indent=2)+"\n")
    (output / "preview_data.json").write_text(json.dumps(payload, ensure_ascii=False)+"\n")
    template = (REPO / "experiments/aoi_candidate_preview.html").read_text()
    (output / "index.html").write_text(template.replace("__DATA__", json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")))
    print(json.dumps({"output": str(output), "run_id": run_id, **protocol["summary"]}, ensure_ascii=False), flush=True)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.output)
