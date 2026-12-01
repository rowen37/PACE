"""Read-only pipeline audit; no downloads, training, or changes to merge/scoring code."""

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import shutil

import networkx as nx
import numpy as np
from pyproj import CRS
from shapely.geometry import LineString, shape
from shapely.ops import transform
import torch

import poi_encoder_ablation as model
from poi_embedding_fix import check_information_flow
from streetview_common import ROOT, dataset_root, write_json
from streetview_evaluate import consensus_ratings, load_responses, knn_loo, is_rating
from streetview_profile_levels import annotator_profiles, purity, excess_purity, FIELDS
from streetview_points import sample_block
from view_ablation import select_layer


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def strict_labels(dataset):
    questions = {q["question_id"]: q for q in read(dataset / "ratings.json")}
    responses = load_responses(dataset)
    by_person = defaultdict(dict)
    repeated_answers = Counter()
    metadata_mismatches = []
    for person, rows in responses.items():
        for qid, r in rows.items():
            if r.get("kind") != "rating":
                continue
            q = questions.get(qid)
            if q is None:
                metadata_mismatches.append([person, qid, "unknown question"])
                continue
            if any(r.get(k) != q[k] for k in ("area", "block", "field")):
                metadata_mismatches.append([person, qid, "metadata mismatch"])
            if "repeat_of" in q:
                repeated_answers[person] += 1
                continue
            if r["value"] != "X":
                by_person[person][(q["area"], q["block"], q["field"])] = r["value"]
    votes = defaultdict(dict)
    profiles = {}
    for person, rows in by_person.items():
        profiles[person] = {}
        for (area, block, field), value in rows.items():
            votes[(area, block, field)][person] = value
            profiles[person].setdefault((area, block), {})[field] = value
    labels = defaultdict(dict)
    for (area, block, field), people in votes.items():
        if len(people) < 2:
            continue
        value, count = Counter(people.values()).most_common(1)[0]
        if count * 2 > len(people):
            labels[field][(area, block)] = value
    current = consensus_ratings(responses)
    comparison = {}
    for field in sorted(set(current) | set(labels)):
        comparison[field] = {}
        for area in ("soho", "hudson_yards", "flushing", "nomad"):
            old = {k: v for k, v in current.get(field, {}).items() if k[0] == area and v != "X"}
            new = {k: v for k, v in labels.get(field, {}).items() if k[0] == area}
            comparison[field][area] = {
                "current_n": len(old), "two_person_original_question_n": len(new),
                "removed": [k[1] for k in old.keys() - new.keys()],
                "added": [k[1] for k in new.keys() - old.keys()],
                "changed": [k[1] for k in old.keys() & new.keys() if old[k] != new[k]]}
    overrides = {}
    for person in profiles:
        live = annotator_profiles(dataset, person)
        overrides[person] = sum(
            live.get(k, {}).get(f) != value
            for k, row in profiles[person].items() for f, value in row.items() if f in FIELDS)
    return labels, profiles, {
        "questions": len(questions), "repeat_questions": sum("repeat_of" in q for q in questions.values()),
        "repeat_answers": dict(repeated_answers), "metadata_mismatches": metadata_mismatches,
        "consensus_comparison": comparison, "original_vs_last_nonX_profile_changes": overrides}


def data_audit(areas):
    result = {}
    for area in areas:
        folder = model.FILTERED_INPUTS / area
        blocks = read(folder / "blocks.geojson")["features"]
        walks = read(folder / "walk.geojson")["features"]
        adjacency = read(folder / "adjacency.json")
        keys = {f["properties"]["block_id"] for f in blocks}
        geometries = {f["properties"]["block_id"]: transform(model.TO_METRES, shape(f["geometry"]))
                      for f in blocks}
        nodes = defaultdict(set)
        walk_graphs = {k: nx.Graph() for k in keys}
        length_errors = []
        for f in walks:
            p = f["properties"]
            assert p["block_id"] in keys
            walk_graphs[p["block_id"]].add_edge(p["u"], p["v"])
            for n in (p["u"], p["v"]):
                nodes[n].add(p["block_id"])
            length_errors.append(abs(transform(model.TO_METRES, shape(f["geometry"])).length - p["length_m"]))
        expected = {tuple(sorted((a, b))) for members in nodes.values()
                    for a in members for b in members if a < b}
        actual = {tuple(sorted(r["blocks"])) for r in adjacency}
        invalid_nodes = [r for r in adjacency if any(not set(r["blocks"]) <= nodes[n]
                                                    for n in r["connection_nodes"])]
        full = model.FULL_INPUTS / area / "places.geojson"
        places = read(full)["features"] if full.exists() else []
        poi_counts = Counter(f["properties"]["block_id"] for f in places)
        result[area] = {
            "blocks": len(keys), "invalid_block_geometries": sum(not g.is_valid for g in geometries.values()),
            "area_max_abs_error_m2": max(abs(geometries[f["properties"]["block_id"]].area - f["properties"]["area_m2"])
                                         for f in blocks),
            "walk_segments": len(walks), "walk_length_max_abs_error_m": max(length_errors, default=0),
            "adjacency_count": len(actual), "adjacency_matches_shared_walk_nodes": actual == expected,
            "invalid_adjacency_connection_nodes": len(invalid_nodes),
            "disconnected_nonempty_walk_blocks": [k for k, g in walk_graphs.items() if g and not nx.is_connected(g)],
            "no_walk_blocks": [k for k, g in walk_graphs.items() if not g],
            "full_taxonomy_ready": full.exists(), "full_pois": len(places),
            "no_POI_blocks": sorted(keys - poi_counts.keys()) if full.exists() else None,
            "POIs_in_blocks_without_walk": sum(poi_counts[k] for k, g in walk_graphs.items() if not g),
            "duplicate_POI_IDs": len(places) - len({f["properties"]["place_id"] for f in places}),
            "POI_geometry_outside_assigned_block": sum(not geometries[f["properties"]["block_id"]].covers(
                transform(model.TO_METRES, shape(f["geometry"]))) for f in places)}
    return result


def replay(run, labels, profiles):
    details = read(run / "after/details.json")
    keys = sorted(f["properties"]["block_id"] for f in read(model.FULL_INPUTS / "soho/blocks.geojson")["features"])
    adjacency = [tuple(r["blocks"]) for r in read(model.FILTERED_INPUTS / "soho/adjacency.json")]
    topology = nx.Graph(adjacency)
    topology.add_nodes_from(keys)
    old_responses = load_responses(run / "labels")
    old_labels = consensus_ratings(old_responses)
    old_selector = annotator_profiles(run / "labels", "001")
    old_auditor = annotator_profiles(run / "labels", "002")
    out = {}
    for seed, row in details.items():
        vectors = {k: np.asarray(v) for k, v in read(run / "after" / f"seed_{seed}_embeddings.json").items()}
        layers = model.merge_tree(keys, vectors, adjacency)
        assert [list(map(list, layer)) for layer in layers] == row["all_layers"]
        assert select_layer(layers, adjacency, old_selector, "soho") == row["layer"]
        chosen = layers[row["layer"]]
        within, across = model.edge_split(chosen, adjacency, old_auditor, "soho")
        assert abs(np.mean(within) - np.mean(across) - row["gap_exact"]) < 1e-12
        assert all(nx.is_connected(topology.subgraph(g)) for layer in layers for g in layer)
        assert all(sorted(b for g in layer for b in g) == keys for layer in layers)
        empty = set(keys) - vectors.keys()
        # No-POI nodes are zero vectors, not necessarily isolated in the merge graph.
        empty_merged = [b for g in chosen if len(g) > 1 for b in g if b in empty]
        normalized = {( "soho", k): {seed: v / np.linalg.norm(v)} for k, v in vectors.items()}
        scores = {}
        for field in ("door_density", "continuity"):
            a = knn_loo(normalized, old_labels[field])[seed]
            b = knn_loo(normalized, labels[field])[seed]
            scores[field] = {"saved_protocol": a, "strict_vote_diagnostic": b}
        canonical_layer = select_layer(layers, adjacency, profiles["001"], "soho")
        w, c = model.edge_split(layers[canonical_layer], adjacency, profiles["002"], "soho")
        out[seed] = {
            "saved_layers_cut_score_reproduced": True, "all_layers_coverage_and_connectivity": True,
            "zero_embedding_blocks_merged_at_selected_cut": empty_merged,
            "saved_layer": row["layer"], "original_question_only_layer": canonical_layer,
            "original_question_only_gap": float(np.mean(w) - np.mean(c)) if w and c else None,
            "loo": scores}
    return out


def probes():
    import random
    import e4_connected_candidates as e4
    line = LineString([(-74, 40.72), (-73.999, 40.72)])
    points = sample_block([line], 100)
    # Direct metric length is only a diagnostic; do not regenerate camera data.
    length = transform(model.TO_METRES, line).length
    profile = {("probe", "a"): dict(zip(FIELDS, "AAA")),
               ("probe", "b"): dict(zip(FIELDS, "BBB"))}
    p = purity((("a", "b"),), profile, "probe")
    with_stroll = {k: v | {"stroll": "A"} for k, v in profile.items()}
    null = excess_purity((("a", "b"),), profile, "probe", random.Random(1))
    candidates = model.predict(["a", "b"], np.eye(2), [("a", "b")])["candidates"]
    return {"embedding": check_information_flow(model),
            "camera_sampling": {"line_length_m": length, "generated_points": len(points),
                                "35m_interval_expected_multiple_points": length > 35},
            "purity_before_stroll": p, "purity_with_identical_three_fields_plus_stroll": purity(
                (("a", "b"),), with_stroll, "probe"),
            "excess_purity_return": null,
            "E4_layer_zero_actual": e4.layer_at(candidates, ["a", "b"], 0),
            "E4_layer_zero_expected": (("a",), ("b",)),
            "pairwise_response_misclassified_as_rating": is_rating(
                {"kind": "pairwise", "value": "b", "triplet_id": "probe"})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/poi_embedding_norm_fix_2026-11-15")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = args.output / "labels"
    frozen.mkdir()
    for name in ("ratings.json", "manifest.json"):
        shutil.copyfile(dataset_root() / name, frozen / name)
    shutil.copytree(dataset_root() / "responses", frozen / "responses")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "scope": "audit only; no training or production mutations"}
    source_paths = [*sorted((ROOT / "experiments").glob("*.py")), *sorted((ROOT / "src/pace").glob("*.py")),
                    *sorted((ROOT / "references/RGSCL/code").glob("*.py"))]
    report["source_inventory"] = {}
    for path in source_paths:
        try:
            ast.parse(path.read_text())
            parsed = True
        except SyntaxError as e:
            parsed = str(e)
        report["source_inventory"][str(path.relative_to(ROOT))] = {"ast_parse": parsed, "sha256": digest(path)}
    report["label_sha256"] = {str(p.relative_to(frozen)): digest(p) for p in frozen.rglob("*") if p.is_file()}
    areas = tuple(read(ROOT / "configs/areas.json"))
    report["data"] = data_audit(areas)
    torch.set_num_threads(1)
    report["probes"] = probes()
    labels, profiles, report["annotations"] = strict_labels(frozen)
    report["saved_run_replay"] = replay(args.run, labels, profiles)
    manifest = read(frozen / "manifest.json")
    images = {"files": 0, "missing": [], "hash_mismatch": [], "shared_panoramas_across_blocks": 0}
    panos = defaultdict(set)
    for area, blocks in manifest["blocks"].items():
        for bid, rows in blocks.items():
            for row in rows:
                images["files"] += 1
                path = dataset_root() / "images" / area / bid / row["file"]
                if not path.exists():
                    images["missing"].append(str(path.relative_to(ROOT)))
                elif digest(path) != row["sha256"]:
                    images["hash_mismatch"].append(str(path.relative_to(ROOT)))
                if row.get("pano_id"):
                    panos[row["pano_id"]].add((area, bid))
    images["shared_panoramas_across_blocks"] = sum(len(v) > 1 for v in panos.values())
    report["images"] = images
    raw = ROOT / "data/raw/nyc/2026-11-09"
    raw_manifest = read(raw / "manifest.json")
    expected = dict(raw_manifest["files"])
    for addition in raw_manifest.get("additions", {}).values():
        expected.update(addition["files"])
    report["raw_hashes"] = {name: digest(raw / name) == value for name, value in expected.items()}
    report["crs_axis_units"] = [axis.unit_name for axis in CRS.from_epsg(6538).axis_info]
    report["merge_source_unchanged_since_run"] = digest(ROOT / "experiments/block_boundary_benchmark.py") == read(args.run / "protocol.json")["source_sha256"]["block_boundary_benchmark.py"]
    write_json(args.output / "audit.json", report)
    print(json.dumps({"data": report["data"], "annotations": report["annotations"],
                      "saved_run_replay": report["saved_run_replay"], "images": report["images"],
                      "raw_hashes": report["raw_hashes"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
