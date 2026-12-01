"""Re-score saved SoHo vectors and infer NoMad with frozen checkpoints; no fitting."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import random
import shutil
import statistics

import networkx as nx
import numpy as np
import torch

import poi_encoder_ablation as model
from streetview_common import ANNOTATORS, write_json
from streetview_evaluate import (load_responses, consensus_ratings, rating_profiles, rating_votes,
                                cohen_kappa, knn_loo, per_annotator)
from streetview_profile_levels import edge_split, purity, excess_purity, NULL_SEED
from view_ablation import select_layer


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quality(dataset, responses, labels):
    questions = {q["question_id"]: q for q in read(dataset / "ratings.json")}
    votes = rating_votes(responses, include_unsure=True)
    expected = {(q["area"], q["block"], q["field"]) for q in questions.values() if "repeat_of" not in q}
    areas = sorted({k[0] for k in expected})
    fields = sorted({k[2] for k in expected})
    out = {"annotators": {}, "areas": {}}
    for person in ANNOTATORS:
        missing = sorted(set(questions) - responses[person].keys())
        if missing:
            raise ValueError(f"Incomplete annotator {person}: {len(missing)} missing questions")
        out["annotators"][person] = per_annotator(person, responses[person], {}, questions)
        out["annotators"][person]["missing_rating_questions"] = 0
    for area in areas:
        out["areas"][area] = {}
        for field in fields:
            keys = sorted(k for k in expected if k[0] == area and k[2] == field)
            paired = [k for k in keys if all(p in votes.get(k, {}) for p in ANNOTATORS)]
            a, b = ([votes[k][person] for k in paired] for person in ANNOTATORS)
            consensus = {k: v for k, v in labels.get(field, {}).items() if k[0] == area}
            out["areas"][area][field] = {
                "blocks": len(keys), "paired": len(paired),
                "raw_agreement_including_X": sum(x == y for x, y in zip(a, b)) / len(paired) if paired else None,
                "kappa_including_X": cohen_kappa(a, b), "consensus_n": len(consensus),
                "consensus_coverage": len(consensus) / len(keys) if keys else None,
                "consensus_distribution": dict(Counter(consensus.values()))}
    return out


def score(area, vectors, keys, adjacency, profiles, labels):
    layers = model.merge_tree(keys, vectors, adjacency)
    index = select_layer(layers, adjacency, profiles["001"], area)
    chosen = layers[index]
    within, across = edge_split(chosen, adjacency, profiles["002"], area)
    graph = nx.Graph(adjacency)
    graph.add_nodes_from(keys)
    assert sorted(b for g in chosen for b in g) == sorted(keys)
    assert all(nx.is_connected(graph.subgraph(g)) for g in chosen)
    gap = statistics.mean(within) - statistics.mean(across) if within and across else None
    return {"layer": index, "groups": len(chosen), "selected_groups": chosen,
            "within": statistics.mean(within) if within else None,
            "cross": statistics.mean(across) if across else None,
            "gap": gap, "n_within": len(within), "n_cross": len(across),
            "purity": purity(chosen, profiles["002"], area),
            "excess_purity": excess_purity(chosen, profiles["002"], area, random.Random(NULL_SEED))[1]}, layers


def evaluate_area(area, vectors_by_seed, inputs, responses, labels, old_profiles, old_labels):
    keys = sorted(f["properties"]["block_id"] for f in read(inputs / area / "blocks.geojson")["features"])
    adjacency = [tuple(r["blocks"]) for r in read(inputs / area / "adjacency.json")]
    profiles = {p: rating_profiles(responses, p) for p in ANNOTATORS}
    rows, prediction_model = {}, {}
    for seed, vectors in vectors_by_seed.items():
        result, layers = score(area, vectors, keys, adjacency, profiles, labels)
        old_index = select_layer(layers, adjacency, old_profiles["001"], area)
        w, c = edge_split(layers[old_index], adjacency, old_profiles["002"], area)
        result["previous_vote_rule"] = {"layer": old_index, "groups": len(layers[old_index]),
                                         "gap": statistics.mean(w) - statistics.mean(c) if w and c else None}
        for block, vector in vectors.items():
            norm = np.linalg.norm(vector)
            if norm:
                prediction_model.setdefault((area, block), {})[seed] = vector / norm
        rows[seed] = result
    predictions = {}
    for field, truth in labels.items():
        predictions[field] = {"current": knn_loo(prediction_model, truth),
                              "previous_vote_rule": knn_loo(prediction_model, old_labels.get(field, {}))}
    gaps = [r["gap"] for r in rows.values() if r["gap"] is not None]
    return {"per_seed": rows, "gap_mean": statistics.mean(gaps) if gaps else None,
            "prediction": predictions, "nonzero_blocks": len(prediction_model), "blocks": len(keys)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="prepared output containing completed labels and source_before")
    parser.add_argument("--nomad-inputs", type=Path, required=True)
    args = parser.parse_args()
    if (args.output / "evaluation.json").exists():
        raise FileExistsError("Refusing to overwrite evaluation.json")
    dataset = args.output / "labels"
    responses = load_responses(dataset)
    labels = consensus_ratings(responses)
    old_eval = load(args.output / "source_before/streetview_evaluate.py", "pace_completed_old_eval")
    old_profile = load(args.output / "source_before/streetview_profile_levels.py", "pace_completed_old_profile")
    old_responses = old_eval.load_responses(dataset)
    old_labels = old_eval.consensus_ratings(old_responses)
    old_profiles = {p: old_profile.annotator_profiles(dataset, p) for p in ANNOTATORS}
    report = {"protocol": {"fit": "none", "annotation_rule": "001/002; original questions only; two non-X votes and strict majority",
                           "partition": "unchanged walking-adjacent complete-link tree",
                           "selection": "local 001 profiles; existing smoothed Welch score", "audit": "002",
                           "selection_fields": ["frontage", "door_density", "continuity"],
                           "stroll": "prediction diagnostic only; not used to select the cut"},
              "quality": quality(dataset, responses, labels), "areas": {}}
    torch.set_num_threads(1)
    baseline = model.ROOT / "outputs/poi_no_node_walk_distance_2026-11-15"
    bp = read(baseline / "protocol.json")
    for name, expected in bp["input_sha256"].items():
        assert digest(model.ROOT / name) == expected, name
    for variant, folder in {"without_node_distance": baseline / "without_node_distance",
                            "with_node_distance": baseline / "baseline"}.items():
        vectors = {str(seed): {b: np.asarray(v, dtype=np.float32) for b, v in read(
            folder / f"seed_{seed}_embeddings.json").items()} for seed in model.SEEDS}
        report["areas"].setdefault("soho", {})[variant] = evaluate_area(
            "soho", vectors, model.FULL_INPUTS, responses, labels, old_profiles, old_labels)
    # Reconstruct the vocabulary in the frozen training source order. No target
    # POIs or labels contribute to fitting or vocabulary creation.
    vocab, train_ids = {}, set()
    for area in ("hudson_yards", "flushing"):
        pois, _, _ = model.read_pois(model.FULL_INPUTS, area)
        for info in pois.values():
            for category in info["cats"]:
                if category not in vocab:
                    vocab[category] = len(vocab)
        train_ids.update(f["properties"]["place_id"] for f in read(model.FULL_INPUTS / area / "places.geojson")["features"])
    vocab[None] = len(vocab)
    pois, walks, _ = model.read_pois(args.nomad_inputs, "nomad")
    target_places = read(args.nomad_inputs / "nomad/places.geojson")["features"]
    assert not train_ids & {f["properties"]["place_id"] for f in target_places}
    graphs = model.build_graphs(pois, walks, vocab, False, True)
    vectors, checkpoints = {}, {}
    folder = args.output / "nomad_inference"
    folder.mkdir()
    for seed in model.SEEDS:
        checkpoint = baseline / "without_node_distance" / f"seed_{seed}_encoder.pt"
        encoder = model.Encoder(len(vocab), 1, 2)
        encoder.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
        encoder.eval()
        vectors[str(seed)] = model.embed(encoder, graphs)
        checkpoints[str(seed)] = {"path": str(checkpoint), "sha256": digest(checkpoint)}
        assert all(np.isfinite(v).all() for v in vectors[str(seed)].values())
        write_json(folder / f"seed_{seed}_embeddings.json", {b: v.tolist() for b, v in vectors[str(seed)].items()})
    write_json(folder / "vocabulary.json", {"categories": {c: i for c, i in vocab.items() if c is not None}, "unknown_index": vocab[None]})
    report["areas"]["nomad"] = {"without_node_distance": evaluate_area(
        "nomad", vectors, args.nomad_inputs, responses, labels, old_profiles, old_labels)}
    report["nomad_inference"] = {"checkpoints": checkpoints, "input_width": len(vocab), "pois": len(target_places),
                                 "unseen_category_pois": sum(f["properties"]["category"] not in vocab for f in target_places),
                                 "shared_train_target_POI_ids": 0}
    report["inputs"] = {"labels": {str(p.relative_to(dataset)): digest(p) for p in dataset.rglob("*") if p.is_file()},
                        "nomad": {p.name: digest(p) for p in (args.nomad_inputs / "nomad").iterdir() if p.is_file()},
                        "soho_baseline_protocol": digest(baseline / "protocol.json")}
    after = args.output / "source_after"
    after.mkdir()
    for name in ("streetview_evaluate.py", "streetview_profile_levels.py", "streetview_profile_audit.py",
                 "feature_views_ablation.py", "poi_density_ablation.py", "full_taxonomy_places.py",
                 "streetview_completed_evaluation.py", "poi_encoder_ablation.py", "view_ablation.py",
                 "block_boundary_benchmark.py", "streetview_common.py"):
        shutil.copyfile(model.ROOT / "experiments" / name, after / name)
    report["source_sha256"] = {p.name: digest(p) for p in after.iterdir()}
    assert report["inputs"]["labels"] == read(args.output / "label_sha256.json")
    write_json(args.output / "evaluation.json", report)
    print(json.dumps({"quality": report["quality"], "nomad_inference": report["nomad_inference"],
                      "gap_mean": {a: {v: r["gap_mean"] for v, r in variants.items()} for a, variants in report["areas"].items()}}, indent=2))


if __name__ == "__main__":
    main()
