"""Compare plain POI category shares with frozen NoMad embeddings; no fitting."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import shutil
import statistics

import numpy as np

from streetview_common import ROOT, ANNOTATORS, write_json
from streetview_evaluate import load_responses, consensus_ratings, rating_profiles, knn_loo
from streetview_completed_evaluation import score


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def category_shares(features, categories, unknown_index):
    width = max([unknown_index, *categories.values()]) + 1
    counts = defaultdict(lambda: np.zeros(width, dtype=np.float64))
    for feature in features:
        p = feature["properties"]
        counts[p["block_id"]][categories.get(p["category"], unknown_index)] += 1
    return {block: values / values.sum() for block, values in counts.items()}


def predictions(vectors, labels):
    """Export the same cosine leave-one-out decisions used by knn_loo."""
    keys = [key for key, label in labels.items() if key[0] == "nomad" and label != "X" and key[1] in vectors]
    matrix = np.stack([vectors[key[1]] for key in keys])
    matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    similarities = matrix @ matrix.T
    np.fill_diagonal(similarities, -np.inf)
    nearest = similarities.argmax(axis=1)
    return [{"block": key[1], "label": labels[key], "nearest": keys[int(nearest[i])][1],
             "prediction": labels[keys[int(nearest[i])]],
             "correct": labels[key] == labels[keys[int(nearest[i])]]} for i, key in enumerate(keys)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "outputs/annotation_recheck_2026-11-16")
    parser.add_argument("--inputs", type=Path, default=ROOT / "data/processed/nyc-full-taxonomy-nomad-2026-11-16")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    reference = read(args.reference / "evaluation.json")
    for name, expected in reference["inputs"]["labels"].items():
        assert digest(args.reference / "labels" / name) == expected
    for name, expected in reference["inputs"]["nomad"].items():
        assert digest(args.inputs / "nomad" / name) == expected
    for name, expected in reference["source_sha256"].items():
        assert digest(ROOT / "experiments" / name) == expected, name
    shutil.copytree(args.reference / "labels", args.output / "labels")
    dataset = args.output / "labels"
    responses = load_responses(dataset)
    labels = consensus_ratings(responses)
    profiles = {p: rating_profiles(responses, p) for p in ANNOTATORS}
    vocabulary = read(args.reference / "nomad_inference/vocabulary.json")
    places = read(args.inputs / "nomad/places.geojson")["features"]
    shares = category_shares(places, vocabulary["categories"], vocabulary["unknown_index"])
    embeddings = {seed: {b: np.asarray(v, dtype=np.float32) for b, v in read(
        args.reference / "nomad_inference" / f"seed_{seed}_embeddings.json").items()}
        for seed in ("13", "29", "53")}
    # Identical support is required: a method must not win by omitting harder
    # blocks. Keep the existing zero/missing treatment in the merge function.
    observed = set(shares)
    assert all(set(vectors) == observed for vectors in embeddings.values())
    assert all(np.linalg.norm(v) > 0 for vectors in embeddings.values() for v in vectors.values())
    assert all(np.isclose(v.sum(), 1) and np.all(v >= 0) for v in shares.values())
    keys = sorted(f["properties"]["block_id"] for f in read(args.inputs / "nomad/blocks.geojson")["features"])
    adjacency = [tuple(row["blocks"]) for row in read(args.inputs / "nomad/adjacency.json")]
    composition_model = {("nomad", b): {"13": v / np.linalg.norm(v)} for b, v in shares.items()}
    embedding_model = {("nomad", b): {seed: embeddings[seed][b] / np.linalg.norm(embeddings[seed][b])
                                      for seed in embeddings} for b in observed}
    result = {"protocol": {"fit": "none", "area": "nomad", "composition": "counts / total POIs; plain cosine; no weighting or feature selection",
                            "vocabulary": "same frozen HY+Flushing categories plus existing UNK",
                            "source_POIs": "identical full-taxonomy rows", "common_observed_blocks": len(observed),
                            "prediction": "within-area cosine LOO-1NN; same strict 001/002 labels and valid blocks",
                            "partition": "unchanged walking-constrained complete link, 001 cut selection and 002 audit",
                            "determinism": "composition scored once; three saved neural seeds reported separately"},
              "prediction": {}, "partitions": {}, "nearest_examples": {}}
    for field, truth in labels.items():
        composition = knn_loo(composition_model, truth)["13"]
        learned = knn_loo(embedding_model, truth)
        for seed, metrics in learned.items():
            saved = reference["areas"]["nomad"]["without_node_distance"]["prediction"][field]["current"][seed]
            assert metrics == saved, (field, seed)
            assert metrics["n"] == composition["n"]
        mean = {key: statistics.mean(row[key] for row in learned.values())
                for key in ("accuracy", "balanced_accuracy", "majority_baseline")}
        result["prediction"][field] = {"category_shares": composition, "embedding_by_seed": learned,
                                         "embedding_mean": mean,
                                         "accuracy_delta_shares_minus_embedding": composition["accuracy"] - mean["accuracy"]}
        # Normalize before calling the exporting helper to match the two-stage
        # normalization of the existing knn_loo caller exactly.
        exported = {"category_shares": predictions({b: v["13"] for (_, b), v in composition_model.items()}, truth)}
        for seed in learned:
            exported[seed] = predictions({b: v[seed] for (_, b), v in embedding_model.items()}, truth)
        for method, rows in exported.items():
            expected = composition["accuracy"] if method == "category_shares" else learned[method]["accuracy"]
            assert np.isclose(statistics.mean(r["correct"] for r in rows), expected)
        result["nearest_examples"][field] = exported
    # The existing helper's empty-vector default is 64-D (neural width).
    # Supply 90-D placeholders explicitly for the same missing-POI blocks,
    # preserving the old missing treatment without changing merge logic.
    width = vocabulary["unknown_index"] + 1
    partition_vectors = {block: shares.get(block, np.zeros(width)) for block in keys}
    comp_partition, layers = score("nomad", partition_vectors, keys, adjacency, profiles, labels)
    result["partitions"]["category_shares"] = comp_partition
    result["partitions"]["embedding_by_seed"] = reference["areas"]["nomad"]["without_node_distance"]["per_seed"]
    result["partitions"]["embedding_gap_mean"] = reference["areas"]["nomad"]["without_node_distance"]["gap_mean"]
    result["inputs"] = {"labels_sha256": reference["inputs"]["labels"], "nomad_sha256": reference["inputs"]["nomad"],
                        "reference_evaluation_sha256": digest(args.reference / "evaluation.json"),
                        "vocabulary_sha256": digest(args.reference / "nomad_inference/vocabulary.json"),
                        "frozen_embedding_sha256": {s: digest(args.reference / "nomad_inference" / f"seed_{s}_embeddings.json") for s in embeddings}}
    write_json(args.output / "category_shares.json", {b: v.tolist() for b, v in shares.items()})
    write_json(args.output / "comparison.json", result)
    shutil.copyfile(Path(__file__), args.output / Path(__file__).name)
    print(json.dumps({"prediction": result["prediction"], "category_shares_partition": comp_partition,
                      "embedding_gap_mean": result["partitions"]["embedding_gap_mean"]}, indent=2))


if __name__ == "__main__":
    main()
