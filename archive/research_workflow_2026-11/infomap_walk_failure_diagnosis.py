"""Decompose frozen accessibility weights and profile failures; no new method fit."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics

from nomad_failure_diagnosis import correlation
from infomap_walk_accessibility import folder, read
from streetview_common import write_json
from streetview_evaluate import load_responses, rating_profiles


def main(source, output):
    output.mkdir(parents=True, exist_ok=False)
    comparison = read(source / "comparison.json")
    profiles = rating_profiles(load_responses(source / "labels"), "002")
    results = {}
    inputs = [source / "comparison.json"]
    inputs.extend(p for p in (source / "labels").rglob("*") if p.is_file())
    for area, info in comparison["areas"].items():
        path = folder(area) / "places.geojson"
        edge_path = source / f"{area}_walk_accessibility.json"
        inputs.extend((path, edge_path))
        features = read(path)["features"]
        counts = Counter(f["properties"]["block_id"] for f in features)
        categories = Counter(f["properties"]["category"].split("/")[0] for f in features)
        raw = read(edge_path)
        edges = [e for e in raw["edges"] if e["weight"] > 0]
        weights = [e["weight"] for e in edges]
        pairs = [e["poi_pairs"] for e in edges]
        inverse = [e["weight"] / e["reachable_poi_pairs"] for e in edges]
        groups = info["methods"]["revised_infomap"]["runs"]["13"]["selected_groups"]
        member = {b: i for i, group in enumerate(groups) for b in group}
        largest = max(groups, key=lambda g: sum(b in counts for b in g))
        field_metrics = {}
        for field in ("frontage", "door_density", "continuity"):
            within, cross = [], []
            for e in raw["edges"]:
                a, b = e["blocks"]
                if a not in counts or b not in counts:
                    continue
                pa, pb = profiles.get((area, a), {}), profiles.get((area, b), {})
                if field not in pa or field not in pb:
                    continue
                target = within if member[a] == member[b] else cross
                target.append(float(pa[field] == pb[field]))
            field_metrics[field] = {"within_n": len(within), "cross_n": len(cross),
                "within": statistics.mean(within) if within else None,
                "cross": statistics.mean(cross) if cross else None,
                "gap": statistics.mean(within) - statistics.mean(cross) if within and cross else None}
        results[area] = {"poi_categories": categories,
            "largest_group": largest,
            "weight_vs_poi_pair_count_spearman": correlation(weights, pairs),
            "weight_vs_mean_inverse_distance_spearman": correlation(weights, inverse),
            "poi_pair_count_range": [min(pairs), max(pairs)],
            "harmonic_access_distance_m_range": [1 / max(inverse), 1 / min(inverse)],
            "field_metrics_seed13": field_metrics}
    write_json(output / "diagnosis.json", results)
    write_json(output / "inputs_sha256.json", {str(p): sha256(p.read_bytes()).hexdigest() for p in inputs})
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.source, args.output)
