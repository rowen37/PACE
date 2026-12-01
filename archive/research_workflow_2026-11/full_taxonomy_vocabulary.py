"""Derive the full-taxonomy level-2 category vocabulary from training areas.

Rule (inherited from the frozen benchmark protocol, no hand-set values):
the vocabulary is the sorted set of level-2 category strings observed in
the TRAINING areas, plus UNK; evaluation areas never extend it.  Training
and evaluation roles are read from configs/workflow_benchmark_2026-11-16.json,
not hardcoded.  Writes data/processed/nyc-full-taxonomy/vocabulary_level2.json
with per-area coverage statistics and source hashes.
"""

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "configs/workflow_benchmark_2026-11-16.json"
FULLTAX = REPO / "data/processed/nyc-full-taxonomy"
FULLTAX_NOMAD = REPO / "data/processed/nyc-full-taxonomy-nomad-2026-11-16"
UNK = "UNK"


def places_path(area):
    for base in (FULLTAX, FULLTAX_NOMAD):
        candidate = base / area / "places.geojson"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(area)


def categories(path):
    features = json.loads(path.read_bytes())["features"]
    return [f["properties"]["category"] for f in features]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=FULLTAX / "vocabulary_level2.json")
    args = parser.parse_args()

    config = json.loads(CONFIG.read_text())
    roles = config["areas"]
    training = list(roles["training"])
    evaluation = list(roles["evaluation"])

    vocab = sorted({c for area in training for c in categories(places_path(area))} | {UNK})
    per_area = {}
    for role, areas in (("training", training), ("evaluation", evaluation)):
        for area in areas:
            cats = categories(places_path(area))
            unseen = sorted(set(cats) - set(vocab))
            per_area[area] = {"role": role, "n_poi": len(cats),
                              "unk_share": cats.count(UNK) / len(cats),
                              "n_distinct": len(set(cats)),
                              "n_unseen_categories": len(unseen),
                              "unseen_share": sum(cats.count(c) for c in unseen) / len(cats)}
    payload = {
        "version": "fulltax_level2_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rule": "sorted level-2 categories observed in TRAINING areas + UNK; "
                "evaluation areas never extend the vocabulary",
        "training_areas": training,
        "evaluation_areas": evaluation,
        "roles_source": str(CONFIG.relative_to(REPO)),
        "dim": len(vocab),
        "vocabulary": vocab,
        "per_area": per_area,
        "sources": {str(p.relative_to(REPO)): sha256(p.read_bytes()).hexdigest()
                    for p in map(places_path, sorted(per_area))},
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"vocabulary dim = {len(vocab)} (含 UNK)")
    for area, stats in per_area.items():
        print(f"{area:14s} role={stats['role']:10s} POI={stats['n_poi']:6d} "
              f"distinct={stats['n_distinct']:4d} UNK占比={stats['unk_share']:.1%} "
              f"未见类目数={stats['n_unseen_categories']} 未见POI占比={stats['unseen_share']:.1%}")
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
