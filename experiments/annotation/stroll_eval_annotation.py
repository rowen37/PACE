"""Stroll-only annotation round for the demo recommendation-quality benchmark.

Separate dataset (data/annotations/demo_stroll_eval_v1): new windows
(upper_west, east_village), one stroll question per imaged block, ~10% hidden
repeats. Reuses the frozen v1 instrument verbatim (question wording, options,
35 m meter-based sampling, GSV fetch protocol) without touching the v1
dataset. The old Manhattan stroll labels are copied in read-only fashion for
training; Flushing is excluded (not Manhattan).

Negative-control round (2026-11-30): the same tooling runs on the fidi window
(off-island Flushing is NOT used for the on-island negative example), writing
to the separate dataset directory demo_stroll_neg_v1 via --dataset and the
--areas flag, so the positive exam dataset is never regenerated or modified.
"""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import random

from streetview_common import ROOT, read_features, write_json
from streetview_points import SAMPLE_INTERVAL_M, DEDUPE_M, sample_block
from streetview_fetch import IMAGE_SIZE, FOV, PITCH, RADIUS_M, fetch_google
from streetview_stroll import FIELD, SPEC, UNSURE

DATASET = ROOT / "data/annotations/demo_stroll_eval_v1"
EVAL_AREAS = ("upper_west", "east_village")
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
OLD_DATASET = ROOT / "data/annotations/nyc_streetview_v1"
MANHATTAN_TRAIN_AREAS = ("soho", "hudson_yards", "nomad")  # flushing is not Manhattan
SEED = 20261130
IMAGES_PER_BLOCK = 4
MAX_POINTS = 8


def cmd_points(args):
    output = args.dataset / "points"
    output.mkdir(parents=True, exist_ok=True)
    summary = {"sample_interval_m": SAMPLE_INTERVAL_M, "dedupe_m": DEDUPE_M,
               "max_points_per_block": MAX_POINTS, "areas": {}}
    for area in args.eval_areas:
        blocks = read_features(INPUTS, area, "blocks")
        walk = read_features(INPUTS, area, "walk")
        per_block = {f["properties"]["block_id"]: [] for f in blocks}
        for f in walk:
            per_block[f["properties"]["block_id"]].append(__import__("shapely").geometry.shape(f["geometry"]))
        features, counts = [], {}
        for block_id, segments in per_block.items():
            points = sample_block(segments, MAX_POINTS)
            counts[block_id] = len(points)
            for i, p in enumerate(points):
                features.append({"type": "Feature",
                                 "geometry": {"type": "Point", "coordinates": [p["lon"], p["lat"]]},
                                 "properties": {"block_id": block_id, "point_index": i,
                                                "heading": round(p["heading"], 1)}})
        path = output / f"{area}_points.geojson"
        write_json(path, {"type": "FeatureCollection", "features": features})
        summary["areas"][area] = {"blocks": len(blocks),
                                  "blocks_with_points": sum(1 for c in counts.values() if c),
                                  "total_points": len(features),
                                  "points_sha256": sha256(path.read_bytes()).hexdigest()}
        print(f"{area}: {len(features)} points over {len(blocks)} blocks")
    write_json(args.dataset / "points_summary.json", summary)


def cmd_fetch(args):
    import os
    if args.provider == "demo":
        from streetview_fetch import fetch_demo
        points = {}
        for area in args.eval_areas:
            raw = json.loads((args.dataset / "points" / f"{area}_points.geojson").read_bytes())
            per_block = {}
            for f in raw["features"]:
                lon, lat = f["geometry"]["coordinates"]
                per_block.setdefault(f["properties"]["block_id"], []).append(
                    {"lon": lon, "lat": lat, "heading": f["properties"]["heading"]})
            points[area] = per_block
        images = fetch_demo(args.dataset, points, IMAGES_PER_BLOCK)
        write_json(args.dataset / "manifest.json", {"provider": "demo",
                                               "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                               "size": IMAGE_SIZE, "fov": FOV, "pitch": PITCH,
                                               "radius_m": RADIUS_M, "images_per_block": IMAGES_PER_BLOCK,
                                               "blocks": images})
        return
    key = os.environ.get("PACE_GSV_API_KEY")
    if not key:
        raise SystemExit("set PACE_GSV_API_KEY for the google provider")
    points = {}
    for area in args.eval_areas:
        raw = json.loads((args.dataset / "points" / f"{area}_points.geojson").read_bytes())
        per_block = {}
        for f in raw["features"]:
            lon, lat = f["geometry"]["coordinates"]
            per_block.setdefault(f["properties"]["block_id"], []).append(
                {"lon": lon, "lat": lat, "heading": f["properties"]["heading"]})
        points[area] = per_block
    images = fetch_google(args.dataset, points, IMAGES_PER_BLOCK, key)
    write_json(args.dataset / "manifest.json", {"provider": "google",
                                           "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                           "size": IMAGE_SIZE, "fov": FOV, "pitch": PITCH,
                                           "radius_m": RADIUS_M, "images_per_block": IMAGES_PER_BLOCK,
                                           "blocks": images})


def cmd_questions(args):
    manifest = json.loads((args.dataset / "manifest.json").read_bytes())
    blocks = [(area, block) for area in args.eval_areas for block in sorted(manifest["blocks"].get(area, {}))]
    rng = random.Random(SEED)
    questions = [{"question_id": f"r{i + 1:04d}", "kind": "rating",
                  "area": area, "block": block, "field": FIELD,
                  "question": SPEC["question"], "options": SPEC["options"] + [UNSURE],
                  "hint": SPEC["hint"]}
                 for i, (area, block) in enumerate(blocks)]
    repeat_count = max(1, math.ceil(len(questions) * args.repeat_fraction))
    for j, q in enumerate(rng.sample(questions, min(repeat_count, len(questions)))):
        questions.append({**q, "question_id": f"r{len(questions) + j + 1:04d}",
                          "repeat_of": q["question_id"]})
    rng.shuffle(questions)
    path = args.dataset / "ratings.json"
    if path.exists():
        raise SystemExit("ratings.json already exists; refusing to regenerate")
    write_json(path, questions)
    write_json(args.dataset / "stroll_protocol.json", {
        "seed": SEED, "field": FIELD, "spec": SPEC, "unsure": UNSURE,
        "areas": list(args.eval_areas), "blocks": len(blocks),
        "repeat_count": repeat_count, "repeat_fraction": args.repeat_fraction,
        "instrument": "identical wording/options to nyc_streetview_v1 stroll round",
        "counts": {"total": len(questions), "repeats": repeat_count},
        "ratings_sha256": sha256(path.read_bytes()).hexdigest()})
    print(f"{len(questions)} stroll questions over {len(blocks)} blocks "
          f"({repeat_count} hidden repeats)")


def cmd_copy_labels(args):
    """Read-only snapshot of the v1 Manhattan stroll answers for training use."""
    old_ratings = {q["question_id"]: q.get("repeat_of")
                   for q in json.loads((OLD_DATASET / "ratings.json").read_bytes())
                   if q.get("field") == FIELD}
    records, sources = [], {}
    for annotator in ("001", "002"):
        path = OLD_DATASET / "responses" / f"{annotator}.jsonl"
        sources[f"responses/{annotator}.jsonl"] = sha256(path.read_bytes()).hexdigest()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("field") != FIELD or row.get("area") not in MANHATTAN_TRAIN_AREAS:
                continue
            records.append({**row, "repeat_of": old_ratings.get(row["question_id"])})
    payload = {"purpose": "training labels for the demo recommendation-quality benchmark",
               "areas": list(MANHATTAN_TRAIN_AREAS),
               "exclusions": ["flushing: not Manhattan", "non-stroll fields", "X (unsure) answers kept as-is"],
               "copied_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "source_dataset": "nyc_streetview_v1", "source_sha256": sources,
               "records": records}
    write_json(args.dataset / "manhattan_stroll_labels_v1.json", payload)
    print(f"copied {len(records)} stroll answers over {len(MANHATTAN_TRAIN_AREAS)} areas")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("points", "fetch", "questions", "copy-labels"))
    parser.add_argument("--repeat-fraction", type=float, default=0.10)
    parser.add_argument("--provider", choices=("google", "demo"), default="google")
    parser.add_argument("--dataset", type=Path, default=DATASET,
                        help="annotation dataset directory (negative round: demo_stroll_neg_v1)")
    parser.add_argument("--areas", nargs="+", default=list(EVAL_AREAS),
                        help="window keys to process (negative round: fidi)")
    args = parser.parse_args()
    args.dataset = args.dataset
    args.eval_areas = tuple(args.areas)
    {"points": cmd_points, "fetch": cmd_fetch,
     "questions": cmd_questions, "copy-labels": cmd_copy_labels}[args.command](args)


if __name__ == "__main__":
    main()
