"""Build a local, read-only demo from frozen PACE artifacts.

Run from anywhere: .venv/bin/python demo/build.py
Images and original annotations stay in place. No training or labels enter ranking.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from streetview_evaluate import consensus_ratings, load_responses, rating_votes

SOURCE = ROOT / "outputs/soho_aoi_candidates_v1/preview_data.json"
DATASET = ROOT / "data/annotations/nyc_streetview_v1"
OUTPUT = ROOT / "outputs/pace_demo/data.json"
CATEGORIES = {
    "shopping": "购物零售", "food_and_drink": "餐饮咖啡",
    "arts_and_entertainment": "艺术娱乐", "cultural_and_historic": "文化历史",
    "lifestyle_services": "生活服务", "services_and_business": "商业服务",
    "health_care": "医疗健康", "education": "教育", "sports_and_recreation": "运动休闲",
    "community_and_government": "社区公共", "travel_and_transportation": "交通",
    "lodging": "住宿", "geographic_entities": "地理实体",
}


def read(path):
    return json.loads(path.read_text())


def build():
    source = read(SOURCE)
    # Same pure-walking proxy as experiments/e4_connected_candidates.py:
    # sum of attached walk-segment lengths / 4.5 km/h. This is not a route ETA.
    walk = Counter()
    for f in read(ROOT / "data/processed/nyc-2026-11-09-block-inputs/soho/walk.geojson")["features"]:
        walk[f["properties"]["block_id"]] += f["properties"]["length_m"]
    categories = defaultdict(Counter)
    for p in source["pois"]:
        categories[p["block"]][p["category"].split("/")[0]] += 1
    responses = load_responses(DATASET)
    consensus = consensus_ratings(responses)
    votes = rating_votes(responses, include_unsure=True)
    questions = read(DATASET / "ratings.json")
    options = {q["field"]: {o["key"]: o["label"] for o in q["options"]} for q in questions}
    manifest = read(DATASET / "manifest.json")
    blocks = []
    for f in source["blocks"]:
        key = f["properties"]["block_id"]
        photos = []
        for photo in manifest["blocks"].get("soho", {}).get(key, []):
            if (DATASET / "images/soho" / key / photo["file"]).is_file():
                photos.append({k: photo.get(k) for k in ("file", "date", "heading", "lat", "lon", "credit")})
        labels = {}
        for field in ("frontage", "door_density", "continuity", "stroll"):
            value = consensus.get(field, {}).get(("soho", key))
            field_votes = votes.get(("soho", key, field), {})
            labels[field] = {"consensus": value, "text": options[field].get(value),
                             "votes": {p: options[field].get(v, v) for p, v in field_votes.items()}}
        blocks.append({"id": key, "geometry": f["geometry"], "photos": photos,
                       "labels": labels, "categories": dict(categories[key])})
    candidates = []
    for c in source["candidates"]:
        counts = Counter()
        for key in c["blocks"]:
            counts.update(categories[key])
        length = sum(walk[key] for key in c["blocks"])
        candidates.append({"id": c["id"], "blocks": c["blocks"], "location": c["location"],
                           "geometry": c["geometry"], "conductance": c["conductance"],
                           "walk_m": length, "minutes": length / 75,
                           "categories": dict(counts), "poi_count": sum(counts.values()),
                           "area_m2": c["area_m2"], "internal_streets": c["internal_streets"]})
    fields = {field: sum(b["labels"][field]["consensus"] is not None for b in blocks)
              for field in options}
    return {"area": "soho", "run_id": source["run_id"], "blocks": blocks,
            "streets": source["streets"], "pois": source["pois"], "candidates": candidates,
            "category_names": CATEGORIES,
            "stats": {"blocks": len(blocks), "candidates": len(candidates),
                      "pois": len(source["pois"]), "photos": sum(len(b["photos"]) for b in blocks),
                      "consensus_blocks": fields,
                      "original_questions_soho": sum(q["area"] == "soho" and "repeat_of" not in q for q in questions)},
            "provenance": {"candidate_source": str(SOURCE.relative_to(ROOT)),
                           "candidate_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                           "speed_kmh": 4.5,
                           "time_rule": "sum(block-attached walk segment lengths) / 75 metres per minute",
                           "ranking": "Frozen conductance ascending; optional category share descending. No human labels.",
                           "imagery": "Existing block-associated imagery; visibility of a specific street is unverified.",
                           "labels": "Original questions only; 001/002 agree on a non-X value. Others shown without consensus."}}


if __name__ == "__main__":
    data = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"Built {OUTPUT}: {data['stats']}")
