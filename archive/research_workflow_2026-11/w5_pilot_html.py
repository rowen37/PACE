"""Offline W5 street-pair annotation, aligned with the street graph.

Build: .venv/bin/python experiments/w5_pilot_html.py --area soho --first 20
Serve/save: .venv/bin/python experiments/w5_pilot_server.py --port 8793

No model outputs or previous answers enter question selection. Original block
questions and annotations are separate; street_aoi_pair_v1 is a NEW schema.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

from pyproj import Transformer
from shapely.geometry import LineString, Point, shape
from shapely.ops import transform

REPO = Path(__file__).resolve().parents[1]
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
DATASET = REPO / "data/annotations/nyc_streetview_v1"
OUTPUT = REPO / "outputs/w5_pilot"
VERSION = "street_aoi_pair_v1"
VALUES = ("merge", "separate", "both_reasonable", "insufficient_evidence")
AREAS = ("soho", "nomad", "hudson_yards", "flushing")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_payload(area="soho", first=20, seed=20261118):
    """Uniform seeded sample of original graph edges, without model filtering.

    Coordinates in the UI use local EPSG:6538 metres (y inverted for SVG).
    Existing photos are explicitly *nearby evidence*, never verified views
    of a specific street/interface. Camera position, heading and distance
    are displayed so the annotator can reject misleading evidence.
    """
    source = UNITS / area
    geo_path, graph_path = source / "streets.geojson", source / "street_graph.json"
    features = json.loads(geo_path.read_text())["features"]
    graph = json.loads(graph_path.read_text())
    project = Transformer.from_crs(4326, 6538, always_xy=True).transform
    lines = {f["properties"]["street_id"]: transform(project, shape(f["geometry"]))
             for f in features}
    x0 = min(line.bounds[0] for line in lines.values())
    y0 = min(line.bounds[1] for line in lines.values())

    def xy(x, y):
        return [round(x - x0, 2), round(-(y - y0), 2)]

    def coords(line):
        return [xy(x, y) for x, y in line.coords]

    streets = [{"id": f["properties"]["street_id"], "name": f["properties"]["name"],
                "coords": coords(lines[f["properties"]["street_id"]]),
                "length_m": f["properties"]["length_m"]} for f in features]
    lookup = {s["id"]: s for s in streets}
    cameras = []
    points_path = DATASET / "points" / f"{area}_points.geojson"
    for f in json.loads(points_path.read_text())["features"]:
        p = f["properties"]
        relative = Path("data/annotations/nyc_streetview_v1/images") / area / p["block_id"] / f"{int(p['point_index'])}.jpg"
        if (REPO / relative).is_file():
            point = transform(project, shape(f["geometry"]))
            cameras.append({"id": f"{p['block_id']}/{p['point_index']}",
                            "src": "../../" + relative.as_posix(),
                            "xy": xy(point.x, point.y), "heading": p.get("heading"),
                            "point": point})
    edges = sorted({tuple(sorted(e)) for e in graph["edges"]})
    if any(a not in lines or b not in lines or a == b for a, b in edges):
        raise ValueError("Graph edge has unknown/duplicate street")
    random.Random(seed).shuffle(edges)
    selected = edges[:first] if first else edges
    questions = []
    for a, b in selected:
        # The graph is built on shared endpoint node IDs. Verify that this
        # exported geometry has a common endpoint; never invent an interface.
        ends_a = {tuple(lines[a].coords[0]), tuple(lines[a].coords[-1])}
        ends_b = {tuple(lines[b].coords[0]), tuple(lines[b].coords[-1])}
        shared = sorted(ends_a & ends_b)
        if not shared:
            raise ValueError(f"Graph/geometry disagree at {a}, {b}")
        junction = Point(shared[0])
        photos = []
        used = set()
        for street_id in (a, b):
            line = lines[street_id]
            for target_name, target in (("连接点附近", junction), ("路段中部附近", line.interpolate(.5, normalized=True))):
                available = [p for p in cameras if p["id"] not in used]
                if not available:
                    continue
                camera = min(available, key=lambda p: (p["point"].distance(target), p["id"]))
                used.add(camera["id"])
                photos.append({k: v for k, v in camera.items() if k != "point"} | {
                    "street_id": street_id, "target": target_name,
                    "target_distance_m": round(camera["point"].distance(target), 1),
                    "street_distance_m": round(camera["point"].distance(line), 1)})
        questions.append({"id": f"{area}:{a}:{b}", "area": area, "street_ids": [a, b],
                          "junction": xy(junction.x, junction.y), "photos": photos})
    places_path = (REPO / "data/processed/nyc-full-taxonomy-nomad-2026-11-16/nomad/places.geojson"
                   if area == "nomad" else REPO / "data/processed/nyc-full-taxonomy" / area / "places.geojson")
    pois = []
    for f in json.loads(places_path.read_text())["features"]:
        p = transform(project, shape(f["geometry"]))
        pois.append({"xy": xy(p.x, p.y), "category": f["properties"].get("category", "未知")})
    block_path = REPO / "data/processed/nyc-2026-11-09-block-inputs" / area / "blocks.geojson"
    blocks = []
    for f in json.loads(block_path.read_text())["features"]:
        geom = transform(project, shape(f["geometry"]))
        polygons = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        blocks.extend([coords(p.exterior) for p in polygons])
    protocol = {"version": VERSION, "area": area, "sampling": "uniform_without_replacement_graph_edges",
                "seed": seed, "requested_count": first, "graph_edge_count": len(edges),
                "input_hashes": {str(p.relative_to(REPO)): digest(p)
                                 for p in (geo_path, graph_path, points_path, places_path, block_path)},
                "question_ids": [q["id"] for q in questions],
                "scope": "single_annotator_development_pilot; not a held-out benchmark",
                "positive": "merge = same AOI; boundary target is 0",
                "negative": "separate = different AOI; boundary target is 1",
                "abstentions": ["both_reasonable", "insufficient_evidence"],
                "photo_rule": "nearest unused camera to junction / street midpoint; visibility unverified"}
    dataset_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    return {"dataset_id": dataset_id, "protocol": protocol, "area": area, "version": VERSION,
            "streets": streets, "blocks": blocks, "pois": pois, "questions": questions,
            "street_count": len(lookup)}


def render(payload):
    template = (REPO / "experiments/w5_pilot.html").read_text()
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    return template.replace("__PAYLOAD__", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--area", choices=AREAS, default="soho")
    parser.add_argument("--first", type=int, default=20, help="0 = all original graph edges")
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.first < 0:
        parser.error("--first must be nonnegative")
    payload = build_payload(args.area, args.first, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = f"{args.area}_pilot{args.first or 'all'}"
    path = args.output / f"{stem}.html"
    # Fail closed rather than silently changing an already annotated task.
    manifest = args.output / f"{stem}.manifest.json"
    if manifest.exists() and json.loads(manifest.read_text())["dataset_id"] != payload["dataset_id"]:
        raise ValueError("Existing task differs; use a new --output directory")
    path.write_text(render(payload))
    manifest.write_text(json.dumps({"dataset_id": payload["dataset_id"], **payload["protocol"]}, ensure_ascii=False, indent=2))
    print(f"written: {path} ({len(payload['questions'])} street pairs; {payload['dataset_id']})")


if __name__ == "__main__":
    main()
