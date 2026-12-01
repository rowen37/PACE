"""Build street-unit (stroll unit) nodes, graph, and W1-P recipe features.

Unit = a named-street stretch between two intersections.  Streets are the
frozen OSM DIVIDERS ways (the same named street lines that polygonize the
blocks in prepare_block_inputs), split at nodes shared by two or more such
ways.  This replaces two earlier candidates, rejected on evidence:
per-walk-segment units (POI support collapses, street_face_pilot 2026-11-18)
and same-source-line pairing (those lines are 5-22 m street CROSSINGS, not
along-street faces; measured on frozen soho walk data).

Threshold-free rules throughout:
  POI -> nearest street segment (argmin perpendicular distance, no cap,
         ties -> lowest street id); category mapped through the frozen
         full-taxonomy level-2 vocabulary (training-fit + UNK, evaluation
         areas never extend it).
  Side = sign of the cross product between the segment's canonical
         direction (from the numerically smaller endpoint node id to the
         larger) and the POI offset at its projected point; n_left/n_right
         are kept as separate count scalars, never averaged away.
  Graph edge = two street segments sharing one intersection node.
  Scalers = training areas only (roles read from the benchmark config),
         population std (ddof=0), zero-variance columns -> 0 and recorded.

Features per street (W1-P street edition, all from pooled two-side counts):
  sqrt(category_share) over the 90-d vocabulary          (category group)
  log1p_n_poi, log1p(n_poi/length_m), entropy/log(vocab) (poi scalars)
  log1p(n_left), log1p(n_right), zero_poi indicator      (side structure)
  walk view columns: log1p_length, cos2t, sin2t, degree, log1p(walk_m/len)
Vector assembly follows the ACTUAL build_w1 implementation (concat category
group + standardized scalars + indicators, then one unit normalization for
the whole POI view) so numbers stay comparable with block-level W1-P.

Outputs -> data/processed/nyc-street-units-2026-11-18/<area>/
  streets.geojson   street nodes with every raw feature as properties
                    (blocks = adjacent block ids via nearest walk segment)
  street_graph.json {nodes, edges} (edges by shared intersection node)
  street_vectors.npz poi_view (unit-normalized), walk_columns, counts, ids
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
import orjson
import shapely
from shapely.geometry import LineString, shape
from shapely.ops import transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import prepare_block_inputs as pbi

REPO = Path(__file__).resolve().parents[1]
SNAPSHOT = REPO / "data/raw/nyc/2026-11-09"
FULLTAX = {area: REPO / "data/processed/nyc-full-taxonomy" / area / "places.geojson"
           for area in ("soho", "hudson_yards", "flushing")}
FULLTAX["nomad"] = REPO / "data/processed/nyc-full-taxonomy-nomad-2026-11-16/nomad/places.geojson"
VOCAB_PATH = REPO / "data/processed/nyc-full-taxonomy/vocabulary_level2.json"
CONFIG = REPO / "configs/workflow_benchmark_2026-11-16.json"
OUTPUT = REPO / "data/processed/nyc-street-units-2026-11-18"


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def named_street_ways(elements):
    """DIVIDERS ways under the same tag rules as block polygonization."""
    nodes = {e["id"]: e for e in elements if e["type"] == "node"}
    ways = []
    for way in elements:
        tags = way.get("tags", {})
        if (way["type"] != "way" or tags.get("highway") not in pbi.DIVIDERS or not tags.get("name")
                or tags.get("tunnel") not in {None, "no"} or tags.get("covered") == "yes"
                or tags.get("access") in {"private", "no"} or not all(n in nodes for n in way["nodes"])):
            continue
        ways.append(way)
    return nodes, ways


def split_into_streets(nodes, ways):
    """Cut every named way at nodes shared by >=2 such ways (and repeats)."""
    node_ways = defaultdict(list)
    for way in ways:
        for node in way["nodes"]:
            node_ways[node].append(way["id"])
    split_nodes = {n for n, owners in node_ways.items()
                   if len(owners) > 1 or len(set(owners)) < len(owners)}
    streets = []
    for way in sorted(ways, key=lambda w: w["id"]):
        run = [way["nodes"][0]]
        for node in way["nodes"][1:]:
            run.append(node)
            if node in split_nodes:
                if len(run) >= 2:
                    streets.append({"way_id": way["id"], "name": way["tags"]["name"],
                                    "node_a": run[0], "node_b": run[-1], "osm_nodes": run})
                run = [node]
    for index, street in enumerate(streets, 1):
        street["street_id"] = f"st{index:04d}"
    return streets, split_nodes


def street_geometry(street, nodes):
    return LineString([(nodes[n]["lon"], nodes[n]["lat"]) for n in street["osm_nodes"]])


def azimuth_2theta(line_metres):
    x1, y1 = line_metres.coords[0]
    x2, y2 = line_metres.coords[-1]
    return math.atan2(y2 - y1, x2 - x1) * 2


def canonical_direction(street):
    """From the numerically smaller endpoint node id to the larger."""
    reverse = street["node_a"] > street["node_b"]
    return reverse


def build_area(area, vocab):
    elements = orjson.loads((SNAPSHOT / f"{area}_osm.json").read_bytes())["elements"]
    nodes, ways = named_street_ways(elements)
    streets, split_nodes = split_into_streets(nodes, ways)

    lines_wgs = [street_geometry(s, nodes) for s in streets]
    lines_m = np.array([transform(pbi.TO_METRES, line) for line in lines_wgs], dtype=object)
    for street, line_wgs, line_m in zip(streets, lines_wgs, lines_m):
        street["length_m"] = float(line_m.length)
        street["theta2"] = azimuth_2theta(line_m)

    places = orjson.loads(FULLTAX[area].read_bytes())["features"]
    points = np.array([transform(pbi.TO_METRES, shape(f["geometry"])) for f in places], dtype=object)
    distances = shapely.distance(points[:, None], lines_m[None, :])
    nearest = distances.argmin(axis=1)  # ties -> lowest street index = smallest street_id

    index_of = {c: i for i, c in enumerate(vocab)}
    unk = index_of["UNK"]
    counts = np.zeros((len(streets), len(vocab)))
    sides = np.zeros((len(streets), 2), dtype=int)  # left, right
    snap = distances.min(axis=1)
    for ix, (poi, street_ix) in enumerate(zip(places, nearest)):
        counts[street_ix, index_of.get(poi["properties"]["category"], unk)] += 1
        # side: cross product of canonical direction x (poi - projection)
        line = lines_m[street_ix]
        coords = list(line.coords)
        start, end = ((coords[-1], coords[0]) if canonical_direction(streets[street_ix])
                      else (coords[0], coords[-1]))
        dx, dy = end[0] - start[0], end[1] - start[1]
        point = points[ix]
        foot = line.interpolate(line.project(point))
        cross = dx * (point.y - foot.y) - dy * (point.x - foot.x)
        sides[street_ix, 0 if cross > 0 else 1] += 1

    # graph edges: street segments sharing an intersection node
    at_node = defaultdict(set)
    for street in streets:
        at_node[street["node_a"]].add(street["street_id"])
        at_node[street["node_b"]].add(street["street_id"])
    edges = sorted({tuple(sorted(pair))
                    for members in at_node.values() if len(members) > 1
                    for pair in combinations_sorted(members)})

    # street -> blocks via nearest walk segment (frozen walk.geojson)
    walk = orjson.loads((REPO / "data/processed/nyc-2026-11-09-block-inputs" / area
                         / "walk.geojson").read_bytes())["features"]
    walk_lines = np.array([transform(pbi.TO_METRES, LineString(f["geometry"]["coordinates"]))
                           for f in walk], dtype=object)
    walk_blocks = [f["properties"]["block_id"] for f in walk]
    wd = shapely.distance(walk_lines[:, None], lines_m[None, :])
    street_blocks = defaultdict(set)
    for walk_ix, street_ix in enumerate(wd.argmin(axis=1)):
        street_blocks[streets[street_ix]["street_id"]].add(walk_blocks[walk_ix])

    degree = defaultdict(int)
    for a, b in edges:
        degree[a] += 1
        degree[b] += 1
    walk_attached = np.zeros(len(streets))
    for walk_ix, street_ix in enumerate(wd.argmin(axis=1)):
        walk_attached[street_ix] += walk_lines[walk_ix].length

    features = []
    for i, street in enumerate(streets):
        n = int(counts[i].sum())
        shares = counts[i] / n if n else counts[i]
        nz = shares[shares > 0]
        entropy = float(-(nz * np.log(nz)).sum()) if n else 0.0
        features.append({
            "street_id": street["street_id"], "way_id": street["way_id"], "name": street["name"],
            "length_m": round(street["length_m"], 2),
            "n_poi": n, "n_left": int(sides[i, 0]), "n_right": int(sides[i, 1]),
            "poi_per_m": n / street["length_m"] if street["length_m"] else 0.0,
            "entropy_over_logvocab": entropy / math.log(len(vocab)) if n else 0.0,
            "cos2t": math.cos(street["theta2"]), "sin2t": math.sin(street["theta2"]),
            "degree": degree.get(street["street_id"], 0),
            "walk_m_attached": round(float(walk_attached[i]), 2),
            "walk_m_per_street_m": float(walk_attached[i] / street["length_m"]) if street["length_m"] else 0.0,
            "blocks": sorted(street_blocks[street["street_id"]]),
        })

    geojson = {"type": "FeatureCollection", "features": [
        {"type": "Feature",
         "geometry": {"type": "LineString", "coordinates": list(line_wgs.coords)},
         "properties": {k: v for k, v in f.items() if k != "way_id"}}
        for f, line_wgs in zip(features, lines_wgs)]}
    has_poi = counts.sum(axis=1) > 0
    stats = {"area": area, "n_streets": len(streets), "n_edges": len(edges),
             "n_poi": len(places), "n_poi_snap_median_m": float(np.median(snap)),
             "n_poi_snap_p90_m": float(np.percentile(snap, 90)),
             "streets_with_poi": int(has_poi.sum()),
             "one_sided_streets": int((((sides[:, 0] == 0) ^ (sides[:, 1] == 0)) & has_poi).sum()),
             "n_split_nodes": len(split_nodes)}
    return {"features": features, "geojson": geojson,
            "edges": edges, "counts": counts, "stats": stats,
            "sides": sides, "snap": snap}


def combinations_sorted(members):
    members = sorted(members)
    for i in range(len(members)):
        for j in range(i + 1, len(members)):
            yield (members[i], members[j])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--areas", nargs="+",
                        default=["soho", "nomad", "hudson_yards", "flushing"])
    args = parser.parse_args()

    vocab = json.loads(VOCAB_PATH.read_text())["vocabulary"]
    config = json.loads(CONFIG.read_text())["areas"]
    training = list(config["training"])

    built = {area: build_area(area, vocab) for area in args.areas}

    # scalers on training areas' street rows: population std, ddof=0
    scalar_names = ["log_n", "log_per_m", "entropy_n", "log_left", "log_right"]
    rows = lambda b: np.column_stack([
        np.log1p(b["counts"].sum(axis=1)),
        np.log1p([f["poi_per_m"] for f in b["features"]]),
        [f["entropy_over_logvocab"] for f in b["features"]],
        np.log1p(b["sides"][:, 0]), np.log1p(b["sides"][:, 1])])

    train = np.vstack([rows(built[area]) for area in training if area in built])
    mean, std = train.mean(axis=0), train.std(axis=0)
    zero_var = [scalar_names[i] for i in range(len(scalar_names)) if std[i] == 0]
    std = np.where(std == 0, 1.0, std)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "vocab": str(VOCAB_PATH.relative_to(REPO)), "vocab_dim": len(vocab),
                "scaler_fit_areas": training, "scaler_mean": mean.tolist(),
                "scaler_std": std.tolist(), "zero_variance_columns": zero_var,
                "rules": "nearest-POI (no cap); side by cross-product sign; "
                         "edges by shared intersection node; scalers population std",
                "areas": {}}
    for area, built_area in built.items():
        folder = OUTPUT / area
        folder.mkdir(exist_ok=True)
        (folder / "streets.geojson").write_bytes(orjson.dumps(built_area["geojson"]))
        (folder / "street_graph.json").write_bytes(orjson.dumps(
            {"nodes": [f["street_id"] for f in built_area["features"]],
             "edges": built_area["edges"]}))
        counts, sides = built_area["counts"], built_area["sides"]
        n = counts.sum(axis=1)
        shares = np.divide(counts, np.where(n[:, None] > 0, n[:, None], 1))
        category = np.sqrt(shares)
        scalars = (rows(built_area) - mean) / std
        indicator = (n == 0)[:, None]
        poi_view = np.concatenate([category, scalars, indicator.astype(float)], axis=1)
        norms = np.linalg.norm(poi_view, axis=1, keepdims=True)
        poi_view = poi_view / np.where(norms > 0, norms, 1.0)
        walk_columns = np.column_stack([
            np.log1p([f["length_m"] for f in built_area["features"]]),
            [f["cos2t"] for f in built_area["features"]],
            [f["sin2t"] for f in built_area["features"]],
            [f["degree"] for f in built_area["features"]],
            np.log1p([f["walk_m_per_street_m"] for f in built_area["features"]])])
        np.savez(folder / "street_vectors.npz",
                 street_ids=np.array([f["street_id"] for f in built_area["features"]]),
                 poi_view=poi_view, walk_columns=walk_columns,
                 counts=counts, sides=sides)
        stats = built_area["stats"]
        stats["input_hashes"] = {
            "osm": digest(SNAPSHOT / f"{area}_osm.json"),
            "places": digest(FULLTAX[area])}
        manifest["areas"][area] = stats
        print(area, json.dumps(stats, ensure_ascii=False))
    (OUTPUT / "manifest.json").write_bytes(orjson.dumps(
        manifest, option=orjson.OPT_INDENT_2))
    print(f"written: {OUTPUT}")


if __name__ == "__main__":
    main()
