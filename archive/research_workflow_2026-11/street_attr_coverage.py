"""Coverage check: join NYC official street attributes to stroll units.

Raw sources (fetched into data/raw/nyc-street-attrs-2026-11-18/):
  NYC_street_segment.csv   Zenodo 10628028, multi-scalar street segments
                           (LION-based: width/sidewalk/H-W/lanes/AADT/
                           ped volume/tree cover, WKT geometry)
  speed_limits_{mn,fl}.geojson  NYC Open Data 5mad-ntua (VZV Speed Limits)
  barnes_dance_*.geojson        NYC Open Data 8kuj-2n3u
  accessible_signals_*.geojson  NYC Open Data de3m-c5p4

Join rule: nearest (argmin distance in EPSG:6538), no cutoff; ties -> first.
Reported: per-area share of streets with a non-empty value per attribute,
against the pre-set 80% bar, plus median join distance as a sanity check.
"""

import csv
import json
import sys
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

import numpy as np
from shapely import STRtree
from shapely import wkt as wkt_mod
from shapely.geometry import LineString, shape
from shapely.ops import transform

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import street_unit_graph as sug

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/raw/nyc-street-attrs-2026-11-18"
UNITS = REPO / "data/processed/nyc-street-units-2026-11-18"
AREAS = {"soho": "mn", "nomad": "mn", "hudson_yards": "mn", "flushing": "fl"}
ATTRS = ["st_width", "sidewalk_width", "height_width_ratio", "number_lane",
         "trafdir", "AADT_all", "number_ped", "tree_coverage"]
BAR = 0.80


def load_lion(window):
    west, south, east, north = window
    rows = []
    with open(RAW / "NYC_street_segment.csv") as handle:
        for row in csv.DictReader(handle):
            geom = wkt_mod.loads(row["WKT"])
            if geom.is_empty:
                continue
            minx, miny, maxx, maxy = geom.bounds
            if maxx < west or minx > east or maxy < south or miny > north:
                continue
            rows.append((geom, row))
    return rows


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    output = REPO / f"outputs/street_attr_coverage_{stamp}"
    output.mkdir(parents=True)

    config = json.loads((REPO / "configs/areas.json").read_text())
    lion_cache = {}
    tag_union = {}
    for area, tag in AREAS.items():
        west, south, east, north = config[area]["bounds"]
        box_ = tag_union.get(tag)
        tag_union[tag] = [min(box_[0], west), min(box_[1], south),
                          max(box_[2], east), max(box_[3], north)] if box_ \
            else [west, south, east, north]
    report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "join_rule": "nearest argmin, EPSG:6538, no cutoff",
              "bar": BAR, "areas": {}}

    def points_or_lines(name, tag):
        path = RAW / f"{name}_{tag}.geojson"
        if not path.exists():
            return []
        return [shape(f["geometry"]) for f in json.loads(path.read_text())["features"]]

    for area, tag in AREAS.items():
        feats = json.loads((UNITS / area / "streets.geojson").read_text())["features"]
        lines = np.array([transform(sug.pbi.TO_METRES,
                                    LineString(f["geometry"]["coordinates"]))
                          for f in feats], dtype=object)

        if tag not in lion_cache:
            raw = load_lion(tag_union[tag])
            lion_cache[tag] = (
                np.array([transform(sug.pbi.TO_METRES, geom) for geom, _ in raw], dtype=object),
                [row for _, row in raw])
        lion, rows = lion_cache[tag]
        tree = STRtree(lion)
        matched, distances, values = 0, [], {a: 0 for a in ATTRS}
        speed_hits, signal_hits = 0, 0
        speed = [transform(sug.pbi.TO_METRES, shape(f["geometry"]))
                 for f in json.loads((RAW / f"speed_limits_{tag}.geojson").read_text())["features"]]
        signals = [transform(sug.pbi.TO_METRES, g)
                   for g in points_or_lines("barnes_dance", tag) + points_or_lines("accessible_signals", tag)]
        speed_n, signal_n = 0, 0
        for line in lines:
            idx = tree.query_nearest(line, return_distance=True)
            index, distance = int(idx[0][0]), float(idx[1][0])
            distances.append(distance)
            row = rows[index]
            if distance is not None:
                matched += 1
                for attr in ATTRS:
                    value = row.get(attr)
                    if value not in (None, "", "None"):
                        values[attr] += 1
            nearest_speed = min((line.distance(s) for s in speed), default=None)
            if nearest_speed is not None and line.length > 0:
                speed_n += 1
                if nearest_speed <= 30.0:  # declared measurement window: same-street match
                    speed_hits += 1
            if signals:
                d = min(line.distance(g) for g in signals)
                signal_n += 1
                if d <= 30.0:
                    signal_hits += 1
        n = len(feats)
        report["areas"][area] = {
            "n_streets": n,
            "lion_join": {"matched": matched, "median_distance_m": float(np.median(distances)),
                          "p90_distance_m": float(np.percentile(distances, 90))},
            "attr_coverage": {a: round(values[a] / n, 3) for a in ATTRS},
            "speed_limit_within30m": round(speed_hits / n, 3),
            "ped_priority_device_within30m": round(signal_hits / n, 3),
        }
        print(area, json.dumps(report["areas"][area], ensure_ascii=False))

    manifest = {"retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "sources": {
                    "NYC_street_segment.csv": "Zenodo 10628028 (NYC Multi-scalar Street Segment Data)",
                    "speed_limits": "NYC Open Data 5mad-ntua VZV Speed Limits",
                    "barnes_dance": "NYC Open Data 8kuj-2n3u",
                    "accessible_signals": "NYC Open Data de3m-c5p4"},
                "hashes": {p.name: sha256(p.read_bytes()).hexdigest()
                           for p in sorted(RAW.iterdir()) if p.is_file()}}
    (RAW / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (output / "coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"written: {output}")


if __name__ == "__main__":
    main()
