"""Generate places.geojson with ALL Overture categories (no commercial filter)."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import transform

from streetview_common import DATA_AREAS, ROOT, write_json

SNAPSHOT = ROOT / "data/raw/nyc/2026-11-09"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
TO_METRES = Transformer.from_crs(4326, 6538, always_xy=True).transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/nyc-full-taxonomy")
    parser.add_argument("--only", choices=DATA_AREAS, help="prepare one area into a new output directory")
    args = parser.parse_args()
    output = args.output
    areas = (args.only,) if args.only else DATA_AREAS
    output.mkdir(parents=True, exist_ok=False)
    for area in areas:
        blocks = json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]
        polygons = [transform(TO_METRES, shape(f["geometry"])) for f in blocks]
        keys = [f["properties"]["block_id"] for f in blocks]
        tree = STRtree(polygons)
        places = []
        for item in json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]:
            hierarchy = (item["properties"].get("taxonomy") or {}).get("hierarchy") or []
            if len(hierarchy) < 2 or not item["geometry"]:
                continue
            point = transform(TO_METRES, shape(item["geometry"]))
            hits = tree.query(point, predicate="covered_by")
            if len(hits) != 1:
                continue
            places.append({
                "type": "Feature",
                "geometry": item["geometry"],
                "properties": {
                    "place_id": item["id"],
                    "block_id": keys[hits[0]],
                    "category": "/".join(hierarchy[:2]),
                    "confidence": item["properties"].get("confidence"),
                },
            })
        folder = output / area
        folder.mkdir()
        write_json(folder / "places.geojson", {"type": "FeatureCollection", "features": places})
        print(f"{area}: {len(places)} POIs (all categories)")
    # symlink unchanged files
    import shutil
    for area in areas:
        for name in ("blocks.geojson", "buildings.geojson", "walk.geojson", "adjacency.json"):
            src = INPUTS / area / name
            dst = output / area / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src.resolve())
    write_json(output / "manifest.json", {
        "note": "all Overture categories, level-2 hierarchy; no commercial/confidence filter; "
                "block assignment rule identical to frozen pipeline",
        "source_sha256": {a: sha256((SNAPSHOT / f"{a}_places.geojson").read_bytes()).hexdigest()
                          for a in areas}})


if __name__ == "__main__":
    main()
