"""Build full-taxonomy POI composition per block from the frozen raw snapshot."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pyproj import Transformer
from shapely import STRtree
from shapely.geometry import shape
from shapely.ops import transform

from streetview_common import ROOT, write_json

SNAPSHOT = ROOT / "data/raw/nyc/2026-11-09"
INPUTS = ROOT / "data/processed/nyc-2026-11-09-block-inputs"
TO_METRES = Transformer.from_crs(4326, 6538, always_xy=True).transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--areas", default="soho,hudson_yards,flushing")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data/processed/nyc-2026-11-09-composition")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    for area in args.areas.split(","):
        blocks = json.loads((INPUTS / area / "blocks.geojson").read_bytes())["features"]
        polygons = [transform(TO_METRES, shape(f["geometry"])) for f in blocks]
        keys = [f["properties"]["block_id"] for f in blocks]
        tree = STRtree(polygons)
        composition = {k: {} for k in keys}
        for item in json.loads((SNAPSHOT / f"{area}_places.geojson").read_bytes())["features"]:
            hierarchy = (item["properties"].get("taxonomy") or {}).get("hierarchy") or []
            if len(hierarchy) < 2 or not item["geometry"]:
                continue
            point = transform(TO_METRES, shape(item["geometry"]))
            hits = tree.query(point, predicate="covered_by")
            if len(hits) != 1:
                continue  # unmatched or multi-block: same rule as the frozen pipeline
            row = composition[keys[hits[0]]]
            row["/".join(hierarchy[:2])] = row.get("/".join(hierarchy[:2]), 0) + 1
        write_json(args.output / f"{area}_composition.json",
                   {k: {"total": sum(v.values()), "categories": v}
                    for k, v in composition.items()})
        print(f"{area}: {sum(sum(v.values()) for v in composition.values())} POIs over {len(keys)} blocks")
    write_json(args.output / "manifest.json", {
        "source": "full taxonomy, level-1/level-2, no category or confidence filter; "
                  "block assignment identical to the frozen pipeline (covered_by, unique hit)",
        "inputs_sha256": {a: {p.name: sha256(p.read_bytes()).hexdigest()
                              for p in (SNAPSHOT / f"{a}_places.geojson", INPUTS / a / "blocks.geojson")}
                          for a in args.areas.split(",")}})


if __name__ == "__main__":
    main()
