"""Generate the extended drawing extent for the SoHo AOI tool.

The frozen soho study window (configs/areas.json) keeps only street faces
fully interior to its box, so the drawing map shows a small core.  This
script builds a larger, drawing-only extent around the official 2020 NTA
"SoHo-Little Italy-Hudson Square" (MN0201, NYC DCP):

    data/processed/soho_full_draw/
        official_soho.geojson   official NTA polygon (display reference)
        blocks_ext.geojson      every interior face of the expanded window,
                                frozen 67 blocks keep their ids, new faces
                                get x### ids (drawing only, never scored)
        walk_ext.geojson        NYCWalks lines clipped to the window (display)
        provenance.json         sources, hashes, coverage stats

Reuses prepare_block_inputs.street_blocks so face definitions match the
frozen pipeline exactly.  Nothing here enters the frozen benchmark; the
scoring edges remain the 103 frozen walk adjacencies.
"""

import argparse
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path

from shapely import STRtree
from shapely.geometry import box, shape
from shapely.ops import transform

import prepare_block_inputs as pbi

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data/raw/nyc/soho_full_draw"
OUT = REPO / "data/processed/soho_full_draw"
FROZEN_BLOCKS = REPO / "data/processed/nyc-2026-11-09-block-inputs/soho/blocks.geojson"
NTA_LOCAL = REPO / "data/annotations/nyc_boundary_pilot"  # display only if present
BUFFER_DEG = 0.002  # ~170 m context ring beyond the official polygon


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nta-geojson", type=Path, default=RAW / "nyc_nta2020.geojson",
                        help="2020 NTA export containing MN0201")
    parser.add_argument("--osm", type=Path, default=RAW / "soho_full_osm.json")
    parser.add_argument("--buffer", type=float, default=BUFFER_DEG)
    args = parser.parse_args()

    nta = json.loads(args.nta_geojson.read_text())
    official = next(f for f in nta["features"]
                    if f["properties"].get("nta2020") == "MN0201")
    official_geom = shape(official["geometry"])
    west, south, east, north = official_geom.bounds
    bounds = [west - args.buffer, south - args.buffer, east + args.buffer, north + args.buffer]

    elements = json.loads(args.osm.read_text())["elements"]
    window = transform(pbi.TO_METRES, box(*bounds))
    blocks = pbi.street_blocks(elements, window)
    print(f"expanded window bounds={bounds}")
    print(f"interior faces: {len(blocks)}")

    frozen = json.loads(FROZEN_BLOCKS.read_text())["features"]
    frozen_geoms = [transform(pbi.TO_METRES, shape(f["geometry"])) for f in frozen]
    frozen_ids = [f["properties"]["block_id"] for f in frozen]
    tree = STRtree(frozen_geoms)

    ext_features, matched = [], 0
    for key, geom in sorted(blocks.items()):
        hit = None
        for i in tree.query(geom, predicate="intersects"):
            share = geom.intersection(frozen_geoms[i]).area / min(geom.area, frozen_geoms[i].area)
            if share > 0.5:
                hit = frozen_ids[i]
                break
        if hit:
            matched += 1
            continue  # frozen blocks are served from the frozen file, unchanged
        ext_features.append(pbi.feature(geom, block_id=f"x{len(ext_features) + 1:03d}",
                                        area_m2=round(geom.area, 1)))
    print(f"frozen blocks reproduced inside window: {matched}/{len(frozen_ids)}; new draw-only: {len(ext_features)}")

    nycwalks = json.loads((REPO / "data/raw/nyc/2026-11-09/nycwalks.geojson").read_text())
    walk_features = []
    for record in nycwalks["features"]:
        geom = shape(record["geometry"])
        if geom.intersects(window):
            walk_features.append(pbi.feature(geom.intersection(window),
                                             line_id=record.get("id")))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "official_soho.geojson").write_text(json.dumps(
        {"type": "FeatureCollection",
         "features": [{**official, "properties": {k: official["properties"][k] for k in
                                                  ("nta2020", "ntaname", "cdtaname", "boroname")}}]},
        ensure_ascii=False))
    (OUT / "blocks_ext.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": ext_features}))
    (OUT / "walk_ext.geojson").write_text(json.dumps(
        {"type": "FeatureCollection", "features": walk_features}))

    official_m = transform(pbi.TO_METRES, official_geom)
    covered = sum(g.intersection(official_m).area for g in frozen_geoms)
    provenance = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "official_nta": {"nta2020": "MN0201", "ntaname": official["properties"]["ntaname"],
                         "source": "NYC DCP 2020 NTAs via data.cityofnewyork.us geospatial 9nt8-h7nd"},
        "expanded_bounds": bounds, "buffer_deg": args.buffer,
        "faces_in_window": len(blocks), "frozen_matched": matched,
        "new_draw_only_blocks": len(ext_features),
        "walk_lines": len(walk_features),
        "official_area_km2": round(official_m.area / 1e6, 3),
        "frozen_coverage_of_official": round(covered / official_m.area, 3),
        "hashes": {name: digest(OUT / name) for name in
                   ("official_soho.geojson", "blocks_ext.geojson", "walk_ext.geojson")},
        "note": "draw-only extension; scoring stays on the 103 frozen adjacency edges",
    }
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2))
    print(json.dumps({k: provenance[k] for k in
                      ("new_draw_only_blocks", "frozen_matched", "walk_lines",
                       "official_area_km2", "frozen_coverage_of_official")}, indent=1))


if __name__ == "__main__":
    main()
