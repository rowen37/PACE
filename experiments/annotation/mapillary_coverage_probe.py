"""Probe Mapillary pano coverage for the demo stroll-eval windows.

Read-only: queries the Mapillary graph API for panorama images near each
sampled camera point, reports per-area/per-block coverage, and writes a
coverage report (no images downloaded, nothing in the v1 dataset touched).
"""

import argparse
import json
import math
import time
import urllib.parse
import urllib.request
from collections import defaultdict

from streetview_common import ROOT
from streetview_points import DEDUPE_M

DATASET = ROOT / "data/annotations/demo_stroll_eval_v1"
EVAL_AREAS = ("upper_west", "east_village")
SNAP_M = 30.0
TO_METRES_CACHE = {}


def request(url, token, retries=3):
    headers = {"Authorization": f"OAuth {token}"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as response:
                return json.loads(response.read())
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 * (attempt + 1))


def metres(lon, lat):
    from pyproj import Transformer
    if "t" not in TO_METRES_CACHE:
        TO_METRES_CACHE["t"] = Transformer.from_crs(4326, 6538, always_xy=True).transform
    return TO_METRES_CACHE["t"](lon, lat)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token", required=True)
    parser.add_argument("--snap-m", type=float, default=SNAP_M)
    parser.add_argument("--out", default=str(DATASET / "mapillary_coverage.json"))
    parser.add_argument("--include-non-pano", action="store_true",
                        help="count ordinary sequence photos instead of panos only")
    parser.add_argument("--min-year", type=int, default=0,
                        help="keep only photos captured in this year or later")
    args = parser.parse_args()
    pano_filter = "false" if args.include_non_pano else "true"

    report = {"snap_m": args.snap_m, "areas": {}}
    for area in EVAL_AREAS:
        raw = json.loads((DATASET / "points" / f"{area}_points.geojson").read_bytes())
        per_block = defaultdict(list)
        for f in raw["features"]:
            lon, lat = f["geometry"]["coordinates"]
            per_block[f["properties"]["block_id"]].append(
                {"lon": lon, "lat": lat, "heading": f["properties"]["heading"]})
        all_lon = [p["lon"] for c in per_block.values() for p in c]
        all_lat = [p["lat"] for c in per_block.values() for p in c]
        pad = 0.002
        # bbox split into a grid of tiles to stay under the API result limit
        tiles = []
        lon_step = 0.01
        lat_step = 0.006
        west, south = min(all_lon) - pad, min(all_lat) - pad
        east, north = max(all_lon) + pad, max(all_lat) + pad
        lon = west
        while lon < east:
            lat = south
            while lat < north:
                tiles.append((lon, lat, min(lon + lon_step, east), min(lat + lat_step, north)))
                lat += lat_step
            lon += lon_step
        photos = {}
        for i, (w, s, e, n) in enumerate(tiles):
            query = urllib.parse.urlencode({"bbox": f"{w},{s},{e},{n}", "is_pano": pano_filter,
                                            "fields": "id,geometry,compass_angle,captured_at,is_pano"})
            rows = request(f"https://graph.mapillary.com/images?{query}", args.token).get("data", [])
            for r in rows:
                year = time.gmtime(r.get("captured_at", 0) / 1000).tm_year
                if year < args.min_year:
                    continue
                lon_, lat_ = r["geometry"]["coordinates"]
                photos[r["id"]] = (lon_, lat_, r.get("compass_angle") or 0.0,
                                   time.strftime("%Y-%m", time.gmtime(r.get("captured_at", 0) / 1000)))
            print(f"{area} tile {i + 1}/{len(tiles)}: cumulative {len(photos)} panos", flush=True)
        block_rows = {}
        covered_blocks = 0
        for block, candidates in sorted(per_block.items()):
            hit_counts = []
            for p in candidates:
                px, py = metres(p["lon"], p["lat"])
                near = None
                best = args.snap_m
                for pid, (qlon, qlat, heading, date) in photos.items():
                    qx, qy = metres(qlon, qlat)
                    d = math.hypot(qx - px, qy - py)
                    if d <= best:
                        best = d
                        near = pid
                hit_counts.append(1 if near else 0)
            covered = sum(hit_counts)
            if covered:
                covered_blocks += 1
            block_rows[block] = {"camera_points": len(candidates), "points_with_pano": covered}
        dates = sorted({p[3] for p in photos.values()})
        report["areas"][area] = {"panos_found": len(photos), "capture_dates": dates,
                                 "blocks_total": len(block_rows), "blocks_with_pano": covered_blocks,
                                 "blocks": block_rows}
        print(f"{area}: {len(photos)} panos, {covered_blocks}/{len(block_rows)} blocks covered", flush=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"report written to {args.out}")


if __name__ == "__main__":
    main()
