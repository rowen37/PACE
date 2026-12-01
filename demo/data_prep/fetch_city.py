"""Fetch public Manhattan boundary and aggregate public Place Pulse observations.

Only image IDs, coordinates and aggregate human comparison counts are retained.
The source CSV's lat/long column names are reversed; coordinate ranges verify it.
"""
from collections import defaultdict
from datetime import datetime, timezone
import csv
import io
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/raw/manhattan-demo"
BOUNDARY = "https://data.cityofnewyork.us/resource/gthc-hcne.geojson"
VOTES = "https://ndownloader.figshare.com/files/21739137"


def coordinates(row, side):
    a, b = float(row['long_' + side]), float(row['lat_' + side])
    if -74.06 < a < -73.90 and 40.67 < b < 40.90:
        return a, b
    if -74.06 < b < -73.90 and 40.67 < a < 40.90:
        return b, a
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "boroughs.geojson").exists():
        response = requests.get(BOUNDARY, timeout=45)
        response.raise_for_status()
        data = response.json()
        assert any(f.get('geometry') for f in data['features'])
        (OUT / "boroughs.geojson").write_text(json.dumps(data))
        print("Downloaded borough boundary", flush=True)
    if (OUT / "placepulse_points.json").exists():
        print("Place Pulse aggregation already exists; preserved")
        return
    counts = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    points = {}
    with requests.get(VOTES, stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        response.raw.auto_close = False
        reader = csv.DictReader(io.TextIOWrapper(response.raw, encoding='utf-8-sig'))
        for i, row in enumerate(reader, 1):
            field = row['study_question']
            for side in ('left', 'right'):
                try:
                    coords = coordinates(row, side)
                except (ValueError, TypeError):
                    continue
                if coords is None or row['choice'] not in ('left', 'right', 'equal'):
                    continue
                # place_id_* denotes the city, while left/right are image IDs.
                key = row[side]
                points[key] = coords
                value = .5 if row['choice'] == 'equal' else float(row['choice'] == side)
                counts[key][field][0] += value
                counts[key][field][1] += 1
            if i % 250000 == 0:
                print(f"Read {i:,} votes; retained {len(points):,} NYC-area locations", flush=True)
    payload = {'source': VOTES, 'doi': '10.6084/m9.figshare.11859993.v1',
               'retrieved_at': datetime.now(timezone.utc).isoformat(),
               'score_definition': 'human pairwise wins + 0.5 ties, divided by comparisons; not TrueSkill or an absolute rating',
               'coordinate_rule': 'range-verified lon/lat; source long_* actually carries latitude for NYC',
               'source_rows': i,
               'points': [{'id': key, 'coords': list(coords), 'attributes': dict(counts[key])} for key, coords in points.items()]}
    (OUT / "placepulse_points.json").write_text(json.dumps(payload, separators=(',', ':')))
    print(f"Saved {len(points):,} locations from {i:,} original human votes", flush=True)


if __name__ == '__main__':
    main()
