"""Add existing OSM cuisine tags to the prepared Manhattan POIs, without rebuilding geometry."""
from pathlib import Path
import sys
sys.path.insert(0, '/private/tmp/pace_manhattan_deps')
import osmium
import orjson
from cuisine import FILTERS, LABELS, names, tokens

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/pace_manhattan/area_data.json'
EXTRACT = ROOT / 'outputs/pace_manhattan/area_osm_extract_v2.json'
PBF = ROOT.parent / 'OpenCity/data/23_osm_extract/new_york_city-latest.osm.pbf'


class CuisineReader(osmium.SimpleHandler):
    def __init__(self, target_ids):
        super().__init__()
        self.target_ids = target_ids
        self.tags = {}

    def collect(self, key, tags):
        if key in self.target_ids:
            self.tags[key] = {'cuisine': tags.get('cuisine') or '',
                              'website': tags.get('website') or tags.get('contact:website') or ''}

    def node(self, node):
        self.collect('n' + str(node.id), node.tags)

    def way(self, way):
        self.collect('w' + str(way.id), way.tags)


def enrich():
    data = orjson.loads(OUT.read_bytes())
    food = {p['id'] for p in data['pois'] if p['function'] == 'food'}
    reader = CuisineReader({p['id'] for p in data['pois']})
    reader.apply_file(str(PBF))
    found = 0
    for poi in data['pois']:
        tags=reader.tags.get(poi['id'], {})
        poi['website']=tags.get('website') or None
        if poi['id'] in food:
            raw=tags.get('cuisine','')
            poi['cuisine']=raw or None
            poi['cuisines']=tokens(raw)
            poi['cuisine_names']=names(raw)
            found+=bool(raw)
    data['cuisine_filter_names'] = {key: LABELS[key] for key in FILTERS}
    OUT.write_bytes(orjson.dumps(data))
    if EXTRACT.exists():
        extract = orjson.loads(EXTRACT.read_bytes())
        for poi in extract['pois']:
            tags=reader.tags.get(poi['id'], {})
            poi['website']=tags.get('website') or None
            if poi['id'] in food:
                raw = tags.get('cuisine','')
                poi['cuisine'] = raw or None
                poi['cuisines'] = tokens(raw)
                poi['cuisine_names'] = names(raw)
        EXTRACT.write_bytes(orjson.dumps(extract))
    print(f'Added OSM cuisine tags to {found}/{len(food)} food POIs')


if __name__ == '__main__':
    enrich()
