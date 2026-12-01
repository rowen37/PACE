"""Prepare all-Manhattan walking graph, OSM context and building geometry.

Uses the existing citywide NYCWalks snapshot and a read-only OSM PBF from
the neighbouring OpenCity project. Never edits either research snapshot.
"""
from collections import defaultdict, Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, '/private/tmp/pace_manhattan_deps')
import osmium
import networkx as nx
import numpy as np
import orjson
from pyproj import Transformer
import shapely
from shapely.geometry import shape, Point, LineString, Polygon, mapping
from shapely.ops import transform
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/pace_manhattan'
RAW = ROOT / 'data/raw/manhattan-demo'
PBF = ROOT.parent / 'OpenCity/data/23_osm_extract/new_york_city-latest.osm.pbf'
WALK = ROOT / 'data/raw/nyc/2026-11-09/nycwalks.geojson'
TO_M = Transformer.from_crs(4326, 6538, always_xy=True).transform
TO_LL = Transformer.from_crs(6538, 4326, always_xy=True).transform
THEMES = ['coffee', 'food', 'shopping', 'art', 'books', 'green']


def theme_for(tags):
    amenity, shop, tourism = tags.get('amenity',''), tags.get('shop',''), tags.get('tourism','')
    result = []
    if amenity in ('cafe','ice_cream') or shop in ('coffee','tea'): result.append('coffee')
    if amenity in ('restaurant','fast_food','food_court','bar','pub','cafe','bakery','ice_cream') or shop in ('bakery','deli','pastry'): result.append('food')
    if shop and shop not in ('vacant','yes'): result.append('shopping')
    if tourism in ('gallery','museum','artwork') or amenity in ('arts_centre','theatre','cinema'): result.append('art')
    if shop in ('books','second_hand_books','comics') or amenity=='library': result.append('books')
    if tags.get('leisure') in ('park','garden','nature_reserve') or tourism=='viewpoint': result.append('green')
    return result


class Extract(osmium.SimpleHandler):
    def __init__(self, land):
        super().__init__(); self.land=land; self.pois=[]; self.buildings=[]; self.ways=0

    def add_poi(self, key, tags, lon, lat):
        themes=theme_for(tags)
        if themes and tags.get('name') and self.land.covers(Point(lon,lat)):
            self.pois.append({'id':key,'name':tags['name'],'coords':[lon,lat],
                              'xy':list(TO_M(lon,lat)), 'themes':themes,
                              'category':tags.get('shop') or tags.get('amenity') or tags.get('tourism') or tags.get('leisure'),
                              'source':'OpenStreetMap'})

    def node(self, n):
        if n.location.valid():
            lon,lat=n.location.lon,n.location.lat
            if -74.05<lon< -73.90 and 40.67<lat<40.90:
                self.add_poi('n'+str(n.id),dict(n.tags),lon,lat)

    def way(self,w):
        tags=dict(w.tags)
        if not tags.get('building') and not (theme_for(tags) and tags.get('name')):return
        try:
            coords=[(n.lon,n.lat) for n in w.nodes]
            if len(coords)<2:return
            lon,lat=coords[0]
            if not (-74.05<lon< -73.90 and 40.67<lat<40.90):return
            poly=Polygon(coords) if w.is_closed() and len(coords)>3 else LineString(coords)
            if not poly.is_valid:poly=shapely.make_valid(poly)
            centre=poly.representative_point()
            if not self.land.covers(centre):return
            self.add_poi('w'+str(w.id),tags,centre.x,centre.y)
            if tags.get('building') and poly.geom_type in ('Polygon','MultiPolygon'):
                metric=transform(TO_M,poly)
                self.buildings.append({'id':'w'+str(w.id),'geometry':mapping(metric.simplify(.15,preserve_topology=True)),
                                       'area_m2':metric.area})
        except (osmium.InvalidLocationError,ValueError):return


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    boroughs=orjson.loads((RAW/'boroughs.geojson').read_bytes())
    land=shape(next(f['geometry'] for f in boroughs['features'] if f['properties']['boroname']=='Manhattan'))
    metric_land=transform(TO_M,land)
    extract_path=OUT/'osm_context.json'
    if not extract_path.exists():
        print('Extracting named places and buildings from local OSM PBF…',flush=True)
        handler=Extract(land);handler.apply_file(str(PBF),locations=True,idx='flex_mem')
        extract_path.write_bytes(orjson.dumps({'pois':handler.pois,'buildings':handler.buildings}))
    context=orjson.loads(extract_path.read_bytes())
    # Identical named node/way duplicates are removed at the same map position.
    seen=set();pois=[]
    for p in context['pois']:
        key=(p['name'].casefold(),round(p['xy'][0]),round(p['xy'][1]))
        if key not in seen:seen.add(key);pois.append(p)
    buildings=context['buildings']
    source=orjson.loads(WALK.read_bytes())
    geometries=np.array([shape(f['geometry']) for f in source['features']],dtype=object)
    hits=shapely.intersects(geometries,metric_land)
    coords=[]; lengths=[]; source_ids=[]
    for i in np.flatnonzero(hits):
        geometry=geometries[i].intersection(metric_land)
        parts=[geometry] if geometry.geom_type=='LineString' else list(getattr(geometry,'geoms',[]))
        for line in parts:
            if line.geom_type=='LineString' and line.length>0:
                coords.append(list(line.coords));lengths.append(line.length);source_ids.append(source['features'][i].get('id',i))
    del geometries, source
    node_edges=defaultdict(list)
    for i,line in enumerate(coords):
        for p in (line[0],line[-1]):node_edges[tuple(round(v,3) for v in p)].append(i)
    graph=nx.Graph();graph.add_nodes_from(range(len(coords)))
    for group in node_edges.values():
        for j,a in enumerate(group):
            for b in group[j+1:]:graph.add_edge(a,b,weight=(lengths[a]+lengths[b])/2)
    # Keep every component, including islands. No invented water connections.
    components=sorted(nx.connected_components(graph),key=len,reverse=True)
    component_ids={node:i for i,group in enumerate(components) for node in group}
    lines=np.array([LineString(c) for c in coords],dtype=object)
    tree=shapely.STRtree(lines)
    for p in pois:
        p['edge']=int(tree.nearest(Point(p['xy'])))
        p['attachment_m']=float(lines[p['edge']].distance(Point(p['xy'])))
    features=np.zeros((len(coords),len(THEMES)+5),dtype=float)
    for p in pois:
        for theme in p['themes']:features[p['edge'],THEMES.index(theme)]+=1
    building_geom=np.array([shape(b['geometry']) for b in buildings],dtype=object)
    for i,b in enumerate(buildings):
        centroid=building_geom[i].representative_point();edge=int(tree.nearest(centroid));b['edge']=edge
        features[edge,len(THEMES)]+=1
        features[edge,len(THEMES)+1]+=b['area_m2']
    features[:,:len(THEMES)+2]=np.log1p(features[:,:len(THEMES)+2])
    features[:,-3]=np.log1p(lengths)
    features[:,-2]=np.log1p([graph.degree(i) for i in range(len(coords))])
    features[:,-1]=[float(np.arctan2(c[-1][1]-c[0][1],c[-1][0]-c[0][0])) for c in coords]
    edges=np.array(list(graph.edges()),dtype=np.int32)
    A=sparse.coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(coords),len(coords))).tocsr()
    A=A+sparse.eye(len(coords));degree=np.asarray(A.sum(1)).ravel();norm=sparse.diags(1/np.sqrt(degree));A=norm@A@norm
    sparse.save_npz(OUT/'adjacency.npz',A)
    np.savez_compressed(OUT/'graph_features.npz',x=features,edges=edges,lengths=lengths)
    payload={'version':'manhattan-walk-v2','built_at':datetime.now(timezone.utc).isoformat(),
             'land':mapping(metric_land.simplify(2,preserve_topology=True)),
             'segments':[{'id':i,'coords':[[round(x,2),round(y,2)] for x,y in c],
                          'length_m':round(lengths[i],3),'component':component_ids[i]} for i,c in enumerate(coords)],
             'pois':pois,'buildings':buildings,'themes':THEMES,
             'stats':{'walk_segments':len(coords),'components':len(components),'largest_component_segments':len(components[0]),
                      'pois':len(pois),'buildings':len(buildings),'theme_counts':dict(Counter(t for p in pois for t in p['themes']))},
             'sources':{'walk':str(WALK.relative_to(ROOT)),'osm':str(PBF),
                        'boundary':'https://data.cityofnewyork.us/resource/gthc-hcne.geojson',
                        'osm_sha256':hashlib.sha256(PBF.read_bytes()).hexdigest(),
                        'walk_sha256':hashlib.sha256(WALK.read_bytes()).hexdigest()},
             'assumptions':{'graph':'NYCWalks segments sharing original endpoints; undirected; no artificial gap snapping',
                            'buildings':'nearest-walk association; runtime first-row line-of-sight check; not verified entrances',
                            'pois':'named OSM places with declared theme tags; incomplete listings, no popularity or business-hours claim'}}
    (OUT/'city.json').write_bytes(orjson.dumps(payload))
    print('Built full Manhattan:',payload['stats'],flush=True)


if __name__=='__main__':build()
