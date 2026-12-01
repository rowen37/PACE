"""Build street-bounded area cells and an offline OSM search/theme index.

Separate artifacts: existing walk graph, model and research data are unchanged.
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
sys.path.insert(0, '/private/tmp/pace_manhattan_deps')
import osmium
import numpy as np
import orjson
import shapely
from shapely.geometry import Point, LineString, Polygon, shape, mapping
from shapely.ops import transform, unary_union, polygonize
from pyproj import Transformer
from cuisine import FILTERS, LABELS, names, tokens

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/pace_manhattan'
PBF=ROOT.parent/'OpenCity/data/23_osm_extract/new_york_city-latest.osm.pbf'
PROJECT=Transformer.from_crs(4326,6538,always_xy=True).transform
THEME_NAMES={'coffee':'咖啡','food':'美食','shopping':'购物','art':'艺术','books':'书店','green':'公园绿地',
             'museum':'博物馆','heritage':'历史建筑','market':'市集','dessert':'甜品','bars':'酒吧',
             'vintage':'唱片／二手','viewpoint':'观景','street_art':'街头艺术'}
FUNCTION_NAMES={'coffee':'咖啡','food':'美食','shopping':'购物','art':'艺术文化','books':'书店唱片',
                'green':'绿地休闲','nightlife':'夜间社交','heritage':'历史人文','market':'市集'}


def categories(t):
    a,s,v,l,h=(t.get(k,'') for k in ['amenity','shop','tourism','leisure','historic'])
    tags=[]
    if a in ('cafe','ice_cream') or s in ('coffee','tea'):tags.append('coffee')
    if a in ('restaurant','fast_food','food_court','bar','pub','cafe','bakery','ice_cream') or s in ('bakery','deli','pastry'):tags.append('food')
    if s and s not in ('vacant','yes'):tags.append('shopping')
    if v in ('gallery','museum','artwork') or a in ('arts_centre','theatre','cinema'):tags.append('art')
    if s in ('books','second_hand_books','comics') or a=='library':tags.append('books')
    if l in ('park','garden','nature_reserve') or v=='viewpoint':tags.append('green')
    if v=='museum':tags.append('museum')
    if h in ('building','monument','memorial','ruins','castle','archaeological_site','yes'):tags.append('heritage')
    if a=='marketplace' or s=='marketplace':tags.append('market')
    if a=='ice_cream' or s in ('bakery','pastry','chocolate','confectionery','ice_cream'):tags.append('dessert')
    if a in ('bar','pub','nightclub'):tags.append('bars')
    if s in ('records','music','second_hand','vintage','antiques','charity'):tags.append('vintage')
    if v=='viewpoint':tags.append('viewpoint')
    if v=='artwork' and t.get('artwork_type') in ('mural','graffiti','street_art','installation'):tags.append('street_art')
    if 'bars' in tags:fn='nightlife'
    elif 'coffee' in tags and a!='ice_cream':fn='coffee'
    elif 'food' in tags or 'dessert' in tags:fn='food'
    elif 'books' in tags or 'vintage' in tags:fn='books'
    elif 'art' in tags:fn='art'
    elif 'market' in tags:fn='market'
    elif 'heritage' in tags:fn='heritage'
    elif 'green' in tags:fn='green'
    else:fn='shopping'
    return tags,fn


class Reader(osmium.SimpleHandler):
    def __init__(self,land):
        super().__init__();self.land=land;self.pois=[];self.roads=[];self.search=[]

    def place(self,key,t,lon,lat):
        if not (-74.05<lon< -73.90 and 40.67<lat<40.90):return
        if not self.land.covers(Point(lon,lat)):return
        xy=list(PROJECT(lon,lat));themes,fn=categories(t)
        address=' '.join(v for v in (t.get('addr:housenumber'),t.get('addr:street')) if v)
        if themes and t.get('name'):
            self.pois.append({'id':key,'name':t['name'],'coords':[lon,lat],'xy':xy,'themes':themes,'function':fn,
                              'category':t.get('shop') or t.get('amenity') or t.get('tourism') or t.get('leisure') or t.get('historic'),
                              'opening_hours':t.get('opening_hours'),'address':address or None,
                              'website':t.get('website') or t.get('contact:website'),
                              'source':'OpenStreetMap',
                              'cuisine':t.get('cuisine') or None,'cuisines':tokens(t.get('cuisine')),
                              'cuisine_names':names(t.get('cuisine'))})
        if address and t.get('addr:housenumber') and t.get('addr:street'):
            self.search.append({'label':address,'xy':xy,'kind':'address'})
        if t.get('name') and (themes or t.get('place')):
            self.search.append({'label':t['name'],'xy':xy,'kind':'place'})

    def node(self,n):
        if n.location.valid():self.place('n'+str(n.id),dict(n.tags),n.location.lon,n.location.lat)

    def way(self,w):
        t=dict(w.tags);highway=t.get('highway')
        relevant=highway or t.get('addr:street') or (t.get('name') and (categories(t)[0] or t.get('place')))
        if not relevant:return
        try:
            coords=[(n.lon,n.lat) for n in w.nodes]
            if len(coords)<2:return
            if not any(-74.05<x< -73.90 and 40.67<y<40.90 for x,y in (coords[0],coords[-1])):return
            geom=Polygon(coords) if w.is_closed() and len(coords)>3 else LineString(coords)
            if not geom.is_valid:geom=shapely.make_valid(geom)
            p=geom.representative_point();self.place('w'+str(w.id),t,p.x,p.y)
            divider=highway in ('primary','secondary','tertiary','residential','living_street','pedestrian','unclassified','trunk') or (highway in ('footway','path') and t.get('name') and t.get('footway') not in ('sidewalk','crossing'))
            if divider and t.get('access') not in ('private','no'):
                line=transform(PROJECT,LineString(coords));self.roads.append(mapping(line))
                if t.get('name') and self.land.covers(p):self.search.append({'label':t['name'],'xy':list(PROJECT(p.x,p.y)),'kind':'street'})
        except (osmium.InvalidLocationError,ValueError):pass


def build():
    city=orjson.loads((OUT/'city.json').read_bytes())
    ll=Transformer.from_crs(6538,4326,always_xy=True).transform
    land=shape(city['land']);cached=OUT/'area_osm_extract_v2.json'
    if not cached.exists():
        reader=Reader(transform(ll,land));print('Reading OSM road boundaries, fine themes and addresses…',flush=True)
        reader.apply_file(str(PBF),locations=True,idx='flex_mem')
        cached.write_bytes(orjson.dumps({'pois':reader.pois,'roads':reader.roads,'search':reader.search}))
    raw=orjson.loads(cached.read_bytes())
    linework=unary_union([shape(g).intersection(land) for g in raw['roads']]+[land.boundary])
    geoms=[g for g in polygonize(linework) if land.covers(g.representative_point()) and g.area>0]
    geoms.sort(key=lambda g:(round(g.centroid.y,3),round(g.centroid.x,3)))
    cells=[{'id':i,'geometry':mapping(g),'area_m2':g.area} for i,g in enumerate(geoms)]
    tree=shapely.STRtree(geoms)
    pair=tree.query(geoms,predicate='touches');edges=[]
    for a,b in zip(*pair):
        if a<b and geoms[a].boundary.intersection(geoms[b].boundary).length>0:edges.append([int(a),int(b)])
    walk_lines=np.array([LineString(s['coords']) for s in city['segments']],dtype=object);wtree=shapely.STRtree(walk_lines)
    midpoint=shapely.line_interpolate_point(walk_lines,.5,normalized=True)
    walk_cell=np.full(len(walk_lines),-1,dtype=np.int32)
    for a,b in zip(*tree.query(midpoint,predicate='intersects')):
        if walk_cell[a]<0:walk_cell[a]=b
    seen=set();pois=[]
    for p in raw['pois']:
        key=(p['name'].casefold(),round(p['xy'][0]),round(p['xy'][1]))
        if key in seen:continue
        seen.add(key);point=Point(p['xy']);hits=tree.query(point,predicate='intersects')
        if not len(hits):continue
        edge=int(wtree.nearest(point));p.update(cell=int(min(hits)),edge=edge,attachment_m=float(point.distance(walk_lines[edge])))
        pois.append(p)
    payload={'version':'street-bounded-area-v1','cells':cells,'edges':edges,'walk_cell':walk_cell.tolist(),
             'pois':pois,'search':raw['search'],'theme_names':THEME_NAMES,'function_names':FUNCTION_NAMES,
             'cuisine_filter_names':{key:LABELS[key] for key in FILTERS},
             'provenance':{'cells':'planar faces of OSM road/public-path centre lines plus NYC Manhattan shoreline; no POI hull or fixed-width buffer',
                           'adjacency':'positive-length shared face boundary; walking feasibility checked separately on NYCWalks',
                           'functions':'one primary function per POI; overlapping fine themes do not inflate function counts',
                           'osm_source':str(PBF)}}
    (OUT/'area_data.json').write_bytes(orjson.dumps(payload))
    print('Prepared',len(cells),'area cells,',len(edges),'adjacencies,',len(pois),'POIs,',len(raw['search']),'offline search records',flush=True)
    print('Fine-theme counts:',dict(Counter(t for p in pois for t in p['themes'])),flush=True)


if __name__=='__main__':build()
