"""Connected, budgeted theme recommendation on Manhattan's actual walk graph."""
from collections import defaultdict
import heapq
import json
from pathlib import Path
import networkx as nx
import numpy as np
import orjson
from pyproj import Transformer
import shapely
from shapely.geometry import Point, LineString, shape, mapping
from shapely.ops import nearest_points, transform, unary_union

OUT=Path(__file__).resolve().parents[2]/'outputs/pace_manhattan'
TO_LL=Transformer.from_crs(6538,4326,always_xy=True).transform
ALIASES={'咖啡':'coffee','咖啡馆':'coffee','cafe':'coffee','美食':'food','餐饮':'food','艺术':'art','画廊':'art',
         '书店':'books','书':'books','book':'books','购物':'shopping','零售':'shopping','公园':'green','绿地':'green'}


class CityEngine:
    def __init__(self):
        self.city=orjson.loads((OUT/'city.json').read_bytes())
        self.land=shape(self.city['land'])
        self.perception=orjson.loads((OUT/'perception.json').read_bytes())
        self.segments=self.city['segments'];self.lengths=np.array([s['length_m'] for s in self.segments])
        self.lines=np.array([LineString(s['coords']) for s in self.segments],dtype=object)
        self.tree=shapely.STRtree(self.lines)
        self.graph=nx.Graph();self.graph.add_nodes_from(range(len(self.lines)))
        for a,b in np.load(OUT/'graph_features.npz')['edges']:
            self.graph.add_edge(int(a),int(b),weight=float((self.lengths[a]+self.lengths[b])/2))
        self.buildings=self.city['buildings']
        self.bgeom=np.array([shape(b['geometry']) for b in self.buildings],dtype=object)
        self.btree=shapely.STRtree(self.bgeom);self.by_edge=defaultdict(list)
        for i,b in enumerate(self.buildings):self.by_edge[b['edge']].append(i)
        self.visible={}

    def public_data(self):
        report=json.loads(json.dumps(self.perception['report']))
        for d in report['dimensions'].values():
            d.pop('coefficients',None);d.pop('intercept',None)
        return {**self.city,'perception_points':self.perception['points'],'model_report':report}

    def first_row(self,i):
        if i in self.visible:return self.visible[i]
        geom=self.bgeom[i];edge=self.buildings[i]['edge']
        a,b=nearest_points(geom,self.lines[edge]);sight=LineString([a,b])
        self.visible[i]=not any(int(j)!=i and sight.crosses(self.bgeom[j]) for j in self.btree.query(sight))
        return self.visible[i]

    def recommend(self,x,y,theme='coffee',budget=30,scenic=.5):
        x,y=float(x),float(y);budget=float(budget);scenic=float(scenic)
        if not (5<=budget<=180 and 0<=scenic<=1):raise ValueError('预算须为 5–180 分钟，街景偏好须为 0–1')
        point=Point(x,y)
        if not np.isfinite([x,y]).all():raise ValueError('无效坐标')
        if not self.land.covers(point):raise ValueError('请在曼哈顿陆地范围内点选起点')
        root=int(self.tree.nearest(point));access=float(point.distance(self.lines[root]))
        # Every chosen segment can be walked out-and-back in <= 2*sum(length).
        # This conservative covering-walk bound replaces the earlier area proxy.
        limit=(budget*75-2*access)/2
        if limit<self.lengths[root]:raise ValueError('预算不足以覆盖当前起点的完整步行线段，请增加时间或换一个起点')
        text=theme.strip().casefold()[:80];canonical=ALIASES.get(text,text)
        known=canonical in self.city['themes']
        match=[p for p in self.city['pois'] if (canonical in p['themes'] if known else
               bool(canonical and canonical in (p['name']+' '+p['category']).casefold()))]
        count=np.zeros(len(self.lines))
        for p in match:count[p['edge']]+=1
        predictions=self.perception['predictions']
        qualities=[]
        for f in ('beautiful','lively'):
            if f in predictions:qualities.append(np.array(predictions[f]))
        for f in ('boring','depressing'):
            if f in predictions:qualities.append(1-np.array(predictions[f]))
        quality=np.mean(qualities,axis=0) if qualities else np.full(len(count),.5)
        reward=np.sqrt(count)*(1+scenic*quality)
        chosen={root};length=float(self.lengths[root]);history=[]
        targets=set(np.flatnonzero(count))
        # Greedy prize-collecting connected subgraph. Recompute shortest connectors
        # after each addition. A heuristic with an explicit feasible budget,
        # never an assertion of a globally optimal or learned AOI boundary.
        while True:
            remaining=limit-length
            distances,paths=nx.multi_source_dijkstra(self.graph,chosen,cutoff=remaining+float(self.lengths[list(chosen)].max())/2,weight='weight')
            best=None
            for target in targets-chosen:
                if target not in paths:continue
                added=set(paths[target])-chosen;cost=float(self.lengths[list(added)].sum())
                if not added or cost>remaining+1e-8:continue
                gain=float(reward[list(added)].sum());ratio=gain/cost
                key=(ratio,gain,-cost,-target)
                if best is None or key>best[0]:best=(key,added,cost)
            if best is None:break
            chosen.update(best[1]);length+=best[2];history.append({'added_segments':len(best[1]),'metres':best[2]})
        indices=sorted(chosen)
        building_ids=[i for edge in indices for i in self.by_edge.get(edge,[]) if self.first_row(i)]
        buildings=[self.buildings[i] for i in building_ids]
        geometry=unary_union([self.bgeom[i] for i in building_ids]) if building_ids else None
        matches=[p for p in match if p['edge'] in chosen]
        distances=nx.single_source_dijkstra_path_length(self.graph,root,cutoff=limit,weight='weight')
        matches.sort(key=lambda p:(-(float(quality[p['edge']])*scenic),distances.get(p['edge'],float('inf')),p['name']))
        observed=[p for p in self.perception['points'] if p['edge'] in chosen]
        perception={f:round(float(np.average(np.array(v)[indices],weights=self.lengths[indices])),4) for f,v in predictions.items()}
        # A POI-to-walk association is an approximation; report its distance.
        return {'origin':[x,y],'snapped':[self.lines[root].interpolate(self.lines[root].project(point)).x,
                                       self.lines[root].interpolate(self.lines[root].project(point)).y],
                'root':root,'theme':theme,'budget':budget,'scenic':scenic,
                'segments':indices,'buildings':[b['id'] for b in buildings],
                'geometry':mapping(geometry) if geometry is not None else None,
                'walk_m':round(length,1),'walk_minutes_upper':round((2*length+2*access)/75,1),
                'access_m':round(access,1),'pois':matches,'pins':matches[:8],
                'perception':perception,'observed_points':len(observed),
                'objective':round(float(reward[indices].sum()),4),
                'optimizer':'greedy prize-collecting shortest connectors under an out-and-back covering-walk budget',
                'iterations':len(history),
                'boundary_rule':'union of selected first-row building footprints, with connected walk segments shown separately; no block/buffer hull',
                'footprint_geojson':{'type':'Feature','geometry':mapping(transform(TO_LL,geometry)) if geometry is not None else None,
                                     'properties':{'theme':theme,'walk_minutes_upper':round((2*length+2*access)/75,1),
                                                   'budget':budget,'building_count':len(buildings),'boundary':'building footprint union'}}}
