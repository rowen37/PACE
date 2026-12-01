"""Area-first recommendation: street-bounded faces, mixed uses and real walk access."""
from collections import Counter, defaultdict
import math
import re
import unicodedata
import networkx as nx
import numpy as np
import orjson
import shapely
from shapely.geometry import Point, LineString, shape, mapping
from shapely.ops import nearest_points, transform, unary_union
from shapely.ops import substring
from pyproj import Transformer
from urllib.parse import urlparse
from city_engine import CityEngine, OUT, TO_LL
from business_hours import visit_window, evaluate
from foursquare import FoursquareProvider
from cuisine import FILTERS, LABELS

TO_M=Transformer.from_crs(4326,6538,always_xy=True).transform
ALIASES={'咖啡':'coffee','美食':'food','艺术':'art','画廊':'art','书店':'books','购物':'shopping','公园':'green','绿地':'green',
         '博物馆':'museum','历史建筑':'heritage','市集':'market','甜品':'dessert','酒吧':'bars','唱片':'vintage','二手':'vintage','观景':'viewpoint','街头艺术':'street_art'}
THEME_FUNCTION={'coffee':'coffee','food':'food','shopping':'shopping','art':'art','books':'books','green':'green',
                'museum':'art','heritage':'heritage','market':'market','dessert':'food','bars':'nightlife','vintage':'books','viewpoint':'green','street_art':'art'}
PLAN_CAPS={
    'coffee':(1,2,3,4),'food':(1,1,1,1),'art':(1,2,3,4),'shopping':(2,3,4,5),
    'books':(1,2,3,4),'green':(1,2,2,3),'museum':(1,1,2,2),
    'heritage':(2,3,4,5),'market':(1,1,2,2),'dessert':(1,1,2,2),
    'bars':(1,1,2,2),'vintage':(1,2,3,4),'viewpoint':(1,2,2,3),
    'street_art':(2,3,4,5),
}
QUICK_FOOD={'fast_food','deli','bakery','pastry','ice_cream','confectionery','food_court'}
PRESETS={'SoHo':(299966.21,61822.91),'Chelsea':(299467.94,64599.14),'West Village':(299771.92,62955.61),
         'Bryant Park':(301376.49,65176.7),'Upper East Side':(303106.46,68042.29),
         'Harlem':(304370.8,71218.94),'Inwood':(306322.96,77550.22)}
ENGLISH_THEMES={'coffee':'Coffee','food':'Food','art':'Art','shopping':'Shopping','books':'Bookshops',
                'green':'Parks','museum':'Museums','heritage':'Historic Sites','market':'Markets',
                'dessert':'Desserts','bars':'Bars','vintage':'Vintage','viewpoint':'Views','street_art':'Street Art'}
PLACE_TYPES={'food_court':'Food Court','fast_food':'Quick Bites','cafe':'Cafes',
             'bakery':'Bakeries','pub':'Pubs','restaurant':'Restaurants',
             'books':'Bookshops','gallery':'Galleries','museum':'Museums',
             'clothes':'Clothing Shops','park':'Parks','bar':'Bars'}


def highlight_label(theme,pois,used_labels=()):
    """Name a cluster from observed POI tags, using the next supported label on ties."""
    categories=Counter(p.get('category','') for p in pois if p.get('category'))
    cuisines=Counter(c for p in pois for c in p.get('cuisines',[]))
    candidates=[]
    for category,n in categories.items():
        label=PLACE_TYPES.get(category,category.replace('_',' ').title())
        if label:candidates.append((n*1.1,n,0,label))
    if len(pois)==1:
        # A single place is described by its actual type, except a generic restaurant
        # can be named by its more informative cuisine.
        candidates=[(score+3 if label!='Restaurants' else score,n,specificity,label)
                    for score,n,specificity,label in candidates]
    for cuisine,n in cuisines.items():
        if n>=2 or len(pois)==1:
            label=cuisine.replace('_',' ').title()+(' Dining' if theme=='food' else '')
            candidates.append((n*3,n,1,label))
    fallback=ENGLISH_THEMES.get(theme,theme.replace('_',' ').title())+' Spots'
    candidates.append((0,0,-1,fallback))
    taken=set(used_labels)
    for _,__,___,label in sorted(candidates,key=lambda v:(-v[0],-v[1],-v[2],v[3])):
        if label not in taken:return label
    return f"{fallback} near {pois[0]['name']}" if pois else fallback


def normalized(text):
    text=unicodedata.normalize('NFKC',text).casefold()
    for a,b in [('street','st'),('avenue','ave'),('west','w'),('east','e')]:text=re.sub(r'\b'+a+r'\b',b,text)
    return re.sub(r'[^\w\s]',' ',text).strip()


class AreaEngine(CityEngine):
    def __init__(self,provider=None):
        super().__init__()
        self.provider=provider if provider is not None else FoursquareProvider()
        self.area=orjson.loads((OUT/'area_data.json').read_bytes())
        self.cells=self.area['cells'];self.cgeom=np.array([shape(c['geometry']) for c in self.cells],dtype=object)
        self.ctree=shapely.STRtree(self.cgeom);self.cgraph=nx.Graph();self.cgraph.add_nodes_from(range(len(self.cells)));self.cgraph.add_edges_from(self.area['edges'])
        self.walk_cell=np.array(self.area['walk_cell']);self.cell_walk=defaultdict(list)
        for edge,cell in enumerate(self.walk_cell):
            if cell>=0:self.cell_walk[int(cell)].append(edge)
        self.cell_pois=defaultdict(list);self.poi_by_id={}
        for p in self.area['pois']:self.cell_pois[p['cell']].append(p);self.poi_by_id[p['id']]=p
        self.anchor={c:min(edges,key=lambda e:self.lines[e].distance(self.cgeom[c].representative_point())) for c,edges in self.cell_walk.items()}
        self.pred={k:np.array(v) for k,v in self.perception['predictions'].items()}
        self.search_index=[{'label':name,'xy':list(xy),'kind':'neighborhood'} for name,xy in PRESETS.items()]+self.area['search']
        self.search_terms=[normalized(p['label']) for p in self.search_index]

    def public_data(self):
        base=super().public_data();base['pois']=self.area['pois'];base['theme_names']=self.area['theme_names'];base['function_names']=self.area['function_names'];base['cuisine_filter_names']=self.area.get('cuisine_filter_names',{key:LABELS[key] for key in FILTERS})
        base['version']='manhattan-area-v3';base['area_provenance']=self.area['provenance']
        base['model_report']['dimensions'].pop('wealthy',None)
        base['perception_points']=[{**p,'attributes':{k:v for k,v in p['attributes'].items() if k!='wealthy'}} for p in base['perception_points']]
        return base

    def snap(self,x,y):
        point=Point(float(x),float(y))
        if not np.isfinite([x,y]).all() or not self.land.covers(point):raise ValueError('Choose a starting point on Manhattan land.')
        edge=int(self.tree.nearest(point));p=self.lines[edge].interpolate(self.lines[edge].project(point));lon,lat=TO_LL(p.x,p.y)
        return {'requested':[x,y],'xy':[p.x,p.y],'coords':[lon,lat],'edge':edge,'distance_m':round(point.distance(p),1)}

    def search(self,query):
        text=normalized(query[:120]);tokens=text.split()
        if not text:return []
        hits=[];seen=set()
        for p,term in zip(self.search_index,self.search_terms):
            if not all(t in term for t in tokens):continue
            key=(p['label'].casefold(),round(p['xy'][0]/10),round(p['xy'][1]/10))
            if key in seen:continue
            seen.add(key);hits.append((0 if term==text else 1,len(term),p))
        return [p for _,__,p in sorted(hits,key=lambda row:(row[0],row[1]))[:7]]

    def mood_quality(self,mood):
        n=len(self.lines);get=lambda f:self.pred.get(f,np.full(n,.5))
        if mood=='lively':return (get('lively')+1-get('boring'))/2
        if mood=='quiet':return (1-get('lively')+1-get('depressing'))/2
        if mood=='scenic':return get('beautiful')
        if mood=='safe':return get('safety')
        if mood!='balanced':raise ValueError('Unknown mood preference.')
        return np.full(n,.5)

    def reference_walk(self,indices,root,origin):
        graph=nx.MultiGraph();key=lambda xy:tuple(round(float(v),3) for v in xy)
        for edge in indices:
            line=self.lines[edge]
            if edge==root:
                t=line.project(Point(origin));parts=[substring(line,0,t),substring(line,t,line.length)]
            else:parts=[line]
            for part in parts:
                if part.geom_type!='LineString' or part.length==0:continue
                coords=list(part.coords);a,b=key(coords[0]),key(coords[-1])
                for _ in range(2):graph.add_edge(a,b,coords=coords)
        source=key(origin)
        if source not in graph or not nx.is_connected(graph):return []
        route=[]
        for a,b,k in nx.eulerian_circuit(graph,source=source,keys=True):
            coords=graph[a][b][k]['coords']
            if key(coords[0])!=a:coords=list(reversed(coords))
            route.extend(coords if not route else coords[1:])
        return route

    def route_to_poi(self,x,y,poi_id):
        poi=self.poi_by_id.get(poi_id)
        if poi is None:raise ValueError('Place not found.')
        snap=self.snap(float(x),float(y))
        edges=nx.shortest_path(self.graph,snap['edge'],poi['edge'],weight='weight')
        links=[nearest_points(self.lines[a],self.lines[b]) for a,b in zip(edges,edges[1:])]
        start=Point(snap['xy']);destination=Point(poi['xy']);points=[tuple(start.coords[0])]
        for i,edge in enumerate(edges):
            line=self.lines[edge]
            enter=start if i==0 else links[i-1][1]
            leave=line.interpolate(line.project(destination)) if i==len(edges)-1 else links[i][0]
            part=substring(line,line.project(enter),line.project(leave))
            coords=list(part.coords) if part.geom_type=='LineString' else [tuple(enter.coords[0])]
            for xy in coords:
                if math.dist(points[-1],xy)>0.01:points.append(tuple(xy))
            if i<len(links):
                connector=tuple(links[i][1].coords[0])
                if math.dist(points[-1],connector)>0.01:points.append(connector)
        end=tuple(destination.coords[0])
        if math.dist(points[-1],end)>0.01:points.append(end)
        metres=sum(math.dist(a,b) for a,b in zip(points,points[1:]))
        return {'poi_id':poi_id,'place_name':poi['name'],'coords':points,
                'distance_m':round(metres),'walk_minutes':round(metres/75,1),'source':'NYCWalks walking network'}

    def atmosphere(self,values,mood):
        candidates=[('热闹','lively',1),('安静','lively',-1),('舒展','depressing',-1),('较有安全感','safety',1),('不易无聊','boring',-1)]
        scored=[]
        for word,key,direction in candidates:
            ref=self.pred.get(key)
            if ref is None or np.ptp(ref)<1e-8:continue
            percentile=float(np.mean(ref<=values.get(key,.5)))
            scored.append((percentile if direction>0 else 1-percentile,word))
        result=[]
        for _,word in sorted(scored,reverse=True):
            if word=='热闹' and '安静' in result or word=='安静' and '热闹' in result:continue
            result.append(word)
            if len(result)==2:break
        return result or ['街面氛围待观察']

    def recommend(self,x,y,theme='coffee',budget=30,scenic=.5,mood='balanced',depart_at='now',end_at=None,known_only=False,enrich=True,cuisine=None):
        budget=float(budget)
        if not 5<=budget<=180:raise ValueError('Choose a time budget between 5 and 180 minutes.')
        canonical=ALIASES.get(theme.strip(),theme.strip().casefold())
        if canonical not in self.area['theme_names']:raise ValueError('Choose a theme available in the area.')
        cuisine=cuisine or None
        if cuisine and (canonical!='food' or cuisine not in FILTERS):raise ValueError('Choose an available cuisine.')
        is_theme=lambda p:canonical in p['themes'] and (not cuisine or cuisine in p.get('cuisines',[]))
        start,end=visit_window(depart_at,budget,end_at)
        snap=self.snap(float(x),float(y));root=snap['edge'];start_cell=int(self.walk_cell[root]);origin=snap['xy'];limit=budget*75/2
        if start_cell<0:raise ValueError('Move the starting pin slightly to a mapped walkable block.')
        distances,root_paths=nx.single_source_dijkstra(self.graph,root,cutoff=limit,weight='weight')
        eligible={int(self.walk_cell[e]) for e in distances if self.walk_cell[e]>=0}
        eligible={c for c in eligible if c in self.anchor and self.anchor[c] in distances}
        # Entire cells must fit the query's physical walking-distance envelope.
        eligible={c for c in eligible if all(Point(v).distance(Point(origin))<=limit for v in self.cgeom[c].exterior.coords)}
        eligible.add(start_cell);local_graph=self.cgraph.subgraph(eligible)
        if start_cell not in local_graph:raise ValueError('No walkable area is available near this point.')
        eligible=set(nx.node_connected_component(local_graph,start_cell));local_graph=self.cgraph.subgraph(eligible)
        candidates=[p for c in sorted(eligible) for p in self.cell_pois[c]]
        overrides,provider_status=self.provider.enrich(candidates,snap['coords'],limit,canonical,start,end) if enrich else ({},{'state':'skipped'})
        available_pois=defaultdict(list);closed=0;unknown=0
        # API updates apply before scoring/counting. Frozen OSM and model data stay untouched.
        for cell,ps in self.cell_pois.items():
            for p in ps:
                patch=overrides.get(p['id'],{})
                hours=patch.get('hours') or {**evaluate(p,start,end),'source':'osm'}
                if hours['status']=='closed':closed+=1;continue
                if hours['status']=='unknown':
                    unknown+=1
                    if known_only:continue
                available_pois[cell].append({**p,**patch,'hours':hours,'hours_source':hours['source']})
        theme_n={c:sum(is_theme(p) for p in available_pois[c]) for c in eligible}
        mood_q=self.mood_quality(mood);chosen={start_cell};walk={root};length=float(self.lengths[root]);best=None
        primary=THEME_FUNCTION[canonical]

        def describe(cells):
            pois=[p for c in cells for p in available_pois[c]]
            funcs=Counter(p['function'] for p in pois);count=sum(is_theme(p) for p in pois)
            area=sum(self.cells[c]['area_m2'] for c in cells)
            geometry=unary_union([self.cgeom[c] for c in sorted(cells)])
            entropy=-sum((n/max(1,len(pois)))*math.log(n/max(1,len(pois))) for n in funcs.values())/math.log(len(self.area['function_names']))
            compactness=4*math.pi*area/max(1,geometry.length**2)
            atmosphere=float(np.mean([mood_q[self.anchor[c]] for c in cells if c in self.anchor]))
            score=math.log1p(count)+math.log1p(count/max(area/10000,.001))+entropy+compactness+(atmosphere if mood!='balanced' else 0)
            return pois,funcs,count,score,geometry

        # Grow adjacent high-scoring faces. Walking connectors validate feasibility;
        # they are auxiliary geometry and are never the main recommendation.
        while True:
            current=describe(chosen);pois,funcs,count,score,geometry=current
            others=set(funcs)-{primary}
            if len(chosen)>=2 and count>0 and len(others)>=3:
                key=(score,count,-length)
                if best is None or key>best[0]:best=(key,set(chosen),set(walk),length,current)
            frontier={n for c in chosen for n in local_graph.neighbors(c)}-chosen
            if not frontier:break
            routes,pathmap=nx.multi_source_dijkstra(self.graph,walk,cutoff=max(0,limit-length)+float(self.lengths[list(walk)].max())/2,weight='weight')
            candidates=[]
            for cell in frontier:
                anchor=self.anchor.get(cell)
                if anchor not in pathmap:continue
                new_walk=set(pathmap[anchor])-walk;new_length=length+float(self.lengths[list(new_walk)].sum())
                if new_length>limit:continue
                add_cells={cell}
                for edge in new_walk:
                    c=int(self.walk_cell[edge])
                    if c<0:continue
                    if c not in eligible:break
                    if c not in chosen:
                        # Face adjacency closes geometric gaps caused by walk crossings.
                        path=nx.shortest_path(local_graph,cell,c);add_cells.update(path)
                else:
                    proposal=chosen|add_cells;details=describe(proposal)
                    added_functions=set(details[1])-set(funcs)
                    gain=details[3]-score+len(added_functions)
                    cost=new_length-length
                    candidates.append(((gain/(1+cost/75),details[3],-cost,-cell),proposal,new_walk,new_length))
            if not candidates:break
            candidate=max(candidates,key=lambda v:v[0]);_,chosen,extra,length=candidate;walk.update(extra)
        if best is None:raise ValueError('No mixed area fits this time budget. Try another time, a longer budget, or a nearby starting point.')
        _,chosen,walk,length,details=best;pois,funcs,count,score,geometry=details
        matches=[p for p in pois if is_theme(p)]
        matches.sort(key=lambda p:(-mood_q[p['edge']],distances.get(p['edge'],float('inf')),p['name']))
        values={k:float(np.average(v[list(walk)],weights=self.lengths[list(walk)])) for k,v in self.pred.items() if k!='wealthy'}
        theme_func=set(funcs)-{primary};climate=self.atmosphere(values,mood)
        cell_scores=sorted(((sum(is_theme(p) for p in available_pois[c])/self.cells[c]['area_m2'],c) for c in chosen if theme_n.get(c,0)>0),reverse=True)
        highlights=[];used=set();used_labels=set()
        for _,cell in cell_scores:
            if cell in used:continue
            patch={cell}|{n for n in self.cgraph.neighbors(cell) if n in chosen and theme_n.get(n,0)>0 and n not in used}
            used.update(patch);g=unary_union([self.cgeom[c] for c in patch]);n=sum(theme_n.get(c,0) for c in patch)
            cluster_pois=[p for c in patch for p in available_pois[c] if is_theme(p)]
            label=highlight_label(canonical,cluster_pois,used_labels);used_labels.add(label)
            highlights.append({'geometry':mapping(g),'name':label,
                               'count':n,'poi_ids':[p['id'] for p in cluster_pois],
                               'xy':list(g.representative_point().coords)[0]})
            if len(highlights)==3:break
        available=Counter(t for p in pois for t in p['themes'])
        groups=[{'key':f,'name':self.area['function_names'][f],'count':funcs[f],
                 'pois':sorted([p for p in pois if p['function']==f],key=lambda p:(canonical not in p['themes'],p['name']))} for f in sorted(funcs,key=lambda f:(f!=primary,-funcs[f],f))]
        observed=sum(p['edge'] in walk for p in self.perception['points'])
        title={'coffee':'咖啡小街区','food':'找好吃的这一片','art':'艺术街区','books':'书店与街角','shopping':'逛店街区','green':'公园周边',
               'museum':'看展街区','heritage':'老纽约的一角','market':'市集周边','dessert':'甜品小街区','bars':'小酌街区','vintage':'淘物街区',
               'viewpoint':'看风景的这一片','street_art':'街头艺术街区'}[canonical]
        other_names=[self.area['function_names'][f] for f in sorted(theme_func,key=lambda f:-funcs[f])[:3]]
        experience='走着走着就换一种逛法，喜欢哪里就多留一会儿。'
        if '热闹' in climate:experience='适合在人来人往里逛逛，顺路发现下一家小店。'
        elif '安静' in climate:experience='适合一个人放慢脚步，走一段，停一会儿。'
        elif '较有安全感' in climate:experience='按自己的节奏慢慢探索，不用急着赶下一站。'
        if mood=='scenic':experience='走走停停，看看有没有让你想拍下来的街角。'
        theme_intro={'art':'把这片街区当作一次小小的画廊漫游','museum':'给自己留一段看展的时间','coffee':'从一杯咖啡开始，慢慢逛开去','food':'沿着这片街区，找几口想吃的味道','books':'给自己留一点翻书的时间','shopping':'沿着小店，一家一家慢慢看','green':'找一片地方，暂时把城市的节奏调慢','heritage':'边走边看看，老纽约留下了什么','market':'到市集里转转，看看今天有什么新发现','dessert':'给今天安排一点甜','bars':'找一片地方，慢慢开启今晚','vintage':'去翻翻唱片和有故事的小物件','viewpoint':'找个角落，看一会儿这座城','street_art':'沿街走走，把街头作品一幅幅找出来'}[canonical]
        extras={'coffee':'找杯咖啡歇一会儿','food':'顺路找点好吃的','shopping':'再钻进几家小店','art':'顺路看看画廊','books':'也能找本书翻一翻','green':'到绿地里透口气','nightlife':'找家酒吧坐坐','heritage':'顺路看看老建筑','market':'再到市集里转一圈'}
        extra_text='，'.join(extras[f] for f in sorted(theme_func,key=lambda f:-funcs[f])[:2])
        if cuisine:
            title='找'+LABELS[cuisine]+'的这一片'
            theme_intro='沿着这片街区，找几家'+LABELS[cuisine]+'。'
        open_count=sum(p['hours']['status']=='open' for p in pois);pending=len(pois)-open_count
        return {'version':'area-first-v4','origin':origin,'snapped':origin,'snap':snap,'root':root,'theme':canonical,'theme_name':LABELS[cuisine] if cuisine else self.area['theme_names'][canonical],'cuisine':cuisine,
                'title':title,'budget':budget,'mood':mood,'cells':sorted(chosen),'geometry':mapping(geometry),'highlights':highlights,
                'segments':sorted(walk),'reference_walk':self.reference_walk(walk,root,origin),'walk_m':round(length,1),'walk_minutes_upper':round(length*2/75,1),
                'time_scope':'pure-walking reference bound between representative block access points; not a tour of every POI and excludes stays',
                'pois':pois,'pins':matches[:8],'theme_count':count,'function_count':len(funcs),'other_function_count':len(theme_func),'groups':groups,
                'available_themes':[{'key':k,'name':self.area['theme_names'][k],'count':v} for k,v in sorted(available.items(),key=lambda x:-x[1])],
                'perception':values,'atmosphere':climate,'experience':experience,'observed_points':observed,'mixed_requirement_met':True,
                'summary':theme_intro.rstrip('。')+'。',
                'why':extra_text+'，喜欢哪里就多留一会儿。',
                'mood_note':'街景模型对拍照体验的区分仍有限，可以先看看店铺和街区再决定。' if mood=='scenic' else None,
                'visit':{'start':start.isoformat(),'end':end.isoformat(),'timezone':'America/New_York','night':start.hour>=18 or start.hour<6,'known_only':bool(known_only),
                         'open_count':open_count,'unknown_count':pending,'closed_excluded_citywide':closed,
                         'rule':'Known hours must remain open throughout the selected interval; unknown hours are never marked open.'},
                'provider':provider_status,
                'objective':score,'optimizer':'connected face growth scored by theme intensity, density, function entropy and compactness, constrained by NYCWalks reference budget',
                'area_geojson':{'type':'Feature','geometry':mapping(transform(TO_LL,geometry)),
                                'properties':{'theme':canonical,'functions':len(funcs),'other_functions':len(theme_func),'budget':budget,'cells':len(chosen)}}}

    def plan(self,result,style='mixed'):
        if style not in ('deep','mixed','quick'):raise ValueError('Unknown area plan style.')
        theme=result['theme'];cuisine=result.get('cuisine');root=result['root'];candidates=result['pois']
        is_theme=lambda p:theme in p['themes'] and (not cuisine or cuisine in p.get('cuisines',[]))
        from business_hours import local_datetime
        from datetime import timezone
        start=local_datetime(result['visit']['start']);end=local_datetime(result['visit']['end'])
        window=(end.astimezone(timezone.utc)-start.astimezone(timezone.utc)).total_seconds()/60
        budget=min(float(result['budget']),window)
        tier=0 if budget<=30 else 1 if budget<=60 else 2 if budget<=90 else 3
        cap=PLAN_CAPS[theme][tier]
        if theme=='food':cap=1
        if style=='quick':cap=max(1,cap-1)
        reserve=min(budget*.35,20 if budget<=60 else 30)
        walk_limit=max(2,budget-reserve)
        main=[p for p in candidates if is_theme(p)]
        all_food=[p for p in main if p['function']=='food'] if theme=='food' else []
        if theme=='food' and budget<=60:
            main=[p for p in main if p['category'] in QUICK_FOOD]
        main.sort(key=lambda p:(p['hours']['status']!='open',p['name']))
        if style=='mixed' and theme not in ('food','dessert','bars','museum','market'):
            extras=[p for p in candidates if not is_theme(p) and p['function']!=THEME_FUNCTION[theme]]
            pool=main[:max(2,cap*2)]+extras[:max(2,cap)]
        else:pool=main[:max(4,cap*3)]
        pool=list({p['id']:p for p in pool}.values());stops=[];at=root;walk_m=0;seen_functions=set()
        while pool and len(stops)<cap:
            dist=nx.single_source_dijkstra_path_length(self.graph,at,weight='weight')
            choices=[p for p in pool if p['edge'] in dist and (stops or is_theme(p))]
            if not choices:break
            choices.sort(key=lambda p:(not is_theme(p) if style=='deep' else (p['function'] in seen_functions),
                                       p['hours']['status']!='open',dist[p['edge']],p['name']))
            chosen=None
            for p in choices:
                travel=(dist[p['edge']]+2*p['attachment_m'])/75
                if walk_m/75+travel<=walk_limit:
                    chosen=(p,travel);break
                pool.remove(p)
            if chosen is None:break
            p,travel=chosen;pool.remove(p);walk_m+=travel*75;seen_functions.add(p['function'])
            keywords=[t.replace('_',' ').title() for t in p.get('cuisines',[])][:3] or [p['function'].replace('_',' ').title()]
            subtype=p.get('category','').replace('_',' ')
            stops.append({'poi':p,'walk_minutes':round(travel,1),
                          'remaining_minutes':max(0,round(budget-walk_m/75,1)),
                          'place_info':{'keywords':keywords[:3],'subtype':subtype,'hours':p.get('opening_hours'),
                                        'hours_status':p['hours']['status'],'hours_source':p.get('hours_source','osm'),
                                        'rating':None,'website':p.get('website') if urlparse(p.get('website') or '').scheme in ('http','https') else None,
                                        'sources':[]}})
            at=p['edge']
        alternatives=[]
        if theme=='food':
            dist=nx.single_source_dijkstra_path_length(self.graph,root,weight='weight')
            used={row['poi']['id'] for row in stops}
            for p in sorted((p for p in all_food if p['id'] not in used and p['edge'] in dist),
                            key=lambda p:(p['category'] not in QUICK_FOOD,p['hours']['status']!='open',dist[p['edge']],p['name'])):
                travel=(dist[p['edge']]+2*p['attachment_m'])/75
                if travel>budget:continue
                alternatives.append({'poi':p,'walk_minutes':round(travel,1),
                    'remaining_minutes':round(max(0,budget-travel),1),
                    'place_info':{'keywords':([t.replace('_',' ').title() for t in p.get('cuisines',[])][:3] or ['Food']),
                                  'subtype':p.get('category','').replace('_',' '),
                                  'hours':p.get('opening_hours'),'hours_status':p['hours']['status'],
                                  'hours_source':p.get('hours_source','osm'),'rating':None,
                                  'website':p.get('website') if urlparse(p.get('website') or '').scheme in ('http','https') else None,
                                  'sources':[]}})
                if len(alternatives)>=3:break
        food_note='One dining stop with other nearby food options.' if theme=='food' else ''
        return {'style':style,'mode':'local_rules','stops':stops,'walking_minutes':round(walk_m/75,1),
                'budget_minutes':round(budget,1),'remaining_minutes':round(budget-walk_m/75,1),
                'alternatives':alternatives,
                'notice':'The time budget includes walking and exploration; time inside places is not estimated. '+food_note}
