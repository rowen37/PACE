"""Regression checks for area-first geometry, temporal truth and planning limits."""
from datetime import datetime
from pathlib import Path
import math
import networkx as nx
from shapely.geometry import Point, LineString, shape
from area_engine import AreaEngine, PLAN_CAPS
from business_hours import evaluate, local_datetime, visit_window


def run():
    engine=AreaEngine();tested=0;unavailable=0
    roots={'SoHo':(299966.21,61822.91),'Chelsea':(299467.94,64599.14),'Harlem':(304370.8,71218.94)}
    for name,xy in roots.items():
        for theme in ('coffee','art','food','bars','books','museum'):
            for when in ('2026-12-01T14:00','2026-12-01T20:00'):
                try:r=engine.recommend(*xy,theme,30,depart_at=when)
                except ValueError:unavailable+=1;continue
                assert len(r['cells'])>=2 and r['other_function_count']>=3
                assert r['mixed_requirement_met'] and r['theme_count']>0
                assert nx.is_connected(engine.cgraph.subgraph(r['cells']))
                assert nx.is_connected(engine.graph.subgraph(r['segments']))
                g=shape(r['geometry']);assert g.is_valid and not g.is_empty
                assert all(g.covers(Point(p['xy'])) for p in r['pois'])
                assert sum(g['count'] for g in r['groups'])==len(r['pois'])
                assert r['function_count']==len({p['function'] for p in r['pois']})
                assert r['walk_minutes_upper']<=30.05
                assert all(p['hours']['status']!='closed' for p in r['pois'])
                assert all(theme in p['themes'] for p in r['pins'])
                assert r['reference_walk'] and Point(r['reference_walk'][0]).distance(Point(r['origin']))<.01
                assert LineString(r['reference_walk']).length<=30*75+1
                assert 'wealthy' not in r['perception']
                tested+=1
    r=engine.recommend(*roots['SoHo'],'food',60,depart_at='2026-12-01T14:00',end_at='2026-12-01T15:00',known_only=True)
    assert all(p['hours']['status']=='open' for p in r['pois'])
    for style in ('deep','mixed','quick'):
        p=engine.plan(r,style);assert p['walking_minutes']<=r['budget']+.1
        assert p['remaining_minutes']>=0 and p['budget_minutes']==60
        assert len(p['stops'])==1 and p['stops'][0]['poi']['category'] in ('fast_food','deli','bakery','pastry','ice_cream','confectionery','food_court')
        assert all('stay_minutes' not in s for s in p['stops'])
        assert all(s['poi']['hours']['status']=='open' for s in p['stops'])
    cuisine=engine.recommend(*roots['SoHo'],'food',30,cuisine='italian',enrich=False)
    assert cuisine['cuisine']=='italian' and cuisine['theme_name']=='意大利菜'
    assert cuisine['theme_count']==sum('food' in p['themes'] and 'italian' in p.get('cuisines',[]) for p in cuisine['pois'])
    assert all('italian' in p['cuisines'] for p in cuisine['pins'])
    for style in ('deep','mixed','quick'):
        tour=engine.plan(cuisine,style)
        assert len(tour['stops'])<=1
        assert all('italian' in s['poi']['cuisines'] and s['poi']['category'] in ('fast_food','deli','bakery','pastry','ice_cream','confectionery','food_court') for s in tour['stops'])
    for theme in engine.area['theme_names']:
        if theme not in ('food','dessert','bars'):
            test={**r,'theme':theme,'cuisine':None,'budget':30}
            test['pois']=[p for p in r['pois'] if theme in p['themes']]+r['pois']
            if not any(theme in p['themes'] for p in test['pois']):continue
            tour=engine.plan(test,'deep')
            assert len(tour['stops'])<=PLAN_CAPS[theme][0]
            assert all('stay_minutes' not in s for s in tour['stops'])
    base={'coords':[-74.0,40.72]}
    def state(rule,at,end):return evaluate({**base,'opening_hours':rule},local_datetime(at),local_datetime(end))['status']
    assert state('Mo-Su 22:00-04:00','2026-12-02T01:00','2026-12-02T02:00')=='open'
    assert state('Mo-Su 10:00-18:00','2026-12-01T17:30','2026-12-01T18:30')=='closed'
    assert state('24/7','2026-12-01T23:30','2026-12-02T00:30')=='open'
    assert state('Mo-Su 10:00-18:00; PH off','2026-12-25T12:00','2026-12-25T13:00')=='closed'
    assert state('not a valid OSM expression','2026-12-01T12:00','2026-12-01T13:00')=='unknown'
    assert evaluate(base,local_datetime('2026-12-01T12:00'),local_datetime('2026-12-01T13:00'))['status']=='unknown'
    try:local_datetime('2027-03-14T02:30')
    except ValueError:pass
    else:raise AssertionError('nonexistent New York DST time must be rejected')
    point=engine.snap(*roots['SoHo']);assert engine.lines[point['edge']].distance(Point(point['xy']))<1e-7
    assert engine.search('SoHo') and engine.search('Chelsea')
    assert not engine.search('not-an-address-xyz123456')
    print(f'PASS {tested} valid temporal area queries; {unavailable} correctly unavailable cases; strict hours, plans, holidays, midnight, unknowns, DST, snap and local search')


if __name__=='__main__':run()
