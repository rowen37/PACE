"""Train six separate multi-hop graph regressors on original human votes.

No image-model synthetic labels. Compare graph, non-graph ridge and constant
baselines with spatially grouped cross-validation; no claims of citywide truth.
"""
import json
from pathlib import Path
import numpy as np
import orjson
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import shapely
from shapely.geometry import Point, LineString, shape
from shapely.ops import transform
from pyproj import Transformer

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/pace_manhattan'
TO_M=Transformer.from_crs(4326,6538,always_xy=True).transform
FIELDS={'safer':'safety','livelier':'lively','more beautiful':'beautiful',
        'more boring':'boring','wealthier':'wealthy','more depressing':'depressing',
        'beautiful':'beautiful','boring':'boring','depressing':'depressing','lively':'lively'}


def train():
    city=orjson.loads((OUT/'city.json').read_bytes())
    raw=orjson.loads((ROOT/'data/raw/manhattan-demo/placepulse_points.json').read_bytes())
    land=shape(city['land']);lines=np.array([LineString(s['coords']) for s in city['segments']],dtype=object)
    tree=shapely.STRtree(lines)
    points=[]
    for p in raw['points']:
        xy=Point(TO_M(*p['coords']))
        if land.covers(xy):
            p={**p,'xy':[xy.x,xy.y],'edge':int(tree.nearest(xy))}
            p['attributes']={FIELDS.get(k,k):v for k,v in p['attributes'].items()}
            p['attachment_m']=float(lines[p['edge']].distance(xy));points.append(p)
    x=np.load(OUT/'graph_features.npz')['x']
    # Transductive, label-free standardization over the deployment graph.
    x=StandardScaler().fit_transform(x);A=sparse.load_npz(OUT/'adjacency.npz')
    views=[x,A@x];views.append(A@views[-1]);features={k:np.concatenate(views[:k+1],axis=1) for k in (0,1,2)}
    report={'method':'Multi-hop graph convolution + learned ridge regression',
            'task':'predict original-human pairwise win fractions, not absolute perception ratings',
            'sample_rule':'one location per dimension; same-location observations aggregated before spatial splitting',
            'cv':'GroupKFold on fixed 1 km metric grid cells; 5 folds when available',
            'caveat':'hyperparameters selected on these CV folds; descriptive model selection, not a fresh held-out performance claim',
            'feature_propagation':'symmetric normalized, bidirectional walking-segment graph with self loops; 0/1/2-hop concatenation',
            'grid':{'hops':[0,1,2],'ridge_alpha':[1,10,100]},'dimensions':{},
            'manhattan_observation_points':len(points),'total_nyc_bbox_points':len(raw['points']),
            'source':raw['doi'],'source_rows':raw['source_rows']}
    predictions={}
    for field in ['beautiful','lively','boring','depressing','safety','wealthy']:
        rows=[p for p in points if field in p['attributes'] and p['attributes'][field][1]>0]
        if not rows:continue
        idx=np.array([p['edge'] for p in rows]);counts=np.array([p['attributes'][field][1] for p in rows])
        y=np.array([p['attributes'][field][0]/p['attributes'][field][1] for p in rows])
        groups=np.array([f"{int(p['xy'][0]//1000)}:{int(p['xy'][1]//1000)}" for p in rows])
        folds=list(GroupKFold(n_splits=min(5,len(set(groups)))).split(idx,y,groups)) if len(set(groups))>=2 else []
        trials=[]
        for hops in (0,1,2):
            for alpha in (1,10,100):
                pred=np.zeros(len(rows));baseline=np.zeros(len(rows))
                for train,test in folds:
                    model=Ridge(alpha=alpha).fit(features[hops][idx[train]],y[train],sample_weight=np.sqrt(counts[train]))
                    pred[test]=np.clip(model.predict(features[hops][idx[test]]),0,1)
                    baseline[test]=np.average(y[train],weights=np.sqrt(counts[train]))
                trials.append({'hops':hops,'alpha':alpha,'spatial_cv_mse':float(np.mean((pred-y)**2)) if folds else None})
        ranked=sorted(trials,key=lambda t:(t['spatial_cv_mse'] if t['spatial_cv_mse'] is not None else float('inf'),t['hops'],t['alpha']))
        best=ranked[0]
        model=Ridge(alpha=best['alpha']).fit(features[best['hops']][idx],y,sample_weight=np.sqrt(counts))
        values=np.clip(model.predict(features[best['hops']]),0,1)
        constant_mse=float(np.mean((baseline-y)**2)) if folds else None
        if constant_mse is not None and constant_mse <= best['spatial_cv_mse']:
            values=np.full(len(x),np.average(y,weights=np.sqrt(counts)))
            best={'hops':None,'alpha':None,'estimator':'constant baseline','spatial_cv_mse':constant_mse}
        predictions[field]=[round(float(v),4) for v in values]
        graph_best=min((t for t in trials if t['hops']>0),key=lambda t:t['spatial_cv_mse'] if t['spatial_cv_mse'] is not None else float('inf'))
        report['dimensions'][field]={'locations':len(rows),'human_comparisons':int(counts.sum()),'selected':best,
                                     'best_graph':graph_best,'constant_cv_mse':constant_mse,
                                     'all_trials':trials,'prediction_range':[float(values.min()),float(values.max())],
                                     'coefficients':model.coef_.tolist(),'intercept':float(model.intercept_)}
    report['limitations']=['Historic sampled imagery; points do not cover every walking segment.',
                           'A pairwise win fraction depends on the sampled comparison opponents.',
                           'Features are map context and morphology, not new visual inference from street-view pixels.',
                           'All deployment estimates are model predictions, never additional human labels.',
                           'Perceived safety is not measured crime risk; wealth is not a walking-quality objective.']
    np.savez_compressed(OUT/'perception_scaler.npz',mean=StandardScaler().fit(np.load(OUT/'graph_features.npz')['x']).mean_)
    (OUT/'perception.json').write_bytes(orjson.dumps({'points':points,'predictions':predictions,'report':report}))
    print('Manhattan observation locations:',len(points))
    for field,d in report['dimensions'].items():print(field,d['locations'],'selected',d['selected'],'constant MSE',d['constant_cv_mse'])


if __name__=='__main__':train()
