"""Post-hoc exploratory ablations; preserves the prespecified pilot report."""
import csv
import json
import warnings
import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from evaluate_soho_visual import fit_predict,losses,interval,metrics
from soho_visual_data import OUT,TASKS,AUX,read,save


def main():
    data=np.load(OUT/'map_features.npz');visual=np.load(OUT/'clip_features.npz')
    ids=data['ids'].tolist();x=data['x'];image=visual['x'];groups=data['groups'];n=len(ids)
    labels=read(OUT/'labels.json');photos=read(OUT/'images.json')
    targets={t:np.array([labels[b][t]['soft'] for b in ids]) for t in TASKS}
    evidence=[{t for im in photos[b] for t in ('pano:'+im['pano_id'],'sha:'+im['sha256'])} for b in ids]
    def purge(train,test):
        ev=set().union(*(evidence[i] for i in test));return np.array([i for i in train if not evidence[i]&ev],dtype=int)
    variants={'all_three':AUX,'without_frontage':['door_density','continuity'],
              'without_door_density':['frontage','continuity'],'without_continuity':['frontage','door_density'],
              **{'only_'+t:[t] for t in AUX},'constant_aux':[]}
    yy=targets['stroll'];pred={v:np.full_like(yy,np.nan) for v in variants}
    for train,test in GroupKFold(n_splits=4).split(x,groups=groups):
        train=purge(train,test);aux={}
        for task in AUX:
            pp=np.full((n,len(TASKS[task])),np.nan)
            for a,b in GroupKFold(n_splits=3).split(train,groups=groups[train]):
                ti=train[b];tr=purge(train[a],ti);pp[ti]=fit_predict([image],targets[task],tr,ti)
            pp[test]=fit_predict([image],targets[task],train,test);aux[task]=pp
        for name,tasks in variants.items():
            view=np.concatenate([aux[t] for t in tasks],axis=1) if tasks else np.ones((n,10))/10
            pred[name][test]=fit_predict([x,image,view],yy,train,test)
    # Reproduce the full-model pilot prediction before comparing any ablation.
    rows=list(csv.DictReader((OUT/'oof_predictions.csv').open()))
    by={m:{r['block']:r for r in rows if r['task']=='stroll' and r['model']==m} for m in ['map_image_aux','image','map_image']}
    expected=np.array([json.loads(by['map_image_aux'][b]['probabilities']) for b in ids])
    assert np.allclose(pred['all_three'],expected,atol=1e-12)
    valid=yy.sum(1)>0;report={'status':'post-hoc exploratory, not a prespecified confirmatory test','variants':{}}
    for name,p in pred.items():
        pp=losses(yy[valid],p[valid]);delta=pp-losses(yy[valid],pred['all_three'][valid])
        report['variants'][name]={'metrics':metrics(yy,p,[labels[b]['stroll']['consensus'] for b in ids],TASKS['stroll']),
                                  'loss_difference_vs_all_three':interval(delta,groups[valid])}
    simple=np.array([json.loads(by['image'][b]['probabilities']) for b in ids])
    report['full_model_vs_image_only']=interval(losses(yy[valid],expected[valid])-losses(yy[valid],simple[valid]),groups[valid])
    save(OUT/'followup_ablation.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='y_pred contains classes not in y_true');main()
