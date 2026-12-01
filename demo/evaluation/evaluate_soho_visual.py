"""Evaluate SoHo annotation reliability and frozen-image label utility.

Protocol is frozen before fitting. No original labels/models/site files are changed.
"""
from collections import Counter
import csv
import json
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/pace-matplotlib')
from pathlib import Path
import sys
import warnings
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import cohen_kappa_score,f1_score,balanced_accuracy_score
from threadpoolctl import threadpool_limits
from soho_visual_data import ROOT,OUT,DATA,MAP,TASKS,AUX,MODELS,SEED,prepare,read,save,digest


def smooth(prob):return .95*prob+.05/prob.shape[1]

def fit_predict(views,targets,train,test,prior=False):
    valid=targets.sum(axis=1)>0;train=np.array([i for i in train if valid[i]])
    k=targets.shape[1]
    if not len(train):return np.full((len(test),k),1/k)
    if prior:
        p=(targets[train].sum(axis=0)+1)/(len(train)+k)
        return smooth(np.tile(p,(len(test),1)))
    a=[];b=[]
    for view in views:
        scaler=StandardScaler().fit(view[train]);mask=scaler.var_>1e-10
        divisor=np.sqrt(max(1,mask.sum()))
        a.append(scaler.transform(view[train])[:,mask]/divisor)
        b.append(scaler.transform(view[test])[:,mask]/divisor)
    xx=np.concatenate(a,axis=1)/np.sqrt(len(views));xt=np.concatenate(b,axis=1)/np.sqrt(len(views))
    if xx.shape[1]==0:return fit_predict([],targets,train,test,prior=True)
    rows,classes=np.nonzero(targets[train]>0)
    weights=targets[train][rows,classes]
    result=np.zeros((len(test),k))
    if len(np.unique(classes))==1:result[:,classes[0]]=1;return smooth(result)
    model=LogisticRegression(C=1,solver='lbfgs',max_iter=500,tol=1e-5)
    model.fit(xx[rows],classes,sample_weight=weights)
    result[:,model.classes_]=model.predict_proba(xt)
    return smooth(result)


def losses(y,p):return -np.sum(y*np.log(np.maximum(p,1e-12)),axis=1)


def metrics(y,p,consensus,classes):
    valid=y.sum(1)>0;hard=np.array([classes.index(v) if v in classes else -1 for v in consensus]);certain=hard>=0
    guessed=p.argmax(axis=1);labels=np.unique(hard[certain])
    return {'n':int(valid.sum()),'soft_log_loss':float(losses(y[valid],p[valid]).mean()),
            'brier':float(np.mean(np.sum((p[valid]-y[valid])**2,axis=1))),
            'consensus_n':int(certain.sum()),'macro_f1':float(f1_score(hard[certain],guessed[certain],labels=labels,average='macro',zero_division=0)) if certain.any() else None,
            'balanced_accuracy':float(balanced_accuracy_score(hard[certain],guessed[certain])) if certain.any() else None,
            'consensus_accuracy':float(np.mean(hard[certain]==guessed[certain])) if certain.any() else None,
            'consensus_supported_classes':[classes[i] for i in labels]}


def interval(values,groups,seed=SEED,reps=2000):
    blocks=[np.flatnonzero(groups==g) for g in np.unique(groups)];rng=np.random.default_rng(seed)
    means=[]
    for _ in range(reps):
        ix=np.concatenate([blocks[k] for k in rng.integers(0,len(blocks),len(blocks))]);means.append(float(values[ix].mean()))
    return {'mean':float(values.mean()),'ci95':np.percentile(means,[2.5,97.5]).tolist(),'spatial_groups':len(blocks)}


def main():
    prepare();visual=np.load(OUT/'clip_features.npz');data=np.load(OUT/'map_features.npz')
    ids=data['ids'].tolist();assert ids==visual['ids'].tolist()
    x=data['x'];image=visual['x'];groups=data['groups'];n=len(ids)
    labels=read(OUT/'labels.json');photos=read(OUT/'images.json')
    targets={f:np.array([labels[b][f]['soft'] for b in ids]) for f in TASKS}
    consensus={f:[labels[b][f]['consensus'] for b in ids] for f in TASKS}
    evidence=[{t for img in photos[b] for t in ('pano:'+img['pano_id'],'sha:'+img['sha256'])} for b in ids]
    def purge(train,test):
        test_evidence=set().union(*(evidence[i] for i in test))
        keep=np.array([i for i in train if not evidence[i]&test_evidence],dtype=int)
        assert not set(keep)&set(test)
        assert not set().union(*(evidence[i] for i in keep))&test_evidence
        return keep
    outer=[];fold_id=np.full(n,-1);audit=[]
    for f,(train,test) in enumerate(GroupKFold(n_splits=4).split(x,groups=groups)):
        clean=purge(train,test);outer.append((clean,test));fold_id[test]=f
        audit.append({'fold':f,'train_before':len(train),'train_after_panorama_purge':len(clean),'test':len(test),
                      'train_spatial_groups':len(set(groups[clean])),'test_spatial_groups':len(set(groups[test])),'shared_photos_after':0})
        assert not set(groups[clean])&set(groups[test]);assert len(clean)>=20
    quality={};questions={q['question_id']:q for q in read(DATA/'ratings.json')}
    sys.path.insert(0,str(ROOT/'experiments'))
    from streetview_evaluate import load_responses
    responses=load_responses(DATA)
    for task,classes in TASKS.items():
        pairs=[labels[b][task]['votes'] for b in ids]
        paired=[p for p in pairs if '001' in p and '002' in p]
        a=[p['001'] for p in paired];b=[p['002'] for p in paired]
        valid=[p for p in paired if p['001'] in classes and p['002'] in classes]
        aa=[p['001'] for p in valid];bb=[p['002'] for p in valid]
        repeats={}
        for person,rr in responses.items():
            repeated=[(q['repeat_of'],qid) for qid,q in questions.items() if q.get('area')=='soho' and q.get('field')==task and 'repeat_of' in q and qid in rr and q['repeat_of'] in rr]
            repeats[person]={'n':len(repeated),'agreement':float(np.mean([rr[a]['value']==rr[b]['value'] for a,b in repeated])) if repeated else None}
        quality[task]={'n':len(paired),'agreement_including_X':float(np.mean(np.array(a)==np.array(b))),
                       'kappa_including_X':float(cohen_kappa_score(a,b)),'paired_non_X':len(valid),
                       'agreement_non_X':float(np.mean(np.array(aa)==np.array(bb))), 'kappa_non_X':float(cohen_kappa_score(aa,bb)),
                       'rater1':dict(Counter(a)),'rater2':dict(Counter(b)),
                       'consensus_n':sum(c is not None for c in consensus[task]),'consensus_distribution':dict(Counter(c for c in consensus[task] if c)),
                       'repeatability':repeats}
    # Direct held-out classification: majority prior, full map features, image, fusion.
    pred={task:{m:np.full_like(y,np.nan) for m in ('prior','map','image','map_image')} for task,y in targets.items()}
    aux_honest={task:np.full_like(targets[task],np.nan) for task in AUX}
    for fold,(train,test) in enumerate(outer):
        for task,y in targets.items():
            for model,views in [('prior',[]),('map',[x]),('image',[image]),('map_image',[x,image])]:
                pred[task][model][test]=fit_predict(views,y,train,test,prior=model=='prior')
            if task in AUX:aux_honest[task][test]=pred[task]['image'][test]
        print('Direct held-out models:',fold+1,'/4 folds',flush=True)
    def auxiliary(train,test,override=None):
        yy=override if override is not None else targets
        inner=list(GroupKFold(n_splits=min(3,len(set(groups[train])))).split(train,groups=groups[train]))
        chunks=[]
        for task in AUX:
            pp=np.full((n,len(TASKS[task])),np.nan)
            for a,b in inner:
                innertest=train[b];innertrain=purge(train[a],innertest)
                pp[innertest]=fit_predict([image],yy[task],innertrain,innertest)
            pp[test]=fit_predict([image],yy[task],train,test)
            assert np.isfinite(pp[np.r_[train,test]]).all()
            chunks.append(pp)
        return np.concatenate(chunks,axis=1)
    provided=np.concatenate([np.where(y.sum(1,keepdims=True)>0,y,1/y.shape[1]) for y in [targets[t] for t in AUX]],axis=1)
    y=targets['stroll']
    for model in ('map_aux','map_image_aux','oracle_map_human_aux'):pred['stroll'][model]=np.full_like(y,np.nan)
    for fold,(train,test) in enumerate(outer):
        aux=auxiliary(train,test)
        pred['stroll']['map_aux'][test]=fit_predict([x,aux],y,train,test)
        pred['stroll']['map_image_aux'][test]=fit_predict([x,image,aux],y,train,test)
        pred['stroll']['oracle_map_human_aux'][test]=fit_predict([x,provided],y,train,test)
        print('Cross-fitted label bottleneck:',fold+1,'/4 folds',flush=True)
    summary={task:{m:metrics(targets[task],p,consensus[task],TASKS[task]) for m,p in models.items()} for task,models in pred.items()}
    comparisons={};valid=y.sum(1)>0
    for model,base in [('map_aux','map'),('map_image_aux','map_image'),('oracle_map_human_aux','map')]:
        delta=losses(y[valid],pred['stroll'][model][valid])-losses(y[valid],pred['stroll'][base][valid])
        comparisons[model+' - '+base]=interval(delta,groups[valid])
    # Explicit negative control: shuffle training structural profiles jointly.
    null={m:[] for m in ('map_aux','map_image_aux')};rng=np.random.default_rng(SEED)
    for repetition in range(50):
        pp={m:np.full_like(y,np.nan) for m in null}
        for train,test in outer:
            shuffled=rng.permutation(train);yy={t:targets[t].copy() for t in AUX}
            for t in AUX:yy[t][train]=targets[t][shuffled]
            aux=auxiliary(train,test,yy)
            pp['map_aux'][test]=fit_predict([x,aux],y,train,test)
            pp['map_image_aux'][test]=fit_predict([x,image,aux],y,train,test)
        for m in null:null[m].append(float(losses(y[valid],pp[m][valid]).mean()))
        if (repetition+1)%10==0:print('Auxiliary-label permutation control:',repetition+1,'/50',flush=True)
    negative={m:{'observed_log_loss':summary['stroll'][m]['soft_log_loss'],'null_mean':float(np.mean(v)),
                 'null_95_range':np.percentile(v,[2.5,97.5]).tolist(),
                 'one_sided_randomization_p':float((1+sum(a<=summary['stroll'][m]['soft_log_loss'] for a in v))/(1+len(v))),
                 'losses':v} for m,v in null.items()}
    # Secondary construct check: human structural labels from one observer predict
    # the other observer's held-out stroll type. This remains photo-based evidence.
    cross={}
    for source,target in [('001','002'),('002','001')]:
        struct=[]
        for task in AUX:
            arr=np.full((n,len(TASKS[task])),1/len(TASKS[task]))
            for i,b in enumerate(ids):
                v=labels[b][task]['votes'].get(source)
                if v in TASKS[task]:arr[i]=0;arr[i,TASKS[task].index(v)]=1
            struct.append(arr)
        struct=np.concatenate(struct,axis=1);other=np.zeros_like(y)
        for i,b in enumerate(ids):
            v=labels[b]['stroll']['votes'].get(target)
            if v in TASKS['stroll']:other[i,TASKS['stroll'].index(v)]=1
        pp={m:np.full_like(y,np.nan) for m in ('map','oracle_map_human_aux')}
        for train,test in outer:
            pp['map'][test]=fit_predict([x],other,train,test)
            pp['oracle_map_human_aux'][test]=fit_predict([x,struct],other,train,test)
        valid_other=other.sum(1)>0;delta=losses(other[valid_other],pp['oracle_map_human_aux'][valid_other])-losses(other[valid_other],pp['map'][valid_other])
        cross[source+' structural -> '+target+' stroll']={'n':int(valid_other.sum()),'map_loss':float(losses(other[valid_other],pp['map'][valid_other]).mean()),
             'provided_label_loss':float(losses(other[valid_other],pp['oracle_map_human_aux'][valid_other]).mean()),'difference':interval(delta,groups[valid_other])}
    report={'scope':'SoHo pilot; no citywide/recommendation-quality claim','protocol':'protocol.json','quality':quality,'fold_audit':audit,
            'metrics':summary,'stroll_paired_comparisons':comparisons,'permutation_controls':negative,'cross_observer_provided_label_check':cross,
            'source_artifacts_unchanged':True,'n_blocks':n,'n_images':sum(len(v) for v in photos.values()),'n_spatial_groups':len(set(groups))}
    for rel,sha in read(OUT/'input_manifest.json').items():assert digest(ROOT/rel)==sha
    for task,models in pred.items():
        for m,p in models.items():assert np.isfinite(p).all() and np.allclose(p.sum(1),1), (task,m)
    save(OUT/'results.json',report)
    rows=[]
    for task,models in pred.items():
        for m,p in models.items():
            for i,b in enumerate(ids):
                rows.append({'block':b,'task':task,'model':m,'fold':int(fold_id[i]),'spatial_group':groups[i],
                             'consensus':consensus[task][i] or '', 'prediction':TASKS[task][p[i].argmax()],
                             'soft_log_loss':float(losses(targets[task][i:i+1],p[i:i+1])[0]) if targets[task][i].sum() else '',
                             'probabilities':json.dumps(p[i].tolist()),'soft_target':json.dumps(targets[task][i].tolist())})
    with (OUT/'oof_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    frozen=read(MAP/'blocks.geojson');by_id={f['properties']['block_id']:f for f in frozen['features']}
    features=[]
    for i,b in enumerate(ids):
        props={'block_id':b,'kind':'held-out visual inference, not human labels','fold':int(fold_id[i]),'image_count':len(photos[b])}
        for task,pp in aux_honest.items():props[task]={'predicted':TASKS[task][pp[i].argmax()],'probabilities':dict(zip(TASKS[task],pp[i].tolist()))}
        features.append({'type':'Feature','geometry':by_id[b]['geometry'],'properties':props})
    save(OUT/'heldout_visual_predictions.geojson',{'type':'FeatureCollection','features':features})
    plot(report)
    print(json.dumps({'quality':quality,'stroll':summary['stroll'],'comparisons':comparisons,'negative_controls':{k:{a:b for a,b in v.items() if a!='losses'} for k,v in negative.items()},'cross_observer':cross},ensure_ascii=False),flush=True)


def plot(report):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'frontage':'Frontage type','door_density':'Door density','continuity':'Frontage continuity','stroll':'Stroll type'}
    short={'prior':'Class-prior baseline','map':'Map only','image':'Frozen CLIP only','map_image':'Map + CLIP','map_aux':'Map + predicted structural labels',
           'map_image_aux':'Map + CLIP + predicted labels','oracle_map_human_aux':'Map + provided human labels (oracle)'}
    fig,axes=plt.subplots(1,2,figsize=(14,5.8),layout='constrained')
    tasks=list(TASKS);q=report['quality'];k=[q[t]['kappa_non_X'] for t in tasks]
    axes[0].barh([names[t] for t in tasks],k,color='#6a8d81');axes[0].set_xlim(0,1);axes[0].set_xlabel("Cohen's kappa (two valid non-X answers)");axes[0].invert_yaxis()
    for i,(t,v) in enumerate(zip(tasks,k)):axes[0].text(v+.015,i,f'{v:.2f}; n={q[t]["paired_non_X"]}',va='center',fontsize=10)
    axes[0].set_title('Are the annotations reproducible?',loc='left',fontweight='bold')
    scores=report['metrics']['stroll'];mm=[m for m in MODELS if m in scores];values=[scores[m]['soft_log_loss'] for m in mm]
    axes[1].barh([short[m] for m in mm],values,color=['#bbc1bd' if m=='prior' else '#bb8756' if m.startswith('oracle') else '#54798b' for m in mm])
    axes[1].invert_yaxis();axes[1].set_xlabel('Held-out soft-vote log loss (lower is better)');axes[1].set_xlim(0,max(values)*1.2)
    for i,v in enumerate(values):axes[1].text(v+.015,i,f'{v:.3f}',va='center',fontsize=10)
    axes[1].set_title('Do labels help predict stroll type?',loc='left',fontweight='bold')
    for ax in axes:ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.suptitle('SoHo visual-label pilot: 67 blocks / 237 local street-view images\n4 spatial folds; shared panoramas purged; frozen CLIP; no image fine-tuning',fontsize=14,fontweight='bold')
    fig.savefig(OUT/'pilot_results.png',dpi=170);plt.close(fig)


if __name__=='__main__':
    with threadpool_limits(limits=1),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='y_pred contains classes not in y_true')
        main()
