"""OOF error vs self/neighbour feature discrepancy; does not modify fitted models.

Run: .venv/bin/python -B demo/analyze_neighbor_errors.py
The existing five spatial folds/model selections are reproduced, not a new test.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import warnings
import numpy as np
from scipy import sparse
from scipy.stats import spearmanr, rankdata, pearsonr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/pace-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/pace_manhattan'
DEST=SOURCE/'neighbor_error_analysis'
FIELDS=['beautiful','lively','boring','depressing','safety','wealthy']
NAMES={'beautiful':'Beauty','lively':'Liveliness','boring':'Boredom','depressing':'Depressingness','safety':'Perceived safety','wealthy':'Wealthiness'}


def rho(x,y):
    if np.ptp(x)==0 or np.ptp(y)==0:return None
    return float(spearmanr(x,y).statistic)


def association(x,y,groups,covariates,repetitions,seed):
    """Exploratory CI resamples entire 1 km blocks, not individual observations."""
    rng=np.random.default_rng(seed);blocks=[np.flatnonzero(groups==g) for g in np.unique(groups)]
    boot=[]
    for _ in range(repetitions):
        ix=np.concatenate([blocks[k] for k in rng.integers(0,len(blocks),len(blocks))])
        r=rho(x[ix],y[ix])
        if r is not None:boot.append(r)
    # Partial rank correlation controlling observed scale/topology/label precision.
    design=np.column_stack([np.ones(len(x)),*[rankdata(c) for c in covariates.T]])
    rx,ry=rankdata(x),rankdata(y)
    rx-=design@np.linalg.lstsq(design,rx,rcond=None)[0]
    ry-=design@np.linalg.lstsq(design,ry,rcond=None)[0]
    partial=float(pearsonr(rx,ry).statistic) if np.std(rx)>1e-10 and np.std(ry)>1e-10 else None
    return {'spearman_rho':rho(x,y),'block_bootstrap_95_ci':np.percentile(boot,[2.5,97.5]).tolist() if boot else None,
            'partial_rank_correlation':partial,'bootstrap_replicates':len(boot),'spatial_blocks':len(blocks)}


def quartiles(x,y):
    # Rank by discrepancy only; tied values can straddle bins, disclosed in metadata.
    bins=np.array_split(np.argsort(x,kind='stable'),4)
    return [{'quartile':j+1,'n':len(ix),'median_difference':float(np.median(x[ix])),
             'mean_error':float(np.mean(y[ix])),'difference_min':float(x[ix].min()),'difference_max':float(x[ix].max())} for j,ix in enumerate(bins)]


def main(repetitions=1000):
    DEST.mkdir(parents=True,exist_ok=True)
    stored=json.loads((SOURCE/'perception.json').read_text());raw=np.load(SOURCE/'graph_features.npz')
    x=StandardScaler().fit_transform(raw['x']);a=sparse.load_npz(SOURCE/'adjacency.npz')
    views=[x,a@x];views.append(a@views[-1])
    z={k:np.concatenate(views[:k+1],axis=1) for k in (0,1,2)}
    rms=lambda v:np.sqrt(np.mean(v*v,axis=1))
    metrics={f'model_input_{k}hop':rms(x-views[k]) for k in (1,2)}
    # Sensitivity: neighbour means without self-loops or symmetric degree scaling.
    edges=raw['edges'];b=sparse.coo_matrix((np.ones(2*len(edges)),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=a.shape).tocsr()
    degree=np.asarray(b.sum(axis=1)).ravel()
    b=b+sparse.diags((degree==0).astype(float));b=sparse.diags(1/np.maximum(1,degree))@b
    neighbour=b@x
    metrics['neighbor_mean_1hop']=rms(x-neighbour)
    metrics['neighbor_mean_2hop']=rms(x-b@neighbour)
    result={'method':{'residual':'e = human win fraction - clipped spatial OOF prediction',
                     'features':'Same label-free transductive standardization as existing model; graph nodes are walk segments',
                     'primary_difference':'RMS(X - A_hat^k X) over standardized feature dimensions; k=1,2',
                     'sensitivity_difference':'RMS(X - B^k X); B is row-normalized adjacency without self loops (isolates retain self)',
                     'selected_error':'absolute OOF residual with existing estimator/hyperparameters, after removing training labels on any test walk segment; beauty uses purged fold-training mean',
                     'graph_harm':'abs(error_khop_Ridge_alpha100) - abs(error_0hop_Ridge_alpha100); positive means graph worse',
                     'intervals':f'{repetitions} cluster bootstrap resamples of 1 km spatial blocks; exploratory unadjusted 95% intervals',
                     'controls':['log1p human comparison count','log1p graph degree','self feature RMS','distance from image to walk segment','OOF fold indicators'],
                     'quartiles':'Equal-count bins sorted by discrepancy; ties may straddle bins',
                     'caveats':['Estimator/hyperparameter choices reused original spatial CV; diagnostic folds additionally purge identical test-road inputs from training. This is not independent test performance.',
                                'OOF models share training data and nearby blocks may remain dependent; cluster CIs are approximate.',
                                'Multiple dimensions/metrics are exploratory, no family-wise significance claim.',
                                'Correlation is not evidence that neighbour difference causes prediction error.',
                                'Map features, not street-view visual embeddings. Wealthiness is diagnostic only, excluded from recommendations.']},
            'source_sha256':{f:hashlib.sha256((SOURCE/f).read_bytes()).hexdigest() for f in ['perception.json','graph_features.npz','adjacency.npz']},
            'n_walk_segments':len(x),'features_per_hop':x.shape[1],'dimensions':{}}
    records=[];plots={}
    for field in FIELDS:
        points=[p for p in stored['points'] if field in p['attributes'] and p['attributes'][field][1]>0]
        idx=np.array([p['edge'] for p in points]);counts=np.array([p['attributes'][field][1] for p in points])
        y=np.array([p['attributes'][field][0]/p['attributes'][field][1] for p in points])
        groups=np.array([f"{int(p['xy'][0]//1000)}:{int(p['xy'][1]//1000)}" for p in points])
        folds=list(GroupKFold(n_splits=min(5,len(np.unique(groups)))).split(idx,y,groups))
        selected=stored['report']['dimensions'][field]['selected'];prediction={k:np.full(len(points),np.nan) for k in (0,1,2)}
        baseline=np.full(len(points),np.nan);fold_ids=np.full(len(points),-1);shared=0;removed=0;affected=0
        original={k:np.full(len(points),np.nan) for k in (0,1,2)};original_baseline=np.full(len(points),np.nan)
        for fold,(train,test) in enumerate(folds):
            overlap=set(idx[train])&set(idx[test]);shared+=len(overlap);fold_ids[test]=fold
            assert not set(groups[train])&set(groups[test])
            original_baseline[test]=np.average(y[train],weights=np.sqrt(counts[train]))
            for k in (0,1,2):
                model=Ridge(alpha=100).fit(z[k][idx[train]],y[train],sample_weight=np.sqrt(counts[train]))
                original[k][test]=np.clip(model.predict(z[k][idx[test]]),0,1)
            keep=~np.isin(idx[train],idx[test]);removed+=int((~keep).sum());affected+=int(np.isin(idx[test],list(overlap)).sum())
            train=train[keep]
            assert not set(idx[train])&set(idx[test])
            baseline[test]=np.average(y[train],weights=np.sqrt(counts[train]))
            for k in (0,1,2):
                model=Ridge(alpha=100).fit(z[k][idx[train]],y[train],sample_weight=np.sqrt(counts[train]))
                prediction[k][test]=np.clip(model.predict(z[k][idx[test]]),0,1)
        # Verify exact reproduction of previously recorded alpha=100 trial errors.
        for k,pred in original.items():
            assert np.isfinite(pred).all()
            expected=next(t['spatial_cv_mse'] for t in stored['report']['dimensions'][field]['all_trials'] if t['hops']==k and t['alpha']==100)
            assert np.isclose(np.mean((pred-y)**2),expected,rtol=1e-8,atol=1e-10),(field,k)
        assert selected['alpha'] in (None,100),'Update diagnostic to reproduce selected regularization'
        original_selected=original_baseline if selected['hops'] is None else original[selected['hops']]
        assert np.isclose(np.mean((original_selected-y)**2),selected['spatial_cv_mse'],rtol=1e-8,atol=1e-10)
        pred=baseline if selected['hops'] is None else prediction[selected['hops']]
        error=y-pred;absolute=np.abs(error);delta={k:np.abs(y-prediction[k])-np.abs(y-prediction[0]) for k in (1,2)}
        folds_onehot=np.eye(len(folds))[fold_ids][:,1:]
        covariates=np.column_stack([np.log1p(counts),np.log1p(degree[idx]),rms(x)[idx],np.array([p['attachment_m'] for p in points]),folds_onehot])
        row={'n':len(points),'unique_walk_segments':len(set(idx)),
             'leakage_audit':{'original_shared_road_fold_pairs':shared,'training_rows_purged_across_folds':removed,'test_rows_with_original_shared_road':affected,'remaining_shared_road_fold_pairs':0},'selected_model':selected,
             'purged_selected_mse':float(np.mean(error**2)),
             'selected_mae':float(absolute.mean()),'mae_by_hops':{str(k):float(np.abs(y-p).mean()) for k,p in prediction.items()},
             'mean_graph_harm':{str(k):float(d.mean()) for k,d in delta.items()},'associations':{}}
        for mi,(metric,values) in enumerate(metrics.items()):
            values=values[idx];k=1 if metric.endswith('1hop') else 2
            row['associations'][metric]={'absolute_error':association(values,absolute,groups,covariates,repetitions,20261129+mi),
                'graph_harm':association(values,delta[k],groups,covariates,repetitions,20262129+mi),
                'absolute_error_quartiles':quartiles(values,absolute),'graph_harm_quartiles':quartiles(values,delta[k])}
        result['dimensions'][field]=row;plots[field]=(metrics['model_input_2hop'][idx],absolute,delta[2])
        for i,p in enumerate(points):
            records.append({'dimension':field,'point_id':p['id'],'walk_segment':int(idx[i]),'spatial_block':groups[i],'fold':int(fold_ids[i]),
                            'human_win_fraction':y[i],'comparisons':int(counts[i]),'oof_prediction':pred[i],'residual':error[i],'absolute_error':absolute[i],
                            'oof_0hop':prediction[0][i],'oof_1hop':prediction[1][i],'oof_2hop':prediction[2][i],
                            'graph_harm_1hop':delta[1][i],'graph_harm_2hop':delta[2][i],
                            **{metric:values[idx[i]] for metric,values in metrics.items()}})
        main=row['associations']['model_input_2hop']
        print(field,'n',len(points),'error rho',round(main['absolute_error']['spearman_rho'],3),
              'graph harm rho',round(main['graph_harm']['spearman_rho'],3),flush=True)
    (DEST/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    with (DEST/'sample_residuals.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'font.size':10})
    for kind,column,title,filename in [('absolute_error',1,'Does local feature disagreement predict error?','absolute_error.png'),
                                      ('graph_harm',2,'Does local feature disagreement make graph context less useful?','graph_harm.png')]:
        fig,axes=plt.subplots(2,3,figsize=(14,8.2),layout='constrained')
        for ax,field in zip(axes.flat,FIELDS):
            xx,absolute,delta=plots[field];yy=(absolute,delta)[column-1]
            ax.scatter(xx,yy,s=12,alpha=.25,color='#517a8c',edgecolor='none')
            q=quartiles(xx,yy);ax.plot([v['median_difference'] for v in q],[v['mean_error'] for v in q],'-o',color='#b85f35',lw=2,ms=6,label='Quartile mean')
            association_row=result['dimensions'][field]['associations']['model_input_2hop'][kind]
            r=association_row['spearman_rho'];lo,hi=association_row['block_bootstrap_95_ci']
            ax.set_title(f"{NAMES[field]} (n={result['dimensions'][field]['n']})",loc='left',fontweight='bold')
            ax.text(.98,.97,f'Spearman rho = {r:.2f}\nBlock bootstrap CI [{lo:.2f}, {hi:.2f}]',transform=ax.transAxes,ha='right',va='top',fontsize=9,bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'})
            if kind=='graph_harm':ax.axhline(0,color='#394c48',lw=.8,ls='--')
            else:ax.set_ylim(bottom=0)
            ax.grid(alpha=.15);ax.set_xlabel('RMS difference: own vs two-hop graph features')
            ax.set_ylabel('Absolute road-purged spatial OOF error' if kind=='absolute_error' else '|error 2-hop| - |error 0-hop|')
        fig.suptitle(title+'\nRoad-purged spatial CV; exploratory associations, not causal effects',fontsize=15,fontweight='bold')
        fig.savefig(DEST/filename,dpi=170);plt.close(fig)
    print('Saved',DEST,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--bootstrap',type=int,default=1000)
    args=parser.parse_args()
    if args.bootstrap<100:parser.error('Use at least 100 block bootstrap replicates')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',category=RuntimeWarning);main(args.bootstrap)
