"""Frozen inputs/protocol for a SoHo visual-label pilot; original data read-only."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from pyproj import Transformer
from shapely.geometry import shape
from shapely.ops import transform

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/soho_visual_pilot_2026-11-29'
DATA=ROOT/'data/annotations/nyc_streetview_v1'
MAP=ROOT/'data/processed/nyc-full-taxonomy/soho'
TASKS={'frontage':['A','B','C','D'],'door_density':['A','B','C'],'continuity':['A','B','C'],'stroll':['A','B','C','D','E']}
AUX=['frontage','door_density','continuity']
MODELS=['prior','map','image','map_image','map_aux','map_image_aux','oracle_map_human_aux']
SEED=20261129

def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,value):p.write_text(json.dumps(value,ensure_ascii=False,indent=2))

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'protocol.json').exists():
        frozen=read(OUT/'input_manifest.json')
        for rel,sha in frozen.items():assert digest(ROOT/rel)==sha,rel
        print('Existing frozen input manifest verified.',flush=True);return
    sys.path.insert(0,str(ROOT/'experiments'))
    from streetview_evaluate import load_responses,rating_votes
    responses=load_responses(DATA);votes=rating_votes(responses,include_unsure=True)
    manifest=read(DATA/'manifest.json')['blocks']['soho']
    blocks={f['properties']['block_id']:f for f in read(MAP/'blocks.geojson')['features']}
    ids=sorted(set(blocks)&set(manifest));n=len(ids);lookup={b:i for i,b in enumerate(ids)}
    to_m=Transformer.from_crs(4326,6538,always_xy=True).transform
    geometries=[transform(to_m,shape(blocks[b]['geometry'])) for b in ids]
    xy=np.array([[g.centroid.x,g.centroid.y] for g in geometries])
    groups=[f'{int(x//250)}:{int(y//250)}' for x,y in xy]
    places=read(MAP/'places.geojson')['features'];buildings=read(MAP/'buildings.geojson')['features'];walk=read(MAP/'walk.geojson')['features']
    coarse=sorted({f['properties']['category'].split('/')[0] for f in places})
    fine=sorted({f['properties']['category'] for f in places})
    names=['coarse:'+c for c in coarse]+['fine:'+c for c in fine]
    category_index={c:j for j,c in enumerate(names)}
    counts=np.zeros((n,len(names)));building_n=np.zeros(n);building_area=np.zeros(n)
    walk_n=np.zeros(n);walk_length=np.zeros(n);endpoints=defaultdict(Counter)
    for f in places:
        p=f['properties'];i=lookup.get(p['block_id'])
        if i is None:continue
        c=p['category'];counts[i,category_index['coarse:'+c.split('/')[0]]]+=1;counts[i,category_index['fine:'+c]]+=1
    for f in buildings:
        p=f['properties'];members=p['blocks']
        for b in members:
            i=lookup.get(b)
            if i is not None:building_n[i]+=1;building_area[i]+=p['area_m2']/max(1,len(members))
    for f in walk:
        p=f['properties'];i=lookup.get(p['block_id'])
        if i is None:continue
        walk_n[i]+=1;walk_length[i]+=p['length_m'];endpoints[i].update([p['u'],p['v']])
    area=np.array([g.area for g in geometries]);perimeter=np.array([g.length for g in geometries])
    totals=counts[:,:len(coarse)].sum(1)
    entropy=np.array([-sum((v/t)*np.log(v/t) for v in row if v>0) if t else 0 for row,t in zip(counts[:,:len(coarse)],totals)])
    extras=np.column_stack([area,perimeter,building_n,building_area,walk_n,walk_length,
                           [len(endpoints[i]) for i in range(n)],[sum(v>=3 for v in endpoints[i].values()) for i in range(n)],totals,totals/np.maximum(area/10000,.001)])
    x=np.column_stack([np.log1p(counts),np.log1p(extras),entropy,4*np.pi*area/perimeter**2])
    names+=['log_area','log_perimeter','log_building_count','log_building_area','log_walk_count','log_walk_length',
            'log_walk_endpoints','log_walk_junctions','log_poi_count','log_poi_density','coarse_entropy','compactness']
    all_images=[];block_images={};pano_sets={};hash_sets={};labels={};questions=read(DATA/'ratings.json')
    used=[DATA/'manifest.json',DATA/'ratings.json',DATA/'responses/001.jsonl',DATA/'responses/002.jsonl']+list(MAP.glob('*'))
    for b in ids:
        imgs=[]
        for record in manifest[b]:
            p=DATA/'images/soho'/b/record['file']
            if p.is_file():
                imgs.append({'file':str(p.relative_to(ROOT)),'pano_id':record['pano_id'],'sha256':digest(p),'date':record.get('date')});used.append(p)
        if not imgs:raise ValueError('No images: '+b)
        block_images[b]=imgs;all_images.extend(imgs);pano_sets[b]=sorted({v['pano_id'] for v in imgs});hash_sets[b]=sorted({v['sha256'] for v in imgs})
        labels[b]={}
        for task,classes in TASKS.items():
            people=votes.get(('soho',b,task),{})
            valid=[v for v in people.values() if v in classes];soft=[valid.count(c)/len(valid) if valid else 0 for c in classes]
            consensus=valid[0] if len(valid)==2 and len(set(valid))==1 else None
            labels[b][task]={'votes':people,'soft':soft,'consensus':consensus}
    protocol={'frozen_before_visual_fitting':True,'seed':SEED,'scope':'SoHo only; 67 street blocks, existing local imagery',
              'question':'Do human structural labels teach visual features useful beyond map-only and raw visual features for held-out stroll-type prediction?',
              'tasks':TASKS,'stroll_is':'Nominal exploration type, NOT an ordinal good/bad walkability score.',
              'primary_target':'Held-out stroll-type soft vote distribution; X excluded, each block total weight 1; no train/test block overlap.',
              'auxiliary_labels':AUX,'vision':'Frozen openai/clip-vit-base-patch32; mean normalized image embeddings per block; no image fine-tuning or upload.',
              'validation':'4 outer GroupKFold folds on fixed 250m centroid grid; purge training blocks sharing panorama ID or exact image hash with test blocks; same protection in 3-fold auxiliary cross-fitting.',
              'map_features':'Fixed full POI category/coarse counts, building count/area, walk size/endpoints/junctions, area/perimeter, density, entropy, compactness; no human labels or coordinates in predictors.',
              'classifier':'L2 logistic regression, C=1 fixed before fitting; training-only per-view StandardScaler, divided by sqrt(active dimensions) and sqrt(number of views); no hyperparameter search.',
              'probabilities':'5% uniform mixture for every model including prior, because tiny samples leave rare classes absent in some training folds.',
              'models':MODELS,'auxiliary_bottleneck':'Predict 3 structural labels from images; cross-fit these probabilities within each outer training fold before training stroll head; test aux probabilities fit only outer-training labels.',
              'oracle':'oracle_map_human_aux consumes actual structural annotations of test blocks; diagnostic upper bound only, not a deployable image inference result.',
              'metrics':{'primary':'soft-vote multiclass log loss, lower is better','secondary':['Brier score','macro F1 on unanimous non-X subset; labels with support in that subset','balanced accuracy on unanimous subset']},
              'uncertainty':'2000 paired bootstrap replicates of 250m blocks; exploratory unadjusted intervals, small single-area pilot.',
              'comparisons':['map_aux - map','map_image_aux - map_image','oracle_map_human_aux - map'],
              'negative_control':'50 joint-row permutations of the 3 auxiliary label profiles within each outer-training set; recompute auxiliary cross-fitting; original validation labels stay untouched.',
              'interpretation':'Reliability and visual predictability alone do not establish recommendation usefulness. A label-utility claim needs lower held-out stroll loss beyond map and raw image baselines; an independent area-preference blind evaluation is still required.',
              'known_limits':['Only two raters; ambiguous blocks remain soft targets, not silently discarded.', 'SoHo class imbalance and limited morphology contrast.', 'Same photo evidence informs both structural and stroll annotations; these are not independent on-site experience outcomes.', 'No citywide generalization or boundary-quality claim from this pilot.']}
    np.savez_compressed(OUT/'map_features.npz',x=x,xy=xy,ids=np.array(ids),groups=np.array(groups),feature_names=np.array(names))
    save(OUT/'labels.json',labels);save(OUT/'images.json',block_images)
    save(OUT/'input_manifest.json',{str(p.relative_to(ROOT)):digest(p) for p in sorted(set(used))})
    save(OUT/'protocol.json',protocol)
    print('Protocol frozen:',n,'blocks;',len(all_images),'images;',x.shape[1],'map features;',len(set(groups)),'spatial groups',flush=True)

if __name__=='__main__':prepare()
