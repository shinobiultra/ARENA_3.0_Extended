"""Offline reduction of Apache-2.0 release files. See NOTICE, LICENSE and README for provenance.

No downloaded Python is executed. New work: retain only numerical outcomes, class indices,
bootstrap order, summary scores and reference coordinates. No prompts or documents.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from urllib.request import urlopen

HERE=Path(__file__).resolve().parent
REV='48a597e4ca82092d8623e0b2718f39ab21e5c97f'
BASE='https://raw.githubusercontent.com/safety-research/nla-release/'+REV+'/figures/'
FILES=json.loads((HERE/'inputs.json').read_text())
FAMILIES=['baseline','multilayer','multiscale','attnpool']
RUNS=[f'{f}_s{i}' for f in FAMILIES for i in range(1,4)]
ANCHORS=['sft_baseline_966','sft_multilayer_952','sft_attnpool_952']
LANES=['natlang','blog','period','hint','math','taboo','steer']


def verified(folder,relative,download=False):
    path=folder/relative
    if download and not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with urlopen(BASE+relative,timeout=240) as r:data=r.read()
        if hashlib.sha256(data).hexdigest()!=FILES[relative]:raise ValueError(relative)
        with path.open('xb') as f:f.write(data)
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=FILES[relative]:raise ValueError(relative)
    return json.loads(data)


def reduce(src,dst,fetch=False):
    dst.mkdir(parents=True,exist_ok=True)
    def load(name):return verified(src,name+'.json',fetch)
    def ev(name):return load('work/evals/'+name)
    rec=[load('receipts/fig_'+m+'_curves') for m in ['score','change']]
    assert all(r['runs']==RUNS for r in rec)
    ref=[ev('trajectories/'+m)['lanes'] for m in ['score_ci','item_bootstrap_ci']]
    latent=ev('latent/cell_scores')
    hint=ev('hint/summary')
    taboo=ev('taboo/recovery_traj')['taboo_recovery']
    steer=ev('steering/delta_vs_iter100')['series']['steer']
    warm=ev('steering/warmstart_steer')['runs']
    # Preserve the three distinct warm starts and explicitly map each later run to one.
    aindex=np.array([ANCHORS.index(warm[r]['anchor_cell']) for r in RUNS])
    assert np.array_equal(aindex,[0]*3+[1]*6+[2]*3)
    for lane in LANES:
        times=[0,100,200,300,400,450,500] if lane!='steer' else [0,100,200,300,400,500]
        names=ANCHORS+[f'{r}_{t}' for t in times[1:] for r in RUNS]
        indices=np.vstack((aindex,np.arange(3,len(names)).reshape(-1,len(RUNS))))
        extras={}
        if lane=='math':
            D=ev('math/grades')['cells']
            ids=sorted(set().union(*(D[c].keys() for c in names)))
            labels=np.zeros(len(ids),int)
            def grade(s):
                if len(s)!=5 or None in s:return -1
                return sum(v in ('mechanism','worked') for v in s)
            hits=np.array([[grade(D[c].get(k,[])) for k in ids] for c in names],np.int8)
            X=np.where(hits>=0,(hits>0).astype(float),np.nan)
            extras.update(hits=hits,delta_order=np.argsort([int(v.split(':')[1]) for v in ids]))
            # There is no separate rounded per-cell summary for this lane.
            points=np.nanmean(X,axis=1)[indices]
        else:
            d=ev('trajectories/peritem/'+lane)
            ids=d['item_ids']
            assert len(ids)==len(set(ids))
            labels=np.unique(d.get('item_labels',[0]*len(ids)),return_inverse=True)[1]
            if lane=='hint':assert set(d['item_labels'])=={0,1}
            X=np.array([d['cells'][c] for c in names],float)
            if lane=='steer':
                # alpha=1 reads only. The publication pools reads for the line and
                # gives carriers equal weight within a concept for the item intervals.
                num,den=X[:,:,0],X[:,:,1]
                extras.update(reads=den.astype(np.int8))
                X=num/den
                points=np.array([[warm[r]['anchor'] if t==0 else warm[r]['100']+steer[r][str(t)]
                                  for r in RUNS] for t in times])
            else:
                def published(c):
                    if lane=='hint':return hint[c]['nla']
                    if lane=='taboo':
                        r,t=c.rsplit('_',1)
                        return taboo[r][t]
                    return latent[lane][c]['score']
                points=np.array([published(c) for c in names])[indices]
        assert X.shape==(len(names),len(ids))
        assert np.all(np.isfinite(X).any(0)) and np.all(np.isfinite(X[3:]).any(0))
        assert len(ids)==ref[0][lane]['n_items']==ref[1][lane]['n_items']
        def array(table,axis):return np.array([table[str(t)] for t in axis])
        for i,k in enumerate(['score','change']):
            extras[k+'_line']=array(rec[i][k][lane],times[i:])
            extras[k+'_ci']=array(rec[i]['ci'][lane],times[i:])
            extras[k+'_point']=array(ref[i][lane]['point' if not i else 'point_delta'],times[i:])
            extras[k+'_interval']=array(ref[i][lane]['ci'],times[i:])
        assert np.isfinite(points).all()
        with (dst/(lane+'.npz')).open('xb') as f:
            np.savez_compressed(f,lane=lane,X=X,labels=labels,indices=indices,runs=RUNS,times=times,
                                names=names,published=points,**extras)
        print(lane,len(ids),len(names),'missing cells x items',np.isnan(X).sum())


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path,help='Path to figures/ in the pinned release or a fresh cache')
    p.add_argument('--dest',required=True,type=Path)
    p.add_argument('--download',action='store_true',help='Fetch missing JSON inputs from the pinned commit')
    a=p.parse_args()
    reduce(a.root,a.dest,a.download)
