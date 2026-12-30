"""Fit and freeze all readouts on the 592 *blank* primary images."""
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Transfer'))
from evaluate import MODELS,load_scores,digest

def unit(x):
    x=np.asarray(x,float)
    n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.all(n>0) or not np.isfinite(n).all():raise ValueError('bad vector')
    return x/n

def centroid(x,y,b):
    # Reweight breeds within species. Works for one or two pseudo-classes per breed.
    means=[]
    for s in (0,1):
        chosen=np.unique(b[y==s])
        if not len(chosen):raise ValueError('missing species')
        means.append(np.mean([x[(y==s)&(b==i)].mean(0) for i in chosen],0))
    return np.stack(means)

def contrast(x,C):
    return (x-C.mean(0))@(C[0]-C[1])

def fit(d):
    y,b=d['label'],d['breed']
    breeds=np.unique(b)
    assert np.array_equal(breeds,np.arange(1,38)) and len(b)==592
    ids=np.random.default_rng(5489).choice(breeds,12,replace=False)
    perm=(~np.isin(b,ids)).astype(int)
    toss=np.ones(len(y),int)
    rng=np.random.default_rng(5490)
    for i in breeds:
        ix=np.flatnonzero(b==i)
        assert len(ix)==16 and len(set(y[ix]))==1
        toss[rng.choice(ix,8,replace=False)]=0
    z=dict(permuted=perm,random=toss,breeds=breeds,primary_ids=d['id'])
    for model in MODELS:
        x=unit(d[model][:,0])
        z[model]=centroid(x,y,b)
        z[model+'_permuted']=centroid(x,perm,b)
        z[model+'_random']=centroid(x,toss,b)
        z[model+'_omit']=np.stack([centroid(x[b!=i],y[b!=i],b[b!=i]) for i in breeds])
    return z

def fingerprint(x):
    p=HERE/'heads.npz'
    if digest(p)!='3c49bba80eeb7aa7c5e50cc3930539a55b6bf5354b6ef2b12768314de1d45313':
        raise ValueError('reader hash mismatch')
    with np.load(p,allow_pickle=False) as data:
        assert set(data)==set(x)
        for k in x:
            if x[k].dtype.kind=='f':
                np.testing.assert_allclose(x[k],data[k],atol=2e-14,rtol=0)
            else:np.testing.assert_equal(x[k],data[k])
        result=dict(data)
    print('Centroid archive',digest(p))
    return result

if __name__=='__main__':
    d=load_scores('primary')
    a=fingerprint(fit(d))
    print('Actual and pseudo-cat overlap in breeds',len(np.unique(d['breed'][(d['label']==0)&(a['permuted']==0)])))
