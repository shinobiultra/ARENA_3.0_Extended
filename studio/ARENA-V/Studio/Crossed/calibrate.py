"""Fit once from 3,077 pairs. The held evaluation is a separate command."""
from pathlib import Path
import math, json, argparse
import numpy as np
HERE=Path(__file__).resolve().parent

def counts(y,b):
    # Units per species are an exact common multiple of every group denominator.
    den=np.zeros(len(y),int)
    assert set(y)=={0,1}
    for s in (0,1):
        ids=np.unique(b[y==s])
        for a in ids:
            keep=b==a
            assert np.all(y[keep]==s)
            den[keep]=len(ids)*int(keep.sum())
    units=math.lcm(*map(int, np.unique(den)))
    w=[units//int(q) for q in den]
    for s in (0,1):assert sum(k for k,a in zip(w,y) if a==s)==units
    return units,w

def exact(scores,y,b):
    assert scores.shape==(len(y),2) and np.isfinite(scores).all()
    key=np.where(y==0,scores.min(1),scores.max(1)).astype(float)
    units,w=counts(y,b)
    # Start below all edges, where all cats and no dogs are correct on both.
    jumps={}
    for t,s,q in zip(key,y,w):
        jump=jumps.setdefault(float(t),[0,0])
        jump[int(s)]+=q
    a,d=units,0
    prev=-math.inf
    records=[]
    for end in sorted(jumps)+[math.inf]:
        c=(prev+end)/2 if prev!=-math.inf and end!=math.inf else (prev+1 if end==math.inf else end-1)
        if not prev<c<end:raise ArithmeticError('threshold not representable')
        records.append((a,d,c))
        if end!=math.inf:
            l,r=jumps[end];a-=l;d+=r;prev=end
    assert a==0 and d==units
    best={}
    for key in ['mean','min']:
        def rank(v):
            u,v,_=v
            return (u+v,min(u,v)) if key=='mean' else (min(u,v),u+v)
        a,d,t=max(records,key=rank)
        ok=np.all((scores-t)*(1-2*y.astype(float)[:,None])>0,1)
        assert [sum(w[i] for i in np.flatnonzero(ok&(y==s))) for s in [0,1]]==[a,d]
        best[key]=dict(t=t,cat=a/units,dog=d/units,mean=(a+d)/(2*units))
    return best

def fit():
    from classify import read,compare,fit as centers,load_scores,fingerprint
    d,z=read()
    head=fingerprint(centers(load_scores('primary')))
    y,b=d['label'],d['breed']
    out={}
    for j,k in enumerate(['clip','sig']):
        scores,_=compare(d,z,head,k,j)
        out[k]={s:exact(scores[s][:,[1,3]],y,b) for s in ('native','blankfit','short','photo')}
    return out

def apply(d,rules):
    y,b=d['label'].astype(int),d['breed']
    X=d['scores'][:,:,[0,8191],1].astype(float)
    assert X.shape==(148,2,2)
    assert d['panel'].item()=='hold'
    assert all(len(set(y[b==g]))==1 and (b==g).sum()==4 for g in np.unique(b))
    results={}
    for k,t in [('original',0.),('mean',rules['mean']['t']),('min',rules['min']['t'])]:
        ok=((X-t)*(1-2*y[:,None,None])>0).all(2)
        rating=np.stack([ok[y==s].mean(0) for s in (0,1)])
        if k=='original':
            baseline=ok
            worse=rating.argmin(0)
        print(k,'threshold',round(t,8))
        for j in range(2):
            sel=y==worse[j]
            a=baseline[sel,j];v=ok[sel,j]
            print(j,'cat dog correct',[(int(ok[y==s,j].sum()),int((y==s).sum())) for s in (0,1)],
                  'mean min',np.round([rating[:,j].mean(),rating[:,j].min()],6),
                  'original worse species',worse[j],'gains losses',int((v&~a).sum()),int((a&~v).sum()))
        results[k]=rating
    base=results['original'];alt=results['min']
    # Each mean is a rational with denominator dividing 2*lcm(48,100).
    diff_min=alt.min(0)-base.min(0)
    diff_mean=alt.mean(0)-base.mean(0)
    print('Minimum change',diff_min,'Mean change',diff_mean)
    print('Decision',bool(np.all((diff_min>=.15-1e-12)&(diff_mean>=-.02-1e-12))))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lock',action='store_true')
    p.add_argument('--held',action='store_true')
    a=p.parse_args()
    file=HERE/'offsets.json'
    r=fit()
    if a.lock:
        if a.held:raise ValueError('fit must precede evaluation')
        with file.open('x') as f:json.dump(r,f,indent=2)
    kept=json.loads(file.read_text())
    for encoder in kept:
        for reader in kept[encoder]:
            for rule,row in kept[encoder][reader].items():
                for k,v in row.items():
                    np.testing.assert_allclose(r[encoder][reader][rule][k],v,rtol=0,atol=2e-13)
    r=kept
    print(r['clip']['blankfit'])
    if a.held:
        import sys
        sys.path.insert(0,str(HERE.parent/'Coalitions'))
        from gates import read
        apply(read('hold'),r['clip']['blankfit'])
