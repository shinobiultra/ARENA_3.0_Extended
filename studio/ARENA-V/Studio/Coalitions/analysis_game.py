"""Replicate primary and descriptive results without any model imports."""
from gates import HERE,ALL,SINGLES,read,weights,choice,mean,margins
import numpy as np
from math import comb
import json
from pathlib import Path
INDICES=np.arange(8192)
SIZE=np.array([i.bit_count() for i in range(8192)])
MASS=np.array([1/(13*comb(12,k)) for k in range(13)])

def game(x,eps=.002):
    """Last axis mask. Return Shapley and marginal extremes, and reversal flags."""
    x=np.asarray(x,dtype=float)
    vals=[];lo=[];hi=[]
    for bit in SINGLES:
        ids=INDICES[(INDICES&bit)==0]
        delta=x[...,ids+bit]-x[...,ids]
        vals.append(delta@MASS[SIZE[ids]])
        lo.append(delta.min(-1))
        hi.append(delta.max(-1))
    phi=np.stack(vals,-1)
    lo=np.stack(lo,-1)
    hi=np.stack(hi,-1)
    np.testing.assert_allclose(phi.sum(-1),x[...,ALL]-x[...,0],rtol=0,atol=2e-8)
    return phi,lo,hi,(lo < -eps)&(hi > eps)

def mask_string(i):
    if i is None:return 'none'
    return ' '.join(map(str,np.flatnonzero(i&SINGLES)))

def groups(x):
    """x has shape [display, mask]."""
    T,F,L=margins(x)
    bottleneck=(np.minimum(F,L)-.5*T[:,None]).min(0)
    candidates=np.flatnonzero((INDICES>0)&(INDICES<4096)&(bottleneck>0)&(T.min()>1))
    winner=min(candidates,key=lambda i:(SIZE[i],-bottleneck[i],i),default=None)
    return winner,bottleneck,candidates

def passed(x,bit):
    t,f,l=margins(x)
    return (t>1)&(f[...,bit]>.5*t)&(l[...,bit]>.5*t)

def discover(d):
    x=mean(d)[:,:,0]
    best,_,cand=groups(x)
    pick=choice(d)
    return dict(pick=pick,group=None if best is None else int(best),
                members=mask_string(best),passing=len(cand))

def joint(a,d):
    smoke=read('smoke')
    assert a['config'].item()==d['config'].item()==smoke['config'].item()
    assert choice(a)==json.loads((HERE/'choice.json').read_text())
    for col in ('id','source'):
        assert not set(smoke[col]) & (set(a[col])|set(d[col]))
    for col in ('id','source'):assert not set(a[col])&set(d[col])
    rule=discover(a)
    assert rule==json.loads((HERE/'decisions.json').read_text())
    j=rule['pick']['head'];bit=1<<j
    gj=rule['group']
    x=mean(d)[:,:,0]
    best,limits,cand=groups(x)
    print('Locked head, group',j,mask_string(gj))
    print('Locked head by display',passed(x,bit),'primary pass',bool(passed(x,bit).all()))
    t,f,l=margins(x)
    if gj is not None:print('Discovery group held T F L pass',t,f[:,gj],l[:,gj],passed(x,gj))
    print('Hindsight, combined, count / winner',len(cand),mask_string(best))
    print('Any single head passes?',[int(k) for k,b in enumerate(SINGLES[:12]) if passed(x,b).all()])
    if best is not None:print('Hindsight T F L',t,f[:,best],l[:,best])
    y,b=d['label'],d['breed']
    w=weights(y,b)
    # First average within breed, then delete a group and recompute target weights.
    ratios=[]
    ix=[0,bit,ALL-bit,ALL]
    for g in np.unique(b):
        use=b!=g
        v=np.tensordot(weights(y[use],b[use]),d['scores'][use,:,:,0][:,:,ix].astype(float),axes=(0,0))
        start,first,last,end=v.T
        ratios.append([end-start,first-start,end-last,np.minimum(first-start,end-last)-.5*(end-start)])
    print('Leave breed out (T,F,L,bottleneck), columns lower / upper strips')
    print('minimum',np.min(ratios,axis=0),'maximum',np.max(ratios,axis=0))
    for k in [0,1]:
        for obs in [0,1]:
            z=d['scores'][:,k,:,obs].astype(float)
            avg=w@z
            T,F,L=margins(avg)
            p,low,high,_=game(avg)
            pi,_,_,reversal=game(z)
            np.testing.assert_allclose(w@pi,p,atol=1e-10)
            P,F0,L0=margins(z)
            print('\nDisplay',k,'observer',obs,'total',T,'weighted total quartiles',np.quantile(P,[.25,.5,.75],weights=w,method="inverted_cdf"))
            print('Highest first, Shapley among heads',np.argmax(F[SINGLES[:12]]),np.argmax(p[:12]))
            print('Highest last among heads',np.argmax(L[SINGLES[:12]]))
            print('Chosen head, weighted 10–90 percentile of first, last, Shapley')
            print(np.quantile(np.stack([F0[:,bit],L0[:,bit],pi[:,j]]),[.1,.9],axis=1,weights=w,method="inverted_cdf"))
            if obs==0:
                print('Positive, reversed behavior, T>1',w@(P>0),w@((z[:,0]<0)&(z[:,-1]>0)),w@(P>1))
                print('Selected passes separately on image (weighted)',w@passed(z,bit))
            print('First, last, Shapley, min and max marginal of weighted mean'+(', weight with sign changes' if not obs else ''))
            raw=[F[SINGLES],L[SINGLES],p,low,high]
            if obs==0:raw.append(w@reversal)
            print(np.round(np.stack(raw,1),6))
    print('Max error diagnostics, native, centroid (3 comparisons), then linear',d['checks'].max((0,1)))

if __name__=='__main__':
    import sys
    d=read('fit')
    if '--lock' in sys.argv:
        with (HERE/'decisions.json').open('x') as f:json.dump(discover(d),f,indent=2)
        print(discover(d))
    else:joint(d,read('hold'))
