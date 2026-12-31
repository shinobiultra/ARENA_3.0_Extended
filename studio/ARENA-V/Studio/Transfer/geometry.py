"""Exploratory follow-up to the frozen two-encoder endpoint."""
from evaluate import MODELS,load_scores,weights,strata,average,score,effects
from math import comb
from fractions import Fraction
from collections import defaultdict
import numpy as np


def residuals(x,y,b):
    out=x.astype(float)
    for _,_,ix,_ in strata(y,b):out[ix]-=out[ix].mean(0)
    return out


def corr(x,w):
    r=x-w@x
    denom=np.prod(np.sqrt(w@(r**2)))
    if not denom:return np.nan
    return (w@np.prod(r,axis=1))/denom


def overlap(n,a,b):
    return {k:Fraction(comb(a,k)*comb(n-a,b-k),comb(n,b))
            for k in range(max(a+b-n,0),min(a,b)+1)}


def null_primary(f,y,b):
    # Equal breed sizes on the primary panel. A cat contributes 25 units per event
    # and a dog contributes 12 units per event, out of 9,600.
    pmf={0:Fraction(1)}
    units=0
    for s,k,ix,w in strata(y,b):
        assert len(ix)==16 and np.isclose(w*9600/16,[25,12][s])
        scale=[25,12][s]
        law=overlap(len(ix),*map(int,f[ix].sum(0)))
        units+=scale*f[ix].all(1).sum()
        new=defaultdict(Fraction)
        for i,p in pmf.items():
            for j,q in law.items():new[i+scale*j]+=p*q
        pmf=dict(new)
    assert sum(pmf.values())==1
    return int(units),pmf


def projections(tape,model):
    j=MODELS.index(model)
    x=tape[model].astype(float)
    t=tape[model+'_text'].astype(float).reshape(2,2,-1)
    v=(t[:,0]-t[:,1]).mean(0)
    dn=np.linalg.norm(v)
    u=v/dn
    shift=x[:,1]-x[:,2]
    norm=np.linalg.norm(shift,axis=1)
    assert np.all(norm>0)
    sign=1-2*tape['label'].astype(float)
    effect=(shift@v)*sign*tape[model+'_scale']
    square=(shift@u/norm)**2
    z=tape['logits'][:,j].astype(float)
    m=(z[...,0]-z[...,1])*sign[:,None,None]
    return effect,square,m


def report(d):
    y,b=d['label'],d['breed']
    w=weights(y,b)
    m,f,joint=score(d)
    print(d['panel'].item(),'n',len(w))
    print('Species · CLIP flip, SigLIP flip, joint flip')
    for s in [0,1]:
        mask=y==s
        print(['Cat','Dog'][s], average(f[mask],w[mask]*2),w[mask]@joint[mask]*2)
    lo,hi=np.zeros(2)
    for s,k,ix,v in strata(y,b):
        x,z=f[ix].mean(0)
        lo+=v*max(0,x+z-1)
        hi+=v*min(x,z)
    print('Fixed within-breed flip counts imply joint range',lo,hi)
    if d['panel'].item()=='primary':
        observed,law=null_primary(f,y,b)
        assert np.isclose(observed/9600,w@joint)
        mean=sum(v*p for v,p in law.items())/9600
        assert np.isclose(float(mean),effects(f,y,b)['expected_same_breed'])
        print('Weighted units',observed,'of 9600 · possible weighted totals',len(law),'null mean',float(mean))
        print('Exact upper and lower tail probabilities (both inclusive)',
              *[float(sum(p for v,p in law.items() if op(v,observed))) for op in [int.__ge__,int.__le__]])
    print('Correlation between systems, overall and centered within breed')
    for name,x in [('flip',f),('control margin',m[:,:,2]),('word margin',m[:,:,1]),('effect',m[:,:,1]-m[:,:,2])]:
        print(name,corr(x,w),corr(residuals(x,y,b),w))
    for k in MODELS:
        e,s,M=projections(d,k)
        true=(M[:,1]-M[:,2]).mean(1)
        print(k,'squared fraction',w@s,'max shift discrepancy',abs(e-true).max())
        print('flip rates by template',w@((M[:,2]>0)&(M[:,1]<0)),
              'word template decision disagreements',np.sum(np.prod(M[:,1],1)<0))
    print()

if __name__=='__main__':
    import sys
    for panel in sys.argv[1:] or ['primary','extension']:report(load_scores(panel))
