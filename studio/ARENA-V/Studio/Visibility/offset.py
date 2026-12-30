"""Exploratory challengers. Keep the score axis fixed and change just one coefficient."""
from scores import load,axes,factors,rules
import numpy as np

def overlap(s):
    """Best possible constant query-side correction. Both wins must be strict."""
    _,_,b,c=factors(s)
    low,high=b-c,b+c
    good=c>0
    ends=np.unique(np.r_[low[good],high[good]])
    if len(ends)<2:return 0,0.
    cand=(ends[1:]+ends[:-1])/2
    hits=((low[:,None]<cand)&(cand<high[:,None])).sum(0)
    i=np.argmax(hits)
    return int(hits[i]),float(cand[i])

def compare(size):
    h=load(size)['last'][...,1,:].astype(float)
    d,u,_=axes(h[:32,:,0])
    rows=[]
    for axis in (d,u):
        offset=factors(h[:32,:,0]@axis)[2].mean()
        for book in (0,1):
            s=h[32:,:,book]@axis
            raw=rules(s)[:,1]
            adjusted=rules(s-offset*np.array([-1.,1.]))[:,1]
            best,k=overlap(s)
            opt=rules(s-k*np.array([-1.,1.]))[:,1]
            assert best==int(opt.sum())
            rows.append((int(raw.sum()),int(adjusted.sum()),best))
            print(size,'mean' if axis is d else 'orthogonal','book',book,rows[-1],
                  'fit offset',round(float(offset),5),'one oracle offset',round(k,5))
    return rows

if __name__=='__main__':
    for size in (256,500):compare(size)
