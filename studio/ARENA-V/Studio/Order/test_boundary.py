"""Independent direct-margin verification of the Order panel and two exploratory follow-ups.

The optional --csv argument names a new file to receive each breed's deletion estimate.
"""
from pathlib import Path
import argparse
import csv
import numpy as np


def read(studio):
    tables=[]
    for folder in ('Order','Pets'):
        with np.load(studio/folder/'primary.npz',allow_pickle=False) as t:
            tables.append({k:t[k] for k in ('id','breed','label','source','rank','logits','prefix','letters','top')})
    for k in ('id','breed','label','source','rank','prefix','letters'):
        np.testing.assert_array_equal(tables[0][k],tables[1][k])
    return tables


def direct(t):
    """Minimum across the two orders of the correct-minus-incorrect letter margin."""
    gold=np.array([[330,389],[389,330]])[t['label']][:,None,:]
    np.testing.assert_array_equal(t['letters'],[330,389])
    np.testing.assert_array_equal(t['prefix'],[19842,42])
    gap=-np.diff(t['logits'].astype(float),axis=-1)[...,0]
    assert np.isfinite(gap).all() and (gap!=0).all()
    m=np.where(gold[...,None]==330,gap,-gap).min(axis=2)
    top=t['top']
    fmt=(top[...,0]==19842)&(top[...,1]==42)&np.isin(top[...,2],[330,389])
    immediate=np.isin(top[...,0],[330,389])
    assert not (immediate&fmt).any()
    # Read a direct letter only when it was the greedy maximum at the prompt itself.
    either=np.where(fmt,top[...,2],np.where(immediate,top[...,0],-1))
    forced=np.where(gap[...,1]>0,330,389)
    observed=immediate|fmt
    np.testing.assert_array_equal(either[fmt],forced[fmt])
    np.testing.assert_array_equal(either[immediate],np.where(gap[...,0]>0,330,389)[immediate])
    return m,fmt,immediate,either,forced,gold,observed


def audit_parser(t,size):
    m,fmt,direct_hit,either,forced,gold,observed=direct(t)
    count=lambda x:x.sum((0,2))
    eq=np.testing.assert_array_equal
    if size==500:
        eq(count(fmt),[1137,719,1040])
        eq(count(direct_hit),[47,465,144])
        eq(count(direct_hit&(either==gold)),[47,7,144])
        eq(count(direct_hit&(either==389)),[47,462,144])
        assert observed.all()
        eq(count(either!=forced),[0,3,0])
        eq(count(either==gold),[1037,330,1051])
        eq(count(forced==gold),[1037,333,1051])
        eq(((either==gold)&fmt).all(2).sum(0),[415,0,350])
        eq((either==gold).all(2),(forced==gold).all(2))
        eq((either==gold).all(2).sum(0),[445,0,460])
    else:
        eq(count(fmt),[1068,1118,1032])
        eq(count(direct_hit),[2,2,1])
        eq(count(~observed),[114,64,151])
        eq((either==gold).all(2).sum(0),[25,0,11])
        eq((forced==gold).all(2).sum(0),[37,0,20])
    # Reading an absent letter as an error is the specified strict convention.
    eq((m[...,1]>0),(forced==gold).all(2))
    print(size,'exact prefix counts',count(fmt),'direct',count(direct_hit),'unresolved',count(~observed))
    return m


def audit_pairs(tables):
    big,small=tables
    first,second=[audit_parser(t,n) for t,n in zip(tables,(500,256),strict=True)]
    y=big['label']
    order=np.concatenate([np.unique(big['breed'][y==s]) for s in (0,1)])
    members=np.array([np.flatnonzero(big['breed']==b) for b in order])
    kinds=y[members[:,0]]
    eq=np.testing.assert_array_equal
    close=np.testing.assert_allclose
    eq(np.bincount(kinds),[12,25])
    eq(members.shape,[37,16])
    eq(y[members],np.tile(kinds[:,None],(1,16)))
    w=np.where(y==0,1/384,1/800)
    def both(m,site):return m[:,0,site]>0
    effect=lambda m:both(m,1).astype(float)-both(m,0)
    d=np.column_stack([effect(m) for m in (first,second)])
    close(w@d,[.0901041666666667,-.15875])
    close([d[y==0].mean(0),d[y==1].mean(0)],[[1/192,-60/192],[70/400,-2/400]])
    for m,expected in zip((first,second),([-.5366666666666666,-.7659375],[-.2371875,-.0480208333333333]),strict=True):
        close(w@((m[:,1]>0).astype(float)-(m[:,2]>0)),expected)
    ds=d[members].mean(1)
    eq(order[ds.prod(1)<0],[1,7,8,27,28,4,11,13,29,32])
    rows=[]
    for j,key in enumerate(order):
        result=np.mean([ds[(order!=key)&(kinds==s)].mean(0) for s in (0,1)],axis=0)
        name=big['id'][members[j,0]].rsplit('_',1)[0]
        rows.append((key,kinds[j],name,*ds[j],*np.round(result,8)))
    discard=np.array([r[-2:] for r in rows])
    close(discard.min(0),[.07613636,-.17295455])
    close(discard.max(0),[.10170455,-.14738636])
    # Use one matrix of complete-image multiplicities. Every column is one original photo.
    rng=np.random.default_rng(161803)
    n=20000
    counts=np.empty((n,len(w)),dtype=np.uint8)
    for indices in members:
        drawn=rng.integers(16,size=(n,16))
        key=drawn+16*np.arange(n)[:,None]
        counts[:,indices]=np.bincount(key.ravel(),minlength=n*16).reshape(n,16)
    eq(counts.sum(1),np.full(n,len(w)))
    def samples(x):
        return np.einsum('ij,j->i',counts,w*x)
    def p05(x):
        return float(np.quantile(samples(x),.05))
    close([p05(d[:,0]),p05(d[:,1])],[.0554166666666667,-.1952083333333333])
    print('Independent weighted site effects',w@d)
    # The worst paired difference over a box of separate logit errors is monotone in radius.
    now,later=first[:,0].T
    def worst(e):
        return (later>2*e).astype(float)-(now > -2*e)
    for e,target in [(.002,.0540625),(.01,.04104166666666667),(.02,.02020833333333333)]:
        close(p05(worst(e)),target)
    # Exactly representable input differences. At an equality use strict correctness.
    edge=np.float64(.01656627655029296875)
    right=np.nextafter(edge,np.inf)
    close(p05(worst(edge)),.03083333333333333)
    close(p05(worst(right)),.02958333333333333)
    flip=np.flatnonzero(worst(edge)!=worst(right))
    eq(big['id'][flip],['american_bulldog_29'])
    assert now[flip[0]]==-2*edge
    print('First boundary',edge,'passes at equality and fails immediately above under worst-case errors.')
    return rows


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--studio',type=Path,default=Path(__file__).resolve().parents[1])
    args.add_argument('--csv',type=Path)
    opt=args.parse_args()
    rows=audit_pairs(read(opt.studio))
    if opt.csv is not None:
        with opt.csv.open('x',encoding='utf-8',newline='') as f:
            writer=csv.writer(f,lineterminator='\n')
            writer.writerow(['breed','label','breed_name','delta500','delta256','drop500','drop256'])
            writer.writerows(rows)
