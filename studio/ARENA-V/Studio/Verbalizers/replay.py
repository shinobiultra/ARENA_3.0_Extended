"""Re-derive Figures 13 & 14 of Bazzani and Mossing from numerical evaluation records.

Implementation uses weight matrices, within-tie masses and matrix products. One row of
weights per draw, shared by every run and training step within an evaluation.
"""
import argparse,os
from pathlib import Path
if __name__=='__main__':os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from prepare import ANCHORS, LANES, RUNS
HERE=Path(__file__).resolve().parent


def verify_alignment(d):
    """Check time, recipe and warm-start identities before averaging runs."""
    lane=d['lane'].item()
    times=[0,100,200,300,400,500] if lane=='steer' else [0,100,200,300,400,450,500]
    names=ANCHORS+[f'{run}_{step}' for step in times[1:] for run in RUNS]
    np.testing.assert_array_equal(d['times'],times)
    np.testing.assert_array_equal(d['runs'],RUNS)
    np.testing.assert_array_equal(d['names'],names)
    expected=np.arange(3,len(names)).reshape(-1,len(RUNS))
    np.testing.assert_array_equal(d['indices'],np.vstack(([0]*3+[1]*6+[2]*3,expected)))


def read(lane,folder=HERE/'data'):
    if lane not in LANES:raise ValueError(lane)
    with np.load(folder/(lane+'.npz'),allow_pickle=False) as f:d=dict(f)
    if d['lane'].item()!=lane:raise ValueError('wrong lane')
    n=len(d['labels'])
    m=len(d['names'])
    k=len(d['times'])
    assert d['X'].shape==(m,n) and d['published'].shape==(k,12)
    verify_alignment(d)
    assert (np.nanmin(d['X'])>=0) and (np.nanmax(d['X'])<=1)
    if lane=='math':
        np.testing.assert_equal(d['X'],np.where(d['hits']<0,np.nan,(d['hits']>0).astype(float)))
        np.testing.assert_equal(np.sort(d['delta_order']),np.arange(n))
    if lane=='steer':assert np.all((d['reads']>0)&(d['reads']<=3))
    return d


def auc(score,y,W):
    """For each draw, count wins plus half ties in weighted positive-negative pairs."""
    assert set(y)=={0,1} and np.isfinite(score).all()
    _,bin_index=np.unique(score,return_inverse=True)
    mask=np.eye(bin_index.max()+1)[bin_index]
    pos=W[:,y==1]@mask[y==1]
    neg=W[:,y==0]@mask[y==0]
    below=neg.cumsum(1)-neg/2
    pairs=pos.sum(1)*neg.sum(1)
    if not np.all(pairs>0):raise ValueError('AUROC needs both classes')
    return (pos*below).sum(1)/pairs


def macro(X,y,W,reads=None):
    """C × N credit matrix, B × N counts -> B × C macro score. Empty groups excluded."""
    assert np.isfinite(X).all()
    total=np.zeros((len(W),len(X)),float)
    groups=np.zeros_like(total)
    for g in np.unique(y):
        flag=y==g
        w=W[:,flag]
        if reads is None:
            num=w@X[:,flag].T
            den=w.sum(1,keepdims=True)
        else:
            den=w@reads[:,flag].T
            num=w@(X[:,flag]*reads[:,flag]).T
        total+=np.divide(num,den,out=np.zeros_like(num),where=den>0)
        groups+=den>0
    if not groups.min():raise ValueError('empty draw')
    return total/groups


def cells(d,W,pooled_reads=False):
    """One score per draw per distinct checkpoint, before weighting repeated warm starts."""
    name=d['lane'].item()
    X,y=d['X'],d['labels']
    if name=='hint':return np.stack([auc(s,y,W) for s in X],axis=1)
    if name in ('math','taboo'):
        den=W@np.isfinite(X).T
        if not den.min():raise ValueError('no eligible item')
        return (W@np.nan_to_num(X).T)/den
    return macro(X,y,W,d['reads'] if name=='steer' and pooled_reads else None)


def counts(n,draws=1000,seed=11):
    rng=np.random.default_rng(seed)
    W=np.empty((draws,n),float)
    for row in W:row[:]=np.bincount(rng.integers(0,n,n),minlength=n)
    return W


def curves(d,W,pooled_reads=False):
    return cells(d,W,pooled_reads)[:,d['indices']].mean(-1)


def bootstrap(d,draws=1000,seed=11):
    W=counts(len(d['labels']),draws,seed)
    full=curves(d,W)
    # The source sorts MATH IDs lexicographically for Figure 13 and numerically for 14.
    if 'delta_order' in d:
        reindexed=np.empty_like(W)
        reindexed[:,d['delta_order']]=W
        full_for_delta=curves(d,reindexed)
    else:full_for_delta=full
    return full,full_for_delta[:,1:]-full_for_delta[:,1,None]


def check(d):
    verify_alignment(d)  # Also check in-memory copies used in the exercise.
    lane=d['lane'].item()
    W=np.ones((1,len(d['labels'])))
    item=cells(d,W)[0][d['indices']]
    line=cells(d,W,True)[0][d['indices']]
    # A run permutation can leave every plotted point and bootstrap band unchanged.
    # Four lanes publish four-decimal summaries. Steering uses pooled reads and
    # a reconstructed summary. MATH and hint match up to numerical roundoff.
    tolerance={'hint':2e-12,'math':2e-12,'steer':5e-7}.get(lane,5e-5+2e-12)
    np.testing.assert_allclose(line,d['published'],rtol=0,atol=tolerance,equal_nan=False)
    discrepancy=np.abs(line-d['published'])
    raw=item.mean(-1)
    plotted=d['published'].mean(-1)
    scores,changes=bootstrap(d)
    maxerr=0.
    for i,(tag,D) in enumerate([('score',scores),('change',changes)]):
        pts=raw if not i else raw[1:]-raw[1]
        visible=plotted if not i else plotted[1:]-plotted[1]
        interval=np.quantile(D,[.025,.975],axis=0).T
        maxerr=max(maxerr,np.max(abs(interval-d[tag+'_interval'])))
        np.testing.assert_allclose(pts,d[tag+'_point'],atol=2e-12,rtol=0)
        np.testing.assert_allclose(interval,d[tag+'_interval'],atol=2e-12,rtol=0)
        # Compare to all five-decimal coordinates, allowing half a last unit only.
        np.testing.assert_allclose(visible,d[tag+'_line'],atol=5.00001e-6,rtol=0)
        np.testing.assert_allclose(interval,d[tag+'_ci'],atol=5.00001e-6,rtol=0)
    print(f'{lane:9} {len(d["labels"]):4}  {plotted[0]:.5f} {plotted[1]:.5f} {plotted[-1]:.5f}',
          f'{plotted[-1]-plotted[1]:+.5f}  [{d["change_ci"][-1,0]:+.5f}, {d["change_ci"][-1,1]:+.5f}]',
          f'{maxerr:.3g}    {discrepancy.max():.4g}    {np.max(abs(raw-plotted)):.4g}',flush=True)
    return np.max(discrepancy)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lane',choices=LANES)
    p.add_argument('--folder',type=Path,default=HERE/'data')
    a=p.parse_args()
    print('Task      items  warm    100     500       Δ       paired item 95%      CI error  cell gap  curve gap')
    for s in LANES if not a.lane else [a.lane]:check(read(s,a.folder))
