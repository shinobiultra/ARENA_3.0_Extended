"""Reproduce the fixed sign decisions and description-order decomposition."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from scipy.stats import beta, binom, spearmanr
from scenes import SALT,N,SMOKE,draw,check_row

HERE=Path(__file__).resolve().parent
SHAPES=dict(grid=(2,2,2,2),low=(2,2,2),color=(2,2),layout=(6,),permutation=(2,))
FILES=['weights.sha256','Design.md','scenes.py','record.py']


def check(d):
    m=json.loads(str(d['manifest']))
    assert m['model']=='451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
    assert m['sources']=={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in FILES}
    np.testing.assert_array_equal(d['seed'],np.arange(SALT,SALT+N))
    assert d['tokens'].shape==(6,77) and d['dist'].shape==(2,77)
    for k,shape in SHAPES.items():
        assert d[k].shape==(N,*shape) and np.isfinite(d[k]).all(),k
    assert (d['permutation']>=0).all() and d['permutation'][:,0].max()<.001
    assert all((d[k]<=0).all() for k in ('grid','low','color'))
    ids=d['tokens'][:4].reshape(2,2,77)
    for m in range(2):
        np.testing.assert_array_equal(np.flatnonzero(ids[m,0]!=ids[m,1]),[6,13])
        np.testing.assert_array_equal(ids[m,0,[6,13]],[1823,1155])
        np.testing.assert_array_equal(ids[m,1,[6,13]],[1155,1823])
    assert np.isfinite(d['dist']).all() and (d['dist'][:,:6]<1e-3).all()
    for seed,layout in zip(d['seed'],d['layout'],strict=True):
        np.testing.assert_array_equal(draw(int(seed))[0],layout)


def collect(folder):
    expected={f'{seed}.npz' for seed in range(SALT,SALT+N)}|{f'{SMOKE}.npz'}
    assert {p.name for p in folder.glob('*.npz')}==expected, 'All 64 layouts and smoke required'
    with np.load(folder/f'{SMOKE}.npz') as s:
        check_row(s,SMOKE)
        out={key:s[key] for key in ['manifest','tokens','dist']}
    records=[]
    for seed in range(SALT,SALT+N):
        with np.load(folder/f'{seed}.npz') as r:
            check_row(r,seed)
            for key,ref in out.items():np.testing.assert_array_equal(r[key],ref)
            records.append({k:r[k] for k in ['seed',*SHAPES]})
    for key in records[0]:out[key]=np.stack([r[key] for r in records])
    check(out)
    return out


def decompose(s):
    """[layout, y, m, d] in (+1,−1) order. Reduce names before averaging images."""
    assert s.shape[1:]==(2,2,2)
    a=np.array([1.,-1.])
    margin=(s[:,:,0,:]-s[:,:,1,:])*(a[:,None]*a[None,:])[None,:,:]
    d=margin.mean(1)
    return dict(B=d.mean(1),H=(d[:,0]-d[:,1])/2,left=d[:,0],right=d[:,1],
                pair=(margin>0).all(1),margin=margin)


def contextual(g):
    """Allocate d− to d+ by first changing L or first changing R."""
    assert g.shape[1:]==(2,2,2,2)
    pp,pm,mp,mm=g[...,0,0],g[...,0,1],g[...,1,0],g[...,1,1]
    ym=np.array([[1.,-1.],[-1.,1.]])
    reduce=lambda u:(u*ym).mean((1,2))
    literal_first=reduce(pm-mm)
    literal_last=reduce(pp-mp)
    rest_first=reduce(mp-mm)
    rest_last=reduce(pp-pm)
    return dict(literal=(literal_first+literal_last)/2,rest=(rest_first+rest_last)/2,
                Lfirst=literal_first,Llast=literal_last,Rfirst=rest_first,Rlast=rest_last,
                absI=abs(pp-pm-mp+mm).mean((1,2)),signedI=literal_last-literal_first)


def gates(x):
    assert x.shape==(N,) and np.isfinite(x).all()
    k=int((x>0).sum())
    return k,binom.sf(k-1,N,.5),beta.ppf(.05,k,N-k+1) if k else 0.


def report(d):
    def stats(name,x):
        k,p,lower=gates(x)
        print(f'{name:>10}   {k:2}/{N} > 0, {(x==0).sum()} ties, {(abs(x)<=1e-6).sum()} near',
              f'mean {x.mean():+.10f}, q05 q50 q95',*(f'{v:+.10f}' for v in np.quantile(x,[.05,.50,.95])))
        if name in ('P','B500'):
            print(f'   p={p:.9g} lower={lower:.8f} pass={p<.05}')
            print('   near positive',np.count_nonzero((x>0)&(x<=1.e-6)),
                  'near negative',np.count_nonzero((x<0)&(x>=-1.e-6)))
    g=d['grid']
    main=decompose(np.diagonal(g,axis1=-2,axis2=-1))
    low=decompose(d['low'])
    alloc=contextual(g)
    c=d['color']
    pos=(c[:,0,0]-c[:,0,1]+c[:,1,1]-c[:,1,0])/2
    print('Primary decisions · blind sign thresholds, zero counts against success')
    stats('P',pos)
    stats('B500',main['B'])
    print('Conjunction passes',all(gates(x)[1]<.05 for x in (pos,main['B'])))
    print('Permutation max errors, tensor then score',d['permutation'].max(0))
    for k in ('B','H','left','right'):
        if k!='B':stats(k+'500',main[k])
        stats(k+'150',low[k])
        print('    Spearman rank association between times',round(float(spearmanr(main[k],low[k]).statistic),5))
    for t,b in ((500,main),(150,low)):
        print(t,'successes by description order (left first / right first)',
              (b['margin']>0).sum((0,1)),'of 128. Both images',b['pair'].sum(0),
              'All four',b['pair'].all(1).sum(),'of 64')
    print('Allocation and order')
    for x,y in [('literal','rest'),('Lfirst','Rlast'),('Rfirst','Llast')]:
        np.testing.assert_allclose(alloc[x]+alloc[y],main['B'],atol=1e-14)
    for key,values in alloc.items():stats(key,values)
    print('First five seed means, where m and y are balanced')
    print('B500 H500 P Literal Remaining')
    for n in range(5):
        print(*(f'{x[n]:+.9f}' for x in (main['B'],main['H'],pos,alloc['literal'],alloc['rest'])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collect',type=Path,help='folder of individual recordings, including smoke')
    p.add_argument('--data',type=Path,default=HERE/'scores.npz')
    opt=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions required')
    if opt.collect:
        payload=collect(opt.collect)
        with opt.data.open('xb') as f:np.savez_compressed(f,**payload)
    with np.load(opt.data) as data:
        check(data)
        report(data)
