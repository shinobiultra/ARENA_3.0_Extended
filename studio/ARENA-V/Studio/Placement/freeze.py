"""One-way import of the earlier fitting records. No new photos required."""
from pathlib import Path
import numpy as np
import sys,hashlib
HERE=Path(__file__).resolve().parent
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
READERS=('native','orthogonal','least','ridge')
def fit():
    sys.path.insert(0,str(HERE.parent/'Erasure'))
    from replay import read,subset,moments,least_change
    from ridge import path
    p=read()
    x,y,w=subset(p,0)
    mu,d,R=moments(x,w)
    a=np.stack([np.zeros_like(d),d/(d@d),least_change(d[:,None],R).ravel(),next(path(R,d,[.0001]))])
    u=p['w']
    v=u-a*(d@u)
    c=(u-v)@mu
    np.testing.assert_allclose(a@d,[0.,1.,1.,1.],atol=1.e-10)
    np.testing.assert_allclose(np.linalg.norm(v,axis=1),[37.7616,26.04,238.8448,39.85491],atol=.01)
    return dict(order=np.array(READERS),mu=mu,d=d,a=a,u=u,v=v,c=c)
def read():
    with np.load(HERE/'frozen.npz',allow_pickle=False) as t:return dict(t)
if __name__=='__main__':
    new=fit()
    if not (HERE/'frozen.npz').exists():
        with (HERE/'frozen.npz').open('xb') as f:np.savez_compressed(f,**new)
    for k,item in read().items():
        if k=='order':np.testing.assert_equal(item,new[k])
        else:np.testing.assert_allclose(item,new[k],rtol=1.e-7,atol=1.e-8)
    print(sha(HERE/'frozen.npz'),np.linalg.norm(new['v'],axis=1))
