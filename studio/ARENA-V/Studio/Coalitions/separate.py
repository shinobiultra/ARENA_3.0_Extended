"""A separate threshold for every photograph versus one for the whole panel."""
from gates import read
import numpy as np

def sweep(a,b,weights):
    # Intersection length. At equality the two decisions cannot both be strict.
    ends=np.unique(np.r_[a,b])
    mid=(ends[1:]+ends[:-1])/2
    assert np.all((ends[:-1]<mid)&(mid<ends[1:]))
    ok=(a[:,None]<mid)&(mid<b[:,None])
    return int(ok.sum(0).max()),int((weights@ok).max())

def main():
    d=read('hold')
    # 25 per cat and 12 per dog, out of 2,400. Four pictures per breed.
    y=d['label']
    assert np.array_equal(np.bincount(y),[48,100])
    units=np.where(y==0,25,12)
    z=d['scores'][...,0].astype(float)
    choose=np.arange(z.shape[2]);ids=choose[(choose&288)==0]
    for k in (0,1):
        v=z[:,k]
        a=v[:,ids].max(1);b=v[:,ids|288].min(1)
        n,w=sweep(a,b,units)
        t=v[:,-1]-v[:,0]
        print(k,'nonempty',int((a<b).sum()),'above half under different contexts',int((2*(b-a)>t).sum()))
        print('min gap',np.min(b-a),'all cases share a threshold?',bool(a.max()<b.min()))
        print('best photo count',n,'best standardized',w/2400)
        print('at zero',np.sum((a<0)&(0<b)))
if __name__=='__main__':main()
