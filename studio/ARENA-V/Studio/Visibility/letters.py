"""Exploratory controls for the max and the RMS denominator. No new model calls."""
import numpy as np
from scores import load,factors

def pairwise(z,book):
    h=z['last'][32:,:,book,:,1,:].astype(float)
    W=z['weight'].astype(float)*z['gain'].astype(float)
    unscaled=h@W.T
    logits=z['logits'][32:,:,book,:,1].astype(float)
    def contrast(x):
        return np.stack([factors(x[...,i]-x[...,j])[-1] for i,j in [(0,1),(0,2),(1,2)]])
    c=contrast(unscaled)
    direct=(W[[0,0,1]]-W[[1,2,2]])@factors(h)[3].T
    np.testing.assert_allclose(c,direct,atol=1.e-10,rtol=0)
    return contrast(logits),c

def report(size):
    z=load(size)
    data=[pairwise(z,i) for i in (0,1)]
    for book,(logits,unscaled) in enumerate(data):
        for label,t in [('logits',logits),('unscaled',unscaled)]:
            print(size,'book',book,label,'positive, zero, min, max')
            for k,row in zip(('A-B','A-C','B-C'),t):
                print(k,(row>0).sum(),(row==0).sum(),round(row.min(),6),round(row.max(),6))
    print('Same interaction sign in both books',
        (np.sign(data[0][0])==np.sign(data[1][0])).sum(1).tolist())

if __name__=='__main__':
    for size in (256,500):report(size)
