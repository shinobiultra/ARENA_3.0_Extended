"""Embed exact noise-compatibility margins in millionths and the scene geometry."""
from pathlib import Path
import numpy as np

def scenes():
    with np.load(Path(__file__).resolve().parents[1]/'Spatial/scores.npz',allow_pickle=False) as t:
        y=np.array([1.,-1.])
        g=t['grid'].astype(float)*1.e6
        high=g.diagonal(axis1=-2,axis2=-1)
        low=t['low'].astype(float)*1.e6
        layout=t['layout']
        def margin(z):
            return ((z[:,:,0]-z[:,:,1])*y[:,None]*y[None,:])
        arrays=[margin(z) for z in [high,low]]
        for a,b in zip(arrays,[31,39]):
            assert (a.mean((1,2))>0).sum()==b
            assert np.count_nonzero(a>0)==127 and not np.all(a>0,axis=(1,2)).any()
        assert np.min(np.abs(arrays))>1.e-6
        # two row groups, literal and remaining, in right-right, left-right, right-left, left-left order
        R=(g*y[:,None,None,None]*y[None,:,None,None]).mean((1,2))
        switches=np.stack((R[:,1,1],R[:,0,1],R[:,1,0],R[:,0,0]),axis=-1)
        np.testing.assert_allclose(switches[:,3]-switches[:,0],arrays[0].mean((1,2)),atol=1.e-8)
        return [dict(seed=int(seed),layout=layout[i].tolist(),
                     scores=[a[i].flatten().tolist() for a in arrays],u=switches[i].tolist())
                for i,seed in enumerate(t['seed'])]
