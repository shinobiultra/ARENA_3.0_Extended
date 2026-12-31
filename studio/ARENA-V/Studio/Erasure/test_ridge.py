"""Recompute the table, solve independently and compare a geometric construction."""
import numpy as np
from pathlib import Path
import csv
from replay import read,moments,subset,project
from ridge import unit_min,evaluate,path,GRID

def verify():
    rng=np.random.default_rng(42)
    # A geometric boundary witness and a dense grid in a two-dimensional plane.
    points=rng.normal(size=(11,2))
    directions=np.linspace(0,2*np.pi,100000,endpoint=False)
    grid=np.stack((np.sin(directions),np.cos(directions)),axis=1)
    for r in [0.,1.e-3,.12,.87,1.42,1.91,2.]:
        for v in (np.zeros(2),np.array([.31,-.85])):
            values=unit_min(v,.2,points,r)
            assert values.shape==(len(points),)
            for x,f in zip(points,values):
                e=x/np.linalg.norm(x)
                s=e@v
                n=np.linalg.norm(v)
                tangent=v-s*e
                guess=e if n==0 else -v/n
                if np.linalg.norm(guess-e)>r:
                    angle=2*np.arcsin(r/2)
                    guess=np.cos(angle)*e-np.sin(angle)*tangent/np.linalg.norm(tangent)
                assert abs(guess@v+.2-f)<1e-10
                assert np.linalg.norm(guess-e)<=r+1e-12
                if r>.0001:
                    brute=(grid[np.linalg.norm(grid-e,axis=1)<=r]@v+.2).min()
                    assert -1e-12<brute-f<7.e-5
    p=read()
    rows=evaluate(p)
    with (Path(__file__).parent/'ridge.csv').open(encoding='utf-8') as f:
        for record,saved in zip(rows,csv.DictReader(f),strict=True):
            for k,val in record.items():
                np.testing.assert_allclose(val,float(saved[k]),atol=2e-8,rtol=2e-7)
    assert [r['penalty'] for r in rows if r['selected']]==[1.e-4]
    x,y,w=subset(p,0)
    z,t,b=subset(p,2)
    u=p['w']
    mu,d,R=moments(x,w)
    prev_cost,prev_op=0.,np.inf
    for a,r in zip(path(R,d,GRID),rows,strict=True):
        lam=r['penalty']
        eye=np.eye(len(d))
        cov=eye if np.isinf(lam) else R.T@R+lam*eye
        h=np.linalg.solve(cov,d)
        np.testing.assert_allclose(a,h/(d@h),rtol=1.e-6,atol=1.e-7)
        assert r['cost']>=prev_cost-1e-12 and r['operator']<=prev_op+1e-10
        prev_cost,prev_op=r['cost'],r['operator']
        M=eye-d[:,None]*a[None,:]
        scalar=(1-2*t[:,None])*(((z[:,1:]-mu)@M.T+mu)@u)
        v=M.T@u
        result=b@(scalar.min(1)>.01*np.linalg.norm(v))
        np.testing.assert_allclose(result,r['ball'])
        if lam in (0.,1.e-4,np.inf):
            np.testing.assert_allclose(np.linalg.norm(M,2),prev_op)
    print('All 12 erasers agree with separate normal equations and explicit affine maps. Sphere checks passed.')
if __name__=='__main__':verify()
