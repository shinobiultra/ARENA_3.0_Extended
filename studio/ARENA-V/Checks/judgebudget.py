"""Exact finite-population design. Invented 400-family panel. No model or human data.
The randomness is in drawing an audit, conditional on a fully fixed archive.
"""
from fractions import Fraction as F
from math import comb
from functools import lru_cache
from statistics import mean, variance
from itertools import combinations

@lru_cache(None)
def miss(N,m,n):
    assert 0<=m<=N and 0<=n<=N
    return F(comb(N-m,n),comb(N,n))
def risk(n,w,k):
    return miss(60,k,w)*miss(300,max(20-2*k,0),n-w)
def fixed(n):
    return min((max(risk(n,w,k) for k in range(11)),w) for w in range(min(n,60)+1))
def mix(k):
    return (5*risk(56,13,k)+3*risk(56,19,k))/8
threshold=F(1,20)
assert miss(400,10,102)>threshold>=miss(400,10,103)
assert fixed(56)[0]>threshold>=fixed(57)[0] and fixed(57)[1]==16
print('uniform',float(miss(400,10,102)),float(miss(400,10,103)))
for n in (56,57):
    worst,w=fixed(n)
    print('fixed',n,w,float(worst))
worst,k=max((mix(k),k) for k in range(61))
assert k==4 and worst < threshold
print('randomized risk',float(worst),'k',k)
assert round(float(worst),9)==.049932682
# Independent counting identity and explicit check over every feasible
# combination of numbers of overstated wins and ties.
for nw in range(61):
    for nt in range(301):
        if 2*nw+nt<20: continue
        def transposed(w):
            return F(comb(60-w,nw)*comb(300-(56-w),nt),comb(60,nw)*comb(300,nt))
        assert (5*transposed(13)+3*transposed(19))/8<=worst
# Dual certificate: hidden error locations uniform in either of two null worlds.
# The best deterministic no-error path against this distribution still fails too often.
dual,w=min(((risk(55,w,0)+risk(55,w,5))/2,w) for w in range(56))
assert dual>threshold and round(float(dual),9)==.051915555
print('necessary worst risk for 55 or fewer',float(dual),'minimum at w',w)
# Generalization for one bad row permitted on the SAME fixed randomization.
def exactly(N,m,n,x):
    if x>m or n-x>N-m or n<x: return F(0)
    return F(comb(m,x)*comb(N-m,n-x),comb(N,n))
def le1(w,k):
    return sum(exactly(60,k,w,a)*exactly(300,20-2*k,56-w,b)
               for a,b in [(0,0),(0,1),(1,0)])
loose=max((5*le1(k=kk,w=13)+3*le1(k=kk,w=19))/8 for kk in range(11))
print('allowing one smaller audited score',float(loose))
assert loose>F(18,100)
# Full-panel difference estimator for 5 of 20, scalar effects on each family.
y=[F(1)]+[F(0)]*19
x=[-t for t in y]
for b in (0,1,-1):
    r=[a-b*z for a,z in zip(y,x)]
    est=[b*mean(x)+mean(r[i] for i in s) for s in combinations(range(20),5)]
    assert len(est)==15504 and mean(est)==mean(y)==F(1,20)
    v=mean((t-mean(y))**2 for t in est)
    assert v==F(3,20)*variance(r)
    print('coefficient',b,'design variance',v)
    if b==1:
        assert est.count(F(-1,20))==3*len(est)//4 and v==F(3,100)
# Component sums for transfer exercise
assert miss(100,5,20)==F(comb(80,5),comb(100,5))
print('transfer',float(miss(100,5,20)))
