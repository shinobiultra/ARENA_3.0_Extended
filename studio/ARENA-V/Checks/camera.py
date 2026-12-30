"""Study design exercise. Exact binomial rejection regions, no model runs."""
from itertools import product
from math import comb
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom

# Concrete falsification of two shortcuts, holding code policy fixed.
# Input = left colour, right colour, marker side, output-code flip.
def all_ok(panel, rule):
    return all(rule(l,r,s,c) == ((l,r)[s]^c) for l,r,s,c in panel)

old = [(t,1-t,0,c) for t,c in product(range(2),repeat=2)]
wedge = [(l,r,s,c) for (l,r,s),c in product([(0,1,0),(0,1,1),(1,1,0)], range(2))]
opposite = lambda l,r,s,c: (1-(l,r)[1-s])^c
left = lambda l,r,s,c: l^c
read = lambda l,r,s,c: (l,r)[s]^c
assert all_ok(old,opposite) and all_ok(old,left)
assert all_ok(wedge,read) and not all_ok(wedge,opposite) and not all_ok(wedge,left)
# Every deterministic map of the available variables to one answer.
for n in range(256):
    def shortcut(x,y,z):
        return (n >> (4*x+2*y+z))&1
    assert not all_ok(wedge,lambda l,r,s,c:shortcut(l,r,c))
    assert not all_ok(wedge,lambda l,r,s,c:shortcut((l,r)[1-s],s,c))

# Conditional on m discordant families, accept only the upper tail of
# a two-sided exact test. Include observed wins minus losses >= N/20 if requested.
def probability(N,q,delta,floor=True):
    assert 0<q<=1 and -q<=delta<=q
    m=np.arange(N+1)
    k=binom.ppf(.025,m,.5).astype(int)
    k-=binom.cdf(k,m,.5)>=.025
    cutoff=m-k # minimum wins
    minimum=(N+19)//20 if floor else 1
    cutoff=np.maximum(cutoff,(m+minimum+1)//2)
    return float(binom.pmf(m,N,q) @ binom.sf(cutoff-1,m,(1+delta/q)/2))

# Independent rational check on a smaller panel.
def brute(N,q,d,floor):
    prob=F(0)
    for m in range(N+1):
        for w in range(m//2+1,m+1):
            if floor and (2*w-m)*20 < N: continue
            if 40*sum(comb(m,i) for i in range(w,m+1))>=2**m:continue
            prob+=comb(N,m)*comb(m,w)*((q+d)/2)**w*((q-d)/2)**(m-w)*(1-q)**(N-m)
    return float(prob)

for floor in (True,False):
    exact=brute(123,F(1,5),F(1,20),floor)
    assert abs(exact-probability(123,.2,.05,floor))<1e-12

def when_m(n,q,d,floor):
    m=np.arange(n+1)
    k=binom.ppf(.025,m,.5).astype(int)
    k-=binom.cdf(k,m,.5)>=.025
    cutoff=np.maximum(m-k,(m+((n+19)//20 if floor else 1)+1)//2)
    return binom.sf(cutoff-1,m,(1+d/q)/2)

def disjoint(n,q1,d1,q2,d2):
    assert q1+q2<=1 and 0<q1<1 and 0<q2<1
    a,b=when_m(n,q1,d1,True),when_m(n,q2,d2,False)
    prob=0.
    for i,pi in enumerate(binom.pmf(np.arange(n+1),n,q1)):
        if pi:
            cond=binom.pmf(np.arange(n-i+1),n-i,q2/(1-q1))
            prob+=pi*a[i]*(cond@b[:n-i+1])
    return float(prob)

# Verify all displayed decisions and that the pass indicators are monotone for the
# one-family coupling proof, including integer thresholds.
for n,d1,d2,pa,pb,joint in [
    (800,.05,.05,.5153,.8746,.4502),(1600,.05,.05,.5108,.9937,.5076),
    (800,.07,.03,.9070,.4449,.4032),(800,.07,.05,.9070,.8746,.7931),
    (820,.07,.05,.9096,.8828,.8027),(900,.07,.05,.9190,.9111,.8371),
    (801,.07,.05,.8938,.8751,.7818)]:
    result=[probability(n,.2,d1),probability(n,.2,d2,False),disjoint(n,.2,d1,.2,d2)]
    assert [round(x,4) for x in result]==[pa,pb,joint]
    a,b,lo=result
    assert a+b-1<lo<=min(a,b)
    print(n,d1,d2,"P(A), P(B), joint lower, joint upper",pa,pb,joint,min(pa,pb))
    m=np.arange(n+1)
    k=binom.ppf(.025,m,.5).astype(int)
    k-=binom.cdf(k,m,.5)>=.025
    k[0]=-1
    for goal in [1,(n+19)//20]:
        cutoff=np.maximum(m-k,(m+goal+1)//2)
        assert np.all((np.diff(cutoff)>=0)&(np.diff(cutoff)<=1))
