"""Crossed-design lab. Published PARC summaries and synthetic planning cases. No model calls."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import sqrt
from statistics import mean, variance

# PARC, CVPR 2025, Table 2. Columns M-S and NYU, calibrated consistency.
verbose, lighting = (72, 49), (56, 62)
def contrast(w, a=verbose, b=lighting):
    return sum(weight * (u-v)/100 for weight, u, v in zip((w,1-w),a,b))
for w, delta in [(F(4,5),F(102,1000)), (F(1,5),F(-72,1000))]:
    assert contrast(w)==delta
    for shifts in product((F(-1,2),F(1,2)), repeat=4):
        x=[v+d for v,d in zip(verbose+lighting,shifts)]
        alt=contrast(w,x[:2],x[2:])
        assert abs(alt-delta)<=F(1,100) and alt*delta>0
    print('MIT weight, consistency contrast',float(w),float(delta))

B = 4096
def var(s,p,r):
    return F(64,s)+F(16,p)+F(4,r)+F(64,B)
grids = [(var(2**i,2**j,2**(12-i-j)),2**i,2**j,2**(12-i-j))
         for i in range(13) for j in range(13-i)]
assert len(grids)==91
assert min(grids)==(F(193,64),64,16,4)
assert var(1024,2,2)==F(645,64)
print('Initial, optimum, naive SE',sqrt(var(1024,2,2)),sqrt(min(grids)[0]),sqrt(148/B))

limits=[4-1.96*sqrt(x) for x in (var(1024,2,2),var(64,16,4),F(148,B))]
assert [round(x,2) for x in limits]==[-2.22,.60,3.63]

def score(i,j,k):
    return F(8) if (i+j)%8==k else F(-8,7)
# Verify uniform marginals for each possible shift in one block.
# Each other block has the identical 8 x 8 residue pattern.
block_means=[]
inclusions=Counter()
for shift in range(8):
    cells=[(i,j,(i+j+shift)%8) for i in range(8) for j in range(8)]
    inclusions.update(cells)
    for a,b in [(0,1),(0,2),(1,2)]:
        assert len({(t[a],t[b]) for t in cells})==64
    block_means.append(mean(score(*t) for t in cells))
assert inclusions==Counter(product(range(8),repeat=3))
assert block_means==[F(8)]+[F(-8,7)]*7
# Average over the missing third axis on each type of pair.
for d in range(3):
    for a,b in product(range(8),repeat=2):
        def triple(c):
            t=[a,b]
            t.insert(d,c)
            return tuple(t)
        assert not sum(score(*triple(c)) for c in range(8))
# Directly evaluate the variance from the coefficient of each random term.
sparse=[(i,j,(i+j)%8) for i in range(128) for j in range(32)]
assert len(sparse)==len(set(sparse))==B
assert all(score(*x)==8 for x in sparse)
v=F(64,B)
for axis,sd in enumerate((8,4,2)):
    v+=sum((F(n*sd,B))**2 for n in Counter(t[axis] for t in sparse).values())
assert v==var(128,32,8)==F(97,64)
assert mean(block_means)==0
vassign=mean(u**2 for u in block_means)
assert vassign==F(64,7)
print('Sparse SE, assignment SD global/independent',sqrt(v),sqrt(vassign),sqrt(vassign/64))
# Independent 3-block miniature with non-identical block populations.
# Each of the 8^3 assignment vectors has equal probability.
blocks=[block_means,[x+3 for x in block_means],[2*x-5 for x in block_means]]
panels=list(product(*blocks))
averages=[mean(y) for y in panels]
actual=mean((y-mean(averages))**2 for y in averages)
estimated=mean(variance(y)/3 for y in panels)
assert estimated-actual==variance([mean(b) for b in blocks])/3
print('Three-block conditional variance, average estimate, exact bias',actual,estimated,estimated-actual)

assert F(64,4096)-F(64,32768)==F(7,512)
