# Reproduce the 40 comparisons from the two NAACL pages. Cells are percentages.
# Each row is [random5, selected5, random10, selected10] for whole-head removal.
# Task order is repetition, recursion, centre embedding, binary WordSeq 1 and 2.
from math import log, sqrt, isclose
from itertools import product
from fractions import Fraction as F
from collections import Counter
pairs = {"T1L1":[[64.9,61.9,85.9,59.7],[66.1,63,86.5,67.9],[57.2,54.9,74.6,53],[82.1,72.1,99.3,96.2],[76.8,65.4,98.8,94.9]],
"T1L3":[[62.6,50,79.7,51.5],[68,52,84.6,52.9],[56.4,49.1,71.5,50.7],[78.8,51.6,98.3,69.4],[72.4,52,97.7,67.2]],
"T1I1":[[67.6,63.3,86.9,73.4],[67.3,62.1,87.1,70.3],[58.6,56.9,74.3,60.1],[76.1,66.5,94.6,90],[82.5,74.2,99,98.1]],
"T1I3":[[64.4,62.4,84.1,72.5],[65.3,59.5,85.1,67.5],[56.7,55.3,70.7,60.2],[77.6,61.5,96.3,89.1],[83.2,68.3,98.7,94.1]],
"T4L1":[[68.5,60.9,90.3,59.5],[69.8,62.1,91.5,66.1],[59.2,54,81.6,53.1],[80.6,72.1,98.4,96.4],[74.4,66,97.3,95.3]],
"T4L3":[[68.5,51.3,91.2,54.3],[70.9,54.9,92.4,58.1],[59.7,48.3,80.3,50.3],[81,54.7,97.9,79.2],[75.1,53.5,97.6,77.2]],
"T4I1":[[68.2,63.3,87.8,73.2],[68.2,61.4,87.7,70.6],[58.9,56.3,74.9,60.3],[76.7,67.4,94.8,91.7],[82.5,74.8,96.2,98.9]],
"T4I3":[[64,60.8,84.1,68.7],[64.4,59.6,84.4,66.1],[56.3,55.1,71.2,56.9],[76.9,59.9,95.6,85.7],[79.9,68.6,98.6,94.1]]}
def gaps(a,b,c,d):
    odds=lambda x:log(x/(100-x))
    return (c-d-a+b, odds(c)-odds(d)-odds(a)+odds(b),
            log((100-d)/(100-c))-log((100-b)/(100-a)))
for alt1,alt4 in product((False,True),repeat=2):
    for table,expected in [('T1',(14,20,6)),('T4',(12,19,7))]:
        rows=[]
        for key,vs in pairs.items():
            if not key.startswith(table): continue
            for t,v in enumerate(vs):
                v=list(v)
                if alt1 and (key,t)==('T1L1',0): v[1]=60.9
                if alt4 and (key,t)==('T4L3',3): v[0]=80.0
                p,o,e = gaps(*v)
                assert o*e>0 and (p*o>0 or t>=3)
                for y in product(*[(x-.05,x+.05) for x in v]):
                    assert all(u*z>0 for u,z in zip((p,o,e),gaps(*y)))
                rows.append((p,o))
        assert (sum(p>0 for p,o in rows),sum(o>0 for p,o in rows),
                sum(p*o<0 for p,o in rows))==expected
# W52 rank, complementary groups, and the higher-order extension.
for k in (4,6):
    def residual(v):
        y=4
        for i in range(0,k,2): y*=v[i]-v[i+1]
        return y
    patterns=list(product((0,1),repeat=k))
    assert sum(residual(v)!=0 for v in patterns)==2**(k//2)
    assert not any(residual(v) for v in patterns if sum(v)<k//2)
    for j in range(k+1):
        v=[1]*j+[0]*(k-j)
        assert residual(v)==residual(v[::-1])==0
assert round(100*(.00934-.00103)/(.00934-.00092),1)==98.7
# Sharp reciprocal dyad bound.
for m in (2,5,94):
    r=[3**i for i in range(m)]
    fake=[x for t in r for x in (-5*t,t)]
    real=[x for t in r for x in (-2*t,-2*t)]
    assert F(sum(x>y for x in fake for y in real),4*m*m)==F(3,4)-F(1,4*m)
# MMLU witness distributions, scaled to units of .01 percentage point
for h in range(1225,3491):
    pieces=[h,4100-h,3490-h,2*h-2450,4860-h]
    assert min(pieces)>=0 and sum(pieces)==10000 and sum(pieces[1:4])==5140
# Two memories, rank change and 6.3 examples
assert isclose(.5-(-.5)-1.5+.5,0)
assert isclose((2/sqrt(5)-1)**2-1/5,8/5-4/sqrt(5))
assert 8/5-4/sqrt(5)<0 and isclose(9*.1/(9*.1+.9),.5)
assert all(isclose(h-s,.3) for s,h in [(3.5,3.8),(4,4.3)])
# Alarm, carry, parity grid, basket and rounding checks
assert [sum(a+k<t for a,t in zip(A,(6,6,4,4))) for A in [(1,1,3,3),(2,2,1,5)] for k in (0,2)]==[4,2,3,3]
assert 499+502==500+501==1001
assert Counter((v[0],v[1]==v[0]) for v in product((0,1),repeat=6))=={(i,j):16 for i,j in product((0,1),repeat=2)}
assert [(a,b) for a in range(21) for b in range(181) if a+b and 13*a==4*(a+b)]==[(4*k,9*k) for k in range(1,6)]
assert (16+180-36,8+180-18)==(160,170)
assert [2*340+125-i*80 for i in (1,2,-1)]==[725,645,885]
assert (80+40+1+1)-4==118
assert round(100*(1-.05**.05),2)==13.91
print('Passed • 40 contrasts, all rounding corners and both sensitivity edits, plus numerical fixtures')
