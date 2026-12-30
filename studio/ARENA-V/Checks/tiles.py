from fractions import Fraction as F
from itertools import product
from math import exp, isclose
def score(row, v):
    return sum(a*b for a,b in zip(row,v))/sum(row)
A=(F(1,2),0,0,0)
B=(F(1,2),0,5,-5)
for w, y in [((16,4,1,1),F(4,11)),((1,4,1,1),F(1,14)),
             ((4,2,1,1),F(1,4)),((16,1,1,1),F(8,19))]:
    assert score(w,A)==score(w,B)==y
assert F(8,19)-F(4,11)==F(12,209)
for d in [F(1,10),-F(1,10)]:
    w=[F(a,22)+d*b for a,b in zip((16,4,1,1),(1,-F(4,5),-F(1,5),0))]
    assert min(w)>=0 and sum(w)==1
    assert (score(w,A),score(w,B))==(F(4,11)+d/2,F(4,11)-d/2)
results=[]
for i,j,h in product(range(2),repeat=3):
    m=(F(21,22),F(18,19))[i]
    s=(F(16,21),F(8,9))[j]
    c=(F(1,5),F(1,2))[h]
    w=(m*s,m*(1-s)*(1-c),m*(1-s)*c,1-m)
    assert sum(w)==1
    results.append((score(w,A),score(w,B)))
assert results==[(F(4,11),F(4,11)),(F(4,11),F(31,44)),
                 (F(14,33),F(10,33)),(F(14,33),F(61,132)),
                 (F(48,133),F(43,133)),(F(48,133),F(88,133)),
                 (F(8,19),F(5,19)),(F(8,19),F(8,19))]
e=.001
for n in range(1001):
    g=n/1000
    w=(16**g,4**(1-g),1,1)
    assert isclose(score(w,A),score(w,B))
    alt=(w[0],w[1],exp((1-g)*e),1)
    assert abs(score(alt,A)-score(alt,(.5,0,5*exp(-e),-5)))<=5*e/6
for k in range(1,9):
    for v in (A,B):
        assert score((16,k,1,1),v)==F(8,18+k)
assert F(8,21)>F(8,22)==F(4,11)>F(8,23)
assert (72-70,214+530,98-72,296-214)==(2,744,26,82)
assert score((25,4,1,1),A)==score((25,4,1,1),B)==F(25,62)
for k in range(1,9):
    row=(25,1,k,1)
    assert score(row,B)-score(row,A)==F(5*(k-1),27+k)
    assert score(row,B)>F(25,62)
    assert (score(row,A)<F(25,62))==(k>4)
