"""Exact checks for the gallery defense. All data constructed."""
from fractions import Fraction as F
from collections import Counter

def auc(x,y):
    return sum(F(2*(i>j)+(i==j),2)*a*b for i,a in Counter(x).items()
               for j,b in Counter(y).items())/(len(x)*len(y))

def test(n,d,c):
    a=[i*d for i in range(n)]
    b=[c-i*d for i in range(n)]
    g=[x+y for x,y in zip(a,b)]
    m=[a[i]+b[i-1] for i in range(n)]
    assert sum(m)==sum(g) and auc(m,g)==1-F(1,n)
    assert all(v.denominator!=2 for v in m+g)
    assert list(map(round,g))==n*[0] and list(map(round,m))==[0]+(n-1)*[1]
    assert auc(list(map(round,m)),list(map(round,g)))==1-F(1,2*n)
    return g,m
g,m=test(12,F(2,100),F(49,100))
assert (g[0],m[0],m[1])==(F(49,100),F(27,100),F(51,100))
for n in range(2,201):
    d=F(1,2*n)
    test(n,d,(1-d)/2)
# Construct a compatible completion at the boundary without a solver
def solve(true_bounds,false_bounds):
    def extremes(bounds):return tuple(map(sum,zip(*bounds)))
    gl,gh=extremes(true_bounds)
    ml,mh=extremes(false_bounds)
    z=max(gl,ml)
    if z>min(gh,mh):return None
    def choose(bounds,l,h):
        t=(z-l)/(h-l) if h>l else 0
        return [a+t*(b-a) for a,b in bounds]
    g=choose(true_bounds,gl,gh)
    m=choose(false_bounds,ml,mh)
    b=[F(0)]
    for i in range(1,len(g)):b.append(b[-1]-m[i]+g[i])
    a=[x-y for x,y in zip(g,b)]
    assert all(a[i]+b[i]==g[i] and a[i]+b[i-1]==m[i] for i in range(len(g)))
    return a,b
def feasible(n,gap,e):
    return solve([(-e,e)]*n,[(gap/n-e,gap/n+e)]*n) is not None
assert not feasible(4,F(1,5),F(1,50)) and feasible(6,F(-1,5),F(1,50))
assert all(feasible(n,gap,F(1,40)) for n,gap in [(4,F(1,5)),(6,F(-1,5))])
assert not feasible(5,F(6,25),F(1,50)) and feasible(7,F(-6,25),F(1,50))
print('Gallery: rounded ceiling, inverse construction and closed intervals passed.')
