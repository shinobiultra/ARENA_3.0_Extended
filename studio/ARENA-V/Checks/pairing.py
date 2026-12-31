"""Aggregate inputs from Eldagla et al., 2611.10297v2, §2 and Table 2.
Everything else in this file is conditional mathematics or a toy.
"""
from fractions import Fraction as F
from collections import Counter
from itertools import product, permutations

def auc(pos, neg):
    # Rank with half credit for every tie, even if the rows share source IDs.
    p, q = Counter(pos), Counter(neg)
    return F(sum(v*w*((a > b)*2+(a == b)) for a,v in p.items()
                 for b,w in q.items()),2*len(pos)*len(neg))

p=F(481,738)
assert auc([1]*481+[0]*257,[1]*257+[0]*481)==p
f=[(F(s,147)+F(481-s,148))/5 for s in range(37,295)]
print('category AUC under full pairing',float(p),'macro extremes',float(min(f)),float(max(f)))
assert min(f)>F(6503,10000) and max(f)<F(653,1000)
assert max(f)<F(6535,10000)
q=(1+(F(638,1000)-F(1,2))/(p-F(1,2)))/2
assert round(100*float(q),2)==95.47
assert q*p+(1-q)*(1-p)==F(638,1000)
# If C0 category count is free, the fixed orientation can even lose.
assert (p+1-F(738,738))/2 < F(1,2)
assert (p+1-F(481,738))/2 == F(1,2)
# Every possible 2x2 additive score over a small, tie-rich integer grid.
for a,b,c,d in product(range(-4,5),repeat=4):
    assert auc([a+d,b+c],[a+c,b+d])==F(1,2)
# Rank performance with identical marginals, and an exact bound on every
# two equal-sum lists. Check all pairs of sorted small multisets.
from itertools import combinations_with_replacement
from collections import defaultdict
for n in range(2,7):
    blocks=defaultdict(list)
    for row in combinations_with_replacement(range(-2,3),n): blocks[sum(row)].append(row)
    for group in blocks.values():
        for x,y in product(group,repeat=2):
            assert auc(x,y)<=F(n-1,n)
for n in range(2,101):
    base=[0]*n
    shifted=[i-((i-1)%n) for i in range(n)]
    assert sum(shifted)==0 and auc(shifted,base)==F(n-1,n)
    assert auc([-v for v in shifted],base)==F(1,n)
print('n=20',float(F(19,20)), 'and every complete 2 by 2 additive block ties')
# Mixing blocks globally need not give the average of within-block AUCs.
a=[[0,0],[0,0]]
b=[[0,1],[-2,-1]]
def split(m):
    return [m[0][1],m[1][0]],[m[0][0],m[1][1]]
assert all(auc(*split(m))==F(1,2) for m in (a,b))
pa,na=split(a)
pb,nb=split(b)
print('pooled across two blocks',auc(pa+pb,na+nb))
assert auc(pa+pb,na+nb)!=F(1,2)

assert auc(pa+pb,na+nb)==F(9,16)
from math import sqrt,log1p,exp,log
for estimate,sd in ((.650,.019),(.638,.031),(.654,.043),(.647,.013)):
    assert abs(float(p)-estimate)>.0005+(sd+.0005)*sqrt(.24)/147.6
cost=(19*log1p(exp(-1))+log1p(exp(19))+20*log(2))/(40*log(2))
assert round(cost,6)==1.399952
print('raw natural-logit ranking on 20 pairs, bits/label',cost)
from itertools import combinations,combinations_with_replacement
def cap(ns):
    return 1-F(sum(ns)+sum(min(a,b) for a,b in combinations(ns,2)),sum(ns)**2)
def witness(ns):
    pos,neg=[],[]
    for j,n in enumerate(sorted(ns)):
        scale=(3*max(ns)+1)**j
        a=[3*scale*i for i in range(n)]
        b=[-2*scale-z for z in a]
        pos.extend(a[i]+b[i-1] for i in range(n))
        neg.extend(a[i]+b[i] for i in range(n))
    assert sum(pos)==sum(neg)
    return auc(pos,neg)
for ell in range(1,6):
    for ns in combinations_with_replacement(range(2,10),ell):
        assert cap(ns)==witness(ns)
for ns in ([2]*94,[23]*4+[24]*4,[2,3,7],[20],[2]*10):
    print('cycle sizes',Counter(ns),'upper',cap(ns),float(cap(ns)))
    assert cap(ns)==witness(ns)
assert cap([2]*94)==F(281,376)
assert cap([23]*4+[24]*4)==1-F(838,188**2)
# Cross-block quantile argument: check all overlapping order-statistic intervals.
for a,b in product(range(2,28), repeat=2):
    for i,j in product(range(1,a+1),range(1,b+1)):
        if i*b>(j-1)*a:
            assert i*(b-j+1)>=min(a,b)
