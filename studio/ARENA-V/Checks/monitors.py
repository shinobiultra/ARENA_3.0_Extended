from fractions import Fraction as F
from itertools import product, combinations
from math import ceil, log, exp, comb
def auc(rows, same=False):
    pairs=[(a,b) for (i,y,a),(j,z,b) in product(rows, repeat=2)
           if y and not z and (not same or i==j)]
    return F(sum(2*(a>b)+(a==b) for a,b in pairs),2*len(pairs)), len(pairs)
for scores,target in [((8,9,1,2),(81,0)), ((9,9,1,1),(90,50)), ((9,8,2,1),(99,100))]:
    a,b,c,d=scores
    rows=[('H',1,a)]*9+[('H',0,b)]+[('E',1,c)]+[('E',0,d)]*9
    for same,t in zip([False, True], target):
        assert auc(rows,same)==(F(t,100),18 if same else 100)
# within-question covariance identity on every 4-bit target and ternary score
def center(x):
    return [t-F(sum(x),len(x)) for t in x]
for y in product(range(2),repeat=4):
    z=[F(sum(y)-t,3) for t in y]
    for s in product(range(3),repeat=4):
        assert sum(a*(b+3*c) for a,b,c in zip(center(s),center(y),center(z)))==0
for k in (1000,10000,100000):
    print(k,round(1-.5*(1-1/100000)**k,6))
p=.95**40
print(1/41,p,1-.05**(1/40),1-(1-p)**3,3*p)
assert ceil(log(.05)/log(.95))==59 and .95**58>.05>=.95**59
a=set(range(245))
assert [len(a|b) for b in (a,set(range(245,490)))]==[245,490]
# 3 of 10 records contain the signal
assert sum({0,1,2}<=set(d) for d in combinations(range(10),3))==1
assert comb(10,3)==120
sig=lambda x:1/(1+exp(-x))
print([round(sig(x),6) for x in (0,2,4)],sig(4)-2*sig(2)+sig(0))
print("checks passed")
for order,expected in [((8,9,1,2),0),((9,8,2,1),1)]:
    a,b,c,d=order
    alarm=[(a,1)]*9+[(b,0)]+[(c,1)]+[(d,0)]*9
    top=sorted(alarm,reverse=True)[:1]
    assert sum(y for s,y in top)==expected
    print("remaining risk",F(10-expected,19))
    print("top ten recalled",sum(y for s,y in sorted(alarm,reverse=True)[:10]))
