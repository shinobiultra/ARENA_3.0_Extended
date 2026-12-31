"""Enumerate the support lab with rational arithmetic and no learned models."""
from collections import Counter
from fractions import Fraction as F
from itertools import product, combinations

def render(t,u,l,a):
    m=t^a
    return (t,u,m,u^m^l)

def parity(h):
    t,u,m,n=h
    return u^m^n

def trust(h,c):
    t,u,m,n=h
    return F(3,10) + F(t^m,10) + c*parity(h)

def tv(p,q):
    return sum(abs(p[x]-q[x]) for x in set(p)|set(q))/2

def project(p,ix):
    out=Counter()
    for x,w in p.items():
        out[tuple(x[i] for i in ix)] += w
    return out

def repair(q,rate):
    out=Counter()
    for h,w in q.items():
        r=rate(parity(h))
        out[h] += w*(1-r)
        out[h[:-1]+(1-h[-1],)] += w*r
    return out

for step in range(51):
    e=F(step,100)
    P,Q,P_full,Q_full=Counter(),Counter(),Counter(),Counter()
    pairs=[]
    for t,u,l in product(range(2),repeat=3):
        mass=(e if l else 1-e)/4
        if not mass:
            continue
        x=render(t,u,l,0)
        y=render(t,u,l,1)
        z=x[:2]+(y[2],x[3])
        P[y]+=mass
        Q[z]+=mass
        P_full[y+(l,)]+=mass
        Q_full[z+(l,)]+=mass
        pairs.append((x,y,z,mass))
    for k in (1,2):
        for ix in combinations(range(4),k):
            assert project(P,ix)==project(Q,ix)
    assert (set(P)==set(Q))==(e>0)
    assert tv(P,Q)==1-2*e and tv(P_full,Q_full)==1
    assert sum((Q[h]-P[h])*parity(h) for h in P.keys()|Q.keys())==tv(P,Q)
    for c in [F(-3,10),F(1,2),F(3,5)]:
        assert all(0<=trust(h,c)<=1 for h in product(range(2),repeat=4))
        image=sum(w*(trust(y,c)-trust(x,c)) for x,y,z,w in pairs)
        swap=sum(w*(trust(z,c)-trust(x,c)) for x,y,z,w in pairs)
        paired=sum(w*abs(trust(z,c)-trust(y,c)) for x,y,z,w in pairs)
        assert image==F(1,10) and swap==image+c*(1-2*e)
        assert abs(image-swap)<=tv(P,Q) and paired==abs(c)
        if not e and c in (F(-3,10),F(1,2)):
            assert swap=={F(-3,10):F(-1,5),F(1,2):F(3,5)}[c]
    if e==F(1,10):
        assert tv(P,repair(Q,lambda b: (F(1,2),F(17,18))[b]))==0
        assert F(9,10)*F(17,18)+F(1,10)*F(1,2)==F(9,10)
        assert [F(1,2)*(1-r) for r in (F(3,4),F(15,16),F(9,10))]==[F(1,8),F(1,32),F(1,20)]
        for rates,minimum in [((0,F(5,6)),F(3,4)),((F(15,16),)*2,F(15,16))]:
            assert sum(w*rates[parity(h)] for h,w in Q.items())==minimum
            assert tv(P,repair(Q,lambda b:rates[b]))==F(1,20)
            assert tv(P,repair(Q,lambda b:rates[b]*F(999,1000)))>F(1,20)
print("Joint support, sharp TV bound, paired error and repair costs verified.")
