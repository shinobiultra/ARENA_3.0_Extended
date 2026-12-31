"""Exact checks for the synthetic oral exam. No external data or models."""
from fractions import Fraction as F
from itertools import product

def avg(items):
    return sum(items, F(0)) / len(items)

def rows(d, early, clock):
    signs = product((-1, 1), repeat=2)
    shift = d if early else -d
    gains = ((F(1,2),)*2 if early else (F(3,4),)*2) if clock else (F(9,16), F(13,24))
    for u,v in signs:
        x = (8+shift+u+2*v, 6+shift+u-2*v)
        yield x + tuple(t*g for t,g in zip(x,gains))

def moments(d,p):
    groups = [list(rows(d,e,True)) for e in (True,False)]
    def mean(f):
        return sum(w*avg([f(*r[:2]) for r in grp]) for w,grp in zip((p,1-p),groups))
    s = mean(lambda x,y: x+y)
    z = mean(lambda x,y: x-y)
    vs = mean(lambda x,y: (x+y-s)**2)/2
    vz = mean(lambda x,y: (x-y-z)**2)/2
    assert mean(lambda x,y: (x+y-s)*(x-y-z)) == 0
    assert vs == 2 + 8*p*(1-p)*d*d and vz == 8
    return vs,vz

def means(d,e,c):
    return tuple(map(avg,zip(*rows(d,e,c))))

for d,clock in [(4,True),(4,False),(F(8,3),False),(2,False)]:
    first,last = [means(d,s,clock) for s in (True,False)]
    assert tuple((x+y)/2 for x,y in zip(first,last)) == (8,6,F(9,2),F(13,4))
    assert moments(d,F(1,2))[0]>8
    for p in (F(0),F(1)): assert moments(d,p) == (2,8)
assert moments(4,F(1,20)) == (F(202,25),8)
assert moments(4,F(1,21)) == (F(3442,441),8)
assert means(4,True,True)[2] == means(F(8,3),True,False)[2] == 6
for e,sign in ((True,1),(False,-1)):
    def receipt(d,c):
        x,y,a,b = means(d,e,c)
        return a-b
    a = receipt(4,True)
    b = receipt(2,False)
    assert a == F(5,4)-sign*F(1,4) and b == F(5,4)+sign*F(1,24)
    assert abs(a+sign*F(3,20)-b) <= F(3,20)
    # d > sqrt(3) > 1.73. The early threshold reflects about 1.25 for late.
    assert F(173,100)**2 < 3
    assert F(14,100) < F(143,1000) < F(1,4)+F(173,4800)-F(14,100)
    assert abs(a-b)>2*F(14,100)
assert F(7,10)+F(3,20)<1
print("Trial passed: matched inputs, archive flip, both receipts, robust and ambiguous allowances.")
