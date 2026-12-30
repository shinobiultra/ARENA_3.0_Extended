"""Sharp W54 fixed-mixture diagnostic and W52 missing-corner checks."""
from fractions import Fraction as F
from itertools import product

# Percentages in order (intact, induction removed, function-vector removed).
rule, lookup, both = (70,64,8), (75,15,82), (71,59,59)
weights = (74, 49)
score = lambda x: sum(w*i for w,i in zip(weights,x[1:]))
assert score(rule) == score(lookup) == 5128
assert score(both)==7257
gap=F(score(both)-score(rule),sum(weights))
assert gap==F(2129,123)
p=F(67,123)
blended=[p*x+(1-p)*y for x,y in zip(rule,lookup)]
assert [both[i]-blended[i] for i in [1,2]]==[gap,gap]
assert abs(blended[0]-both[0])<gap
assert gap-1>16
# Counts in two latent groups. The group label never depends on ablation.
r1,r2,l1,l2=[80,109,15],[88,45,4],[90,3,70],[90,33,127]
def add(x,y):
    return [i+j for i,j in zip(x,y)]
for row, size in [(r1,110),(l1,110),(r2,130),(l2,130)]:
    assert all(0<=i<=size for i in row)
for totals, goal in [(add(r1,r2),rule),(add(l1,l2),lookup),(add(r1,l2),both)]:
    assert all(abs(F(100*n,240)-g)<F(1,2) for n,g in zip(totals,goal))
allowed=[n for n in range(241) if abs(F(100*n,240)-59)<=F(1,2)]
assert allowed==[141,142]
assert min(max(0,a+b-240) for a,b in product(allowed,repeat=2))==42
assert max(min(a,b) for a,b in product(allowed,repeat=2))==142
print("W54 minimum maximum discrepancy in pp",float(gap),"shared successes 42..142")

# Acyclic two-group illustration. First group F contains A,X and
# second group R contains B,Y. Each group admits clean, donor or free.
def response(h,Fmode,Rmode):
    alpha = F(34,63)
    beta = (63-h)/(71-h)
    def val(mode,v):
        return v if mode=="free" else F(mode)
    a = val(Fmode,0)
    b = val(Rmode,0)
    x = val(Fmode,alpha*b+(1-alpha)*a)
    y = val(Rmode,beta*a+(1-beta)*b)
    return (h*x+8*y+(63-h)*x*y)/10
for h in map(F,(0,63)):
    assert [response(h,f,r)*10 for f,r in
            [(0,0),(1,"free"),("free",1),(0,1),(1,1)]]==[0,63,42,8,71]
    corner=response(h,1,0)
    delta=response(h,1,1)-corner-response(h,0,1)+response(h,0,0)
    assert 10*delta==63-h
    print("W52 unmeasured corner, controlled interaction",float(corner),float(delta))

# Independent verification using closed rounding bands for Table 1, 1%.
def endpoints(permille):
    return {i for i in range(1537) if abs(F(1000*i,1536)-permille)<=F(1,2)}
lo1=min(endpoints(721))-max(endpoints(718))
lo2=min(endpoints(973))-max(endpoints(962))
assert (lo1,lo2)==(4,16)
assert all(n in endpoints(k) for n,k in [(1107,721),(1103,718),(1494,973),(1478,962)])
print("Aligned table, minimum heterogeneous rows",lo1+lo2)

# Broad lookup and arbitrary contamination.

broad = (72, 16, 83)
all_endpoints = [rule, broad, lookup]
assert max(x+y for _,x,y in all_endpoints) == 99 < sum(both[1:]) == 118
assert [75*x+48*y for _,x,y in all_endpoints] == [5184, 5184, 5061]
limit = F(75*59+48*59-5184,123)
assert limit == F(691,41)
mix = [(67*F(x)+56*y)/123 for x,y in zip(rule,broad)]
assert mix[1:]==[F(1728,41)]*2
assert max(abs(i-j) for i,j in zip(mix,both)) == limit

z = F(2073,12300-5184)
arbitrary = [(F(t)-(1-z)*b)/z for t,b in zip(both,mix)]
assert arbitrary[1:]==[100,100] and 0 <= arbitrary[0] <=100
assert z*12300+(1-z)*5184 == 7257
print('Broad lookup optimum', float(limit), 'arbitrary fraction', float(z), 'intact', float(arbitrary[0]))
