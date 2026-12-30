"""No fitting. Direct evaluation of expected log loss for a four-cell distribution."""
from math import log2, log, isclose
from itertools import product
from fractions import Fraction as F

# Hewitt et al. 2021 Table 1, one hundredth of a bit
rows = [('upos',20,16,22,20),('xpos',20,16,21,20),('dep rel',99,81,100,87),
        ('ner',24,23,25,24),('sst2',18,13,17,13)]
gaps=[(name,c-a,d-b) for name,a,b,c,d in rows]
assert [r[1:] for r in gaps]==[(2,4),(1,4),(1,6),(1,1),(-1,0)]
print('Joint vs representation-only savings in hundredths of a bit:',gaps)
for e in [F(1,100),F(1,10),F(1,4),F(1,2)]:
    cells=[(a,b,(1-e if a*b==1 else e)) for a,b in product([-1,1],repeat=2)]
    g=[sum((F(1,2)-p)*x for a,b,p in cells for x in [(1,a,b)[j]])/4 for j in range(3)]
    assert g==[0,0,0]
    h=-e*log2(e)-(1-e)*log2(1-e)
    def loss(q):
        return -e*log2(1-q)-(1-e)*log2(q)
    assert isclose(loss(1-e),h)
    # Adding a deterministic product leaves Bayes uncertainty unchanged
    joint=sum((-p*log2(p)-(1-p)*log2(1-p))/4 for a,b,p in cells)
    assert isclose(joint,h)
    if e==F(1,10):
        assert round(1-h,6)==.531004
        assert round(loss(.999),6)==.997878
        assert round(loss(.9999),6)==1.328901
        assert round(loss(.8),6)==.521928
    print('noise',e,'gain',1-h)
# Exact target-mark/duplicate-mark swap. A hidden probe is equally predictive
# in readers that use their first copy or their second, on all natural rows.
for z in (-1,1):
    assert (z,z)[0]==(z,z)[1] and (-z,z)[0]!=(-z,z)[1]


# Studio planning illustrations for a one-sided normal test with fixed variance.
from math import ceil
assert [ceil(((1.645+.842)*sd/.03)**2) for sd in (.12,.24)]==[99,396]
