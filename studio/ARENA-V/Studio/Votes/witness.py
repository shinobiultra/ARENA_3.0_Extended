"""Two mathematical populations matching the 27 Hao et al. metric cells.

The populations do not model the reported additional Figure 2 evidence.
No claim is made that the source authors used weighting or these prevalences.
"""
from fractions import Fraction as Q
from itertools import product
from math import prod
from test_votes import data


def population(left):
    """Use milli-units for population inputs, then calculate exact probabilities."""
    # Rows are all, F, M, other. Hold every group mass, total positives and
    # positives outside F/M fixed. Vary only the F/M split of positives.
    masses=(1000,400,300,300)
    yes=(300,left,145-left,155)
    d=data()
    offset=((-1,0,0),(0,2,0),(-4,0,0))
    moments=[]
    for g in range(3):
        row=[]
        for i,(p,r,f) in enumerate(d[g]):
            prec=Q(10*p+offset[g][i],10000)
            rec=Q(10*r+offset[g][i],10000)
            tp=rec*yes[g]
            row.append([tp*(1/prec-1),tp]) # false positives, true positives
        moments.append(row)
    other=[[a-b-c for a,b,c in zip(x,y,z)]
           for x,y,z in zip(*moments)]
    moments.append(other)
    cells=[]
    for g in (1,2,3):
        for label in (0,1):
            size=yes[g] if label else masses[g]-yes[g]
            probs=[row[label]/size for row in moments[g]]
            assert all(0<u<1 for u in probs)
            for actions in product((0,1),repeat=3):
                w=Q(size,1000)*prod(p if bit else 1-p for p,bit in zip(probs,actions))
                cells.append((g,label,actions,w))
    return cells


def verify(cells):
    assert len(cells)==48 and all(w>0 for g,y,a,w in cells)
    assert sum(w for g,y,a,w in cells)==1
    rates=[]
    for j,spec in enumerate(data()):
        rows=[item for item in cells if j==0 or item[0]==j]
        size=sum(w for g,y,a,w in rows)
        positives=sum(w for g,y,a,w in rows if y)
        assert size==(1,Q(2,5),Q(3,10))[j]
        rates.append(positives/size)
        for k,printed in enumerate(spec):
            called=sum(w for g,y,a,w in rows if a[k])
            tp=sum(w for g,y,a,w in rows if a[k] and y)
            measured=(tp/called,tp/positives,2*tp/(called+positives))
            assert all(abs(q*1000-m)<Q(1,2) for q,m in zip(measured,printed))
    assert rates[0]==Q(3,10)
    return rates[1]-rates[2]


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled.')
    for left,expected in [(75,Q(-11,240)),(110,Q(19,120))]:
        gap=verify(population(left))
        assert gap==expected
        print('All 27 printed cells match. Hypothetical F minus M gap',gap,float(gap))
