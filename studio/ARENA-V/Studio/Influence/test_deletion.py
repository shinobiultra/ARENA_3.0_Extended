"""Check the scene deletion puzzle in exact fractions, independently of NumPy.

Run after the notebook. We multiply each observation by its target sign to
reduce the fit to seven positive vectors in quarter units, all with target 1.
"""
from fractions import Fraction as F
from itertools import combinations
from math import comb

CARDS = ((4,4),(4,2),(2,2),(2,2),(1,2),(3,4),(2,2))
A = (0,1)


def totals(group, alpha=F(1), cards=CARDS):
    """Two normal equations scaled by 16, so that the penalty contributes 1."""
    if len(set(group)) != len(group) or any(i not in range(len(cards)) for i in group):
        raise ValueError('Require distinct row indices in the panel')
    if not F(0) <= alpha <= F(1):
        raise ValueError('Expect a removal fraction between 0 and 1')
    a, b, c, u, v = map(F, (1,0,1,0,0))
    for i,(x,t) in enumerate(cards):
        mass = 1-alpha if i in group else F(1)
        a += mass*x*x
        b += mass*x*t
        c += mass*t*t
        u += 4*mass*x
        v += 4*mass*t
    return a,b,c,u,v


def solve(group, alpha=F(1), cards=CARDS):
    a,b,c,u,v = totals(group,alpha,cards)
    det = a*c-b*b
    assert det > 0
    return (u*c-b*v)/det, (a*v-b*u)/det


def score(group, alpha=F(1), cards=CARDS):
    visual,text = solve(group,alpha,cards)
    return visual-text


def derivative(group, cards=CARDS):
    """Differentiate the scalar quotient directly at the full fit."""
    a,b,c,u,v = full = totals((),cards=cards)
    da,db,dc,du,dv = (z-o for z,o in zip(totals(group,cards=cards),full))
    num = u*(c+b)-v*(a+b)
    den = a*c-b*b
    dn = du*(c+b)+u*(dc+db)-dv*(a+b)-v*(da+db)
    dd = da*c+a*dc-2*b*db
    return (dn*den-num*dd)/(den*den)


def rank(values):
    """Twice the centered midrank for each value."""
    return [sum(int(u<z)-int(u>z) for u in values) for z in values]


def verify_all():
    f = score(())
    assert f == F(-144,415)
    assert solve(()) == (F(216,415), F(360,415))
    assert solve(A) == (F(72,83), F(64,83))
    for t in (F(i,32) for i in range(33)):
        assert score(A,t) == 8*(8*t*t+11*t-18)/(64*t*t-396*t+415)
    assert score(A,F(2563,4472)) == f
    assert score(A,F(9625,10000)) < 0 < score(A,F(9626,10000))
    d = [derivative((i,)) for i in range(7)]
    one = [score((i,))-f for i in range(7)]
    assert one[:2] == [F(-736,17015),F(-15352,61005)]
    assert all(x*y > 0 for x,y in zip(one,d))
    assert derivative(A) == F(-20504,172225)
    assert score(A)-f == F(184,415)
    pairs = list(combinations(range(7),2))
    truth = [score(g)-f for g in pairs]
    for est,num_errors in [(d,1),(one,2)]:
        pred = [est[i]+est[j] for i,j in pairs]
        assert [g for g,x,y in zip(pairs,pred,truth) if x*y<0] == [A]
        assert min(map(abs,truth)) > F(1,10**8)
        assert sum((x+f>0)!=(y+f>0) for x,y in zip(pred,truth)) == num_errors
        u,v = rank(pred),rank(truth)
        uv = sum(x*y for x,y in zip(u,v))
        uu = sum(x*x for x in u)
        vv = sum(y*y for y in v)
        assert uv>0 and F(uv**2,uu*vv) == F(17,20)**2
    # Extra exercise beyond the 21-pair audit. Group as records, then as scenes.
    panels = [
        ([(i,) for i in range(7)], [0,1,4,3,3,0,0], [0,1,4,6,2,2,0], 16),
        ([A]+[(i,) for i in range(2,7)], [1,3,0,0,0,0], [1,1,6,3,2,0], 8),
    ]
    for units,signs,binary,ties in panels:
        zero_scores = 0
        for size in range(1,len(units)+1):
            groups = [sum(t,()) for t in combinations(units,size)]
            assert len(groups) == comb(len(units),size)
            wrong_sign = wrong_decision = 0
            for g in groups:
                forecast = derivative(g)
                assert forecast == sum(d[i] for i in g)
                after = score(g)
                zero_scores += int(after == 0)
                assert forecast*(after-f) != 0
                wrong_sign += int(forecast*(after-f) < 0)
                wrong_decision += int((f+forecast > 0) != (after > 0))
            assert wrong_sign == signs[size-1]
            assert wrong_decision == binary[size-1]
        assert zero_scores == ties
    repeated = (CARDS[0],)*2+CARDS[2:]
    assert score(A,cards=repeated)==score(A)
    assert score(A)-score((),cards=repeated) > derivative(A,repeated) > 0


def verify_interventions():
    u,v = solve(())
    a,b = solve(A)
    for sign,expected in [(-1,[1,8,7,4]),(1,[8,8,8,8])]:
        counts = [0]*4
        witnesses = 0
        for strength in range(1,5):
            for multiplier in [2,1]:
                x = F(strength,4)
                t = F(sign*multiplier,2)
                # Pull the patched activation back to the original coordinates.
                xx,tt = x-t/2,t/2
                scores = [u*x+v*t, u*x, u*xx+v*tt, a*x+b*t]
                witnesses += int(0<abs(xx)<=1 and abs(tt)==F(1,2))
                for j,s in enumerate(scores):
                    counts[j] += int(s>0)
                if sign == -1:
                    assert scores[-1] > scores[0]
        assert counts == expected
        if sign == -1:
            assert witnesses == 2


def verify_test_loss():
    # Separate two-example regression puzzle from the Day 1 return.
    # The first parameter satisfies (3-t)*u+v=2-t and u+2*v=1.
    def score_after(t):
        return 4*F(1,5-2*t)
    loss = lambda z: (z-1)**2/2
    assert (score_after(0)-1)*F(8,25)<0
    assert loss(score_after(1)) == F(1,18) > loss(score_after(0)) == F(1,50)


def test_reference():
    verify_test_loss()
    verify_all()
    verify_interventions()
    for args in [((0,0),), ((-1,),), ((7,),), (A,F(5,4))]:
        try:
            totals(*args)
        except ValueError:
            continue
        raise AssertionError('Malformed group or mass passed checks')


if __name__ == '__main__':
    test_reference()
    print('Exact checks passed for 7 singletons, 21 pairs and 16 transfer inputs.')
    print('Local effects add over all 127 nonempty record groups and 63 scene groups.')
