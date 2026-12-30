"""B12. Only printed numbers and deliberately constructed comparisons. No model run."""
from fractions import Fraction as F
from itertools import product, permutations

def average(x):
    return sum(x, F(0)) / len(x)

def lotteries(totals, scores):
    # Unique amount with mean confidence over orders. Enumerate independent
    # Bernoulli outcomes as a check on the odds shortcut.
    amounts = list(dict.fromkeys(totals))
    p = [average([s for t,s in zip(totals, scores) if t==a]) for a in amounts]
    assert all(0<x<1 for x in p) and len(amounts)>1
    auc = []
    for a in amounts:
        good = [s for t,s in zip(totals, scores) if t==a]
        bad = [s for t,s in zip(totals, scores) if t!=a]
        auc.append(average([int(x>y)+F(x==y, 2) for x in good for y in bad]))
    masses = [F(0)]*len(p)
    none = F(0)
    for z in product((0,1), repeat=len(p)):
        if sum(z)>1:
            continue
        w = F(1)
        for x,b in zip(p,z):
            w *= x if b else 1-x
        if sum(z)==0:
            none += w
        else:
            masses[z.index(1)] += w
    assert all(m == none*x/(1-x) for x,m in zip(p,masses))
    def expected(weights):
        return sum(a*w for a,w in zip(auc, weights))/sum(weights)
    return auc, min(1,sum(p)), expected(p),sum(masses)/(sum(masses)+none),expected(masses)

def checks():
    result=lotteries([149,200],[F(78,100),F(33,100)])
    assert result==([1,0],1,F(26,37),F(2976,3713),F(871,992))
    print("W56 two-candidate toy, eligibility and conditional scores",result)
    result=lotteries([63,145,55,63,53,63],[F(x,100) for x in [48,36,24,90,53,82]])
    assert result==([F(8,9),F(1,5),0,F(3,5)],1,F(2813,5031),F(67953,82241),F(2079037,3057885)),result
    print("W56 six orders, treating displayed percentages as exact",result)
    def bins(p):
        return [n for n in range(515) if abs(n*100-514*p)*2<514]
    assert (bins(96),bins(36))==(list(range(491,497)),list(range(183,188)))
    assert min(a-b for a in bins(96) for b in bins(36))==304
    # Compute actual feasible pair scores for six orders, each final price twice.
    # A and B have both outcomes overall, but only A has a mixed final-price group.
    def profiles(good):
        pairs=[(i,j) for i in range(6) if good[i] for j in range(6) if not good[j]]
        matched=[(i,j) for i,j in pairs if i//2==j//2]
        def score(doubt,where):
            return average([int(doubt[i]<doubt[j]) for i,j in where]) if where else None
        return {(score(d,pairs),score(d,matched))
                 for d in permutations(range(6))}
    A=profiles([1,0,1,1,0,0])
    B=profiles([1,1,0,0,0,0])
    for n8,n1,perfect in [(63,0,38),(9,9,31),(0,63,24)]:
        common=[(F(1),1)]*(163-n8)+[(F(8,9),1)]*n8+[(F(0),0)]*(80-n1)+[(F(1,9),0)]*n1
        excluded=[(F(1),None)]*perfect+[(F(0),None)]*(38-perfect)
        assert all(any(v[:2]==r for v in A) for r in common)
        assert all(any(v[:2]==r for v in B) for r in excluded)
        assert len(common)==243 and len(excluded)==38
        assert sum(v[0] for v in common+excluded)==194
        assert sum(v[1] for v in common)==163
        # The figure uses a single pair per bill. A freely chosen eligible pair
        # can win or lose on each mixed score. No claim about its actual selector.
        assert 163-n8+perfect<=189<=163+perfect+n1
        print("W60 unrestricted on retained, restricted, full",float(average([r[0] for r in common])),163/243,194/281)
if __name__=="__main__":
    checks()
