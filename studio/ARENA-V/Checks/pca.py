"""W17b. Source aggregates, subset bounds, then an exact synthetic PCA counterexample.
Run with standard Python 3, no downloads. No GPT-2 result is simulated.
"""
from fractions import Fraction as F
from itertools import combinations, product

def recover(r):
    # Nearest .001 with either convention for exact ties.
    hits = [n for n in range(737) if abs(1000*n - 736*r) <= 368]
    assert len(hits) == 1
    return hits[0]

a, b = map(recover, (126, 856))
assert (a, b) == (93, 630)
# Witness obeys the two totals only, not necessarily reported intervals.
witness = [(23, 0)]*4 + [(1, 9)] + [(0, 23)]*27
assert tuple(map(sum, zip(*witness))) == (a, b)
gains = sorted(y - x for x, y in witness)
for n in range(33):
    # Two unavoidable bounds, both attained together by this one witness.
    assert sum(gains[:n]) == max(-23*n, b-a-23*(32-n))
assert (sum(gains[:8]), sum(gains[:9])) == (-15, 8)

# Page KL in thousandths. Row order is assumed to align.
P = [385,394,129,547,434,204,262,411,254,418,214,276]
M = [478,485,174,661,580,249,292,455,269,519,274,253]
gaps = [y-x for x,y in zip(P,M)]
assert sum(gaps) == 761
for n in range(2, 13):
    worst = min(map(sum, combinations(gaps,n)))
    assert worst == sum(sorted(gaps)[:n])
    if n == 2:
        assert worst == -8
    elif n == 3:
        assert worst == 22
    if n >= 3:
        assert worst - n > 0  # one thousandth uncertainty per displayed difference
print("W17b minimum net on any 9 lists: +8. Any 3 pages: +.022 summed KL before rounding.")

# Synthetic states. Only the two sample sizes and the mask match the source.
def moments(points):
    n = len(points)
    mx, my = (F(sum(z), n) for z in zip(*points))
    xx = sum((x-mx)**2 for x,y in points)/n
    yy = sum((y-my)**2 for x,y in points)/n
    xy = sum((x-mx)*(y-my) for x,y in points)/n
    return (mx,my), (xx,yy,xy)

def axis(cov):
    xx,yy,xy = cov
    assert xy == 0 and xx != yy
    return 0 if xx > yy else 1

pages = list(product((-2,2),(-1,1)))*762
lists = list(product((-2,2),(3,5)))*384
assert (len(pages),len(lists)) == (3048,1536)
p = F(len(lists),len(pages)+len(lists))
cp, vp = moments(pages)
cl, vl = moments(lists)
cm, vm = moments(pages + lists)
cw, vw = moments(pages + [(x,y-4) for x,y in lists])
assert moments(pages + pages[:1536]) == (cp,vp)
assert cp == cw == (0,0) and cl == (0,4)
assert vp == vl == vw == (4,1,0) and cm == (0,4*p)
assert vm == (4,1+16*p*(1-p),0)
assert [axis(v) for v in (vp,vm,vw)] == [0,1,0]
print("Pooled variance on y:",vm[1],float(vm[1]))

# 24 first-pass positions, 23 scored second-pass positions and the final position.
signs = [(-1)**i for i in range(23)]
rows = [(4*s,-s) for s in signs]+[(0,0)]+[(-s,4*s) for s in signs]+[(0,0)]
assert len(rows) == 48 and rows[24:-1] == [(-s,4*s) for s in signs]
def score(k, center):
    copied = [tuple(z[j] if j==k else center[j] for j in (0,1)) for z in rows]
    err = [sum((u-v)**2 for u,v in zip(z,r)) for z,r in zip(rows,copied)]
    correct = sum((2*x+y)*s > 0 for (x,y),s in zip(copied[24:-1],signs))
    return sum(err[24:-1]),sum(err[:24])+err[-1],correct

assert score(0,cp) == (368,23,0)
assert score(1,cp) == (23,368,23)
assert sum(x*x+y*y for x,y in rows) == 782
assert all(score(0,c)[2] == 0 and score(1,c)[2] == 23 for c in (cp,cm))
print("At zero center, scored SSE, unscored SSE, right:",score(0,cp),score(1,cp))
