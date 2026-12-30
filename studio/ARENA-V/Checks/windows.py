"""Independent W54 fixtures. No weights or repository needed."""
from fractions import Fraction as F
import random

def summarize(row):
    assert len(row) == 511
    return sum(row, F()) / 511, sum(row[40:60], F()) / 20 - sum(row[480:], F()) / 31

def profile(indices, size=F(1,10)):
    return [size if i in indices else F() for i in range(511)]

a, b = map(summarize, [profile(range(40,71)), profile(range(480,511))])
assert a[0] == b[0] == F(31,5110)
assert a[1] == -b[1] == F(1,10)
assert summarize(profile({40}, F(31,10)))[1] - summarize(profile({510}, F(31,10)))[1] == F(255,1000)
values = [F(i,200) - F(j,310) for i in range(21) for j in range(32) if i+j <= 31]
assert (min(values),max(values)) == (-F(1,10), F(1,10))
assert summarize(profile(range(511)))[1] == 0

def generate(n, vocabulary=100):
    rng = random.Random("pairs 1")
    out = []
    for _ in range(n):
        tokens = rng.sample(range(vocabulary),10)
        out.append((tokens,rng.choice(list(zip(tokens[::2],tokens[1::2])))))
    return out

assert generate(160) == generate(480)[:160]
assert generate(240,60) != generate(480)[:240]
assert F(312-120, 480-160) == F(3,5)
assert F(120,160)-F(312,480) == F(2,3)*(F(120,160)-F(192,320))
assert F(1,160)+F(1,480) == 2*(F(1,160)-F(1,480))
print("W54 synthetic checks passed. Capped difference 0.200, uncapped 0.255, variance ratio 2.")
