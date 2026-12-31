"""W52 author checks. Standard library only, no model weights or network calls."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from statistics import variance

# Grid reconstructed from Sentences, 6057bb2. Link indices represent four prepositions.
links = Counter((i + 2 * a + b) % 4 for i, a, b in product(range(16), range(2), range(2)))
assert links == {j: 16 for j in range(4)}
assert 12 * 12 * 5 * sum(links.values()) == 46080
assert (12 * 12 * 5 - 5, (12 * 12 - 5) * 5) == (715, 695)

# A toy causal mixing block. Overwrite both last-position messages before the
# pointwise update. Includes donor row and final-token corruption as negative checks.
def run(tokens, forced=None, where=2):
    states = list(tokens)
    hist = []
    for layer in range(4):
        messages = [(sum(states[:i+1]), (layer+1)*v) for i, v in enumerate(states)]
        if forced is not None:
            messages[where] = forced[layer][where]
        hist.append(messages)
        states = [(q + a + 2*b)**2 % 997 for q, (a, b) in zip(states, messages)]
    return states, hist

clean = [2,3,7]
twin = [2,4,7]
donor, record = run(twin)
recipient, _ = run(clean)
assert recipient[-1] != donor[-1]
assert run(clean, record)[0][-1] == donor[-1]
assert run(clean, record, where=0)[0] == recipient
assert run([2,3,8], record)[0][-1] != donor[-1]
assert run(clean, run([2,5,7])[1])[0][-1] != donor[-1]

# A joint interval and a mean prediction can never encode this covariance.
joint = list(range(16))
for predictions, scale in [(joint, 0), (joint[::-1], 4)]:
    assert sum(predictions) == sum(joint)
    assert variance([x-y for x, y in zip(joint, predictions)]) == scale * variance(joint)

# Enumerate all nonzero 2 by 2 signed coefficient matrices in {-2,...,2}.
# A nonlinear within-pool nuisance term is intentionally present.
masks = list(product((0, 1), repeat=4))
hit_counts = []
for coeff in product(range(-2,3), repeat=4):
    if not any(coeff):
        continue
    def score(a,b,c,d):
        return 2 + 5*a*b - 7*c*d + sum(i*j for i,j in zip(coeff,(a*c,a*d,b*c,b*d)))
    ds = [score(a,b,c,d)-score(a,b,0,0)-score(0,0,c,d)+score(0,0,0,0)
          for a,b,c,d in masks]
    largest = max(map(abs, coeff))
    hit_counts.append(sum(4*abs(d) >= largest for d in ds))
assert min(hit_counts) == 4
assert sum((a-b)*(c-d) != 0 for a,b,c,d in masks) == 4
assert sum(a*b*c for a,b,c,d in masks) == 2
assert F(3,4)**11 < F(1,20) < F(3,4)**10
assert round(100 * F(3,4)**11, 2) == F(422,100)
# A coefficient just above 32e suffices after worst-case error on the contrast.
e = F(1,100)
assert (32*e + F(1,1000))/4 - 4*e > 4*e

def costs(p):
    return 5*p/6, 3*(1-p)/14

def f1(p):
    return F(10,11), 28*p/(25*p+3)

for fn, p in ((costs, F(9,44)), (f1, F(15,29))):
    first, second = fn(p)
    assert first == second
assert costs(F(1,10)) == (F(1,12), F(27,140))
assert costs(F(3,10)) == (F(1,4), F(3,20))
assert f1(F(3,10)) == (F(10,11), F(12,15))
print("W52 grid, toy controls, paired error, 624 interaction matrices, two probe breakpoints passed")
