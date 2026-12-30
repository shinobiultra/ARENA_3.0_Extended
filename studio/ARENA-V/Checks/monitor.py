"""Finite-panel bounds for the B09 README at 773909a. No model or corpus calls."""
from fractions import Fraction as F

def printed(n, value, scale):
    """Integer counts with rate in rounding bin of value/scale. Allow either tie."""
    return [k for k in range(n * max(1, value // scale + 1)+1)
            if abs(2*(scale*k - value*n)) <= n]

# W44. On the high budget, matched runs give the exact numerator 288.
total = 451
mixed = 291
matched_alerts = 288
unmatched = total - mixed
assert unmatched == 10*16
assert printed(total,80,100) == list(range(359,364))
other = {h-matched_alerts for h in printed(total,80,100)}
assert other == set(range(71,76))
assert other.intersection(printed(unmatched,47,100)) == {75}
assert printed(total,74,100) == list(range(332,336))
# Lower budget is a subset when the only change is the threshold.
totals_small = set(printed(total,74,100))
possible = [(m,h) for m in range(289) for h in range(76) if m+h in totals_small]
assert {h for m,h in possible} == set(range(44,76))
assert (288,44) in possible and (257,75) in possible
print("W44 mixed + other at high budget", matched_alerts,75,
      "other at low budget", min(h for m,h in possible),max(h for m,h in possible))

# W45 wrong-story recall. Allow conventional rounding ties both ways.
N = 1000
C = 269
sign=printed(N,74,100)
net=[n for n in printed(N,77,100) if n-31 in sign]
assert max(net) == 775
full,restricted = printed(N,91,100),printed(N,71,100)
full_rings = printed(C,41,10)
assert (min(full),min(restricted),max(full_rings)) == (905,705,1116)
# Expectations over one fair coin per run. No independence of policies required.
min_hits=F(min(full)+min(restricted),2)
max_rings=F(max(full_rings)+582,2)
assert (min_hits,max_rings) == (805,849)
assert min_hits-max(net) == 30 and 863-max_rings == 14
plow=F(max(net)-min(restricted),min(full)-min(restricted))
phigh=F(863-582,max(full_rings)-582)
assert plow == F(7,20) < F(1,2) < phigh == F(281,534)
# No admissible reported marginals can remove both strict improvements.
for p in (F(3,8), F(1,2)):
    assert all(p*a+(1-p)*b>n for a in full for b in restricted for n in net)
    assert all(p*x+(1-p)*582<863 for x in full_rings)
# Scores on the two arms are nested under restricting the same threshold to signs.
# Simultaneously feasible synthetic endpoints at the least favorable values.
S = set(range(744))
Fired = set(range(705)) | set(range(744,944))
assert (len(S),len(Fired),len(S & Fired)) == (744,905,705)
Network = set(range(614)) | set(range(744,905))
assert (len(Network),len(Network-S),len(S-Network)) == (775,161,130)
print("W45 robust interval",plow,phigh,"50:50 expected hits >=",min_hits,
      "and clean rings <=",max_rings)

# Source-linked precision challenge. Numbers are exact fractions. No half ties.
def counts(unit, packed):
    def score(i):
        x = F(i,10000)/unit
        return min(32000,max(-32000,round(1000*x))) if packed else x
    a, b, e = map(score,(1004,1001,1003))
    threshold = sorted((a,b),reverse=True)[1]
    return (sum(x>threshold for x in (a,b)),int(e>threshold))
assert counts(F(1),False) == counts(F(1,2),False) == (1,1)
assert counts(F(1),True) == (0,0) and counts(F(1,2),True) == (1,1)
