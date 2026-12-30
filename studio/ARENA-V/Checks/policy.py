"""Audit conditional implications of the rounded B09 summaries, without course data."""
from fractions import Fraction as F

def nearest(numer, denom, printed, scale):
    return abs(2*(scale*numer-printed*denom)) <= denom

# W44. Denominators must agree across the pre-error and correct-run statistics.
wrong = 451
right = 2560 - 4 - wrong
catches = [i for i in range(wrong+1) if nearest(i,wrong,80,100)
           and nearest(i-288,wrong-291,47,100)]
assert catches == [363]
right_counts = [i for i in range(2*right) if nearest(i,right,99,100)]
# First-error precision excludes rings after the first error.
relevant_counts = [i for i in range(363,4000) if nearest(363,i,14,100)]
assert (min(right_counts),max(right_counts))==(2074,2094)
assert (min(relevant_counts),max(relevant_counts))==(2504,2688)
prior = {t-g-363 for t in relevant_counts for g in right_counts}
assert prior==set(range(47,252)) and 363-max(prior)==112
assert nearest(2084,right,99,100) and nearest(363,2597,14,100)
assert 363-(2597-2084-363)==213 < wrong/2
print("W44 first-ticket outer bounds",112,363,"out of",wrong)

# W45. Worst-case rounding envelope, including both half-ties.
counts=lambda pc: [k for k in range(1001) if nearest(k,1000,pc,100)]
full, restricted, network = min(counts(91)), min(counts(71)), max(counts(77))
assert (full,restricted,network) == (905,705,775)
assert network-31 in counts(74)
full_rings=max(k for k in range(2000) if nearest(k,269,41,10))
assert full_rings==1116
def audit(x,y):
    # x full, y sign-restricted, 1-x-y silent.
    assert 0<=x and 0<=y and x+y<=1
    return (full*x+restricted*y,full_rings*x+582*y,269*(x+y))
assert audit(F(1,2),F(1,2)) == (805,849,269)
assert audit(F(11,20),F(8,20)) == (F(3119,4),F(4233,5),F(5111,20))
# For fixed participation a, full share x must be above the catch line
# and below the ring line, allowing exact endpoints for the limiting equality.
def low(a): return (775-705*a)/200
def high(a): return (863-582*a)/534
limit = F(534*775-200*863,534*705-200*582)
assert F(1)-limit == F(1882,26007)
assert low(limit) == high(limit) == F(10491,17338)
assert audit(low(limit), limit-low(limit))[:2] == (775,863)
assert low(F(19,20)) < F(11,20) < high(F(19,20))
assert low(F(1)) == F(7,20) and high(F(1)) == F(281,534)
# Tightness within the outer envelope. Simultaneous one-point sign/table counts.
assert (network-31)-130 == network-161 == 614
assert 705 <= network-31 and full-705 <= 1000-(network-31)
assert 269 <= 582 <= 4*269 and 582 <= full_rings
print("W45 robust three-way expectation", audit(F(11,20),F(8,20)),
      "supremum silence", 1-limit)
