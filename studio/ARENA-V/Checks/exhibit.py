from collections import Counter
from itertools import product

for exhibit, delta in [
    (['WWL']*2 + ['WWB','WBP','LPP'] + ['PPP']*7, -1),
    (['WWW']*2 + ['WPP','LLL','BBP'] + ['PPP']*7, 2),
]:
    assert Counter(''.join(exhibit)) == Counter(W=7,L=3,B=2,P=24)
    old = sum('W' not in e and 'B' not in e for e in exhibit)
    new = sum('L' not in e and 'B' not in e for e in exhibit)
    assert (old, new-old) == (8, delta)

# Enumerate attainable totals after each whole exhibit, omitting excess states.
states = {(0,0,0,0,0)}
patterns = [(w,l,b,int(w+b>0),int(l+b>0))
            for w,l,b in product(range(4), repeat=3) if w+l+b <= 3]
for _ in range(12):
    states = {tuple(x+y for x,y in zip(s,p)) for s in states for p in patterns
              if all(x+y <= z for x,y,z in zip(s,p,(7,3,2,4,5)))}
assert {4-f for w,l,b,o,f in states if (w,l,b,o)==(7,3,2,4)} == {-1,0,1,2}
