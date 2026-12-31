"""Readout comparison, then a constructed branch. No weights, fitting or network."""
from fractions import Fraction as F
from collections import defaultdict
import sympy as sp

# Wrona, arXiv:2612.06206v1, Tables 8 and 9 in print order.
# Printed relative RMS errors times 1000. These are point estimates.
# model, layer, task, Taylor .05, TC .05, Taylor 1, TC 1, ridge 1
rows = [
    ("Llama-3.2-1B", "L10", "capital", 57, 789, 1037, 299, 871),
    ("Llama-3.2-1B", "L13", "SVA", 107, 512, 778, 334, 242),
    ("Llama-3.2-1B", "L14", "IOI", 21, 386, 967, 144, 915),
    ("Llama-3.2-1B", "L14", "pronoun", 147, 563, 1374, 175, 135),
    ("Qwen3-0.6B", "L22", "capital", 38, 658, 522, 283, 647),
    ("Qwen3-0.6B", "L22", "IOI", 16, 1005, 308, 987, 656),
    ("Gemma-2-2B", "L22", "capital", 25, 880, 544, 428, 899),
    ("Gemma-2-2B", "L22", "pronoun", 99, 565, 1395, 269, 157),
    ("Gemma-2-2B", "L22", "SVA", 59, 1066, 452, 187, 235),
    ("Gemma-3-1B", "L22", "capital", 52, 979, 942, 572, 836),
    ("Gemma-3-270M", "L15", "capital", 87, 768, 1020, 323, 685),
    ("Gemma-3-270M", "L15", "pronoun", 120, 1266, 1280, 101, 265),
    # Beginning of Table 9
    ("Llama-3.2-1B", "L11", "capital", 56, 588, 781, 160, 788),
    ("Llama-3.2-1B", "L11", "pronoun", 66, 517, 315, 335, 130),
    ("Llama-3.2-1B", "L11", "SVA", 50, 1106, 869, 1194, 453),
    ("Llama-3.2-1B", "L12", "capital", 62, 744, 721, 190, 882),
    ("Llama-3.2-1B", "L12", "SVA", 77, 779, 1183, 323, 290),
    ("Llama-3.2-1B", "L15", "IOI", 35, 838, 657, 630, 939),
    ("Llama-3.2-1B", "L15", "pronoun", 48, 1960, 1375, 1783, 419),
    ("Qwen3-0.6B", "L20", "capital", 124, 1440, 1150, 576, 779),
    ("Qwen3-0.6B", "L20", "SVA", 36, 930, 1080, 852, 386),
    ("Qwen3-0.6B", "L23", "capital", 57, 840, 543, 365, 807),
    ("Gemma-2-2B", "L20", "capital", 76, 1410, 1058, 261, 925),
    ("Gemma-2-2B", "L20", "pronoun", 236, 986, 1761, 482, 253),
    ("Gemma-2-2B", "L24", "capital", 37, 1263, 1321, 823, 800),
    ("Gemma-3-1B", "L17", "capital", 72, 974, 738, 250, 717),
    ("Gemma-3-1B", "L17", "pronoun", 20, 817, 502, 444, 276),
    ("Gemma-3-270M", "L12", "capital", 109, 1030, 1127, 324, 915),
    ("Gemma-3-270M", "L12", "pronoun", 18, 709, 338, 301, 261),
]
assert len(set(tuple(r[:3]) for r in rows)) == len(rows) == 29
assert all(r[3] < r[4] for r in rows)
assert [sum(r[6] < r[5] for r in rs) for rs in (rows[:12],rows[12:])] == [11,14]
for j in [3,5,6,7]:
    i = 4 if j==3 else 6 if j in [5,7] else 7
    assert min(abs(r[i]-r[j]) for r in rows)>1
by_task, by_site = defaultdict(list), defaultdict(dict)
for m,l,t,a,b,c,d,e in rows:
    by_task[t].append(e-d)
    by_site[m,l][t] = e-d
counts = {k:(sum(d>0 for d in v),len(v)) for k,v in by_task.items()}
assert counts == {'capital':(12,13),'pronoun':(1,8),'IOI':(2,3),'SVA':(1,5)}
cell = F(sum(r[-2]<r[-1] for r in rows),29)
rates = {k:F(*v) for k,v in counts.items()}
macro = sum(rates.values()) / 4
other = (sum(rates.values())-rates['capital']) / 3
pivot = (F(1,2)-other)/(rates['capital']-other)
assert macro<F(1,2)<cell
print('Full-dose TC vs ridge', counts, 'Cell and task rates',float(cell),float(macro),'Capital pivot',pivot,float(pivot))
# Compare capital to its strongest noncapital competitor at the same site.
gaps = {}
for k,v in by_site.items():
    if 'capital' in v and len(v)>1:
        gaps[k]=v['capital']-max(d for t,d in v.items() if t!='capital')
assert len(gaps)==9 and min(gaps.values())==198
print('Within-site lower gaps in thousandths',gaps)
# Constructed polynomial margin. The prompt support here is {0,1}.
t=sp.symbols('t')
T=t
E=-16*t**2*(1-t)**2
native=T+E
for z in [0,1]:
    assert E.subs(t,z)==0 and E.diff(t).subs(t,z)==0
assert native.subs(t,sp.Rational(1,2))==-sp.Rational(1,2)
assert E.subs(t,sp.Rational(1,4))==-sp.Rational(9,16)
def absmax(poly):
    roots = sp.solve(poly.diff(t),t)
    return max(abs(poly.subs(t,x)) for x in [0,1]+[x for x in roots if 0<x<1])
assert absmax(E)==1 and absmax(E.diff(t,2))==32
# Interpolation envelope with M=8 and pointwise measurement tolerance .01.
def bound(n):
    return F(1,100)+F(8,8*n*n)
assert bound(4)>F(1,20)>=bound(5)
assert bound(2)==F(26,100)
print('0→1 midpoint native, surrogate:',-.5,.5,'Bounds at 2, 4, 5 intervals',*[float(bound(i)) for i in [2,4,5]])


# Compare win fractions and effect sizes separately on the two grids.
for sample,expected in [(rows,(16,F(2987,6240),F(141841,3120000))),
                        (rows[:12],(8,F(7,12),F(3043,20000))),
                        (rows[12:],(8,F(15,32),-F(713,60000)))]:
    by_t=defaultdict(list)
    for r in sample:
        by_t[r[2]].append(F(r[-1]-r[-2],1000))
    nwin=sum(sum(x>0 for x in v) for v in by_t.values())
    rate=sum(F(sum(t>0 for t in v),len(v)) for v in by_t.values())/len(by_t)
    gain=sum(sum(v)/len(v) for v in by_t.values())/len(by_t)
    assert (nwin,rate,gain)==expected
    print(len(sample),'cells, wins, task-weighted fraction and mean relative RMS reduction', nwin,float(rate),float(gain))
