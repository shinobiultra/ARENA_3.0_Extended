"""Offline inspection of Şahin et al., EMNLP 2026, printed Tables A2, A6.
The sampler and derivatives below are teaching examples, independent of the experiment.
Run with standard Python 3, assertions enabled.
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import isclose, exp, log

# Row-major order across column pairs at https://aclanthology.org/2026.emnlp-main.2286.pdf
# Name, Vanilla, HAPAX (A2), Vanilla, HAPAX (A6). Unit = one tenth of a percentage point.
rows = [
    ('AG News',327,56,3,74),('Antonym',7,22,6,25),
    ('Cap full',782,590,782,590),('Cap first',371,668,365,740),
    ('Cap last',93,38,31,63),('Cap second',119,24,3,32),
    ('Chinese',41,68,41,68),('CommonsenseQA',204,52,112,100),
    ('Country capital',296,423,307,423),('Country currency',54,54,54,86),
    ('French',110,119,110,119),('Indonesian',10,6,10,6),
    ('Italian',48,51,48,51),('Japanese',4,23,4,23),
    ('Landmark country',328,366,310,392),('Lower first',711,665,724,768),
    ('Lower last',70,72,37,101),('National parks',182,208,171,228),
    ('Next cap',65,63,33,86),('Next item',124,267,124,276),
    ('Park country',128,168,113,168),('Person instrument',239,14,0,35),
    ('Person occupation',185,44,4,26),('Person sport',233,286,101,428),
    ('Polish',17,22,17,22),('Portuguese',47,81,47,81),
    ('Present past',553,782,553,782),('Previous item',31,44,27,36),
    ('Product company',186,195,155,259),('Sentiment',646,174,27,368),
    ('Singular plural',639,766,639,766),('Spanish',70,117,70,117),
    ('Synonym',12,24,14,23),('Word length',77,66,81,154),
]

def show(panel):
    means = [sum(v)/len(v)/10 for v in list(zip(*panel))[1:]]
    vs,hs,ve,he = means
    print(len(panel),means,'H minus V',hs-vs,he-ve,'swing',he-ve-(hs-vs))
    return means

def swing(row):
    name,v,h,w,k = row
    return (k-w)-(h-v)
assert len(rows) == len(set(row[0] for row in rows)) == 34
assert [sum(v) for v in list(zip(*rows))[1:]] == [7009,6618,5123,7516]
assert [round(x,1) for x in show(rows)] == [20.6,19.5,15.1,22.1]
assert sum(map(swing,rows)) == 2784
assert abs(swing(rows[29])/2784 - 0.2920) < .00005
assert sorted((swing(r),r[0]) for r in rows)[-1] == (813,'Sentiment')
loo = {}
for r in rows:
    keep=[t for t in rows if t!=r]
    loo[r[0]]=[F(sum(t[j+1]-t[j] for t in keep),330) for j in (1,3)]
assert [k for k,(a,b) in loo.items() if a>=0]==['Sentiment']
assert min(b for a,b in loo.values())>6
assert loo['Sentiment']==[F(81,330),F(2052,330)]
show([r for r in rows if r[0]!='Sentiment'])
print('Sentiment contribution to interaction',813/2784)

# Conditional masked loss with equal denominator in each contribution.
p=[F(7,10),F(2,10),F(1,10)]
def tilt(w):
    kept=[a*b for a,b in zip(p,w)]
    return [t/sum(kept) for t in kept] if sum(kept) else None
assert tilt([0,1,1])==[F(0),F(2,3),F(1,3)]
assert tilt([1,1,1])==p and tilt([0,0,0]) is None
# Finite difference on a logit at q=p, conditional on being retained.
def risk(delta):
    weights=[.7*exp(delta),.2,.1]
    return -sum(float(q)*log(w/sum(weights)) for q,w in zip(tilt([0,1,1]), weights))
eps=1e-5
assert isclose((risk(eps)-risk(-eps))/(2*eps),.7,abs_tol=1e-8)

# Count independent uniform draws from three labelled nontarget choices.
occ=Counter(len(set(labels)) for labels in product(range(3),repeat=5))
assert occ=={1:3,2:90,3:150}
accuracy=sum(F(n,4-d) for d,n in occ.items())/3**5
assert accuracy==F(196,243)
print('Known-alphabet control under uniform exclusion',occ,accuracy,float(accuracy))

# Verify two panels and Bayes accuracy under several restricted observers.
def best(obs):
    by_key={}
    for key,answer in obs:
        by_key.setdefault(key,Counter())[answer]+=1
    return F(sum(max(v.values()) for v in by_key.values()),len(obs))
for N,m in product((4,6),(5,6)):
    even=range(0,N,2)
    odd=range(1,N,2)
    panel=[]
    for xs in product(even,repeat=m):
        if len(set(xs))!=len(even): continue
        if m==6 and len(set(Counter(xs).values()))!=1: continue
        for direction,q in product((-1,1),odd):
            ys=tuple((x+direction)%N for x in xs)
            y=(q+direction)%N
            assert y not in ys and (q+ys[0]-xs[0])%N == y
            panel.append((xs,ys,q,y))
    assert len(panel)=={(4,5):120,(6,5):900,(4,6):80,(6,6):540}[N,m]
    assert best([((ys,q),y) for xs,ys,q,y in panel])==F(1,2)
    assert best([((xs,q),y) for xs,ys,q,y in panel])==F(1,2)
    assert best([((xs,ys,q),y) for xs,ys,q,y in panel])==1
    # Sorting xs or ys separately destroys all pairings. Reveal even MORE
    # than two histograms (the full other sequence), then check both ways.
    hist = best([((tuple(sorted(xs)),tuple(sorted(ys)),q),y) for xs,ys,q,y in panel])
    assert hist=={5:1,6:F(1,2)}[m]
    assert best([((xs,tuple(sorted(ys)),q),y) for xs,ys,q,y in panel])==hist
    assert best([((tuple(sorted(xs)),ys,q),y) for xs,ys,q,y in panel])==hist
    print(N,m,len(panel),'queries. Either isolated stream + query capped at 1/2. Two histograms + query',hist)

# Sahin et al., EMNLP 2026, printed Tables H11 and H12 (p. 29).
# Task order as for rows. Entries again in tenths of a percentage point.
large=[
    (420, 237, 34, 359),
    (23, 79, 24, 82),
    (728, 813, 728, 813),
    (403, 608, 359, 716),
    (72, 48, 49, 81),
    (83, 41, 19, 64),
    (110, 141, 110, 141),
    (199, 170, 140, 443),
    (487, 614, 487, 614),
    (129, 215, 140, 237),
    (192, 251, 192, 251),
    (17, 23, 17, 23),
    (108, 147, 108, 147),
    (29, 47, 29, 47),
    (313, 400, 300, 409),
    (550, 742, 576, 876),
    (82, 55, 53, 95),
    (246, 313, 224, 333),
    (42, 45, 38, 48),
    (147, 262, 147, 262),
    (107, 197, 108, 190),
    (210, 16, 24, 53),
    (175, 30, 28, 26),
    (283, 371, 208, 566),
    (43, 59, 43, 59),
    (112, 170, 112, 170),
    (679, 713, 679, 713),
    (18, 53, 4, 44),
    (239, 264, 149, 385),
    (619, 288, 206, 867),
    (712, 829, 712, 829),
    (157, 224, 157, 224),
    (30, 49, 30, 51),
    (43, 44, 36, 88),
]
large=[(r[0],*s) for r,s in zip(rows,large,strict=True)]
assert [sum(v) for v in list(zip(*large))[1:]] == [7807,8558,6270,10306]
assert [round(x,1) for x in show(large)] == [23.0,25.2,18.4,30.3]
assert sum(map(swing,large))==3285 and swing(large[29])==992
assert large[29][0]=='Sentiment'
assert [min(sum(t[j+1]-t[j] for t in large if t!=r) for r in large) for j in (1,3)]==[546,3375]
print('2.8B: worst single-deletion point gaps',546/330,3375/330,'Sentiment contribution',992/3285)

# How much task probability does it take to erase the printed lead?
# Exact greedy transport checked against a separate linear program.
import numpy as np
from scipy.optimize import linprog
def vulnerability(data,j,delta):
    diff=[F(r[j+1]-r[j],10) for r in data]
    sign=1 if sum(diff)>0 else -1
    v=sorted([d*sign+delta for d in diff])
    n=len(v)
    need=sum(v)/n
    moved=F(0)
    for d in reversed(v[1:]):
        if not need: break
        t=min(need/(d-v[0]),F(1,n))
        moved+=t
        need-=t*(d-v[0])
    assert need==0
    # variables are new probability vector p and individual absolute deviations u
    I=np.eye(n)
    A=np.vstack([np.hstack([I,-I]),np.hstack([-I,-I]),np.r_[np.array(v,float),np.zeros(n)]])
    zeros=np.zeros(n)
    ones=np.ones(n)
    lp=linprog(np.r_[zeros,ones/2], A_ub=A, b_ub=np.r_[ones/n,-ones/n,0],
               A_eq=[np.r_[ones,zeros]],b_eq=[1],bounds=(0,None),method='highs')
    assert lp.success and abs(lp.fun-float(moved))<1e-8
    return moved
for data,j,expected in [(rows,1,F(23,1538)),(rows,3,F(802,5423)),
                        (large,1,F(369,8891)),(large,3,F(657,782))]:
    radii=[vulnerability(data,j,F(k,10)) for k in (-1,0,1)]
    assert radii[0]<=radii[1]==expected<=radii[2]
    print('Task mass for first tie, lower/printed/upper',*[float(t) for t in radii])
