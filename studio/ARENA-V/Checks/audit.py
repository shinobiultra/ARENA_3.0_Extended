# Offline audit. Python 3, scipy.optimize.milp and numpy. All models below are integer tables.
from math import comb, ceil
from fractions import Fraction as F
from itertools import product
from collections import Counter
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

# NAACL Tables 1 and 4, absolute scores in tenths of a percentage point.
# L=Llama, I=InternLM2, final digit = percent. Order Rep, Rec, CE, WS1, WS2.
# random5, induction5, random10, induction10
pairs = {"T1L1":[[649,619,859,597],[661,630,865,679],[572,549,746,530],[821,721,993,962],[768,654,988,949]],
"T1L3":[[626,500,797,515],[680,520,846,529],[564,491,715,507],[788,516,983,694],[724,520,977,672]],
"T1I1":[[676,633,869,734],[673,621,871,703],[586,569,743,601],[761,665,946,900],[825,742,990,981]],
"T1I3":[[644,624,841,725],[653,595,851,675],[567,553,707,602],[776,615,963,891],[832,683,987,941]],
"T4L1":[[685,609,903,595],[698,621,915,661],[592,540,816,531],[806,721,984,964],[744,660,973,953]],
"T4L3":[[685,513,912,543],[709,549,924,581],[597,483,803,503],[810,547,979,792],[751,535,976,772]],
"T4I1":[[682,633,878,732],[682,614,877,706],[589,563,749,603],[767,674,948,917],[825,748,962,989]],
"T4I3":[[640,608,841,687],[644,596,844,661],[563,551,712,569],[769,599,956,857],[799,686,986,941]]}
def s(x): return int(x>0)-int(x<0)
def classify(v):
    a,b,c,d=v # scores scaled to 2000
    assert a>b and c>a
    point=s(c-d-a+b)
    odds=s(c*b*(2000-a)*(2000-d)-a*d*(2000-b)*(2000-c))
    err=s((2000-d)*(2000-a)-(2000-b)*(2000-c))
    assert odds==err and point*err
    less,more=sorted((c,b)),sorted((a,d))
    ordinal=(1 if min(x-y for x,y in zip(less,more))>=0 else
        -1 if max(x-y for x,y in zip(less,more))<=0 else 0)
    # Common increasing functions, exactly evaluated with unbounded Python integers
    assert s(2**c+2**b-2**a-2**d)==(ordinal or 1)
    assert s(2**(2000-a)+2**(2000-d)-2**(2000-c)-2**(2000-b))==(ordinal or -1)
    return point,err,ordinal
for r1,r4 in product((0,1),repeat=2):
    tab=Counter()
    for label,rows in pairs.items():
        for j,row in enumerate(rows):
            x=row.copy()
            if r1 and label=='T1L1' and j==0:x[1]=609
            if r4 and label=='T4L3' and j==3:x[0]=800
            v=classify([2*t for t in x])
            assert all(classify([2*t+u for t,u in zip(x,z)])==v for z in product([-1,1],repeat=4))
            tab[v]+=1
    assert tab=={(1,1,1):4,(1,1,0):22,(-1,1,0):13,(-1,-1,-1):1}
print('W54',tab)
# Each endpoint gets an integer nonnegative witness table.
def bounds(rows,targets,goals):
    M=np.array([v for v,stats in rows],int).T
    G=np.array([stats for v,stats in rows],int).T
    def extremum(g,d):
        fit=milp(d*g,integrality=1,bounds=Bounds(0,np.inf),
                 constraints=LinearConstraint(M,targets,targets),options={'mip_rel_gap':0})
        assert fit.success
        z=np.rint(fit.x).astype(int)
        assert np.all(z>=0) and np.all(M@z==targets) and abs(g@z-d*fit.fun)<1e-6
        return int(g@z)
    return {k:tuple(extremum(g,d) for d in (1,-1)) for k,g in zip(goals,G)}
def unique(total,r,scale=1000):
    k,=[i for i in range(total+1) if abs(scale*i-r*total)*2<=total]
    return k
# W17b equal list-error rules. Variables prefix page/mix and per-word page/mix.
n=32*23
counts=[unique(n,r) for r in (834,894,933,908)]
assert counts==[614,658,687,668]
w=[]
for a,b,c,d in product([0,1],repeat=4):
    x,y=b-a,d-c
    w.append(([1,a,b,c,d],[x!=y,x*y<0,x>y,x<y,x==1 and y==-1]))
print('W17b',bounds(w,[n]+counts,['different','opposite','prefix larger','word larger','+ then -']))
# Attaining minimum discordance of change scores vs zero opposite signs
for case in [dict(zip(['0110','0100','0101','1111','0011','0000'],[31,1,12,614,42,36])),
             dict(zip(['0111','1110','1111','0011','0000'],[44,19,595,29,49]))]:
    assert sum(case.values())==736
    assert [sum(int(k[i])*v for k,v in case.items()) for i in range(4)]==counts
print('216 totals',unique(n,126),unique(n,856))
for p in range(24,33):
    h=ceil((537-11*p)/12)
    gains=[23]*h+[11]*(p-h)+[0]*(32-p)
    gains[h-1]-=sum(gains)-537
    assert sum(gains)==537 and sum(x>=12 for x in gains)==h
    assert sum(23-x for x in gains)>=93 # distribute initial correct up to capacities
    print('improved',p,'min gain>=12 lists',h)
for fixed,k,active in [(216,97,46),(422,170,62)]:
    support=(comb(768,k)-1).bit_length()
    for q in (8,16):
        f,d,p,e=fixed*q,15+(q+15)*active,k*(q+10),k*q+support
        print('bits',q,f,d,p,e,'closure%',round(100*(f-p)/(f-d),2),round(100*(f-e)/(f-d),2))
# V* order: n trigger, cleaned/raw hits, baseline acc, cleaned vs base W/L and vs raw W/L
for rate,ch,rh,base,bw,bl,rw,rl in [(597,90,22,791,9,2,7,4),(654,89,8,822,11,6,13,4)]:
    t=unique(191,rate)
    targets=[191,t,unique(t,ch,100),unique(t,rh,100),unique(191,base),bw,bl,rw,rl]
    for assumption in ('free','miss neutral','one bad raw miss','hit only','monotone hits'):
        rows=[]
        for trig,h,g,b,r,c in product([0,1],repeat=6): # h=raw hit g=clean hit
            if not trig and (h or g or not (b==r==c)):continue # placeholders, no crop
            if assumption=='miss neutral' and ((not h and r!=b) or (not g and c!=b)):continue
            bad=(not h and b>r)
            if assumption=='one bad raw miss' and ((not h and b<r) or (not g and b!=c)):continue
            if assumption=='hit only' and ((g-h)*(c-r)<0 or (g==h and c!=r)):continue
            if assumption=='monotone hits' and g<h:continue
            new=g>h
            rows.append(([1,trig,g,h,b,c>b,c<b,c>r,c<r]+([bad] if assumption=='one bad raw miss' else []),
                [new,new and c==r,new*(c-r),c>r and b==1,c<r and b==0,h>g,
                 trig and h==g and r!=c, h and b>r]))
        print('V*',t,assumption,bounds(rows,targets+([1] if assumption=='one bad raw miss' else []),['new','stable','net','restored','lost raw fix','hit lost','same hit flip','raw hit worse']))

# Include the printed eight-word prefix example assuming normalized strings recover correctness.
W=[]
for v,stats in w:
    _,a,b,c,d=v
    for shown in (False,True):
        W.append((v+[int(shown and (a,b)==z) for z in product([0,1],repeat=2)],stats))
print('first8',bounds(W,[n]+counts+[1,2,1,4],['different','opposite','prefix larger','word larger','+ then -']))
# New explicit 32-change and zero-opposite witnesses include the displayed prefix constraint.
# 100? prefix change -1 can pair with a word change -1 at no cost.
for case in [dict(zip(['0110','0100','0101','1010','1111','0011','0000'],[31,1,13,1,613,42,35])),
             dict(zip(['0111','1010','1110','1111','0011','0000'],[45,1,18,595,28,49]))]:
    assert sum(case.values())==736
    assert [sum(int(k[i])*v for k,v in case.items()) for i in range(4)]==counts
    assert all(sum(v for k,v in case.items() if k[:2]==a)>=b for a,b in zip(['00','01','10','11'],[1,2,1,4]))
# V* witness fields are raw-hit, clean-hit, base, raw, clean.
witness={'11001':7,'11100':2,'11101':1,'01001':4,'01110':4,'00101':1,'01111':93,'00111':56,'00000':23}
assert sum(witness.values())==191
rows=[list(map(int,k)) for k,v in witness.items() for i in range(v)]
assert np.sum(rows,axis=0).tolist()==[10,111,157,153,162]
assert [sum(v) for v in zip(*[[c>r,c<r,c>b,c<b,(g>h)*(c-r),int(h==0 and b!=r),int(g==0 and b!=c)] for h,g,b,r,c in rows])]==[13,4,11,6,0,1,0]
# V* 4B first 125 triggered by construction (split the 56 identical correct rows 13+43)
assert len(rows[:125])==125 and all(not h and not g and b==r==c for h,g,b,r,c in rows[125:])
from math import log2
V=50257
sae=65*(7+log2(25000))
print('MDL',sae,7*768,7+128*log2(V),7*128*log2(V))
assert [round(x) for x in (sae,7*768,7+128*log2(V),7*128*log2(V))]==[1405,5376,2006,13993]
assert sum(7+(V**i-1).bit_length() for i in range(1,129))==129895
assert (V**128-1).bit_length()==1999
print('prefix',7+64.5*log2(V),129895/128,1999/128)
# W52 independent pattern and pair draws
print('miss',*[float((1-F(4,k))**10) for k in (16,comb(144,2),5*139)])
# W44 budgets. 1 means an error flagged, 0 a correct run flagged.
alarms=[0]+[1]*9+[0]*9+[1]
assert [k for k in range(1,20) if 2*sum(alarms[k:])<20-k]==list(range(3,18))
# Table 15 rows in paper order. Alternate base and raw except for the three Gemma rows.
from scipy.stats import binomtest
t15=[[[9,2],[7,4],[51,18],[40,13],[65,30],[41,22],[114,75],[83,64]],
[[11,6],[13,4],[30,23],[32,21],[62,21],[59,30],[144,79],[118,68]],
[[14,11],[4,7],[58,34],[12,12],[71,46],[16,24],[159,120],[38,40]],
[[23,6],[5,2],[65,16],[17,18],[86,30],[10,16],[172,113],[95,77]],
[[34,14],[4,3],[108,74],[8,11],[142,66],[12,9],[189,181],[57,51]],
[[22,9],[88,51],[122,43],[200,147]],
[[38,17],[96,81],[108,68],[216,146]],
[[33,22],[83,73],[127,74],[182,191]],
[[21,10],[0,0],[85,82],[1,0],[121,78],[2,2],[226,208],[9,9]],
[[30,16],[13,7],[83,74],[60,34],[111,86],[58,38],[253,182],[152,107]]]
assert np.array([r[:3] if len(r)==4 else r[:6:2] for r in t15]).sum((0,1)).tolist()==[1997,1181]
raw=np.array([r[1::2] for r in t15 if len(r)==8])
assert raw.sum((0,1)).tolist()==[966,693]
p=sorted(binomtest(int(a),int(a+b)).pvalue if a+b else 1. for a,b in raw.reshape(-1,2))
adjusted=np.minimum(1,np.maximum.accumulate(np.arange(28,0,-1)*p))
print('raw by task',raw.sum(0),sum(z<.05 for z in p),sum(adjusted<.05),adjusted[:3])
assert sum(z<.05 for z in p)==7 and sum(adjusted<.05)==2
assert (comb(64,8)-1).bit_length()==33 and 8*6+33==81
assert [(F(-69,10)+t*F(31,10)) for t in (2,3)]==[F(-7,10),F(24,10)]
assert F(44+19,736)*100>F(855,100)
assert [unique(n,r) for r in (126,856)]==[93,630]
for case in [dict(zip(['0110','0100','0101','1010','1111','0011','0000'],[31,1,13,1,613,42,35])),
             dict(zip(['0111','1010','1110','1111','0011','0000'],[45,1,18,595,28,49]))]:
    diff=opposite=0
    for k,f in case.items():
        a,b,c,d=map(int,k)
        diff+=f*((b-a)!=(d-c))
        opposite+=f*((b-a)*(d-c)<0)
    assert (diff,opposite) in [(32,31),(63,0)]
