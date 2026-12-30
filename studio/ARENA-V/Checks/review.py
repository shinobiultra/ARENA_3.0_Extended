from math import comb
from itertools import product
from fractions import Fraction as F
import numpy as np
from scipy.stats import binom
# Table 15 vs raw map, in V*, HR4K, HR8K, MME order
raw={
'Q8':[(7,4),(40,13),(41,22),(83,64)],
'Q4':[(13,4),(32,21),(59,30),(118,68)],
'Q2':[(4,7),(12,12),(16,24),(38,40)],
'I8':[(5,2),(17,18),(10,16),(95,77)],
'I2':[(4,3),(8,11),(12,9),(57,51)],
'I3':[(0,0),(1,0),(2,2),(9,9)],
'Pix':[(13,7),(60,34),(58,38),(152,107)]}
def mc(w,l):
    return min(F(1),F(2*sum(comb(w+l,k) for k in range(min(w,l)+1)),2**(w+l)))
ps=sorted((mc(w,l),model,j) for model,a in raw.items() for j,(w,l) in enumerate(a))
adj=0
for i,(p,model,j) in enumerate(ps[:9]):
    adj=min(1,max(adj,p*(28-i)))
    print(model,j,round(float(p),7),round(float(adj),7))
print('raw wins/losses',sum(w for a in raw.values() for w,l in a),sum(l for a in raw.values() for w,l in a))
# Exact reconstruction at displayed precision
for name,rate,pc,pr in [('Q8',597,90,22),('Q4',654,89,8)]:
    n,=[n for n in range(192) if 2*abs(1000*n-rate*191)<191]
    c,r=[[j for j in range(n+1) if 2*abs(100*j-p*n)<n] for p in (pc,pr)]
    w,l=raw[name][0]
    bounds=[]
    for a,b in product(c,r):
        for both in range(max(0,a+b-n),min(a,b)+1):
            t=a-both
            # feasible joint of improved hits by answer change
            for win in range(w+1):
                for loss in range(l+1):
                    if 0<=t-win-loss<=n-w-l:
                        bounds.append((t,t-win-loss,win-loss,win,loss))
    print(name,n,c,r,[(min(z),max(z)) for z in zip(*bounds)])
# Power for exact two-sided paired sign test. condition on # discordances then integrate
def power(N,q,delta):
    assert 0<delta<=q<1
    m=np.arange(N+1)
    k=binom.ppf(.025,m,.5).astype(int)
    k-=binom.cdf(k,m,.5)>.025
    p=.5+delta/(2*q)
    return float(binom.pmf(m,N,q)@(binom.cdf(k,m,p)+binom.sf(m-k-1,m,p)))
for q in [.1,.2,.4]:
    print('power',q,[(n,round(power(n,q,.05),5)) for n in [200,400,800,1000,1600]])
# key offset intervention, exact ratios with exp(offset)=a
for a in [F(1,8),F(1,4),F(1),F(4)]:
    print(a,8*a/(17*a+2),8*a/(17*a+2)-F(4,11))
# MSC cube rederived
for bits in product(range(2),repeat=3):
    m,s,c=[p[i] for p,i in zip([(F(21,22),F(18,19)),(F(16,21),F(8,9)),(F(1,5),F(1,2))],bits)]
    print(bits,m*s/2,m*s/2+5*(m*(1-s)*c-(1-m)))
# W17b as a worst-case allocation
k=[(a,b) for a in range(-23,24) for b in range(a,24) if 16*a+b+15*23>=537]
assert min(a+b for a,b in k)==24
# Use 17 gains of 12, 12 of 22 and 3 of 23 = 537.
P=[5]*16+[10]+[1]*3+[0]*12
M=[a+b for a,b in zip(P,[12]*17+[22]*12+[23]*3)]
assert sum(P)==93 and sum(M)==630 and max(M)<=23
# W44
data=[(.8,1)]*9+[(.9,0),(.1,1)]+[(.2,0)]*9
assert sum(s>t for s,y in data if y for t,z in data if not z)==81
# W48
# W52
x=list(product([0,1],repeat=4))
assert sum(4*(a-b)*(c-d)!=0 for a,b,c,d in x)==4
print('W52',.75**10,(1-4/comb(144,2))**10,(1-4/(5*139))**10)
# W54 extremes in tenths of a percentage point, +/- half of one unit
for r,i in [(821,721),(993,962)]:
    print('W54',[(r-i+v)/10 for v in [-1,1]],[(1000-i+v)/(1000-r-v) for v in [-.5,.5]])

# Construct witness worlds satisfying all three answer margins
# 0..t-1 = improved hit, t..a-1 both hit, a..n-1 neither
for n,t,a,cc,w,l,bw,bl in [(114,78,103,158,7,4,9,2),(125,101,111,162,13,4,11,6)]:
    for sgn in [-1,1]:
        win=set(range(t,t+w) if sgn==-1 else range(w))
        loss=set(range(l) if sgn==-1 else range(t,t+l))
        pool=set(range(n))-loss-win
        c=win|set(sorted(pool)[:cc-60-w])|set(range(n,n+60))
        r=(c-win)|loss
        b=(c-set(sorted(c&set(range(n)))[:bw]))|set(sorted(set(range(n))-c)[:bl])
        assert (len(c),len(c-r),len(r-c),len(c-b),len(b-c))==(cc,w,l,bw,bl)
        assert len(c&set(range(t)))-len(r&set(range(t)))==(-l if sgn==-1 else w)
        print('base raw clean',len(b),len(r),len(c))
# Near the 5% boundary, two-sided exact change by one additional loss.
print(float(mc(13,5)),float(mc(7,4)))
# Independent exact conditional tail for the smallest design
N=200
p=sum(comb(N,m)*.2**m*.8**(N-m)*sum(comb(m,w)*.625**w*.375**(m-w)
    for w in range(m+1) if mc(w,m-w)<=F(1,20)) for m in range(N+1))
assert abs(p-power(N,.2,.05))<1e-10
# Conditional mass shift with +0.10 to S
print('odds multiplier', (F(16,22)+F(1,10))/(F(5,22)-F(1,10))*F(5,16))
# W54 fixed penalty countermodel
for counts in [(169,10,100,721),(6,1,31,962)]:
    acc=[sum(c for m,c in zip([-.5,.5,1.5,2.5],counts) if m>pen) for pen in [0,1,2]]
    print('W54 intact random selected',acc)
    a,b,c=acc
    print('selected-only errors among random correct',(b-c)/b,(1000-c)/b)
# W44 risk after k alarms in the constructed batch
yes=sorted(data,reverse=True)
print('W44',[(i,sum(y for x,y in yes[i:])/(20-i)) for i in [0,1,2,3,10,18,19]])
# Verify the key-shift pivot
a=F(2,5)
assert 8*a/(17*a+2)==F(4,11)
# 6/6 is fixed for binary correctness, answer-direction skew is unconstrained
assert 925-6==919 and 1080-919-12==149
for n_yes in (0,6,12):
    # first 6 lose, last 6 gain. First n_yes switch toward yes.
    wide=[i<n_yes for i in range(12)]
    label=[x if i>=6 else not x for i,x in enumerate(wide)]
    assert sum(x==t for x,t in zip(wide,label))==6
    assert sum((not x)==t for x,t in zip(wide,label))==6
    print('yes shift',2*n_yes-12)
# Nested change counts at the assigned widths
for n in [1080]:
    assert [n-1074,1074-750,750-12,12]==[6,324,738,12]
print('power at q=.2 n=800 with .03 gain',power(800,.2,.03))
