from math import comb, sqrt
from statistics import mean, stdev
from fractions import Fraction as F
from itertools import product
# Salazar Tables 3 and 9
assert 184+108+108 == 399+1 == 400
print('unrestricted losses/gains',[(216-b,1-b) for b in (0,1)])
for k in (1,20):
    probs=[74,20,20,20]+[F(866,k)]*k
    assert sum(probs)==1000 and (max(probs)==74)==(k==20)
    assert (probs[0]-10)*100==8*(810-10)
    print(k,float(F(74,134)),max(probs))
assert [2*i-1 for i in [1,0]]==[1,-1]
# Luo, T-I, I-I, T-T, I-T and image prompt, units of percentage points
ti=[61,40,48,62,53,39]
ii=[58,32,40,3,39,17]
tt=[97,61,74,54,63,41]
it=[81,43,58,4,40,27]
ip=[71,57,43,12,41,35]
for b in (ip,ii):
    delta=[a-z for a,z in zip(ti,b)]
    print('gains, mean, leave one out',delta,mean(delta),[(sum(delta)-x)/5 for x in delta])
assert sum(ti)-sum(ip)-50 == -6
assert sum(ti)-sum(ii)-59 == 55
print('cross sum minus same', [a+d-b-c for a,b,c,d in zip(ti,ii,tt,it)])
# Kang
boards=[1]*183+[.5]*(440-366)+[0]*(512-183-74)
p=mean(boards)
assert p==440/1024
print('hit and SEs',p,stdev(boards)/sqrt(512),sqrt(p*(1-p)/1024))
print('points',[100*x/n for x,n in [(439,1024),(159,386),(280,638),(157,386),(35,1584),(46,2048)]])
possible=[i for i in range(184) if 0<=160-2*i<=193-i and 0<=280-2*(183-i)<=319-(183-i)]
assert possible==list(range(43,81))
assert 402+38==440 and 402+11==413 and 291+137==428 and 291+10==301
assert 137-10 == (38-11)+(413-301)-(440-428)
print('possible both, any', (min(possible),max(possible)),(160-max(possible),160-min(possible)))
def choices(b,c):
    return ''.join('ABC'[max(range(3),key=[50,b*m,c*m].__getitem__)] for m in (2,F(5,3)))
profiles=[choices(b,c) for b,c in [(32,18),(28,22),(22,28),(18,32)]]
assert profiles==['BB','BA','CA','CC']
# best deterministic single-bit code and cue-specific answer lookup
# The code must be selected BEFORE the cue
score=max(sum(max(sum(a==b for a,b in zip(x,y)) for y in pair) for x in profiles) for pair in product([''.join(y) for y in product('ABC',repeat=2)],repeat=2))
assert score==6
print('one bit',score)
# Parikh G.4, illustration
def flagged(xs,v):
    return v>sorted(xs,reverse=True)[len(xs)//20]
for n in (40,59,60,62,65,605,612):
    r=n//20
    risk=sum(comb(n,k)*.05**k*.95**(n-k) for k in range(r+1))
    print(n,r,(r+1)/(n+1),risk,((n-1)//20+1)/n)
for x in [list(range(62)),[0]*58+[1]*4,[0]*57+[1]*5]:
    print('calib, LOO',sum(flagged(x,v) for v in x),sum(flagged(x[:j]+x[j+1:],v) for j,v in enumerate(x)))
# Taylor Table 7, tenths of a percentage point
for c,m,u,k in [(917,30,901,797),(795,421,496,802)]:
    cells=u,c-u,m-c+u,1000-m-u
    assert min(cells)>=0 and sum(cells)==1000
    print(cells,'joint bounds',max(0,u+k-1000),min(u,k))
assert 405==122+283 and 901+797-1000-496==202

for q in (.25,.5):
    print('tail',sum(comb(20,k)*q**k*(1-q)**(20-k) for k in range(10,21)))
assert (round(6/293,3),round(57/293,3),round(-51/293,3))==(.020,.195,-.174)
assert 4800-9-1000-359==3432
