"""Referee cross-check by forward sampling and sequential decision recursion."""
from fractions import Fraction as Q
from functools import lru_cache

@lru_cache(None)
def path(size,bad,draw):
    """probabilities of 0,1 overstatements via forward draws without replacement"""
    z=Q(1); o=Q(0)
    for i in range(draw):
        remain=size-i
        z,o=z*(remain-bad)/remain, o*(remain-bad+1)/remain+z*bad/remain
    return z,o

def row(n,w,k):
    x,y=path(60,k,w)
    a,b=path(300,20-2*k,n-w)
    return x*a,x*a+x*b+y*a

def adversary(n,policy,allow=0):
    return max((sum(weight*row(n,w,k)[allow] for w,weight in policy),k)
               for k in range(11))
def fixed(n):
    val,w=min((adversary(n,[(w,Q(1))]),w) for w in range(n+1))
    print("Fixed",n,w,float(val[0]),val[1])
    return val[0],w

def dual(n, worlds):
    """Bellman lower bound for Bayesian auditor, conditioning on no errors so far.
    Any error lets auditor optimally decline. Agreement forces final certification.
    The probability of next result depends solely on action counts. Sampling a
    known correct row is never advantageous, so it suffices to check unseen IDs.
    """
    @lru_cache(None)
    def recurse(w,t):
        if w+t==n: return Q(1)
        draws=[]
        denom=Q(0); p1=Q(0); p2=Q(0)
        for k,r in worlds:
            post=r*row(w+t,w,k)[0]
            denom+=post
            p1+=post*(60-k-w)/(60-w)
            p2+=post*(300-20+2*k-t)/(300-t)
        if denom==0: return Q(0)
        return min(p1*recurse(w+1,t),p2*recurse(w,t+1))/denom
    return recurse(0,0)

assert path(400,10,102)[0]>Q(1,20)>=path(400,10,103)[0]
print("uniform",*[float(path(400,10,i)[0]) for i in (102,103)])
f56,s56=fixed(56)
f57,s57=fixed(57)
assert (s56,s57)==(15,16) and f56>Q(1,20)>f57
for n in (54,55,56):
    bd=dual(n, [(0,Q(1,2)),(5,Q(1,2))])
    assert (bd>Q(1,20))==(n<56)
    print("Bayes lower bound",n,float(bd))
    if n==55: assert round(float(bd),8)==.05191555
policy=[(13,Q(5,8)),(19,Q(3,8))]
for allow in (0,1):
    v,k=adversary(56,policy,allow)
    print("random",allow,float(v),k)
    assert (v<=Q(1,20))==(allow==0)
    if allow==0: assert k==4
    if allow==1: assert round(float(v),5)==.22846
for w in (13,19):
    v,k=adversary(56,[(w,Q(1))])
    assert v>Q(1,20)
    print("conditional",w,float(v),k)
# Which biased coins preserve the guarantee?
lo=Q(0); hi=Q(1)
for k in range(11):
    a=row(56,13,k)[0]; b=row(56,19,k)[0]
    c=(Q(1,20)-b)/(a-b)
    if a>b: hi=min(hi,c)
    else: lo=max(lo,c)
print("coin interval",float(lo),float(hi))
assert lo<Q(5,8)<hi
# If at most one overstated record doesn't trigger escalation
for n in range(57,130):
    v,w=min((adversary(n,[(w,Q(1))],1),w) for w in range(min(n,60)+1))
    if v[0]<=Q(1,20):
        print('one allowed, best passing fixed split, n,w,risk,k',n,w,float(v[0]),v[1])
        assert (n,w)==(88,24) and round(float(v[0]),6)==.047905
        break
print('transfer',float(path(100,5,20)[0]))
assert round(float(path(100,5,20)[0]),5)==.31931
for n in range(11):
    if path(10,5,n)[0]<=Q(1,20):
        print('restricted transfer needs only',n,'risk',float(path(10,5,n)[0]))
        break
# proxy mean b=-1,0,1 law of total expectation
for b in (-1,0,1):
    hit=Q(-b,20)+Q(1+b,5)
    miss=Q(-b,20)
    avg=(hit+3*miss)/4
    var=((hit-avg)**2+3*(miss-avg)**2)/4
    print(b,'estimates, mean & var',*[float(t) for t in (hit,miss,avg,var)])
    assert avg==Q(1,20) and var==Q(3,400)*(1+b)**2
# Identical positive aggregate, certain non-certification in every audited split.
assert (60*0+30*1+10*(-1))==20
assert all(path(60,60,w)[0]==0 for w,_ in policy)
# Overstatement threshold sensitivity in the one-error transfer.
assert path(10,5,4)[0]==Q(1,42) and path(10,5,3)[0]==Q(1,12)
