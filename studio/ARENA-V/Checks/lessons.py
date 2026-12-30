from collections import Counter
from itertools import permutations, product
from math import log, sqrt
from fractions import Fraction as F
import numpy as np

# 5.7 grid, 2 orders x 4 languages per set
messages=list(product('ic','FGSI'))
counts=Counter((a,b,l!=m) for (a,l),(b,m) in permutations(messages,2) for _ in range(8))
assert sum(counts.values())==448 and sum(c for (a,b,t),c in counts.items() if t)==384
assert [sum(v for (a,b,t),v in counts.items() if a==i and b==j)
        for i,j in product('ic',repeat=2)]==[96,128,128,96]
r='FGFSFIGSGISI'
assert Counter(zip(r,r[1:]+r[:1]))==Counter(permutations('FGSI',2))
for n,p,ans in [(12,42,5),(12,33,4),(12,8,1),(24,4,1),(24,54,13),(24,67,16),(24,83,20)]:
    assert [i for i in range(n+1) if abs(F(i,n)*100-p)<=F(1,2)]==[ans]
poss=[(5-x,4-x,x,3+x) for x in range(5)]
assert all(sum(row)==12 and min(row)>=0 for row in poss)
assert [min(x[0] for x in poss),max(x[0] for x in poss)]==[1,5]
# switch vs directional effect, logits in English, state, list order
arms=[[0,-1,-2],[0,2,1],[0,2,-2]]
assert np.argmax(arms,axis=1).tolist()==[0,1,1]
assert [s-l for e,s,l in arms]==[1,1,4]
assert np.argmax([0,2,3])==2
# one lag reads previous input. All post-boundary inputs are zero
h=F(0)
buf=[0,0,1]
for t in range(4):
    h=h/2+buf[-1]
    buf=buf[1:]+[0]
assert (buf,h)==([0,0,0],F(1,8))
# two independent state components, last-step logit check
def out(r,c): return np.array([c+r,c-r,0.])
assert np.max(abs(out(0,1)-out(0,0)))==1
assert np.max(abs(out(1,1)-out(0,1)))==1
assert [int(np.argmax([1/(n+1),.3])) for n in (0,3)]==[0,1]
# ACL Anthology 2026.findings-emnlp.2061, Table 7 REC-ONLY
for row in [(32,10,18,5),(17,3,8,3),(15,1,6,4),(75,68,61,48),(52,20,50,52),(15,0,5,2)]:
    both,neutral,left,right=row
    print(row,both-max(left,right),both+neutral-left-right)
def logodds(p): return log(p/(1-p))
def interaction(a,b,c,d):return logodds(a)+logodds(b)-logodds(c)-logodds(d)
r3=[.15,.01,.06,.04]
corners=[interaction(*(v+d for v,d in zip(r3,ds))) for ds in product([-.005,.005],repeat=4)]
assert round(interaction(*r3),3)==-.4 and min(corners)<0<max(corners)
# even with 600 rows and conventional nearest rounding, signs can disagree
values=[interaction(*(v/600 for v in ns)) for ns in product(*[range(round(600*p)-2,round(600*p)+3) for p in r3])]
assert min(values)<0<max(values)
print('integer range',min(values),max(values))

# 6.3 three summaries
def stats(s,h,z):
    return s-(h+24*z)/25,s-max(h,z),h-z
assert np.allclose([stats(*v) for v in [(4,3.8,1),(3.7,3.8,1),(4,3.8,2)]],
                   [[2.888,.2,2.8],[2.588,-.1,2.8],[1.928,.2,1.8]])
assert np.allclose(stats(4,4.1,.9875),[2.888,-.1,3.1125])
p=np.array([1.,0.])
for c in [np.array([.6,3]),np.array([.6,-4])]:
    assert np.allclose(p*(p@c),[.6,0])
    assert np.allclose(p*(p@c)+(c-p*(p@c)),c)
assert sqrt(1-.12**2)/.12>8
assert F(92,100)+F(91,100)-1==F(83,100)
# exact projection equality and an invented null for candidate selection
assert round(1-.95**20,4)==.6415

# 15.1 DoRA unit rows
n=16
u=np.ones(n)/4
D=6*np.outer(u,u)
V=np.eye(n)+D
assert np.linalg.matrix_rank(D)==1 and np.allclose(np.linalg.norm(V,axis=1),2)
change=V/2-np.eye(n)
s=np.linalg.svd(change,compute_uv=False)
assert np.allclose(s,[2.5]+[.5]*15)
energy=np.cumsum(s*s)
assert np.isclose(energy[0]/energy[-1],.625)
assert np.argmax(energy>=.9*energy[-1]-1e-10)+1==12
assert np.allclose(change@u,2.5*u)
# rank-one perturbation causing an apparent intruder
for e in [1e-4,1e-6,1e-8]:
    d=np.arange(1.,17.)
    W=np.diag(np.r_[1-e*d,.5])
    v=np.r_[d,0.]
    update=e*np.outer(v,v)/sum(d)
    R,s,_=np.linalg.svd(W+update)
    assert np.isclose(s[0],1) and s[1]<1
    assert np.isclose(np.abs(R[:,0]).max(),.25)
    assert np.allclose(R[:,:16]@R[:,:16].T,np.diag([1]*16+[0]))
    assert np.isclose(np.linalg.norm(update,2),11*e)
    print(e,np.abs(R[:,0]).max(),np.linalg.norm(update,2))
# ranked energy vs signed task gain and mean matching
assert np.cumsum([10,-9,9]).tolist()==[10,1,10]
assert np.dot([3,2,1],[10/3,-4.5,9])==10
a=np.array([1.,1.,-1.,-1.])
b=np.array([0.,1.])
writes=a[:,None]*b
assert np.allclose(writes.mean(0),0)
for scores in [a,-a]:
    assert sum(scores)==0 and sum(scores*scores)==4
assert np.all(a*a>0) and np.all(a*(-a)<0)
assert round(.498-.497,3)==.001 and round(.263-.224,3)==.039
print('verified')
assert np.isclose((.86-.5)/(.9-.5),.9) and np.isclose((.86-.8)/(.9-.8),.6)
assert F(13,14)>F(9,10)>F(9,14)
assert sum(i*i for i in range(1,17))==1496
assert np.argmax([0,2,1.8])==1
assert np.allclose((change-2.5*np.outer(u,u))@u,0)
assert F(64,448)==F(1,7)
assert 1*(1-0)-0*(1-0)==1 and 1*(1-1)-0*(1-1)==0
print("all passed")
