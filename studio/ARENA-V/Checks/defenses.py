from collections import Counter
from math import gcd,sqrt
from statistics import NormalDist
from itertools import product, permutations
import numpy as np
# Rows transcribed from two rendered JSONs. ? means local definition absent.
# week, assignment, weekly focus, reading mode, introduction, r2, r3
rows=[["W51","X52",1,"Read",51,53,57],
["W51","X53",0,"Read",51,53,57],
["W51","A37",0,"Skim",51,53,57],
["W51","G16",0,"Read",51,53,57],
["W52","G40",1,"Read",52,54,58],
["W52","G46",0,"Skim",52,54,58],
["W52","G53",0,"Skim",52,54,58],
["W52","A30",0,"Skim",52,54,58],
["W53","A65",1,"Read",53,55,58],
["W53","A68",0,"Read",53,55,58],
["W53","A69",0,"Read",53,55,58],
["W53","A70",0,"Read",53,55,58],
["W54","G17",0,"Skim",54,56,59],
["W54","G51",0,"Skim",54,56,59],
["W54","G55",0,"Skim",54,56,59],
["W54","A50",1,"Read",54,56,59],
["W55","G52",1,"Read",55,57,59],
["W55","A39",0,"Read",55,57,59],
["W55","A53",0,"Skim",55,57,59],
["W56","A25",1,"Skim",56,58,60],
["W56","A26",0,"Read",56,58,60],
["W56","A28",0,"Skim",56,58,60],
["W57","G54",0,"Skim",57,59,60],
["W57","G56",0,"Skim",57,59,60],
["W57","A64",1,"Read",57,59,60],
["W58","G57",1,"Skim",58,59,60],
["W58","A66",0,"Skim",58,59,60],
["W58","A67",0,"Read",58,59,60],
["W59","A27",0,"?",0,0,0],
["W59","G35",0,"?",0,0,0],
["W59","L2",1,"?",0,0,0],
["W60","A29",0,"?",0,0,0],
["W60","G50",1,"?",0,0,0],
["W60","L19",0,"?",0,0,0]]
known=[r for r in rows if r[4]]
assert len(set(r[1] for r in rows))==len(rows)==34
assert len(known)==28
assert all(int(w[1:])==i<j<k for w,a,f,m,i,j,k in known)
print("modes",Counter(r[3] for r in known),"focus",Counter(r[3] for r in rows if r[2]))
print("r2",sorted(Counter(r[5] for r in known).items()),"r3",sorted(Counter(r[6] for r in known).items()))
print("outside local keys",[r[1] for r in rows if not r[4]])
# W59 precision, unconditional power and an explicit three-language distribution
N=NormalDist()
z=N.inv_cdf(.975)
sd=.4/z
def prob(n,mu=0):
    se=sd/sqrt(n)
    v=.04-z*se
    if n<=100:return 0
    return N.cdf((v-mu)/se)-N.cdf((-v-mu)/se)
def lattice(n,k):
    # total language sum in a scene is +k or -k with probability q/2 each
    q=(sd*3/k)**2
    p=np.array([1.])
    for _ in range(n):
        p=np.convolve(p,[q/2,1-q,q/2])
    x=np.arange(-n,n+1)*k/(3*n)
    assert abs(p.sum()-1)<1e-12
    return p[abs(x)+.4/sqrt(n)<.04].sum(),p[abs(x)<=.4/sqrt(n)].sum()
for n in (100,101,200,273,274,400):
    print(n,round(.4/sqrt(n),7),round(prob(n),7),round(prob(n,.02),7),
        [tuple(round(float(x),7) for x in lattice(n,k)) for k in (1,3)])
print("first normal 80%",[next(n for n in range(101,5000) if prob(n,d)>=.8) for d in [0,.01,.02,.03]])
u=sd**2
for law in [1,3]:
    X=[]; p=[]
    if law==1:
        for i in [-1,1]:
            X+=sorted(set(permutations((i,0,0))))
            p+=[1.5*u]*3
    else:
        X+=[(-1,)*3,(1,)*3]+sorted(set(permutations((-1,0,1))))
        p+=[u/2]*8
    X+=[(0,0,0)]; p+=[1-sum(p)]
    X=np.array(X); p=np.array(p)
    assert np.min(p)>=0 and np.allclose(p@X,0)
    assert np.allclose(X.T@(p[:,None]*X),3*u*np.eye(3))
    assert np.isclose(p@(X.mean(axis=1)**2),u)
print("u",u,"zero rules",1-9*u,1-4*u)
# W60 mixture and regret
for w in [.5,.6,5/7,5/6,.9]:
    print("identity share",w,.2*w-.5*(1-w))
# blind transfer 1: phase grid
def R(n,m,extra=()):
    idx=np.arange(n*m).reshape(n,m)
    I=np.eye(n*m)
    edges=[(idx[i,j],idx[(i+1)%n,(j+1)%m]) for i,j in product(range(n),range(m))]
    rows=[I[b]-I[a] for a,b in edges+list(extra)]
    rows.extend(I[x].mean(0) for x in idx)
    rows.extend(I[x].mean(0) for x in idx.T)
    return np.array(rows)
for n,m in [(4,6),(4,5),(6,9),(6,8)]:
    A=R(n,m)
    assert n*m-np.linalg.matrix_rank(A)==gcd(n,m)-1
    print("grid",n,m,np.linalg.matrix_rank(A))
assert [np.linalg.matrix_rank(R(4,6,x)) for x in [[],[(0,2)],[(0,1)]]]==[23,23,24]
v=(-1.)**np.indices((4,6)).sum(0).ravel()
assert np.allclose(R(4,6)@(.5+.1*v),R(4,6)@(.5-.1*v))
# blind transfer 2: unit decoder columns, disjoint supports
for m in (4,20,100):
    k=m//2
    a=np.r_[np.ones(k),np.zeros(k)]
    b=1-a
    D=sqrt(m/(m-1))*(np.eye(m)-np.ones((m,m))/m)@np.diag(a-b)
    G=D.T@D
    l=np.linalg.eigvalsh(G)
    assert np.allclose(D@a,D@b) and np.allclose(np.diag(G),1)
    assert np.allclose(l,np.r_[0,np.full(m-1,m/(m-1))])
    assert np.isclose(np.mean((l-1)**2),1/(m-1))
    h=.001
    E=np.vstack([D,h*np.eye(m)])/sqrt(1+h*h)
    gap=np.linalg.norm(E@(a-b))
    print("dictionary",m,np.mean((l-1)**2),np.linalg.svd(E,compute_uv=False)[-1],gap,gap/(2*np.linalg.norm(E@((a+b)/2))))
# Corrected diversity illustration and W52 join
X=np.array([[1,1],[2,2],[1,2],[2,4]])
print("population covariance",np.cov(X.T,bias=True),np.linalg.det(np.cov(X.T,bias=True)))
assert [np.linalg.matrix_rank(x) for x in [X,X[:2],X[2:]]]==[2,1,1]
for z in [np.array([3,5]),np.array([5,3])]:
    print("W52 pairing",z-[3,5],np.mean(np.abs(z-[3,5])))

# W60 route an intervention under two success marginals and a routing quota
from fractions import Fraction as F
def possible(n,before,after,quota):
    ds=set()
    for x in range(quota+1):
        for y in range(quota+1):
            if 0<=before-x<=n-quota and 0<=after-y<=n-quota:
                ds.add(F(y-x,n))
    return ds
I=possible(20,12,16,16); C=possible(4,3,1,1)
print("contribution",min(I),max(I),min(C),max(C))
for w in [F(3,5),F(9,10)]:
    z=[w*i+(1-w)*c for i,c in product(I,C)]
    naive=w*F(4,5)*F(1,5)-(1-w)*F(1,4)*F(1,2)
    print("routing",float(w),float(naive),float(min(z)),float(max(z)))
r=F(13,21)
assert r*8==(1-r)*13
print("regret",r*8)

# Practice 08. Exact gains for a frozen router under two demand mixtures.
from fractions import Fraction as F
def attainable(n,q,c):
    return range(max(0,c-n+q), min(c,q)+1)
def gains(n,q,b,a):
    return {i-j for i in attainable(n,q,a) for j in attainable(n,q,b)}
I,C=gains(20,16,12,16),gains(4,1,3,1)
assert I==set(range(9)) and C=={-1,0,1}
for w,low,high in [(F(3,5),F(-1,10),F(34,100)),(F(9,10),F(-25,1000),F(385,1000))]:
    G={w*i/20+(1-w)*c/4 for i,c in product(I,C)}
    assert (min(G),max(G))==(low,high)
    if w==F(3,5):
        assert G=={F(3*i+10*c,100) for i,c in product(I,C)}
        expectation=w*F(16,20)*F(4,20)+(1-w)*F(1,4)*F(-2,4)
        assert expectation==F(46,1000) and expectation not in G
print('Router checked: randomized expectation +.046 is unattainable on this frozen panel.')
