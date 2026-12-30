from math import comb, exp, log, isclose
from statistics import mean
def near(x,y):
    assert isclose(x,y,abs_tol=1e-10), (x,y)
# Wang Fig 2 vs Ahmad Table 31. Use strings so 10.1 and 10.10 cannot collide.
back=set('9.0 9.7 10.1 10.2 10.6 10.10 11.2 11.9'.split())
rows='10.7 11.2 10.2 11.6 10.0 11.10 11.9 10.10 10.6 10.1'.split()
cert=set(rows)-{'11.10','10.6','10.1'}
assert len(rows)==len(set(rows))==10 and len(cert)==7
assert back&cert=={'11.2','10.2','11.9','10.10'}
assert set(rows)-back-{'10.7','10.0','11.10'}=={'11.6'}
# Depth and top-k
P=(2,4,2)
Q=(8,7,10)
n=sum(P)*sum(Q)
within=sum(i*j for i,j in zip(P,Q))
assert (n,within)==(200,64)
print("depth-only", (108+25/2)/133)
print("late same-layer lower",1-(1-.9085)*n/within)
for total,late in [(.941,.909),(.930,.776)]:
    print("implied vs early, crossover numerator", (133*total-25*late)/108)
early=(133*(.941-.930)-25*(.909-.776))/108
print("crossover", -early/(.909-.776-early))
def tail(N,k,h):
    return sum(comb(8,i)*comb(N-8,k-i) for i in range(h,9))/comb(N,k)
for N in (141,33):
    print("uniform tails", N,[tail(N,k,h) for k,h in [(8,4),(10,4),(15,5),(20,6)]])
gaps=[a-b for a,b in zip([.945,.944,.934,.943],[.652,.677,.666,.665])]
near(mean(gaps),.2765)
print("rounded pairs",gaps,mean(gaps))
# Conditional ablation, mirror symmetry
for power in [1,2]:
    scores=[x+on*.8*(1-x)**power for x,on in [(1,1),(0,1),(1,0),(0,0)]]
    assert scores==[1,.8,1,0]
    print("midpoint score",.5+.8*(.5**power))
for h in (0,1.5):
    def b(x): return -.4*x+h*(x*x-1)
    for x in (-1,-.5,0,.5,1):
        near(b(x)-b(-x),-.8*x)
    print("fixed donor at zero",b(0)-b(1))
# Distributional sensitivity
def norm2(x):
    return sum((a-mean(x))**2 for a in x)
def var(p,x):
    m=sum(a*b for a,b in zip(p,x))
    return sum(a*(b-m)**2 for a,b in zip(p,x))
def kl(p,x,e):
    return log(sum(a*exp(e*b) for a,b in zip(p,x)))-e*sum(a*b for a,b in zip(p,x))
d=(1,-1,0)
t=(1,1,-2)
p=(.49,.49,.02)
for q in [p,(.1,.1,.8)]:
    print("local protection",1-var(q,t)/var(q,d))
def K(e):
    return 1-kl(p,t,e)/kl(p,d,e)
for e in [-2,-1,.01,1,2]:
    print("dose, direct KL, total KL, protection",e,kl(p,d,e),kl(p,t,e),K(e))
lo,hi=0.1,2
assert K(-lo)>0>K(-hi)
for _ in range(60):
    m=(lo+hi)/2
    if K(-m)>0: lo=m
    else: hi=m
print("one crossing",-lo)
for k in (1,2,20):
    q=(1/3,1/3)+(1/(3*k),)*k
    a=(1,-1)+(0,)*k
    b=(.5,.5)+(-1,)*k
    near(1-norm2(b)/norm2(a),1-2.25*k/(k+2))
    near(1-var(q,b)/var(q,a),.25)
    for e in (-2,-.25,1,3):
        for x in [a,b]:
            near(kl(q,x,e),kl((1/3,)*3,x[:3],e))
    print("alias",k,1-norm2(b)/norm2(a),1-kl(q,b,1)/kl(q,a,1))

# Blind transfer, exact enumeration under random family tie-breaking
from itertools import combinations
losses=[sum(r)-10 for r in combinations(range(1,11),4)]
assert sorted(set(m for m in losses if .935<=1-m/184<.945))==[11]
assert sum([1,2,8,10])-10==11
print("transfer",sum(m<=11 for m in losses),len(losses),(40+3)/46,1-.065*46/6,13/24)
assert sum(1 for m in losses if m<=11)==sum(1 for m in losses if m>=13)
assert 1-17/16==-1/16 and 1-12/2==-5
near(1-(2*3**2*.49*.02)/.98,.82)
assert round(K(-2),5)==-.58952 and round(K(2),5)==.92379
