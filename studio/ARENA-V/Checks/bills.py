# 2607.22554v1 Tables 15 (N), 11 (six rates), 2 (three rates)
# label N orig strict lost% recovered% ND_right ND_other deltaMV mismatch ND
rows="""GPT3.5 929 80.6 43.4 6.9 36.7 46.9 68.3 1.51 12.70 31.65
GPT4.1 970 94.0 70.0 1.9 22.4 25.9 36.2 -0.41 3.09 15.05
GPT4.1Mini 979 94.9 70.0 2.2 12.0 26.2 36.0 -1.43 2.66 15.93
GPT4o 973 94.0 68.8 2.0 17.2 27.0 44.8 -0.82 2.88 16.44
LLaMA38B 870 77.8 39.3 10.9 23.3 49.9 59.6 -3.33 13.68 34.02
LLaMA3.18B 921 84.9 52.2 6.9 31.7 38.7 64.7 -1.09 10.64 28.45
Qwen2.57B 963 91.0 59.6 4.6 21.8 34.4 55.2 -2.18 6.13 22.12
Qwen30.6B 938 62.7 22.2 16.0 20.6 64.1 66.3 -2.35 17.70 47.55
Qwen31.7B 947 83.1 47.1 7.9 28.7 43.6 63.1 -1.69 11.40 31.68
Qwen34B 970 90.8 59.6 3.2 30.3 34.7 53.9 -0.10 5.67 23.09
Qwen38B 962 93.2 62.3 3.5 23.1 33.2 49.2 -1.66 4.78 20.79
Qwen314B 973 94.6 68.1 2.5 17.0 28.0 41.5 -1.44 3.29 17.16
Qwen332B 970 94.2 67.9 3.2 19.6 28.0 41.1 -1.86 4.12 16.49"""
from fractions import Fraction as F
def compatible(n,p):
    d=len(p.split('.')[1])
    return [k for k in range(n+1) if abs(100*k-F(p)*n)<=F(n,2*10**d)]
def single(n,p):
    c=compatible(n,p)
    assert len(c)==1,(n,p,c)
    return c[0]
# Counts compatible with ordinary nearest rounding, including boundary ties
gaps=[]
for row in rows.splitlines():
    name,n,o,s,l,g,r,w,d,m,q=row.split()
    n=int(n)
    a=single(n,o)
    strict,lost,gain,x,y,mismatch,nd=[single(k,p) for k,p in
        [(n,s),(a,l),(n-a,g),(a,r),(n-a,w),(n,m),(n,q)]]
    assert abs(F(100*(gain-lost),n)-F(d)) <= F(1,200)
    assert mismatch==lost+gain
    gaps.append((x+y-nd,a-strict-nd,a-strict-nd-mismatch))
    print(name,n,a,strict,lost,gain,mismatch,x,y,nd)
    if name=="Qwen34B":
        assert (n,a,strict,lost,gain,mismatch,x,y,nd)==(970,881,578,28,27,55,306,48,224)
        assert not compatible(989,m)
print('range and positive counts',[(min(v),max(v),sum(x>0 for x in v)) for v in zip(*gaps)])
# MGSM v2 Table 4 German columns, paper order (raw, parser, data, both)
de="""93.6 93.6 100.0 100.0
92.8 92.8 99.6 99.6
92.0 92.0 97.2 97.2
87.2 87.2 93.6 93.6
93.6 93.6 99.6 99.6
91.6 91.6 97.2 97.2
92.0 92.0 98.8 98.8
94.0 94.0 99.6 99.6
92.4 92.4 98.8 98.8
93.2 93.2 98.0 98.0
92.8 92.8 99.6 99.6"""
deltas=[]
for row in de.splitlines():
    a,b,c,d=[single(250,p) for p in row.split()]
    assert a==b and c==d
    deltas.append(c-a)
print('German gains',deltas,sum(deltas),F(sum(deltas),11*250)*100)
for n in range(1,6):
    even=500*n-200*(n//2)
    extra=500*n-200*(n-1)
    print(n,even,extra)
    assert (even==extra)==(n<=2)
# W56 single-order reliability with an incoherent sum after conditioning
cases=[(1,1)]*4+[(1,0)]*4+[(0,1)]*2
assert tuple(map(sum,zip(*cases)))==(8,6)
diff=[pair for pair in cases if pair[0]!=pair[1]]
assert tuple(map(sum,zip(*diff)))==(4,2)
assert (F(4,5)+F(3,5)-1)**2/2==F(2,25)
# W57/W58 score sensitivity, in hundredths, explicit deterministic tie policy
from itertools import product
scores=[95,71,69,50,45,40,35,30,25,20]
cost=[0,80,1,0,0,0,0,0,0,0]
def pick(z):
    return tuple(sorted(range(10),key=lambda j:(-z[j],j))[:2])
for eta in [0,1,2]:
    choices={pick([x+y for x,y in zip(scores,shift)]) for shift in product((-eta,eta),repeat=10)}
    print('allowed',eta,choices,{sum(cost)-sum(cost[i] for i in p) for p in choices})
    assert len(choices)==1+(eta>1)
# W51 carry and W55 variant counts
def digit(x): return sum(map(int,str(x)))
def carries(a,b):
    k=c=0
    while a or b:
        c=int(a%10+b%10+c>=10)
        k+=c
        a//=10
        b//=10
    return k
for a in range(100):
    for b in range(100):
        assert digit(a)+digit(b)-digit(a+b)==9*carries(a,b)
assert [carries(a,b) for a,b in [(499,502),(500,501)]]==[3,1]
from math import comb
# Each question has a pool of 8 variants. In half, one variant fails.
for k in [1,2,4,8]:
    print('strict',k,F(1,2)+F(comb(7,k),2*comb(8,k)))
# Assignment of points to variants at fixed reference result
assert (48+16)==64 and F(48,64)==F(3,4)
# Digit-matched W58 conditional confidence composition
f=[.99,.91,.60]
q=[.98,.90,.59]
assert all(a>b for a,b in zip(f,q))
print('means before and after selection',sum(f[1:])/2,sum(q[:2])/2)

assert sum(v[0]>0 for v in gaps)==13
assert sum(v[1]>0 for v in gaps)==12
assert sum(v[2]>0 for v in gaps)==8
assert sum(deltas)==167 and (min(deltas),max(deltas))==(12,17)
# W56 squared loss projection
p,q=(F(4,5),F(3,5)),(F(3,5),F(2,5))
def loss(z,t): return sum((a-b)**2 for a,b in zip(z,t))
assert [loss(p,t)-loss(q,t) for t in [(1,0),(0,1),(0,0)]]==[F(2,25),F(2,25),F(12,25)]
# W53 independent panel vs five exchangeable identical attempts per model
assert round(1-.95**5,5)==.22622
# W60 when 19 of 989 items lack a paired result
assert (27-28-19,27-28+19)==(-20,18)
print('W60 bounds',-2000/989,1800/989)
# translation family vetoes are insensitive to shuffling rows
families=[('A','de','test',False),('A','en','dev',False),('B','de','test',True),('C','de','test',False)]
def admissible(rows):
    used={i for i,_,split,adapt in rows if split=='dev' or adapt}
    return {i for i,_,split,_ in rows if split=='test'}-used
assert admissible(families)==admissible(families[::-1])=={'C'}
def pattern(a,b):
    c=0
    out=[]
    while a or b:
        c=int(a%10+b%10+c>=10)
        out.append(str(c))
        a//=10
        b//=10
    return ''.join(out)
for p,q,t,u in [((118,914),(141,891),'101','011'),
                ((109911,890200),(110012,890099),'001111','110011')]:
    assert sum(p)==sum(q) and carries(*p)==carries(*q)
    assert sorted(''.join(map(str,p)))==sorted(''.join(map(str,q)))
    assert (pattern(*p),pattern(*q))==(t,u)
    print(sum(p),pattern(*p),pattern(*q))
assert all(sum(int(s[0] or s[1]) for s in product([0,1],repeat=6) if s[0]==i)==v
           for i,v in [(0,16),(1,32)])
assert F(3,4)*F(1,2)+F(1,4)==F(5,8)
assert F(1,2)+F(1,2)*F(3,4)==F(7,8)
assert round(35400/970,2)==36.49 and round(22400/970,2)==23.09
assert round(100*sum(deltas)/(11*250),2)==6.07
assert F("98.4")-88-(90-80)==F(".4")
assert 881-578-55==248
print("verified")
