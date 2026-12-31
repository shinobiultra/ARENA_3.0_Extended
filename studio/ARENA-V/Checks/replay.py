from fractions import Fraction as F
from collections import Counter
from itertools import product, permutations
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw

# W17b.json, damage per text x 1000, in file order
D=[288,266,330,335,256,497,333,341,359,280,547,468]
P=[385,394,129,547,434,204,262,411,254,418,214,276]
M=[478,485,174,661,580,249,292,455,269,519,274,253]
gap=[b-a for a,b in zip(P,M)]
assert [sum(v) for v in ([x-y for x,y in zip(P,D)],[x-y for x,y in zip(M,D)],gap)]==[-372,389,761]
assert sum(x>0 for x in gap)==11
assert [i for i,x in enumerate(gap,1) if x<0]==[12]
assert min(y-x for x,y in zip(sorted(P),sorted(M)))==12
assert (sum(gap)-max(gap),sum(gap)-min(gap))==(615,784)
assert sum(x<y for x,y in zip(P,D))==sum(x<y for x,y in zip(M,D))==6
print('KL sums and means',[(sum(v),sum(v)/12000) for v in (D,P,M)])
@lru_cache(None)
def counts(mask):
    i=mask.bit_count()
    if i==12: return Counter({0:1})
    c=Counter()
    for j in range(12):
        if not (mask>>j)&1:
            for n,mult in counts(mask|(1<<j)).items():
                c[n+(M[j]>P[i])]+=mult
    return c
print('positive gap counts by bijection',sorted(counts(0).items()))
assert sum(counts(0).values())==479001600
print('nearest cross-gap',min(abs(x-y) for x,y in product(P,M)))
print('at 736', [[n for n in range(737) if abs(F(n,736)-F(r,1000))<=F(1,2000)] for r in [126,856,814]])
print('states',3048/24,(4584-3048)/32)
# Repeat observations vs changing which observations, centered PCA
p=np.array([[2,0],[-2,0],[0,1],[0,-1]],float)
q=p[:,::-1]
def proj(z):
    z=z-z.mean(0)
    v=np.linalg.svd(z,full_matrices=False)[2][0]
    return np.outer(v,v)
assert np.allclose(proj(p),proj(np.vstack((p,p))))
assert np.allclose(proj(np.vstack((p,q*2))),np.diag([0,1]))
# rival vs check_with, controlled basis, dictionary error budget
def ranks(x,budget):
    loss=[sum(a*a for a in x[k:]) for k in range(3)]
    return loss,sum(a>budget for a in loss),1+sum(a>budget for a in loss[1:])
assert ranks([1,1],2)==([2,1,0],0,1)
assert ranks([1,1],1)==([2,1,0],1,1)
assert ranks([1,1],0)==([2,1,0],2,2)
assert ranks([4096,1],.25)==([16777217,1,0],2,2)
sq=np.array([4096,1],np.float32)**2
assert float(sq.sum()-sq[0])==0
assert float(sq.astype(float).sum()-sq[0])==1
def order(names):
    alone=None
    rows={}
    for name in names:
        need={'P':216,'M':244}[name]
        if alone is not None: rows[name]=alone
        if alone is None: alone=need
    return rows
assert order('PM')=={'M':216} and order('MP')=={'P':244}
for n in (12,13):
    print('fit windows',n,list(range(n,n+24))[0::23])
assert len(set(range(12,36)) ^ set(range(13,37)))==2
# W25 synthetic normalized edit, symmetric uncentered second moments
k=np.array([1.,0.])
for s in (1,-1):
    X=np.array([[1.,s*.8],[0.,.6]])*np.sqrt(2)
    C=X.T@X/2
    assert np.allclose(np.linalg.eigvalsh(C),[.2,1.8])
    u=np.linalg.solve(C,k)
    a=u/(k@u)
    assert np.allclose([k@a,a@a,a@C@a],[1,1.64,.36])
    assert np.allclose([np.array([1.,s])@a,np.array([1.,-s])@a],[.2,1.8])
    a=np.linalg.solve(C+np.eye(2),k)
    assert np.allclose(a/(k@a),[1,-s*.4])
assert round(1-.05**(1/12),4)==.2209
# W03 and W15b
assert [163-164,7+56,-8+79]==[-1,63,71]
assert (64-9)-(45-27)==37
# B10 center crop unchanged, category union, resolution and quota
def mask(n,box,size=None):
    im=Image.new("L",(n,n),0)
    x,y,w,h=box
    ImageDraw.Draw(im).polygon([(x,y),(x+w-1,y),(x+w-1,y+h-1),(x,y+h-1)],fill=255)
    if size: im=im.resize((size,size),Image.Resampling.NEAREST)
    return np.asarray(im)>127
a,b,c=[mask(224,box) for box in [(0,0,90,100),(100,0,50,50),(160,0,50,50)]]
assert a.sum()==9000 and b.sum()==c.sum()==2500 and (b|c).sum()==5000
assert .08<=a.mean()<=.30 and b.sum()<=a.sum()/3<(b|c).sum()
for x in range(13):
    for w in range(1,13-x+1):
        m=[int(mask(13,(x,0,w,13),size).sum()) for size in (224,336)]
        ok=[.08<=n/(size*size)<=.3 for n,size in zip(m,(224,336))]
        if ok[0]!=ok[1]: print('resolution',x,w,m,ok)
def retry(success):
    cached=False
    for i in range(4):
        if cached:return 'returned'
        if i==success:cached=True
    return 'raised',cached
assert retry(2)=='returned' and retry(3)==('raised',True)
# a row-weighted point with a whole-group resampling plan
assert F(6-2,8)==F(1,2) and F(1-2,3)==-F(1,3)


witness5=[1,2,4,8,3,5,6,7,12,9,10,11]
witness12=[1,2,3,4,5,6,9,8,11,10,12,7]
for perm,n in [(witness5,5),(witness12,12)]:
    assert sorted(perm)==list(range(1,13)) and sum(M[j-1]>p for p,j in zip(P,perm))==n
assert (min(counts(0)),max(counts(0)))==(5,12)
assert all([n for n in range(737) if abs(F(n,736)-F(r,1000))<=F(1,2000)]==[wanted]
           for r,wanted in [(126,93),(856,630),(814,599)])
assert 23*23 < 537 <= 24*23
assert 15*23 + 17*11 < 537 <=16*23 +16*11
# sharp over aggregate margins
for old,new,n,n12 in [
    ([0]*23+[0]+[12]*7+[9],[23]*23+[8]+[12]*7+[9],24,23),
    ([0]*16+[6]*15+[3],[23]*16+[17]*15+[7],32,16)]:
    assert (len(old),len(new),sum(old),sum(new))==(32,32,93,630)
    assert sum(y>x for x,y in zip(old,new))==n
    assert sum(y-x>=12 for x,y in zip(old,new))==n12
assert (24*127+32*48,24*127+16*48)==(4584,3816)
assert F(24,32)==F(3,4)
assert np.allclose([4032/224**2,8736/336**2],[18/224,26/336])
assert (F(4032,224**2)>=F(8,100)) and (F(8736,336**2)<F(8,100))
im=Image.new("L",(13,13),0)
ImageDraw.Draw(im).polygon([(2.,0.),(2.9,0.),(2.9,12.),(2.,12.)],fill=255)
assert [int((np.array(im.resize((n,n),Image.Resampling.NEAREST))>127).sum())
        for n in (13,224,336)]==[13,4032,8736]
print("verified")
