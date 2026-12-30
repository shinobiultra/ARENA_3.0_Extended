from itertools import product
from fractions import Fraction as F
def auc(x,y):
 return F(sum(2*(a>b)+(a==b) for a in x for b in y),2*len(x)*len(y))
R=[];S=[]
for n in [23]*4+[24]*4:
 R.extend([i-i for i in range(n)])
 S.extend([i-((i-1)%n) for i in range(n)])
assert len(R)==len(S)==188 and sum(R)==sum(S)==0
print('pooled',auc(S,R),float(auc(S,R)))
for a,b,c,d in product(range(-3,4),repeat=4):
 assert auc([a+d,b+c],[a+c,b+d])==F(1,2)
print('dyads',7**4)
pairs=[([m-f,m+f],[m-r,m+r]) for m,f,r in product(range(4),repeat=3)]
best=max((auc(i+l,j+k),i,j,l,k) for i,j in pairs for l,k in pairs)
print('two dyads',len(pairs)**2,best)
assert best[0]==F(5,8)
print('94 dyads upper',F(3,4)-F(1,4*94))
from math import sqrt
print('squared lengths', (5*.3)**2, 5*.3**2, 'cos',1/sqrt(2))
for p in (1,2):
 for q in (1,2):
  print('name',p,'operand',q,'rules',[1,2,p,q])
print('max attrition width',16/94)
from math import comb
for k in (0,15):
 n=32-2*k
 print(k,n,2*sum(comb(n,i) for i in range(16-k))/2**n)
print('possible joint successes and p',[(k,round(2*sum(comb(32-2*k,i) for i in range(16-k))/2**(32-2*k),5)) for k in range(16)])
