from fractions import Fraction as F

def dot(a,b):
    return sum(x*y for x,y in zip(a,b))

def patch(base,source,v,normalize=True):
    gain = F(dot(v,source)-dot(v,base), dot(v,v) if normalize else 1)
    return tuple(x+gain*u for x,u in zip(base,v))

def read(h,e=0):
    return (2*h[1]+h[2], e*h[2])

a,b=(1,0,1),(5,0,5)
A,B=(0,0,1),(1,1,0)
w=(0,2,1)
r=tuple(F(z,5) for z in w)
assert dot(r,r)==F(1,5)
assert read(patch(a,b,r,False))[0]==F(9,5)
for scale in (1,7,-2):
    assert read(patch(a,b,tuple(scale*x for x in r)))==(5,0)
for v in (A,B):
    row=tuple(F(dot(v,w)*z,dot(w,w)) for z in w)
    assert read(patch(a,b,row))==read(patch(a,b,v))==(5,0)
for e in (F(1,100),F(-2,100)):
    assert read(patch(a,b,A),e)==(5,5*e)
    assert read(patch(a,b,B),e)==(5,e)
    assert read(patch(a,b,(0,1,0)),e)==(1,e)
m=[F(1,100),1,1,1]
n=[F(-4,100),1,1,1]
assert sum(1-F(y,x) for x,y in zip(m,n))/4==F(5,4)
assert 1-sum(n)/sum(m)==F(5,301)
assert (sum(m)-sum(n))/4==F(1,80)
assert sum(y<0 for y in n)==1
N,x,y=1124,1096,78
assert (max(0,x-y),min(x,N-y))==(1018,1046)
assert round(100*(x-y)/N,2)==90.57
assert round(86/9,2)==9.56
