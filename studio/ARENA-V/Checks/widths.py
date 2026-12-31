from math import exp,sin,pi
from itertools import product
import numpy as np
# Illustrative two-order contrast, not an import of the course
def decompose(a):
    x,y=a[:,0]-a[:,1]
    return (x-y)/2,(x+y)/2
a=np.array([[-2,-4],[-4,-2]],dtype=np.float32)
b=np.array([[-2,-7],[-2,-3]],dtype=np.float32)
assert all((np.exp(t).sum(axis=1)<1).all() for t in (a,b))
assert decompose(a)==(2,0) and decompose(b)==(2,3)
for t in (a,b):
    print("order margin, letter tilt, mean conditional yes",decompose(t),
          sum(1/(1+exp(-v)) for v in (t[0,0]-t[0,1],t[1,1]-t[1,0]))/2)
t=np.array([[np.nextafter(np.float32(-.75),np.float32(0)),-2.75],[-.75,-2.75]],dtype=np.float32)
assert decompose(t)[0]==0 and decompose(t.astype(float))[0]==2**-25
assert (1080-1074,1074-750,750-12,12)==(6,324,738,12)
assert 190*12-1080==1200
sig=np.array([1,-1,-1,1,-1,1,1,-1])
assert max(abs(sig@x) for x in product((-1,1),repeat=8))==8
print("rounding-safe radii",.05/8,.25/8)
# W47 exclusion sensitivity using only a hypothetical shared panel
print("overlap-only effect",6.3*48/21)
# Paired source sensitivity and top-k
assert min(r for r in range(532) if 5+r>404)==400
print("tie weight",399/531,"1,000-case rate at full recode",(5+531)/1000)
assert 137/148*100>92.55 and 137/148*100<92.65
assert 5*1.1/5>1>5*1.1/6
# W49 class-sum invariant changes
s=np.array([.2525,.2525,.2475,.2475])
d=np.array([-.06,.06,0,0])
g=np.array([1.,1.,-1.,-1.])
v=np.array([.1,-.1,0,0])
assert np.allclose(d.reshape(2,2).sum(1),0)
for i in [0,1,-1]:
    h=g+i*v
    assert np.isclose(h@s,.01)
    print("same totals",i,round(h@(s+d),6), "cos",h@g/np.linalg.norm(h)/2)
assert (g+v)@(s+d)<0<g@(s+d)
print("crossing radius",.01/np.linalg.norm(v))
# W50 circular errors and held-out hue axes
deg=lambda a,b:abs((a-b+180)%360-180)
theta=list(range(0,360,45))
for out in ([0]*8,[x%180 for x in theta],[x%180-90 for x in theta]):
    print("full and axis",sum(deg(x,y) for x,y in zip(theta,out))/8,
          sum(deg(2*x,2*y)/2 for x,y in zip(theta,out))/8)
for a in [.2,.5]:
    print("independent uniform half-width",a,
          [(sin(2*pi*k*a)/(2*pi*k*a))**2 for k in [1,2]])
print("brightness change, difference of means", (55.2-5.8)-(9.9-3.3))

# 24 invented scenes, percentile check, shared row resamples
rng=np.random.default_rng(42)
x=rng.normal(size=(24,8))
sel=np.random.default_rng(0).integers(0,24,(4000,24))
for dx in [rng.uniform(-1,1,x.shape),np.tile(sig,(24,1))]:
    def limits(t):
        return np.quantile((t@sig)[sel].mean(axis=1),[.025,.975])
    jump=limits(x+dx)-limits(x)
    print("synthetic endpoints moved by",jump)
    assert max(abs(jump))<=8+1e-12
assert np.allclose(jump,[8,8])
assert round((48*6.3-200)/50,2)==2.05 and round((48*6.3+200)/50,2)==10.05
assert 3*100/48==6.25 and 4*100/48>6.25
assert 5+531==404+132
