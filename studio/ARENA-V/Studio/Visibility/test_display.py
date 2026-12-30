"""Finite synthetic checks of factorization, decisions and paired rasters."""
import hashlib
import itertools as it
import numpy as np
from scores import factors, rules,fixed,axes,letter
from panels import render,question

X=np.array([[-1,-1],[1,1]])
Y=X.T
H=X!=Y
V=~H
coefs=np.array(list(it.product(range(-3,4),repeat=4)),dtype=np.float64)
m,a,b,c=coefs.T
s=sum(q[:,None,None]*k for q,k in zip(coefs.T,(1,X,Y,-X*Y)))
np.testing.assert_equal(np.array(factors(s)).T,coefs)
np.testing.assert_equal(rules(s),np.c_[c>0,c>abs(b),c>np.maximum(abs(a),abs(b))])
for t in range(-10,11):
    np.testing.assert_equal(fixed(s,t), np.array([min(row[H])>t>max(row[V]) for row in s]))
print('orthogonal expansion',len(coefs),'coefficient tuples,',21*len(s),'thresholds')
h=(3*Y-X*Y)[None,:,:,None]*np.array([1.,0.])
p,u,keep=axes(h)
assert u is None and keep==0
np.testing.assert_equal(p,[1.,0.])
np.testing.assert_equal(rules(h[...,0]),[[True,False,False]])
assert axes(np.zeros_like(h))==(None,None,None)
p,u,keep=axes((-X*Y)[None,:,:,None]*np.array([3.,4.]))
np.testing.assert_allclose(p,[.6,.8])
np.testing.assert_equal(u,p)
assert keep==1
h2=np.concatenate([h,np.broadcast_to(Y[None,:,:,None],(1,2,2,1))],axis=3)
p,u,keep=axes(h2)
np.testing.assert_allclose(p,[1.,0.,0.])
np.testing.assert_allclose(u,np.array([1.,0.,-3.])/np.sqrt(10))
np.testing.assert_allclose(keep,1/np.sqrt(10))
print('orthogonal projection',p,u,keep)
images=set()
n=128
letters=np.array([71,233,419])
top=np.full((n,2,2,2,2),-1)
logits=np.full((*top.shape,3),-5.)
for i in range(n):
    for x,image in enumerate(render(i)):
        images.add(hashlib.sha256(image.tobytes()).hexdigest())
        for q in range(2):
            r,g,b=image.getpixel((128+q*256,256))
            obs='hidden' if r==b else ('red' if r>b else 'blue')
            assert (obs=='hidden')==(q!=x)
            for book in range(2):
                prompt=question(book,q)
                assert ('left' if q==0 else 'right') in prompt
                hit='ABC'.index(prompt.split(': '+obs+'.',1)[0][-1])
                top[i,x,book,q]=letters[hit]
                logits[i,x,book,q,:,hit]=10
print(len(images),'distinct 512x512 images')
z={'letters':letters,'logits':logits,'mass':np.ones_like(top),'top':top}
for book,site in it.product(range(2),repeat=2):
    margin,win,exact,mass=letter(z,book,site)
    assert np.all(rules(margin)) and np.all(fixed(margin,0))
    assert np.all(exact) and np.all(win)
print('perfect codebook output',top.size,'choices and aligned labels')
rng=np.random.default_rng(4332)
top2=rng.choice([*letters,-1],size=top.shape)
logits2=rng.integers(low=0,high=3,size=logits.shape)
z2=z|{'top':top2,'logits':logits2}
for book,site in it.product(range(2),repeat=2):
    score,win,exact,mass=letter(z2,book,site)
    for i,x,y in it.product(range(32,n),range(2),range(2)):
        idx=i,x,book,y,site
        j=np.where(letters==top[idx])[0][0]
        u=logits2[idx]
        assert win[i-32,x,y]==all(u[j]>u[k] for k in range(3) if k!=j)
        assert exact[i-32,x,y]==(top[idx]==top2[idx])
        hidden=2 if book==0 else 0
        assert score[i-32,x,y]==u[hidden]-max(u[j] for j in range(3) if j!=hidden)
print('random ties and vocabulary scores',top2[32:].size,'held test cases')
