"""One real final CLIP image block. Only the CLS output is needed. No web access."""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
REV = '3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268'
DIGEST = 'a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
BLOCK = HERE / 'block.npz'
SETUP = (
    "Prepare the local CLIP block once. From ARENA-V run "
    "python Studio/Microscope/extract.py --checkpoint /path/to/pytorch_model.bin "
    "or see Studio/Microscope/README.md for the exercises without weights."
)


def load(dtype=torch.float64, device='cpu', path=BLOCK):
    if Path(path) == BLOCK and not BLOCK.exists():
        raise FileNotFoundError(SETUP)
    with np.load(path,allow_pickle=False) as b, np.load(HERE.parent/'Vision/tape.npz',allow_pickle=False) as a:
        if b['revision'] != REV or b['digest'] != DIGEST:
            raise ValueError("Unexpected CLIP checkpoint metadata. " + SETUP)
        cast=lambda t:torch.as_tensor(t,device=device,dtype=dtype)
        w={k:cast(b[k]) for k in b if k not in ('revision','digest','cut')}
        return w,cast(b['cut']),cast(a['text']),cast(a['scale']),a['names'].tolist()

def norm(x,w,k):
    return F.layer_norm(x,(768,),w[k+'_weight'],w[k+'_bias'],1.e-5)

def fc(x,w,k):
    return F.linear(x,w[k+'_weight'],w.get(k+'_bias'))

def inputs(x,w):
    z=norm(x,w,'pre')
    q=fc(z[...,0,:],w,'q').unflatten(-1,(12,64))
    k,v=(fc(z,w,n).unflatten(-1,(12,64)).transpose(-2,-3) for n in ('k','v'))
    return q,k,v,x[...,0,:]

def attention(q,k,v):
    a=((q.unsqueeze(-2)*k).sum(-1)/8).softmax(-1)
    return (a.unsqueeze(-1)*v).sum(-2),a

def finish(h,r,w):
    y=r+fc(h.flatten(-2),w,'o')
    u=fc(norm(y,w,'mid'),w,'up')
    c=y+fc(u*torch.sigmoid(1.702*u),w,'down')
    return F.normalize(fc(norm(c,w,'post'),w,'project'),dim=-1)

def encode(x,w):
    q,k,v,r=inputs(x,w)
    h,_=attention(q,k,v)
    return finish(h,r,w)

def probes(text,scale):
    return (text-text.roll(-1,dims=1)).mean(0)*scale

def margin(x,w,p):
    return (encode(x,w)*p).sum(-1)

def slopes(x,delta,w,p):
    # Each batch item has its own probe and normalization.
    with torch.enable_grad():
        leaf=x.detach().requires_grad_()
        f=margin(leaf,w,p)
        g,=torch.autograd.grad(f.sum(),leaf)
        return (g*delta).detach().sum(-1)

def joint(x,y,w,p,n):
    t,weight=np.polynomial.legendre.leggauss(n)
    return sum(a/2*slopes(x+(s+1)/2*(y-x),y-x,w,p) for s,a in zip(t,weight,strict=True))

def singleton(x,y,w,p):
    """Exact site effects via projected donor rows. Valid because pre-LN acts on features only."""
    a,b=inputs(x,w),inputs(y,w)
    results=[]
    for j in range(50):
        q,_,_,r=(b if j==0 else a)
        k,v=(a[i].clone() for i in [1,2])
        for z,i in [(k,1),(v,2)]:z[...,j,:]=b[i][...,j,:]
        h,_=attention(q,k,v)
        results.append((finish(h,r,w)*p).sum(-1))
    return torch.stack(results,-1)-margin(x,w,p).unsqueeze(-1)
