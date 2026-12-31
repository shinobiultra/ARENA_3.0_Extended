"""Numerical checks against the full-forward records and an independent combinatorial sum."""
from math import comb
from block import *
from game import table,dividends

def main():
    torch.set_num_threads(1)
    w,cut,text,scale,names=load()
    p=probes(text,scale)
    y,x=cut[:2]
    near=torch.testing.assert_close
    z=encode(cut,w)
    with np.load(HERE.parent/'Vision/tape.npz',allow_pickle=False) as t:
        ref=torch.from_numpy(t['embedding']).double()
        a=torch.from_numpy(t['attention']).double()
        scores=torch.from_numpy(t['logits']).double()
        factorial=torch.from_numpy(t['factorial']).double()
        sweep=torch.from_numpy(t['sweep']).double()
    logits=lambda z:scale*torch.einsum('...d,kcd->...kc',z,text)
    print('worst feature and logit residual',float((z-ref).abs().max()),float((logits(z)-scores).abs().max()))
    near(z,ref,atol=5e-6,rtol=0.)
    near(logits(z),scores,atol=3e-4,rtol=0.)
    raw=inputs(cut[:2],w)
    for mask in range(16):
        q,k,v,r=[u[int(not (mask&(1<<i)))] for i,u in enumerate(raw)]
        h,t=attention(q,k,v)
        if mask in (0,15):near(t,a[int(not mask)],atol=5e-6,rtol=0.)
        near(logits(finish(h,r,w)),factorial[mask],atol=3e-4,rtol=0.)
    # Direct edits of both the CLS and spatial tokens. Test a non-natural interpolation as well.
    truth=singleton(x,y,w,p)
    for j in (0,1,29,36,37,38,39,40,41,42,49):
        u=x.clone();u[:,j]=y[:,j]
        near(truth[:,j],margin(u,w,p)-margin(x,w,p),atol=2e-10,rtol=0.)
    m=margin(x,w,p)
    base=slopes(x,y-x,w,p)
    eps=1e-5
    for j in (0,12,39):
        delta=torch.zeros_like(x);delta[:,j]=y[:,j]-x[:,j]
        near(base[:,j],(margin(x+eps*delta,w,p)-margin(x-eps*delta,w,p))/(2*eps),atol=1e-7,rtol=0.)
    g=table(x,y,w,p)
    masks=1<<torch.arange(7)
    near(g[:,0],m)
    near(g[:,masks]-g[:,:1],truth[:,36:43])
    for mask in (3,17,66,79,120,127):
        u=x.clone();take=36+torch.where((masks&mask)>0)[0];u[:,take]=y[:,take]
        near(g[:,mask],margin(u,w,p))
    ref=torch.diagonal(sweep[-2,1].mean(1),0)-torch.diagonal(sweep[-2,1].mean(1).roll(-1,-1),0)
    near(g[:,-1],ref,atol=4e-4,rtol=0.)
    d,size,phi=dividends(g)
    out=torch.zeros_like(phi)
    for j in range(7):
        bit=1<<j
        for mask in range(128):
            if not (bit&mask):
                out[:,j]+=(g[:,mask+bit]-g[:,mask])/(7*comb(6,mask.bit_count()))
    near(phi,out)
    near(d.sum(-1),g[:,-1])
    near(phi.sum(-1),g[:,-1]-m)
    all_path=joint(x,y,w,p,32)
    near(all_path.sum(-1),margin(y,w,p)-m,atol=5.e-8,rtol=0.)
    assert float((all_path-truth).abs().max())>2.7
    print('All endpoint, directional, mask, dividend, independent allocation and completeness checks passed.')

if __name__=='__main__':main()
