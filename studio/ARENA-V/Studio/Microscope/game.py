"""A seven-token substitution game on each scene. The CLS token never moves."""
import torch
from block import inputs,finish,probes,joint,load

def table(x,y,w,p):
    """Result [scene,mask]. Bit j selects the blank donor at token 36+j."""
    a,b=inputs(x,w),inputs(y,w)
    q,_,_,r=a
    la,lb=[(q.unsqueeze(-2)*d[1]).sum(-1)/8 for d in (a,b)]
    common=torch.maximum(la.amax(-1,True),lb[...,36:43].amax(-1,True))
    source,target=(torch.exp(z-common) for z in (la,lb))
    qa,qb=source.unsqueeze(-1)*a[2],target.unsqueeze(-1)*b[2]
    masks=torch.arange(128,device=x.device)
    m=((masks[:,None]>>torch.arange(7,device=x.device))&1).to(x.dtype)
    num=qa.sum(-2).unsqueeze(1)+torch.einsum('mi,bhid->bmhd',m,(qb-qa)[:,:,36:43,:])
    den=source.sum(-1).unsqueeze(1)+torch.einsum('mi,bhi->bmh',m,(target-source)[:,:,36:43])
    return (finish(num/den.unsqueeze(-1),r[:,None,:],w)*p[:,None,:]).sum(-1)

def dividends(t):
    d=t.clone()
    i=torch.arange(128,device=t.device)
    bits=1<<torch.arange(7,device=t.device)
    for b in bits:
        keep=i[(i&b)!=0]
        d[:,keep]-=d[:,keep-b]
    groups=(i[:,None]&bits>0).to(t.dtype)
    order=groups.sum(-1).long()
    phi=d@(groups/order.clamp_min(1)[:,None])
    return d,order,phi

def compare(w,x,y,p,n=32):
    game=table(x,y,w,p)
    d,order,phi=dividends(game)
    target=x.clone()
    target[:,36:43]=y[:,36:43]
    ig=joint(x,target,w,p,n)[:,36:43]
    return dict(game=game,d=d,order=order,phi=phi,ig=ig)
if __name__=='__main__':
    torch.set_num_threads(1)
    w,cut,text,scale,names=load()
    p=probes(text,scale)
    a=compare(w,cut[1],cut[0],p)
    g,d,h,phi,ig=a.values()
    print('band gain and gains by order 1–7, where first order is isolated sum')
    for i,name in enumerate(names):
        print(name,'%.5f'%(g[i,-1]-g[i,0]),' '.join('%.5f'%d[i,h==k].sum() for k in range(1,8)))
    print('sum errors maximum',*[float((z.sum(-1)-g[:,-1]+g[:,0]).abs().max()) for z in [phi,ig]])
    print('allocation mismatch mean absolute, worst',float((phi-ig).abs().mean()),float((phi-ig).abs().max()))
    print('strict sign mismatch count',int((phi*ig<0).sum()))
    print('peak token',phi.abs().argmax(-1)+36,ig.abs().argmax(-1)+36)
    print('each largest discrepancy between the discrete and continuous deals')
    for i,j in enumerate((phi-ig).abs().argmax(-1)):
        print(names[i],j.item()+36, 'phi %.7f ig %.7f first %.7f last %.7f'%(phi[i,j],ig[i,j],g[i,1<<j]-g[i,0],g[i,-1]-g[i,127-(1<<j)]))
