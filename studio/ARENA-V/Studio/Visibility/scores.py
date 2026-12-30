"""Read-only, offline analysis. The codebook change is part of every held comparison by default."""
from pathlib import Path
import numpy as np

def load(size):
    with np.load(Path(__file__).with_name(f'v{size}.npz'),allow_pickle=False) as rec:
        return {k:rec[k] for k in rec.files}

def factors(s):
    """Scene by display by queried side, optionally with a final feature dimension."""
    z=np.asarray(s,dtype=np.float64)
    assert z.ndim in (3,4) and z.shape[1:3]==(2,2)
    u,v,w,t=z[:,0,0],z[:,0,1],z[:,1,0],z[:,1,1]
    return (u+v+w+t)/4,(-u-v+w+t)/4,(-u+v-w+t)/4,(-u+v+w-t)/4

def rules(s):
    """Use direct strict contrasts. Columns give mean, paired and separated, in that order."""
    z=np.asarray(s,dtype=np.float64)
    assert z.shape[1:]==(2,2)
    hi=np.column_stack([z[:,0,1],z[:,1,0]])
    lo=np.column_stack([z[:,0,0],z[:,1,1]])
    return np.column_stack([hi.mean(1)>lo.mean(1),(hi>lo).all(1),hi.min(1)>lo.max(1)])

def axes(fit):
    _,_,q,k=factors(fit)
    b=q.mean(0)
    c=k.mean(0)
    residual=c.copy()
    if b@b>0:
        residual-=b*((c@b)/(b@b))
    length=np.linalg.norm(c)
    rem=np.linalg.norm(residual)
    if length==0:
        return None,None,None
    revised=residual/rem if rem>1e-12*length else None
    return c/length,revised,rem/length

def letter(z,book,site):
    logits=z['logits'][32:,:,book,:,site].astype(float)
    hidden=2 if book==0 else 0
    colors=[0,1] if book==0 else [2,1]
    score=logits[...,hidden]-logits[...,colors].max(-1)
    target=np.where(np.eye(2,dtype=bool)[None],np.array(colors)[np.arange(96)%2,None,None],hidden)
    best=np.take_along_axis(logits,target[...,None],-1)[...,0]
    win=(best[...,None]>logits).sum(-1)==2
    top=z['top'][32:,:,book,:,site]
    exact=top==z['letters'][target]
    mass=z['mass'][32:,:,book,:,site].astype(float)
    return score,win,exact,mass

def fixed(scores,t):
    """Require >t for hidden, <t for visible. Equality fails in either direction."""
    signs=1-2*np.eye(2)
    return ((scores-t)*signs>0).all((1,2))

def report(z,book=1):
    for name,h in [('last',z['last'][...,1,:]),('immediate',z['last'][...,0,:]),('middle',z['mid'])]:
        fit,held=h[:32,:,0].astype(float),h[32:,:,book].astype(float)
        d,u,keep=axes(fit)
        print(name,'retained',round(keep,7) if keep is not None else 'zero contrast')
        for axis in (d,u):
            if axis is None:
                print('  no direction' if d is None else '  adjusted probe undefined')
                continue
            s=held@axis
            b0=factors(fit@axis)[2]
            _,a,b,c=factors(s)
            threshold=(fit@axis).mean()
            print('  mean/both/sep',rules(s).sum(0),'red',rules(s)[::2].sum(0),'blue',rules(s)[1::2].sum(0),'fixed',fixed(s,threshold).sum(),
                  'b fit signed/abs, held signed/abs, c held, t, drift',
                  np.round([b0.mean(),abs(b0).mean(),b.mean(),abs(b).mean(),c.mean(),threshold,s.mean()-threshold],7))
    for site in [1,0]:
        s,win,exact,mass=letter(z,book,site)
        print('  hidden margin',site,rules(s).sum(0),'fixed',fixed(s,0).sum(),
              '3-way all/rows',win.all((1,2)).sum(),win.sum(),'literal all/rows',exact.all((1,2)).sum(),
              exact.sum(),'mass',round(mass.mean(),7),'top letter frequencies',
              [(z['top'][32:,:,book,:,site]==k).sum().item() for k in z['letters']])

if __name__=='__main__':
    for size in (256,500):
        rec=load(size)
        for book in (1,0):
            print(size,'book',book)
            report(rec,book)
