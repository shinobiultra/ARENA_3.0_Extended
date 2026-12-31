"""NumPy VJP and permutation checks. No import of course model code.
Run with a single BLAS thread. Optional argument points to the Microscope folder.
"""
from pathlib import Path
import itertools, math, sys
import numpy as np

def load(folder):
    if not (folder / 'block.npz').exists():
        raise FileNotFoundError("Prepare the local CLIP weights first. See Studio/Microscope/README.md.")
    with np.load(folder/'block.npz',allow_pickle=False) as b:
        x=b['cut'].astype('d')
        weights={k:b[k].astype('d') for k in b if k.endswith(('_weight','_bias'))}
    with np.load(folder.parent/'Vision/tape.npz',allow_pickle=False) as c:
        txt=c['text'].astype('d')
        scale=float(c['scale'])
        ref=c['logits'].astype('d')
    return x,weights,txt,scale,ref

def weighted(x,s,w):
    return x@w[s+'_weight'].T+w.get(s+'_bias',0)

def normalize(x,s,w):
    centered=x-x.mean(-1,keepdims=True)
    inverse=(1e-5+(centered**2).mean(-1,keepdims=True))**(-.5)
    z=centered*inverse
    def backward(g):
        v=g*w[s+'_weight']
        return inverse*(v-v.mean(-1,keepdims=True)-z*(z*v).mean(-1,keepdims=True))
    return z*w[s+'_weight']+w[s+'_bias'],backward

def prepare(x,w):
    z,back=normalize(x,'pre',w)
    q=weighted(z[:,0],'q',w).reshape(-1,12,64)
    k=weighted(z,'k',w).reshape(-1,50,12,64)
    v=weighted(z,'v',w).reshape(-1,50,12,64)
    return (q,k,v,x[:,0]),back

def score(raw,w,probe=None,back=None):
    q,k,v,r=raw
    logits=np.einsum('ntij,nij->nti',k,q)/8.
    mass=np.exp(logits-logits.max(1,keepdims=True))
    a=mass/mass.sum(1,keepdims=True)
    h=np.einsum('nti,ntij->nij',a,v)
    y=r+weighted(h.reshape(-1,768),'o',w)
    z,back_mid=normalize(y,'mid',w)
    u=weighted(z,'up',w)
    sig=1./(1.+np.exp(-1.702*u))
    t,back_post=normalize(y+weighted(sig*u,'down',w),'post',w)
    c=weighted(t,'project',w)
    length=np.linalg.norm(c,axis=-1,keepdims=True)
    e=c/length
    if probe is None:
        return e
    f=(e*probe).sum(-1)
    if back is None:
        return f
    dt=((probe-e*f[:,None])/length)@w['project_weight']
    dg=back_post(dt)
    du=(dg@w['down_weight'])*(sig+1.702*u*sig*(1.-sig))
    dy=dg+back_mid(du@w['up_weight'])
    dh=(dy@w['o_weight']).reshape(-1,12,64)
    dv=a[...,None]*dh[:,None]
    dlogit=(dv*(v-h[:,None])).sum(-1)
    dq=np.einsum('nti,ntij->nij',dlogit,k)/8.
    dk=dlogit[...,None]*q[:,None]/8.
    dz=dv.reshape(-1,50,768)@w['v_weight']+dk.reshape(-1,50,768)@w['k_weight']
    dz[:,0]+=dq.reshape(-1,768)@w['q_weight']
    dx=back(dz)
    dx[:,0]+=dy
    return f,dx

def exact(raw_a,raw_b,w,p,selection):
    scores=[]
    for mask in selection:
        q,k,v,r=raw_a
        k=k.copy()
        v=v.copy()
        if 0 in mask:
            q,r=raw_b[0],raw_b[3]
        k[:,mask]=raw_b[1][:,mask]
        v[:,mask]=raw_b[2][:,mask]
        scores.append(score((q,k,v,r),w,p))
    return np.stack(scores,axis=1)

def path(x,d,w,p,n):
    # Independent quadrature via the symmetric tridiagonal Jacobi matrix.
    j=np.arange(1,n)
    link=j/np.sqrt(4*j*j-1.)
    alpha,V=np.linalg.eigh(np.diag(link,1)+np.diag(link,-1))
    out=np.zeros(d.shape[:2])
    for a,wt in zip((alpha+1)/2,V[0]**2,strict=True):
        raw,back=prepare(x+a*d,w)
        _,g=score(raw,w,p,back)
        out+=wt*(g*d).sum(-1)
    return out

def shapley(g):
    # All 7! joining orders, where no player moves twice.
    phi=np.zeros((g.shape[0],7))
    for perm in itertools.permutations(range(7)):
        i=0
        for bit in perm:
            end=i|(1<<bit)
            phi[:,bit]+=g[:,end]-g[:,i]
            i=end
    return phi/math.factorial(7)

def check(a,b,tol=1.e-7):
    np.testing.assert_allclose(a,b,rtol=0.,atol=tol)

def audit(folder):
    xx,w,txt,scale,ref=load(folder)
    probe=np.stack([scale*(txt[:,i]-txt[:,(i+1)%8]).mean(0) for i in range(8)])
    total=[]
    for x0,r in zip(xx,ref,strict=True):
        raw,_=prepare(x0,w)
        features=score(raw,w)
        scores=np.einsum('bd,kcd->bkc',features,txt)*scale
        total.append(abs(scores-r).max())
        check(scores,r,2.e-5)
    print('Maximum full-model logit residual',max(total),flush=True)
    y,x=xx[:2]
    base,back=prepare(x,w)
    target=prepare(y,w)[0]
    f,grad=score(base,w,probe,back)
    d=y-x
    local=(d*grad).sum(-1)
    direct=exact(base,target,w,probe,[[j] for j in range(50)])-f[:,None]
    full=score(target,w,probe)-f
    # Compare analytical derivative with a centered difference for an arbitrary direction.
    step=1.e-5
    delta=d*np.random.default_rng(42).standard_normal(d.shape[:2])[...,None]
    pert=lambda t:score(prepare(x+t*delta,w)[0],w,probe)
    check((pert(step)-pert(-step))/(2*step),(grad*delta).sum((1,2)))
    exacts=abs(direct)>.25
    signs=(direct*local<=0)&exacts
    assert (exacts.sum(),signs.sum())==(29,1)
    check(np.argwhere(signs),[[6,0]],tol=0.)
    check([local[6,0],direct[6,0]],[-.128932578478,.276123369243])
    check(abs(local-direct).mean(),.104786,tol=5.e-7)
    check(abs(local-direct).max(),6.290022,tol=5.e-7)
    assert (abs(local).argmax(-1)==abs(direct).argmax(-1)).sum()==7
    check(abs(full-direct.sum(-1)).mean()/50,.03974719940590235)
    print('Checked 400 edits, analytical gradients, rank and absolute errors.',flush=True)
    g=exact(base,target,w,probe,[[j+36 for j in range(7) if i&(1<<j)] for i in range(128)])
    phi=shapley(g)
    check(phi.sum(-1),g[:,-1]-g[:,0],1.e-11)
    check(phi[7,3],4.9034133)
    print('Checked 1,024 scores and 5,040 joining orders.',flush=True)
    d7=np.zeros_like(d)
    d7[:,36:43]=d[:,36:43]
    for key,move,goal in [('band',d7,g[:,-1]-g[:,0]),('all',d,full)]:
        previous=None
        for n in (16,32,64):
            ig=path(x,move,w,probe,n)
            c=abs(ig.sum(-1)-goal).max()
            diff=None if previous is None else abs(ig-previous).max()
            print(key,'n',n,'maximum sum defect',c,'maximum coordinate change',diff,flush=True)
            if n==64:
                assert diff<1.e-7 and c<1.e-10
            previous=ig
        if key=='band':
            ig=ig[:,36:43]
            check(abs(ig-phi).mean(),.042366110409492064)
            check(abs(ig-phi).max(),.3694823198235495)
            assert np.all(ig*phi>0)
            assert np.all(abs(ig).argmax(-1)==abs(phi).argmax(-1))
        else:
            check(abs(ig-direct).mean(),.055830,tol=5.e-7)
            check(abs(ig-direct).max(),2.780330,tol=5.e-7)
            check([ig[7,38],direct[7,38]],[5.1225966,2.3422665])
            assert np.all(abs(ig).argmax(-1)==abs(direct).argmax(-1))
    print('Independent checks passed.')

if __name__=='__main__':
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
