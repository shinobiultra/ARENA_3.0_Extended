"""Generate or replay uncentered 512x512 second moments for the optional exercise."""
from pathlib import Path
import numpy as np
from pack import load
from scoring import weights
from freeze import sha, read, HERE, READERS
import argparse

VECTOR_SHA='2f048d17d17cfa112b9b571b860fca3e66356fbcecb2294da84151be27eddfe3'
RANKS=np.array([1,2,4,8,16,32,64,128,256,512])

def moments(motion,w):
    n=len(motion)
    assert motion.shape==(n,8,512)
    mean=(motion.reshape(n,-1).T@w).reshape(8,512)
    z=(motion*np.sqrt(w[:,None,None]/8)).reshape(-1,512)
    return z.T@z,mean

def energy(V,S):
    return np.einsum('...j,...j->...',V@S,V)

def projection(S,T,v,ranks):
    vals,Q=np.linalg.eigh(S)
    Q=Q[:,::-1]
    assert vals.min()>=-1.e-12
    baseline=energy(v,T)
    assert (baseline>0).all()
    result=[]
    for r in ranks:
        basis=Q[:,:r]
        used=np.sum(basis*(T@basis))/np.trace(T)
        residual=v-(v@basis)@basis.T
        R=1-energy(residual,T)/baseline
        result.append([used,*R])
    return np.asarray(result),Q

def calculate(a):
    s,t,m,n=(a[k] for k in ('fit','held','mean_fit','mean_held'))
    u=read()['v']
    v2=np.sum(u*u,axis=1)
    error=energy(u,t)
    bound=np.trace(t)*v2
    table,Q=projection(s,t,u,RANKS)
    mm=m@u.T
    nn=n@u.T
    skill=(2*mm*nn-mm*mm).mean(0)/error
    whole=np.sum(2*m*n-m*m)/(8*np.trace(t))
    return dict(RMS=np.sqrt(error),RMS_bound=np.sqrt(bound),RMS_isotropic=np.sqrt(bound/512),
                means=np.r_[whole,skill],table=table),Q

def record(file,out):
    assert sha(file)==VECTOR_SHA
    p=load(extra=file)
    with np.load(file,allow_pickle=False) as t:
        x=t['features'].astype(float)
    x/=np.linalg.norm(x,axis=2,keepdims=True)
    j=np.array([2,3,6,7,10,11,14,15])
    D=x[:,j+2]-x[:,j]
    f=read()
    raw=D@f['v'].T
    np.testing.assert_allclose(raw,p['scores'][:,j+2]-p['scores'][:,j],atol=2e-10,rtol=0.)
    a=dict(source_sha=np.array(VECTOR_SHA))
    for k,index in [('fit',p['rank']<32),('held',p['rank']>=32)]:
        w=weights(p['breed'][index],p['y'][index])
        assert index.sum()==1184
        a[k],a['mean_'+k]=moments(D[index],w)
    results,Q=calculate(a)
    # Verify both diagnostics point by point, using no moment expansions.
    z=D[index]
    s=raw[index]
    def direct(recovered):
        ftr=1-(w@np.square(z-recovered).sum((1,2)))/(w@np.square(z).sum((1,2)))
        pr=recovered@f['v'].T
        return np.r_[ftr,1-(w@np.square(s-pr).sum(1))/(w@np.square(s).sum(1))]
    np.testing.assert_allclose(direct(a['mean_fit']),results['means'],atol=1.e-11,rtol=0.)
    for r,row in zip(RANKS,results['table']):
        basis=Q[:,:r]
        approx=(z.reshape(-1,512)@basis@basis.T).reshape(z.shape)
        np.testing.assert_allclose(direct(approx),row,atol=1.e-11,rtol=0.)
    with out.open('xb') as f:np.savez_compressed(f,**a)

def get(file=HERE/'moments.npz'):
    with np.load(file,allow_pickle=False) as data:a=dict(data)
    assert a['source_sha']==VECTOR_SHA
    for part in ('fit','held'):
        S=a[part]
        m=a['mean_'+part]
        assert S.shape==(512,512) and m.shape==(8,512) and np.isfinite(S).all()
        np.testing.assert_allclose(S,S.T,atol=1.e-13)
        assert np.linalg.eigvalsh(S-m.T@m/8).min()>-1.e-12
    return a

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--vectors',type=Path,help='Recompute from the optional exact vector file')
    p.add_argument('--file',type=Path,default=HERE/'moments.npz')
    opt=p.parse_args()
    if opt.vectors:record(opt.vectors,opt.file)
    result,Q=calculate(get(opt.file))
    np.set_printoptions(precision=7,suppress=True,linewidth=120)
    print('readers',*READERS)
    for k in ['RMS','RMS_bound','RMS_isotropic']:print(k,result[k])
    print('means, vectors then four readers',result['means'])
    print('rank, vectors then four readers')
    print(np.column_stack([RANKS,result['table']]))
