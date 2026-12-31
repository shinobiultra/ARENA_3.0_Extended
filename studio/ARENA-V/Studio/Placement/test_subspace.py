"""Audit the motion reconstruction with saved moments and scores, no separate vectors needed."""
from subspace import get,calculate,load,read,RANKS
import numpy as np
from scoring import weights

def audit():
    p=load()
    v=read()['v']
    a=get()
    result,_=calculate(a)
    k=np.array([2,3,6,7,10,11,14,15])
    z=p['scores'][:,k+2]-p['scores'][:,k]
    dist=2.-2.*p['gram'][:,k,k+2]
    near=lambda x,y:np.testing.assert_allclose(x,y,atol=2.e-11,rtol=0.)
    for part,mask in [('fit',p['rank']<32),('held',p['rank']>=32)]:
        w=weights(p['breed'][mask],p['y'][mask])
        y=z[mask]
        assert len(y)==1184
        S=a[part]
        near(np.trace(S),w@dist[mask].mean(1))
        near(a['mean_'+part]@v.T,np.einsum('i,ijk->jk',w,y))
        near(v@S@v.T,np.einsum('i,ijk,ijl->kl',w/8,y,y))
    near(result['RMS']**2,w@(y**2).mean(1))
    mean=a['mean_fit']@v.T
    near(result['means'][1:],1-(w@((y-mean)**2).mean(1))/(w@(y**2).mean(1)))
    # SVD of PSD S must give the same leading subspaces as the symmetric solve.
    U,_,_=np.linalg.svd(a['fit'])
    T=a['held']
    def recover(P):
        error=(np.eye(512)-P)@T@(np.eye(512)-P)
        return np.r_[1-np.trace(error)/np.trace(T),1-np.diag(v@error@v.T)/np.diag(v@T@v.T)]
    for r,row in zip(RANKS,result['table']):
        near(recover(U[:,:r]@U[:,:r].T),row)
    V,sv,_=np.linalg.svd(v.T,full_matrices=False)
    assert np.min(sv)>1e-6
    value=recover(V@V.T)
    near(value[1:],np.ones(4))
    print('Post hoc four-reader span, movement energy and four score recoveries')
    print(value)
    print('Two halves, ten subspace ranks, four readers. All checks passed.')

if __name__=='__main__':audit()
