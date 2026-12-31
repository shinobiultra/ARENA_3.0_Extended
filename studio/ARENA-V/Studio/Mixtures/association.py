"""Cross-system effects, standardized covariance and confirmation on held images."""
from pathlib import Path
import numpy as np
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Transfer'))
from evaluate import load_scores,score,weights,strata
from collect import load,require
from analysis import choices
MODELS=['CLIP','SigLIP']
SITES=['immediate','after_prefix']


def paired(a,b):
    keys=('id','source','breed','label','rank')
    n=len(a['id'])
    for k in keys:require(len(a[k])==len(b[k])==n,'record count')
    for k in keys[:2]:
        require(len(set(a[k]))==len(set(b[k]))==n,'duplicate or missing rows')
    ix={name:i for i,name in enumerate(b['id'])}
    require(set(ix)==set(a['id']),'IDs')
    idx=[ix[i] for i in a['id']]
    for k in keys:np.testing.assert_array_equal(a[k],b[k][idx])
    require(str(a['panel'])==str(b['panel']),'panel mismatch')
    clip=score(a)[0]
    vlm=choices(b)['margin'][idx].mean(2)
    X=clip[:,:,2]-clip[:,:,1]
    Y=vlm[:,2]-vlm[:,1]
    # Check the two score orientations by direct selection, independent of signed contrasts.
    label=a['label'].astype(int)
    i=np.arange(n)
    x=a['logits'].astype(float)
    lm=b['logits'][idx].astype(float)
    for k in range(2):
        for band in [2,1]:
            direct=(x[i,k,band,:,label]-x[i,k,band,:,1-label]).mean(1)
            np.testing.assert_allclose(direct,clip[:,k,band],rtol=0,atol=1e-12)
            direct=0
            for order in range(2):
                correct=label^order
                direct=direct+(lm[i,band,order,k,correct]-lm[i,band,order,k,1-correct])/2
            np.testing.assert_allclose(direct,vlm[:,band,k],rtol=0,atol=1e-12)
    out={k:a[k] for k in keys}
    require(np.isfinite(np.c_[X,Y]).all(),'nonfinite effects')
    return dict(**out,X=X,Y=Y,w=weights(label,a['breed']))


def panel(name):
    return paired(load_scores(name),load(name))


def center(A,g,w):
    out=np.asarray(A,dtype=float).copy()
    for b in np.unique(g):
        ix=g==b
        fixed=(out[ix]==out[ix][0]).all(axis=0)
        out[ix]-=np.average(out[ix],axis=0,weights=w[ix])
        out[ix]=np.where(fixed,0.,out[ix])
    return out


def decompose(A,g,w):
    """Last axis holds two measurements. Supports non-uniform weights within a group."""
    np.testing.assert_allclose(w.sum(),1,rtol=0,atol=1e-12)
    r=center(A,g,w)
    total=A-(w@A)
    cov=lambda x:x.T@(w[:,None]*x)
    T,W,B=cov(total),cov(r),cov(total-r)
    np.testing.assert_allclose(T,W+B,rtol=2e-10,atol=1e-12)
    scale=lambda t:np.sqrt(t[0,0]*t[1,1])
    if scale(T)==0 or scale(W)==0:raise ValueError('Undefined correlation')
    return np.array([T[0,1]/scale(T),W[0,1]/scale(T),B[0,1]/scale(T),W[0,1]/scale(W)])


def resample(A,y,b,reps=20000,seed=271904):
    """Fixed breed counts. Re-estimate within-group and overall centers on each draw."""
    rng=np.random.default_rng(seed)
    sums=np.zeros((reps,5))
    within=np.zeros((reps,3))
    for _,_,ix,v in strata(y,b):
        for start in range(0,reps,1024):
            stop=min(start+1024,reps)
            z=A[rng.choice(ix,size=(stop-start,len(ix)),replace=True)]
            x,q=z[...,0],z[...,1]
            mean=lambda a:a.mean(1)
            u,t=mean(x),mean(q)
            sums[start:stop]+=v*np.stack((u,t,mean(x*x),mean(q*q),mean(x*q)),axis=1)
            x=x-u[:,None]
            q=q-t[:,None]
            within[start:stop]+=v*np.stack((mean(x*x),mean(q*q),mean(x*q)),axis=1)
    u,t,xx,tt,xt=sums.T
    total=np.stack((xx-u*u,tt-t*t,xt-u*t),axis=1)
    def corr(s):
        if (s[:,:2]<=0).any():raise ValueError('Undefined bootstrap correlation')
        return s[:,2]/np.sqrt(s[:,0]*s[:,1])
    return np.stack((corr(total),corr(within)),axis=1)


def decide(limits):
    lo,hi=limits
    return bool(hi[0]<-.50 and lo[1]>-.10 and hi[1]<.10)


def residuals(data):
    g,w=data['breed'],data['w']
    return center(data['X'],g,w),center(data['Y'],g,w),w


def slopes(train):
    x,y,w=residuals(train)
    s=np.sqrt(w)[:,None]
    beta,_,rank,_=np.linalg.lstsq(s*x,s*y,rcond=None)
    require(rank==2,'collinear pilot')
    return beta


def gain(data,beta):
    x,y,w=residuals(data)
    den=w@(y**2)
    if (den<=0).any():raise ValueError('undefined loss reduction')
    return 1-(w@((y-x@beta)**2))/den


def differences(data,beta):
    """Weighted ordered pairs. Diagonal terms vanish. No materialized all-image matrix."""
    y,b=data['label'],data['breed']
    out=np.zeros((2,2))
    E=data['Y']-data['X']@beta
    for _,_,ix,v in strata(y,b):
        for j,z in enumerate([data['Y'],E]):
            d=z[ix,None,:]-z[ix][None,:,:]
            out[j]+=v*np.sum(d*d,axis=(0,1))/(2*len(ix)**2)
    if (out[0]<=0).any():raise ValueError('undefined pair loss reduction')
    return 1-out[1]/out[0]


def report(data,beta,confirm):
    y,b,w=data['label'],data['breed'],data['w']
    print('Images',len(w))
    print('model site grouping · pooled, within contribution, between contribution, residual correlation')
    for j,k in np.ndindex(2,2):
        A=np.c_[data['X'][:,j],data['Y'][:,k]]
        for name,g in [('species',y),('breed',b)]:
            print(MODELS[j],SITES[k],name,*np.round(decompose(A,g,w),7))
        own=[]
        for s in (0,1):
            ix=y==s
            own.append(decompose(A[ix],b[ix],2*w[ix])[[0,3]])
        print('  cat and dog (raw and within breed)',np.round(own,6).tolist())
        deletion=[]
        for group in np.unique(b):
            ix=b!=group
            deletion.append(decompose(A[ix],b[ix],weights(y[ix],b[ix]))[[0,3]])
        print('  leave one breed out (min, max)',np.round([np.min(deletion,0),np.max(deletion,0)],6).tolist())
        if confirm and j==k==0:
            samples=resample(A,y,b)
            limits=np.quantile(samples,[.05,.95],axis=0,method='linear')
            print('  pooled then within-breed fifth and 95th percentiles',limits.tolist())
            print('  conjunction passes',decide(limits))
    imp=gain(data,beta)
    np.testing.assert_allclose(imp,differences(data,beta),atol=1e-12)
    print('MSE reduction fractions by answer site',imp)


if __name__=='__main__':
    pilot=panel('primary')
    beta=slopes(pilot)
    print('Pilot slopes. CLIP then SigLIP rows, immediate then after-prefix columns')
    print(beta)
    print('Discovery')
    report(pilot,beta,False)
    if '--confirm' in sys.argv:
        held=panel('extension')
        for k in ['id','source']:
            require(set(held[k]).isdisjoint(pilot[k]),'panel overlap')
        print('Confirmation')
        report(held,beta,True)
