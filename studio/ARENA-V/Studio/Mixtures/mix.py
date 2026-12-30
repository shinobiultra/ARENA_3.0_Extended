"""Exploratory species reweighting on a fixed set of score pairs."""
import numpy as np
from association import panel, decompose

def law(a):
    rows=np.column_stack([a['X'][:,0],a['Y']])
    mean=[]
    cov=[]
    for group in (0,1):
        keep=a['label']==group
        z=rows[keep]
        w=a['w'][keep]*2.
        assert np.isclose(w.sum(),1.)
        m=w@z
        mean.append(m)
        cov.append((z-m).T@((z-m)*w[:,None]))
    diff=mean[0]-mean[1]
    across=np.outer(diff,diff)
    coeff=np.stack([cov[1],cov[0]-cov[1]+across,-across])
    return rows,np.array(mean),np.array(cov),coeff

def mix(coeff,p):
    C=coeff[0]+p*coeff[1]+p*p*coeff[2]
    return C[0,1:]/np.sqrt(C[0,0]*C.diagonal()[1:])

def turns(coeff):
    roots=np.polynomial.polynomial.polyroots(coeff[:,0,1])
    assert np.isreal(roots).all()
    return roots[(roots>0)&(roots<1)]

def test_mix():
    for name in ('primary','extension'):
        a=panel(name)
        z,mu,cov,coef=law(a)
        roots=turns(coef)
        for p in (0.,*roots,.03,.20,.5,.75,.98,1.):
            w=a['w']*np.where(a['label']==0,2*p,2*(1-p))
            t=w>0
            direct=[decompose(z[t][:,[0,j]],a['label'][t],w[t])[0] for j in (1,2)]
            np.testing.assert_allclose(direct,mix(coef,p),atol=2.e-12)
        np.testing.assert_allclose([mix(coef,u)[0] for u in roots],0.,atol=2.e-12)
        if name=="extension":assert len(roots)==2 and np.min(cov[:,0,2])>0 and -coef[2,0,2]>0
        print(name,'means, CLIP and immediate and after-prefix losses, cats then dogs',mu)
        print('immediate covariance coefficients, ascending',coef[:,0,1])
        print('later covariance coefficients, ascending',coef[:,0,2])
        print('immediate roots in cat share',roots)
        for p in (0,.01,.5,.99,1):print(p,mix(coef,p))

if __name__=='__main__':test_mix()
