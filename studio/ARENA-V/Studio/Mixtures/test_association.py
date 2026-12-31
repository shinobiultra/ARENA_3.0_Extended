import unittest
import numpy as np
from association import paired,load,load_scores,weights,decompose,resample,decide,gain,differences,slopes,center

class Cases(unittest.TestCase):
    def setUp(self):
        self.b=np.repeat([1,2,3,4,5],[6,9,7,5,8])
        self.y=(self.b>=3).astype(int)
        self.w=weights(self.y,self.b)
        self.z=np.random.default_rng(42).standard_normal((len(self.b),4))
        self.rows=dict(breed=self.b,label=self.y,w=self.w,X=self.z[:,:2],Y=self.z[:,2:])

    def test_cov(self):
        a,b,w=self.z[:,:2],self.b,self.w
        x=decompose(a,b,w)
        cov=np.cov(a.T,ddof=0,aweights=w)
        self.assertAlmostEqual(x[0],x[1]+x[2])
        self.assertAlmostEqual(x[0],cov[0,1]/np.sqrt(cov[0,0]*cov[1,1]))
        r=center(a,b,w)
        centers=center(a,b,w)
        for k in np.unique(b):np.testing.assert_allclose(centers[b==k].mean(0),0,atol=1e-12)
        self.assertAlmostEqual(decompose(a+np.c_[self.b,-self.b],b,w)[-1],x[-1])
        self.assertAlmostEqual(decompose(r,b,w)[0],x[-1])

    def test_constant(self):
        fixed=np.array([[7.,0.],[7.,1.],[11.,2.],[11.,10.]])
        with self.assertRaises(ValueError):
            decompose(fixed,np.array([1,1,2,2]),np.array([.1,.2,.3,.4]))
        for metric in (gain,differences):
            with self.assertRaises(ValueError):
                metric(dict(self.rows,Y=np.c_[self.b,self.z[:,2]]),np.eye(2))
    def test_bootstrap(self):
        a,b,w=self.z[:,:2],self.b,self.w
        rng=np.random.default_rng(271904)
        indices=np.empty((18,len(b)),int)
        for g in np.unique(b):
            ix=np.flatnonzero(b==g)
            indices[:,ix]=rng.choice(ix,size=(len(indices),len(ix)),replace=True)
        slow=np.array([decompose(a[row],b,w)[[0,-1]] for row in indices])
        np.testing.assert_allclose(slow,resample(a,self.y,b,reps=18),atol=1e-12)

    def test_pair_identity(self):
        beta=slopes(self.rows)
        for coefs in (beta,np.zeros_like(beta),-10*beta):
            np.testing.assert_allclose(gain(self.rows,coefs),differences(self.rows,coefs),atol=1e-12)
        self.assertTrue((gain(self.rows,-10*beta)<0).all())

    def test_boundaries(self):
        self.assertTrue(decide([[-.7,-.09],[-.51,.09]]))
        for lo,hi,neg in ((-.10,.09,-.51),(-.09,.10,-.51),(-.09,.09,-.50)):
            self.assertFalse(decide([[-.7,lo],[neg,hi]]))

    def test_join(self):
        x=load_scores('primary')
        y=load('primary')
        a=paired(x,y)
        for k in ('id','source','rank','breed','label','logits','mass','top'):
            y[k]=y[k][::-1]
        z=paired(x,y)
        np.testing.assert_array_equal(z['Y'],a['Y'])
        extra={k:np.concatenate([v,v[-1:]]) if k in ('id','source','rank','breed','label','logits','mass','top') else v for k,v in y.items()}
        with self.assertRaises((ValueError,AssertionError)):paired(x,extra)
        y['source'][0]=y['source'][1]
        with self.assertRaises((ValueError,AssertionError)):paired(x,y)

if __name__=='__main__':unittest.main()
