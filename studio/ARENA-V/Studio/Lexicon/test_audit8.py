import unittest
from audit8 import *

class Test(unittest.TestCase):
    def test_assignment(self):
        p=np.repeat(np.array(pairs()),8,axis=0)
        A=incidence(p)
        np.testing.assert_equal(A.T@A,8*(8*np.eye(8)-np.ones((8,8))))
        r=np.tile(np.arange(4),56)
        rng=np.random.default_rng(42)
        X=A@rng.normal(size=(8,10))
        z=predictions(X,p,r)
        for k in ['word','omitted','pair']:
            np.testing.assert_allclose(z[k],X[r>=2],atol=1e-11)
        # A perturbation restricted to one pair at training cannot affect
        # that pair's omitted prediction, even when it changes the full fit.
        Y=X.copy();Y[:2]+=100
        Y[r>=2]+=500
        zz=predictions(Y,p,r)
        np.testing.assert_array_equal(zz['omitted'][:4],z['omitted'][:4])
        self.assertTrue(np.all(zz['word'][:4]>z['word'][:4]))
        with self.assertRaises(ValueError):fit(A[:8],X[:8])
    def test_gate(self):
        v=np.arange(16)
        a,b,c,d=((v[:,None]>>np.arange(4))&1).T
        x=6*a+2*b+2*c-30*a*b-30*a*c+60*a*b*c
        y=np.stack([x,6*a+4*b,5*a+5*b,a])
        z=inspect(y,9)
        np.testing.assert_equal(z['endpoints'],[1,1,0,0])
        np.testing.assert_equal(z['all'],[0,1,0,0])
        np.testing.assert_equal(z['failed'],[2,0,4,0])
        np.testing.assert_equal(z['certain'],[0,1,0,0])
        np.testing.assert_equal(z['possible'],[0,1,1,1])
    def test_rank(self):
        z=np.zeros((16,8))
        r=np.repeat([0,2],8)
        z[:8,0]=1;z[8:,1]=1
        e=energy(z,r)
        self.assertAlmostEqual(e[0],0)
        self.assertAlmostEqual(e[3],1)
        x=np.tile(np.eye(8),(2,1))
        np.testing.assert_allclose(energy(x,r),[.125,.25,.875,.125])
    def test_smoke(self):
        d=read('practice')
        q=inspect(d['scores'])
        for i in range(2):
            for j in range(2):
                v=d['scores'][i,j].astype(float)
                ref=[v[k|G]-v[k] for k in range(8192) if k&G==0]
                self.assertEqual(len(ref),2048)
                self.assertEqual(q['minimum'][i,j],min(ref)-(v[-1]-v[0])/2)
if __name__=='__main__':unittest.main()
