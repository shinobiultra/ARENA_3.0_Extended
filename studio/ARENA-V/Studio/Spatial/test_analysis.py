import unittest
from itertools import product
import numpy as np
from analysis import decompose,contextual,gates,N
from scenes import descriptions,draw,SMOKE,alpha

class Checks(unittest.TestCase):
    def test_draw(self):
        for seed in [SMOKE,70,83,16628]:
            row,x,e=draw(seed)
            self.assertEqual(len(row),6)
            self.assertEqual(e.shape,(4,32,32))
            counts=lambda t:np.unique(t.reshape(-1,3),axis=0,return_counts=True)
            a,b=counts(x[0])
            c,d=counts(x[1])
            np.testing.assert_array_equal((a==c).all(),True)
            np.testing.assert_array_equal(b,d)
            self.assertEqual(len(a),3)
            self.assertEqual(len(counts(x[2])[0]),2)
            self.assertEqual(len(counts(x[3])[0]),2)
        self.assertTrue(np.all(np.diff(alpha())<0))
        prompts=descriptions()
        self.assertEqual(len(set(prompts)),6)
        self.assertTrue(prompts[1].startswith('a red circle on the right'))
        self.assertTrue(prompts[3].startswith('a blue circle on the right'))

    def test_first_mention(self):
        a=np.array([1,-1])
        y,m,d=np.meshgrid(a,a,a,indexing='ij')
        for s,b,h in [(y*m,0,2),(y*m*d,2,0),(d+y+m,0,0),(5*y*m+2*y*m*d,4,10)]:
            measures=decompose(s[None])
            self.assertEqual(measures['B'][0],b)
            self.assertEqual(measures['H'][0],h)
        results=decompose((y*m)[None])
        np.testing.assert_array_equal(results['pair'][0],[True,False])

    def test_nonadditive(self):
        a=np.array([1,-1])
        y,m,l,r=np.meshgrid(a,a,a,a,indexing='ij')
        result=contextual((y*m*(l+2*r-4*l*r))[None])
        self.assertEqual(result['literal'][0],2)
        self.assertEqual(result['rest'][0],4)
        self.assertEqual(result['absI'][0],16)
        self.assertEqual(result['Lfirst'][0],10)
        self.assertEqual(result['Llast'][0],-6)

    def test_random(self):
        g=np.random.default_rng(42).standard_normal((12,2,2,2,2))
        s=np.diagonal(g,axis1=-2,axis2=-1)
        result=contextual(g)
        n=decompose(s)
        sign=[1.,-1.]
        for i in range(len(g)):
            L,R,B,H=0,0,0,0
            for y,m,l,r in product(range(2),repeat=4):
                z=sign[y]*sign[m]*g[i,y,m,l,r]
                L+=z*sign[l]/8
                R+=z*sign[r]/8
                if l==r:
                    B+=z*sign[l]/4
                    H+=z/4
            np.testing.assert_allclose([L,R,B,H],[result['literal'][i],result['rest'][i],n['B'][i],n['H'][i]],atol=1e-14)
            self.assertAlmostEqual(B,L+R)

    def test_decision(self):
        for k in (0,39,40,64):
            self.assertEqual(gates((np.arange(N)<k).astype(float))[1]<.05,k>=40)
            self.assertEqual(gates((np.arange(N)<k).astype(float))[2]>.5,k>=40)

if __name__=='__main__':unittest.main()
