"""Elementary controls including an aggregate association made only of breed differences."""
from evaluate import score,effects
import numpy as np
import unittest

class Tests(unittest.TestCase):
    def test_strict(self):
        z=np.zeros((4,2,3,2,2),float)
        z[...,0]=1
        z[:,:,1,:,0]=-1
        z[0,0,2,0,0]=-1  # mean margin zero
        z[1,1,1,0,0]=1   # mean margin zero
        z[2]*=-1
        m,f,y=score(dict(logits=z,label=np.array([0,0,1,1])))
        np.testing.assert_equal(f,[[False,True],[True,False],[True,True],[False,False]])
        np.testing.assert_equal(y,[False,False,True,False])
        np.testing.assert_equal(m[2,0],[1,-1,1])
    def test_composition(self):
        f=np.array([[1,1]]*2+[[0,0]]*6,bool)
        r=effects(f,np.array([0,0,1,1,1,1,1,1]),np.array([1,1,2,2,2,2,2,2]))
        self.assertAlmostEqual(r['joint'],.5)
        self.assertAlmostEqual(r['pooled_cov'],.25)
        self.assertEqual(r['within_breed_cov'],0)
    def test_conditional(self):
        f=np.array([[1,1],[0,0],[1,0],[0,1]],bool)
        r=effects(f,np.array([0,0,1,1]),np.array([1,1,2,2]))
        self.assertEqual(r['joint'],.25)
        self.assertEqual(r['within_breed_cov'],0)
if __name__=='__main__':unittest.main()
