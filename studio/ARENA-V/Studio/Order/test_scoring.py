from scoring import decompose,hybrid,change
import numpy as np
import unittest

class Tests(unittest.TestCase):
    def test_exact_grid(self):
        # Exhaust the two orders on a tied and signed integer grid with both truths.
        rows=np.array([(a,b,c) for a in range(-4,5) for b in range(-4,5) for c in [0,1]])
        z=np.zeros((len(rows),1,2,2,2))
        z[:,0,:,:,0]=rows[:,:2,None]
        t=decompose(z,rows[:,2])
        expect=[(a>0>b if c==0 else b>0>a) for a,b,c in rows]
        np.testing.assert_equal(t['good'][:,0,0],expect)
        self.assertTrue((change(t)==0).all())
    def test_interaction(self):
        # Sign comparison is a threshold, so two changes can be redundant.
        L=np.array([[4,0],[4,2]])
        S=np.array([[1,5],[1,3]])
        h=hybrid(L,S)
        np.testing.assert_equal(h['interaction'],[-1,1])
        np.testing.assert_equal(h['full'],[1,1])
    def test_mismatch_without_vision(self):
        z=np.zeros((2,1,2,2,2))
        z[:,:,:,0,0]=1
        z[:,:,:,1,1]=1
        t=decompose(z,np.arange(2))
        self.assertFalse(t['good'].any())
        self.assertTrue(t['bad'].all())
if __name__=='__main__':unittest.main()
