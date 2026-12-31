import unittest
from thresholds import sweep
import numpy as np

class Test(unittest.TestCase):
    def test_ties(self):
        y=np.array([0,1])
        for pair in [[1,1],[1,3],[8,3]]:
            x,z=np.array([8,-1]),np.array(pair)
            best,lo,hi=sweep(x,z,y,np.array([.5,.5]))
            self.assertAlmostEqual(best,1. if pair[0]==8 else .5)
            self.assertLess(lo,hi)

    def test_brute(self):
        rng=np.random.default_rng(8149)
        for _ in range(100):
            x=rng.integers(-5,6,(19,2));y=rng.integers(2,size=19)
            w=rng.dirichlet(np.ones(len(y)))
            best,lo,hi=sweep(*x.T,y,w)
            thresholds=np.arange(-6,6.1,.5)
            brute=(((x[:,:,None]-thresholds)*(1-2*y[:,None,None]))>0).all(1)
            self.assertAlmostEqual(best,max(w@brute),places=11)
            self.assertLess(lo,hi)

if __name__=='__main__':unittest.main()
