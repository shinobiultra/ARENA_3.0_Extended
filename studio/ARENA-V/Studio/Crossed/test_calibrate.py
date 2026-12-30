import unittest
from calibrate import exact
import numpy as np
from fractions import Fraction

class Test(unittest.TestCase):
    def test_exact(self):
        y=np.array([0,0,0,0,1,1,1])
        b=np.array([1,1,1,2,3,4,4])
        w=list(map(Fraction,['1/6','1/6','1/6','1/2','1/2','1/4','1/4']))
        rng=np.random.default_rng(108)
        for _ in range(120):
            z=rng.integers(-2,3,(7,2))
            out=exact(z,y,b)
            rows=[]
            for t in np.arange(-3,4,.5):
                ok=((z-t)*(1-2*y[:,None])>0).all(1)
                a,d=[sum(w[i] for i in np.flatnonzero(ok&(y==s))) for s in (0,1)]
                rows.append(((a+d)/2,min(a,d)))
            p=out['mean'];q=out['min']
            np.testing.assert_allclose((p['mean'],min(p['cat'],p['dog'])),[float(x) for x in max(rows)])
            np.testing.assert_allclose((min(q['cat'],q['dog']),q['mean']),[float(x) for x in max(r[::-1] for r in rows)])

    def test_constant(self):
        z=exact(np.ones((2,2)),np.array([0,1]),np.array([4,7]))
        self.assertEqual(z['min']['t'],0.)
        self.assertEqual(z['min']['mean'],.5)
if __name__=='__main__':unittest.main()
