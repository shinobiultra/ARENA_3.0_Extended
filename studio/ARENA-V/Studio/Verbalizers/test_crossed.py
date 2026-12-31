"""Offline checks for crossed.py. No upstream files or network required."""
from itertools import product
import os
import unittest

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import crossed as c


class Crossed(unittest.TestCase):
    def test_alignment_and_bad_keys(self):
        tiny = c.align(["b|1","a|1","a|0","b|0"])
        np.testing.assert_array_equal(tiny, [[2,1],[3,0]])
        for keys in ([], ["a|"], ["a|0","b|1"], ["a|1","a|1"], ["bad"]):
            with self.assertRaises(ValueError):
                c.align(keys)
        with np.load(c.HERE / "grid.npz", allow_pickle=False) as f:
            self.assertEqual(set(f.files),set(c.SHAPES))
            for lane in c.SHAPES:
                original = f[lane]
                c.verify_grid(lane,original)
                # Same offsets and row sets, mismatched columns.
                original[0] = original[0,::-1]
                with self.assertRaisesRegex(ValueError,"Alignment"):
                    c.verify_grid(lane,original)
                original[0,0] = original[0,1]
                with self.assertRaisesRegex(ValueError,"each original"):
                    c.verify_grid(lane,original)

    def test_direct_repeat(self):
        rng = np.random.default_rng(127)
        with np.load(c.HERE / "grid.npz", allow_pickle=False) as f:
            for lane,(g,h) in c.SHAPES.items():
                z,point,_ = c.endpoints(lane,f[lane])
                natural = c.contrast(z,np.ones((1,g)),np.ones((1,h)))
                np.testing.assert_allclose(natural,point,rtol=0,atol=2e-15)
                for _ in range(12):
                    rows = rng.integers(g,size=g)
                    cols = rng.integers(h,size=h)
                    literal = z[:,:,rows,:][:,:,:,cols]
                    if lane == "taboo":
                        score = np.nanmean(literal,axis=(2,3))
                    else:
                        score = literal.mean(axis=3).mean(axis=2)
                    actual = c.contrast(z,np.bincount(rows,minlength=g)[None],
                                        np.bincount(cols,minlength=h)[None])
                    np.testing.assert_allclose(actual,np.diff(score.mean(1)),rtol=0,atol=2e-15)

    def test_exact_conditional_variance(self):
        # Exhaust all 2^2 × 3^3 equally likely ordered draws.
        d = np.array([[.4,.2,.3],[.1,.8,.2]])
        v = c.components(d)
        for r,q in ((True,False),(False,True),(True,True)):
            rows = list(product(range(2),repeat=2)) if r else [(0,1)]
            cols = list(product(range(3),repeat=3)) if q else [(0,1,2)]
            means = [d[np.ix_(i,j)].mean() for i,j in product(rows,cols)]
            self.assertAlmostEqual(np.var(means),r*v[0]+q*v[1]+(r and q)*v[2])
        aligned = np.array([[1.,-1.],[1.,-1.]])
        crossed = aligned.copy()
        crossed[1] = aligned[1,::-1]
        np.testing.assert_allclose(c.components(aligned),[0,.5,0])
        np.testing.assert_allclose(c.components(crossed),[0,0,.25])
        with self.assertRaises(ValueError):
            c.components(np.array([[np.nan]]))

    def test_independent_noise_inflation(self):
        # A quadratic form's expectation on unit-covariance noise equals its
        # trace. Sum the response to each coordinate basis vector exactly.
        for g,h in ((2,3),(20,5)):
            basis = np.eye(g*h).reshape(-1,g,h)
            expected = sum(c.components(d) for d in basis)
            ratio = expected * (g*h)
            np.testing.assert_allclose(ratio,[1-1/g,1-1/h,(1-1/g)*(1-1/h)])

    def test_missing_and_shared_weights(self):
        a = np.array([[[1.,0.],[0.,np.nan]]])
        z = np.stack((a,a))
        good = np.array([[1,1.]])
        empty = np.array([[0,2.]])
        np.testing.assert_array_equal(c.contrast(z,good,good),[0])
        with self.assertRaisesRegex(ValueError,"no usable item"):
            c.contrast(z,empty,empty)
        z = np.nan_to_num(z)
        np.testing.assert_array_equal(c.simulate(z,True,True,draws=203),np.zeros(203))

    def test_published_example(self):
        # Exact Monte Carlo regression below targets the pinned Studio NumPy.
        expected = {
            "taboo": [[.0284723,.0568567],[.0351762,.0498815],[.0263872,.0603996]],
            "steer": [[.0241075,.0424181],[.0261785,.0402863],[.0216049,.0457488]],
        }
        with np.load(c.HERE / "grid.npz",allow_pickle=False) as f:
            for lane,targets in expected.items():
                z,_,_ = c.endpoints(lane,f[lane])
                modes = [(True,False),(False,True),(True,True)]
                for mode,target in zip(modes,targets,strict=True):
                    sample = c.simulate(z,*mode)
                    limits = np.percentile(sample,[2.5,97.5])
                    np.testing.assert_allclose(limits,target,rtol=0,atol=5.1e-8)
                if lane == "steer":
                    exact = c.components((z[1]-z[0]).mean(0)).sum()
                    self.assertLess(abs(sample.var()/exact-1),.05)


if __name__ == "__main__":
    unittest.main()
