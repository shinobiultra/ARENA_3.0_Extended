"""Small independent checks on synthetic examples and saved measurements."""
import csv, unittest
import numpy as np
from panel import HERE, panel, standardize, PINS, balance, allocation
from scorecards import constrained, expand, rank, load, split, measure, report

class Test(unittest.TestCase):
    def test_graph(self):
        y = np.array([0,0,1,1,1,1])
        b = np.array([2,2,3,3,3,1])
        np.testing.assert_allclose(balance(y,b),[1/2/2,1/2/2,1/12,1/12,1/12,1/4])
        with self.assertRaises(ValueError):
            allocation(np.array(['a']*60), np.zeros(60))

    def test_expansion(self):
        idx = np.array([[1,0],[0,2]])
        val = np.array([[3.,2.],[1,8]])
        np.testing.assert_equal(expand(idx,val,3),[[2,3,0],[1,0,8]])
        for malformed in [idx-1,idx+1,np.zeros_like(idx)]:
            with self.assertRaises(ValueError):
                expand(malformed,val,3)
        with self.assertRaises(ValueError): expand(idx,-val,3)

    def test_order(self):
        # The largest absolute feature opposes the change. Break a tie by column.
        z = np.zeros((2,4,4))
        z[:,1] = [[2,2,1,5],[0,0,3,3]]
        idx,q = rank(z,np.array([1.,1.,-5.,1.]),np.array([.5,.5]))
        np.testing.assert_equal(idx,[3,0,1,2])
        np.testing.assert_equal(q,[1.,1.,-10.,4.])

    def test_geometry(self):
        rng=np.random.default_rng(42)
        for _ in range(50):
            w,v,z=rng.normal(size=(3,9))
            u=constrained(w,v,z)
            # Direct constrained symmetric eigensolve.
            Q=np.linalg.qr(z[:,None],mode='complete')[0][:,1:]
            A=(np.outer(w,v)+np.outer(v,w))/2
            val=np.linalg.eigvalsh(Q.T@A@Q).max()
            np.testing.assert_allclose(u@z,0,atol=1e-10)
            np.testing.assert_allclose(u@A@u,val)
            self.assertAlmostEqual(u@u,1.)

    def test_sign(self):
        # A single coordinate drops the entire blank gap, reproduces both signs
        # and explains just one tenth of the physical word displacement.
        x = np.array([[[1,0],[1,3],[-1,-3],[0,0]],
                      [[-1,0],[1,3],[-1,-3],[0,0]]],float)
        p = dict(x=x, y=np.array([0,1]), breed=np.array([1,2]),
                 w=np.array([1.,0.]), part=np.ones(2))
        t=split(p,1)
        z=x[:,:,:1]
        a=measure(t,t,z,z,np.ones(1),np.array([[1.,0.]]))
        self.assertAlmostEqual(a['Q'],1.)
        self.assertAlmostEqual(a['both'],1.)
        self.assertAlmostEqual(a['U'],1.)
        self.assertAlmostEqual(a['blank_accuracy'],0.)
        self.assertAlmostEqual(a['vector_E'],.1)

    def test_archive(self):
        p=panel()
        mean,scale=standardize(p)
        te=split(p,2)
        d=load(8,11)
        # Reconstruct the full residual from stored coefficients and all atoms.
        # The code reflects FP32 TopK ordering, including ties.
        z=expand(d['index'][444:],d['value'][444:])
        atoms=d['decoder'].astype(float)*scale
        residual=te['x']-mean-z@atoms
        np.testing.assert_allclose(np.sum(residual**2,axis=2),d['cost'][444:],atol=1e-10)
        np.testing.assert_allclose(residual@p['w'],d['residual_score'][444:],atol=1e-10)
        np.testing.assert_allclose(atoms@p['w'],d['projection'],atol=1e-10)
        # Test that assignment survives shuffling the input archive.
        idx=np.random.default_rng(7).permutation(len(p['part']))
        np.testing.assert_array_equal(allocation(p['source'][idx],p['breed'][idx]),p['part'][idx])

    def test_tables(self):
        fitted,controls=report()
        for name,rows in [('fits',fitted),('controls',controls)]:
            with (HERE/(name+'.csv')).open(encoding='utf-8') as f:
                saved=list(csv.DictReader(f))
            for row,a in zip(saved,rows,strict=True):
                self.assertEqual(set(row),set(a))
                for key,val in a.items():
                    if isinstance(val,(str,bool,int)):
                        self.assertEqual(str(val),row[key])
                    else:
                        np.testing.assert_allclose(float(row[key]),val,atol=1e-8)

    def test_equivalent_draws(self):
        from itertools import product
        from selection import reweight,within,decompose
        b=np.array([0,0,1,1,1])
        mass=np.array([.3,.3,.4/3,.4/3,.4/3])
        ok=np.array([1,0,1,0,0])
        W=reweight(b,mass,draws=8)
        np.testing.assert_allclose(W[:,:2].sum(1),.6)
        np.testing.assert_allclose(W[:,2:].sum(1),.4)
        # Exact enumeration of a two-breed stratified empirical resample.
        values=[mass@ok[list(x+y)] for x in product(range(2),repeat=2)
                for y in product(range(2,5),repeat=3)]
        self.assertAlmostEqual(within(ok,b,mass),np.var(values))
        vals=np.array([values,[0.]*len(values),[0.]*len(values)])
        avg,ve,vs=decompose(np.array([1,2]),np.array([np.mean(values),0]),
                            np.array([np.var(values),0]))
        self.assertAlmostEqual(avg,vals.mean())
        self.assertAlmostEqual(ve+vs,vals.var())
        with self.assertRaises(ValueError):
            decompose(np.array([1,-3]),np.array([1,0]),np.array([.1,.2]))

    def test_exploratory(self):
        from figure import diagnostics
        from selection import records
        budgets,_=diagnostics()
        pairs,summary=records()
        for name,rows in [('pairs',pairs),('selection',summary),('budget',budgets)]:
            with (HERE/(name+'.csv')).open(encoding='utf-8') as f:
                saved=list(csv.DictReader(f))
            for row,a in zip(saved,rows,strict=True):
                self.assertEqual(set(row),set(a))
                for key,val in a.items():
                    if isinstance(val,bool):
                        self.assertEqual(str(val),row[key])
                    else:
                        np.testing.assert_allclose(float(row[key]),val,atol=1e-8)
        with (HERE/'fits.csv').open(encoding='utf-8') as f:
            saved=list(csv.DictReader(f))
        for r in saved:
            key=int(r['k']),int(r['seed'])
            selected=[x for x in pairs if (x['k'],x['seed'])==key]
            self.assertEqual(sum(x['draws'] for x in selected),4096)
            chosen=[x for x in selected if x['original_pair']]
            self.assertEqual(len(chosen),1)
            for x in selected:
                self.assertAlmostEqual(x['both'],(x['cat_both']+x['dog_both'])/2)
            for metric in ['both','Q']:
                self.assertAlmostEqual(chosen[0][metric],float(r[metric]))
            curve=[x for x in budgets if (x['k'],x['seed'])==key]
            for x in curve:
                self.assertAlmostEqual(x['Q'],float(r[f"Q_{x['features']}"]))
                self.assertGreaterEqual(x['over_half'],x['both'])


if __name__=='__main__':unittest.main()
