import unittest
from grade import *
from bank import validate


class Test(unittest.TestCase):
    def test_decision(self):
        def row(e):return dict(E=e,n=10,over1=10)
        est=[row(i) for i in [1,.75,.55,.3,-1]]
        self.assertTrue(rule(.7,est))
        self.assertFalse(rule(.5,est))
        self.assertFalse(rule(np.nan,est))
        est[2]['E']=.551
        self.assertFalse(rule(.8,est))
        est[2]['E']=.5
        est[1]['over1']=9
        self.assertFalse(rule(.7,est))
        self.assertTrue(np.isnan(fraction(np.zeros(4),np.zeros(4))))
        self.assertEqual(fraction(np.ones(4),-np.ones(4)),-3)

    def test_axes(self):
        rng=np.random.default_rng(31)
        d=dict(true=KEEP[:4],scores=rng.normal(size=(4,5,8,8,8)),natural=rng.normal(size=(4,8,8)),
            activations=rng.normal(size=(4,8,128)),basis=rng.normal(size=(8,128)))
        v,u,r,x,y,gaps,other=values(d)
        np.testing.assert_array_equal(np.bincount(r.ravel()),[168,28,28])
        for i in range(4):
            for j,(a,b) in enumerate(zip(v,u)):
                self.assertEqual(int(r[i,j]),1 if a==i else 2 if b==i else 0)
                for k in range(5):
                    s=d['scores'][i,k,a,b]-d['natural'][i,a]
                    self.assertAlmostEqual(gaps[i,k,j],s[b]-s[a])
                    t=np.delete(s,[a,b])
                    np.testing.assert_allclose(other[i,k,j],t-t.mean())
                np.testing.assert_allclose(x[i,j],d['activations'][i,b]-d['activations'][i,a])
                np.testing.assert_allclose(y[i,j],d['basis'][b]-d['basis'][a])

    def test_gate(self):
        I=np.eye(8)
        g=(I-1/8)*np.sqrt(8/7)
        yz=(I[:,:,None]*g)[:,None].repeat(28,1).reshape(224,8,8)
        s=[]
        for i in range(8):
            for j in range(i+1,8):
                for scene in [i,j]:s.append((yz[28*scene,i]-yz[28*scene,j],.5*(g[i]-g[j])))
        a,b=map(np.stack,zip(*s))
        self.assertAlmostEqual(fraction(a,b),4/7)
        self.assertAlmostEqual(np.linalg.svd(a,compute_uv=False)[0]**2/(a*a).sum(),1/7)
        self.assertTrue(np.all(yz[0,1:]==0))

    def test_replay(self):
        d,e=check('practice')
        self.assertLess(max(e.values()),.002)
        for key,k in [('hooked',(0,1,1)),('activations',(1,0,9)),('natural',(0,0,0)),('scores',(0,0,0,1,0))]:
            x=d[key].copy()
            x[k]+=1
            with self.assertRaises((ValueError,AssertionError)):
                validate(dict(d,**{key:x}),'practice')

if __name__=='__main__':unittest.main()
