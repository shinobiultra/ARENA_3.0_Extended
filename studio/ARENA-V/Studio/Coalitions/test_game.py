"""Small games with closed forms and corruptions of the real practice file."""
import unittest
from analysis_game import *
from gates import validate

class Test(unittest.TestCase):
    def test_linear_and_components(self):
        a=np.arange(13)-3.4
        m=(INDICES[:,None]&SINGLES)>0
        # Each pure unanimity term divides equally among its members.
        x=m@a+10*(m[:,0]&m[:,3])-12*m[:,[2,5,12]].all(1)
        p,lo,hi,r=game(x)
        target=a.copy()
        target[[0,3]]+=5
        target[[2,5,12]]-=4
        np.testing.assert_allclose(p,target)
        self.assertAlmostEqual(lo[2],a[2]-12)
        self.assertAlmostEqual(hi[0],a[0]+10)
        np.testing.assert_array_equal(np.flatnonzero(r),[0,3,5,12])
        self.assertAlmostEqual(r.sum(),4)
        p2,*_=game(-x[::-1])
        np.testing.assert_allclose(p,p2)
    def test_group(self):
        x=(INDICES[:,None]&SINGLES)>0
        # Each pair among 3 tied contributors suffices.
        a=x[:,:3].sum(1)[None,:]
        self.assertEqual(groups(a)[0],3)
        np.testing.assert_equal(groups(a)[2].size,4*2**9)
        self.assertEqual(groups(x[:,12][None,:].astype(float)*4)[0],None)
        self.assertEqual(groups(np.concatenate((a,a*0)))[0],None)
        self.assertFalse(passed(a/3,7).any())
    def test_orientation(self):
        z=read('smoke')
        t,f,l=margins(z['scores'][:,:,:,0])
        np.testing.assert_allclose(f[:,:,-1],t)
        np.testing.assert_allclose(l[:,:,-1],t)
        np.testing.assert_allclose(f[:,:,0],0)
        np.testing.assert_allclose(l[:,:,0],0)
        self.assertTrue(np.all(t>0))
        for col in ('scores','checks','linear','reference','source'):
            d={k:v.copy() for k,v in z.items()}
            if col=='source':d[col][0]=d[col][1]
            elif col=='linear':d[col].flat[0]=np.nan
            else:d[col].flat[0]+=1.
            with self.assertRaises(AssertionError):validate(d,'smoke',HERE)

if __name__=='__main__':unittest.main()
