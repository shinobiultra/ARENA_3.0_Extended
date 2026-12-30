import unittest
import numpy as np
from classify import outcomes,max_roundoff
from heads import centroid,contrast,unit

class Test(unittest.TestCase):
    def test_patterns(self):
        # Scores indexed by printed CAT / DOG, with exact ties on each side.
        C=np.array([3,-2,2,-3,0,-1])
        D=np.array([2,-1,-1,3,1,0])
        for s in [0,1]:
            x=np.zeros((len(C),4))
            x[:,3 if s==0 else 1]=C
            x[:,1 if s==0 else 3]=D
            t=outcomes(x,np.full(len(C),s))
            np.testing.assert_equal(t['patterns'].argmax(1),[0,1,2,3,4,4])
            np.testing.assert_equal(t['dual'],np.arange(len(C))==s)
            np.testing.assert_equal(t['word'],(C-D)/2)
    def test_species_breed(self):
        y=np.array([0,0,0,1])
        b=np.array([4,4,2,1])
        x=np.array([[0,0],[1,0],[1,0],[0,1.]])
        c=centroid(x,y,b)
        np.testing.assert_equal(c,[[.75,0],[0,1]])
        d=((x[:,None]-c)**2).sum(-1)
        np.testing.assert_allclose(contrast(x,c),(d[:,1]-d[:,0])/2)
    def test_bound(self):
        rng=np.random.default_rng(42)
        C=unit(rng.normal(size=(2,16)))
        x=unit(rng.normal(size=(17,16)))
        for _ in range(40):
            shift=lambda a:a+.0011*unit(rng.normal(size=a.shape))
            gap=np.abs(contrast(x,C)-contrast(shift(x),shift(C)))
            self.assertTrue((gap<=max_roundoff(x,C)).all())

if __name__=='__main__':unittest.main()
