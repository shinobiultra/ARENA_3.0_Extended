"""Small counterexamples with known answers. No private images needed."""
import unittest
import numpy as np
from collect import PREFIX, LETTERS, validate, PATCH_SHAPE
from analysis import choices,primary,diagnostics,weights,bootstrap,patch

def toy():
    # 2 images, 2 orders. A wins early. Greedy prefix then B wins later.
    z=dict(id=np.array(['Cat_1','dog_1']),source=np.array(['c','d']),
        label=np.array([0,1]),breed=np.array([1,2]),rank=np.zeros(2,dtype=int),
        prefix=PREFIX,letters=LETTERS,panel=np.array('smoke'),intervention=np.ones(2,bool),
        mass=np.full((2,3,2,2),.5),logits=np.zeros((2,3,2,2,2)),
        top=np.tile([*PREFIX,LETTERS[1]],(2,3,2,1)))
    z['logits'][...,0,0]=1
    z['logits'][...,1,1]=1
    z['patched']=np.stack([z['logits'][:,[2,1]],z['logits'][:,[1,1]],z['logits'][:,[1,2]]],axis=1)
    return z

class Analysis(unittest.TestCase):
    def test_denominator(self):
        z=toy()
        z['top'][0,0,1,1]=111 # prefix failure even though the teacher-forced letter looks valid
        z['top'][1,0,0,2]=111 # expected prefix then other token
        z['logits'][0,0,0,0]=0 # tie
        r=primary(z)
        self.assertEqual((r['estimate'],r['coverage'],r['max_if_all_unknown_disagree']),(.25,.5,1.))
        self.assertIsNone(r['pass_both'])
    def test_orders(self):
        z=toy()
        r=choices(z)
        np.testing.assert_equal(r['truth'][:,0],[[0,1],[1,0]])
        np.testing.assert_equal(r['margin'][:,0],np.array([[[1,-1],[-1,1]],[[-1,1],[1,-1]]]))
        for row in diagnostics(z):
            self.assertEqual((row['both_orders'],row['accuracy'],row['strict_disagreement']),(0,.5,1.))
    def test_standardization(self):
        y=[0,1,1,1,1,1]
        b=[4,5,5,5,5,6]
        w=weights(y,b)
        np.testing.assert_allclose(w,[.5,.0625,.0625,.0625,.0625,.25])
        # Every stratum constant, so every bootstrap draw should agree.
        self.assertTrue(np.all(bootstrap([0,0,0,0,0,1],y,b,200)==.25))
        with self.assertRaises(ValueError):weights([0,1],[3,3])
    def test_endpoints(self):
        z=toy()
        validate('smoke',z)
        z['patched'][1,2,0,0,1,0]+=1
        with self.assertRaises(AssertionError):validate('smoke',z)
        z=toy()
        z['source'][0]=z['source'][1]
        with self.assertRaises(ValueError):validate('smoke',z)
    def test_hybrid_interaction(self):
        z=toy()
        z['patched'][0,1,0,0,0,0]+=2
        z['patched'][0,1,1,0,0,0]+=3
        r=patch(z)
        self.assertEqual([r[k][0,0,0] for k in ('full','visual','complement','interaction')],[0,2,3,-5])
    def test_maximum_check(self):
        z=toy()
        z['top'][0,0,0,2]=LETTERS[0]
        with self.assertRaises(ValueError):choices(z)

if __name__=='__main__':unittest.main()
