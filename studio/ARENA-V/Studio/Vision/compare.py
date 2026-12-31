"""Check the replay arrays against all reference fields. Run inside Vision."""
import numpy as np
def check(a,b):
    with np.load(a,allow_pickle=False) as x,np.load(b,allow_pickle=False) as y:
        assert set(x.files)==set(y.files)
        for k in x:
            assert x[k].shape==y[k].shape,k
            if x[k].dtype.kind=='f':
                print(a,k,'max absolute deviation',abs(x[k]-y[k]).max())
                np.testing.assert_allclose(x[k],y[k],atol=.002,rtol=0)
            else:
                np.testing.assert_array_equal(x[k],y[k])
if __name__=='__main__':
    for a,b in [('tape','replay'),('assistant','replay_assistant'),('variants','replay_variants')]:
        check(a+'.npz',b+'.npz')
