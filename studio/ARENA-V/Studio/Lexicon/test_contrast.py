import numpy as np
from itertools import permutations
from contrast import separate,contrast
rng=np.random.default_rng(42)
x=rng.normal(size=(56,84))
a=separate(x,x)
assert a['E']==a['mean_pair_E']==a['within_pair_E']==1
assert separate(x*0+2,x+1)['within_pair_E'] is None
np.testing.assert_allclose(separate(x,x.mean(1)[:,None]+0*x)['within_pair_E'],0,atol=1e-12)
# Mock data with asymmetric true gains. Use only a few masks, no saved states.
y,o,r=map(np.asarray,zip(*[(i,j,k) for i,j in permutations(range(8),2) for k in range(4)]))
idx=np.arange(224)
a,b=np.minimum(y,o),np.maximum(y,o)
f=rng.normal(size=(8,8))
f[np.diag_indices(8)]=0
raw=dict(rep=r,index=idx,pair=np.stack([a,b],-1),scores=np.zeros((224,1,8192),'f4'))
raw['scores'][:,0,288]=f[b,a]
raw['scores'][:,0,8191-288]=-f[a,b]
raw['scores'][r>=2]=1e4
d=dict(index=idx[r>=2],true=np.array([0,1,2,4,6,7,8,9])[y[r>=2]],natural=np.zeros((112,8,8)),scores=np.zeros((112,2,8,8,8)))
for v,u in permutations(range(8),2):
    d['scores'][:,:,v,u,u]=f[v,u]
out=contrast(raw,d)
for k,z in out.items():
    assert z['within_pair_E'] is None
    np.testing.assert_allclose(z['E'],1,rtol=0,atol=1e-12)
    np.testing.assert_allclose(z['mae'],0,rtol=0,atol=5e-8)
print('Independent within-pair decomposition and orientation tests passed')
