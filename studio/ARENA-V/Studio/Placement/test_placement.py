"""Cross-check geometric bounds, roster, bootstrap and factorial effects."""
from freeze import HERE
import independent
from pack import load
from scoring import caps,summarize
import numpy as np

def compare(panel):
    a=load(panel)
    p=summarize(a)
    q=independent.check(panel)
    def near(x,y):
        np.testing.assert_allclose(x,y,rtol=0,atol=2e-10)
    for k in ('reference','blank','joint','ball01','same_ball','same_cap'):near(p[k],q[k])
    near(p['word'],q['printed'])
    for i,k in enumerate(['upper_minus_lower','lower_minus_uppercase','right_minus_center','dog_minus_cat']):
        near(p['factor'][i],q[k])
    if not q['tie_pairs'].any():
        near(p['shift_flips'],q['flips'])
        near(p['shift_flips_w'],q['strict_flip_rate'])
    near(p['shift_ball'],q['mean_max_loss'])
    near(p['shift_m'],q['mean_step'])
    near(p['shift_abs'],q['mean_abs_step'])
    near(p['shift_partition'][-1],q['pixel_ball'])
    near(p['shift_partition'][-2:].sum(0),q['pixel_cap'])
    near(p['primary'],q['point'])
    near(np.array([p['rescued'],p['lost']]).T,[q['raw_rescued_lost'],q['weighted_rescued_lost']])
    if panel=='main':
        near(p['deletion'],q['drop_breed'])
        near(p['low'],q['low'])
        assert p['gates'].all()==q['passed']
    print(panel,'agrees. Smallest eigenvalue of residual Gram matrix',q['min_residual_eigenvalue'])

if __name__=='__main__':
    np.testing.assert_allclose(caps(np.array([.5,-.5]),.5,1.,np.array([.6,.6])),[-.3,-.5])
    compare('smoke')
    compare('main')
