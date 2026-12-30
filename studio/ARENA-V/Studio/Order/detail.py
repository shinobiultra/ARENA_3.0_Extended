"""Descriptive companion calculations. Rates always use the complete assignment roster."""
from scoring import read,decompose,weights,choices,average
from pathlib import Path
import numpy as np

def measure(data):
    label,breed=data['label'],data['breed']
    w=weights(label,breed)
    t=decompose(data['logits'],label)
    q=choices(data)
    sign=t['signed']
    limit=abs(t['L'])
    good=t['good']
    both_wrong=sign<(-limit)
    tied=(q['pick']<0).any(2)
    same=(~(good|both_wrong|tied))
    right=(q['pick']==q['truth'][...,None]).mean(2)
    np.testing.assert_array_equal(right[~tied],(good+.5*same)[~tied])
    alt=(q['natural']==q['truth'])
    both_parsed=q['parsed'].all(2)
    can_both=(alt|~q['parsed']).all(2)
    delta=good.astype(float)[:,1]-good.astype(float)[:,2]
    return dict(correct=average(right,w),always_A=average((q['pick']==0).all(2),w),
                always_B=average((q['pick']==1).all(2),w),
                both_wrong=average(both_wrong,w),s_positive=average(sign>0,w),
                prefix=average(q['prefix'].mean(2),w),parsed_prompt=q['parsed'].sum((0,2)),
                both_parsed=average(both_parsed,w),natural_each=average(alt.mean(2),w),
                natural_lower=average(alt.all(2),w),natural_upper=average(can_both,w),
                word_minus_ink_both=w@delta)
if __name__=='__main__':
    for name,z in zip(['500M','256M'],read('primary'),strict=True):
        print(name)
        for k,r in measure(z).items():print(k,r)
