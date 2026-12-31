"""Generate compact population moments for the offline mixture experiment."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]

def moments(panel):
    with np.load(root/'Transfer'/(panel+'.npz'),allow_pickle=False) as t,np.load(root/'Pets'/(panel+'.npz'),allow_pickle=False) as a:
        for key in ('id','source','label','breed','rank'):np.testing.assert_equal(t[key],a[key])
        x=t['logits'].astype(float)
        y=a['logits'].astype(float)
        label=t['label'].astype(int)
        breeds=t['breed']
    def delta(z):return z[...,0]-z[...,1]
    # Permuted minus wrong. Mean template or appropriately signed order.
    images=delta(x[:,:,2]-x[:,:,1]).mean(-1)
    lm=delta(y[:,2]-y[:,1])
    effects=np.column_stack([images,(lm[:,0]-lm[:,1])/2])*(1-2*label[:,None])
    result=[]
    for group in (0,1):
        ids=np.unique(breeds[label==group])
        residuals=[]
        mats=[]
        for i in ids:
            z=effects[breeds==i]
            r=z-z.mean(0)
            residuals.append(r.T@r/len(z))
            mats.append(z)
        mu=np.mean([z.mean(0) for z in mats],axis=0)
        var=np.mean([(z-mu).T@(z-mu)/len(z) for z in mats],axis=0)
        within=np.mean(residuals,axis=0)
        result.append(dict(avg=mu.round(12).tolist(),cov=var.round(12).tolist(),within=within.round(12).tolist()))
    return result

def mixdesk():
    return [moments(name) for name in ('primary','extension')]
