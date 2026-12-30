"""Optional descriptive checks after the locked decision. No file access.
Pass the original verified source dict as raw and the verified grid dict as d.
Only old training rows enter the blind pair predictions.
"""
import numpy as np


def separate(x,y):
    # Rows are directed word pairs, columns are images, equal support per pair.
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    assert x.shape==y.shape and x.ndim==2
    mean_x=x[:,:1]+(x-x[:,:1]).mean(axis=1,keepdims=True)
    mean_y=y[:,:1]+(y-y[:,:1]).mean(axis=1,keepdims=True)
    dx=x-mean_x
    dy=y-mean_y
    sum2=lambda a:float(np.sum(a*a))
    scale=lambda a,b: 1-sum2(a-b)/sum2(a) if sum2(a)>0 else None
    np.testing.assert_allclose(sum2(x-y),sum2(dx-dy)+x.shape[1]*sum2(mean_x-mean_y),atol=1e-10)
    return dict(E=scale(x,y),mean_pair_E=scale(mean_x,mean_y),within_pair_E=scale(dx,dy),
                rms_target=float(np.sqrt(np.mean(x*x))),
                rms_within_target=float(np.sqrt(np.mean(dx*dx))),
                mean_target=float(x.mean()),mean_prediction=float(y.mean()),
                mean_signed_error=float((y-x).mean()),mae=float(np.mean(abs(y-x))))


def contrast(raw,d):
    classes=np.array([0,1,2,4,6,7,8,9])
    G=2**5+2**8
    fit=raw['rep']<2
    assert fit.sum()==112
    np.testing.assert_array_equal(raw['index'][~fit],d['index'])
    A=raw['scores'][fit,0].astype(float)
    p=raw['pair'][fit]
    actual=[];predicted=[];blind=[]
    for v in range(8):
        for u in range(8):
            if v==u:continue
            i,j=sorted((u,v))
            q=np.all(p==[i,j],axis=1)
            assert q.sum()==4
            # Original masks score i minus j for i < j.
            gain=A[q,G]-A[q,0] if u==i else A[q,-1]-A[q,8191-G]
            blind.append(np.full(84,gain.mean()))
            neither=~np.isin(d['true'],classes[[i,j]])
            assert neither.sum()==84
            base=d['natural'][neither,v].astype(float)
            for k,output in enumerate((actual,predicted)):
                t=d['scores'][neither,k,v,u].astype(float)
                output.append((t[:,u]-t[:,v])-(base[:,u]-base[:,v]))
    return dict(fitted=separate(actual,predicted),training_pair_mean=separate(actual,blind))

if __name__=='__main__':
    import bank, json
    d,_=bank.check()
    raw,*_=bank.source('main')
    print(json.dumps(contrast(raw,d),indent=2))
