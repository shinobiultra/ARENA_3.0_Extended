"""X37 · Find unit vectors producing a proposed rectangular cosine table, if possible."""
import numpy as np


def realize(rows):
    pairs=np.asarray(rows,float)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or not (np.abs(pairs)<=1).all():
        raise ValueError('Provide a nonempty two-column cosine table.')
    a,b=pairs.T
    gap=np.sqrt((1-a*a)*(1-b*b))
    low,high=max(a*b-gap),min(a*b+gap)
    if low>high+1e-12:raise ValueError(f'No joint solution. Lower limit {low:.8f} exceeds {high:.8f}.')
    c=(low+high)/2
    # C1=e1, C2=c e1 + s e2. Any slack in the norm goes into e3.
    s=np.sqrt(max(0.,1-c*c))
    columns=np.array([[1.,0,0],[c,s,0]])
    u=(b-a*c)/s if s else np.zeros_like(a)
    out=np.stack((a,u,np.sqrt(np.maximum(0.,1-a*a-u*u))),axis=1)
    np.testing.assert_allclose(np.linalg.norm(out,axis=-1),1.,atol=1e-10)
    np.testing.assert_allclose(out@columns.T,pairs,atol=1e-10)
    return (low,high),columns,out


if __name__=='__main__':
    for x in [.94,.93]:
        try:
            interval,columns,rows=realize([[x,.82],[.82,0.]])
        except ValueError as ex:
            assert x==.94
            print(x,ex)
        else:
            assert x==.93
            print(x,'Possible intervals for column cosine',interval)
            print('Rows',rows,'Columns',columns,'Reconstructed',rows@columns.T,sep='\n')
    for s in [-1,1]:
        realize([[1,s],[0,0],[-.5,-.5*s]])
