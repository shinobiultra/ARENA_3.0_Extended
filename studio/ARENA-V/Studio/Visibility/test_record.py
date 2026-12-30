"""Recompute the letter readout, response codes and observer claims in independent forms."""
import json,hashlib
import numpy as np
from pathlib import Path
from scores import load,axes,letter,rules,factors,fixed

same=np.testing.assert_equal
near=np.testing.assert_allclose
home=Path(__file__).parent
def verify(size):
    z=load(size)
    cfg=json.loads(str(z['cfg']))
    digest=lambda file:hashlib.sha256((home/file).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert cfg['code']==digest('record.py') and cfg['panels']==digest('panels.py')
    assert cfg['size']==size and cfg['device']=='cpu'
    assert cfg['weights']=={256:'74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e',
                            500:'d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2'}[size]
    d={256:576,500:960}[size]
    same(z['last'].shape,(128,2,2,2,2,d))
    same(z['mid'].shape,(128,2,2,2,d))
    same(z['letters'],[330,389,340])
    same((z['ids']==49190).sum(-1),[64]*4)
    same(z['ids'][:,-2:],np.tile([19842,42],(4,1)))
    assert np.unique(z['ids'],axis=0).shape==(4,114)
    for k in ('last','mid','mass','weight','gain','logits','top'):assert np.isfinite(z[k]).all()
    assert np.all((z['mass']>=0)&(z['mass']<=1.00001))
    h=z['last'].astype(float)
    norm=np.sqrt(np.einsum('...i,...i->...',h,h)/d+float(z['eps']))
    estimated=np.einsum('...i,ki,i->...k',h,z['weight'],z['gain'])/norm[...,None]
    error=np.max(abs(estimated-z['logits']))
    assert error<.002
    print(size,'max discrepancy',error)
    for k,t in enumerate(z['letters']):
        rows=z['top']==t
        same(z['logits'][rows,k],z['logits'][rows].max(-1))
    # Alternate implementation using a projection onto the orthogonal complement.
    H=h[...,1,:]
    fit=H[:32,:,0]
    c=fit[:,[0,1],[1,0]].mean((0,1))-fit[:,[0,1],[0,1]].mean((0,1))
    b=(fit[:,:,1]-fit[:,:,0]).mean((0,1))
    r=c-b*np.linalg.lstsq(b[:,None],c,rcond=None)[0]
    plain,adjusted,keep=axes(fit)
    near(plain,c/np.linalg.norm(c),atol=1e-12)
    near(adjusted,r/np.linalg.norm(r),atol=1e-12)
    near(b@adjusted,0,atol=1e-10)
    near(keep,np.linalg.norm(r)/np.linalg.norm(c))
    rows=[]
    for axis in (plain,adjusted):
        s=H[32:,:,1]@axis
        q=rules(s)
        _,a,b,c=factors(s)
        same(q,np.stack([c>0,c>abs(b),c>np.maximum(abs(a),abs(b))],axis=1))
        count=list(q.sum(0))+[fixed(s,(fit@axis).mean()).sum()]
        rows.append(count)
    # The independent test_display script checks perfect labels and ties at both books and sites.
    margin,win,top,mass=letter(z,1,1)
    rows.append(list(rules(margin).sum(0))+[fixed(margin,0).sum()])
    print(size,'mean / both / threshold per scene / fixed threshold',np.array(rows).tolist())
    print('Correct letters, correct argmax, all-four argmax, letter mass',
          win.sum(),top.sum(),top.all((1,2)).sum(),mass.mean())
    if size==256:
        same(rows,[[96,0,0,0],[96,75,23,0],[7,0,0,0]])
        assert np.all(z['top'][32:,:,1,:,1]==340)
        assert np.count_nonzero(top)==96
        assert np.count_nonzero(top.all((1,2)))==0
    else:
        same(rows,[[96,2,1,0],[96,87,30,6],[0,0,0,0]])
        same([int((z['top'][32:,:,1,:,1]==k).sum()) for k in z['letters']],[0,263,121])
        assert (factors(margin)[3]<0).all() and top.sum()==140
    return rows

if __name__=='__main__':
    for size in (256,500):verify(size)
    from offset import overlap,compare
    # Open intervals (0,2) and (2,4) only touch. A singleton and a reversed interval never win.
    def grid(b,c):
        return np.array([[-b-c,b+c],[-b+c,b-c]],float)
    inputs=np.stack([grid(1,1),grid(3,1),grid(2,0),grid(2,-1)])
    assert overlap(inputs)[0]==1
    assert overlap(inputs[2:])[0]==0
    assert overlap(np.concatenate([inputs,grid(1,2)[None]]))[0]==2
    same(compare(256),[[0,95,95],[0,71,76],[95,95,96],[75,75,81]])
    same(compare(500),[[6,96,96],[2,95,96],[96,96,96],[87,87,96]])
    for size,counts in [(256,[67,4,8,17]),(500,[87,8,0,1])]:
        H=load(size)['last'][...,1,:].astype(float)
        fit=H[:32,:,0]
        d,u,_=axes(fit)
        k=factors(fit@d)[2].mean()
        a=rules(H[32:,:,1]@d-k*np.array([-1.,1.]))[:,1]
        b=rules(H[32:,:,1]@u)[:,1]
        same([(a&b).sum(),(a&~b).sum(),(~a&b).sum(),(~a&~b).sum()],counts)
        print(size,'discordant layouts',(a!=b).reshape(-1,2).any(1).sum())
    from letters import pairwise
    big=load(500)
    (z0,r0),(z1,r1)=[pairwise(big,i) for i in (0,1)]
    for contrasts in (z0,z1,r0,r1):
        assert np.all(contrasts[:2]<0)
    near(z1.max(1)[:2],[-.064947,-.073842],atol=1.e-6)
    near(r1.max(1)[:2],[-1.491783,-1.548923],atol=1.e-6)
    same((z0>0).sum(1),[0,0,87])
    same((z1>0).sum(1),[0,0,8])
    same((np.sign(z0)==np.sign(z1)).sum(1),[96,96,17])
    same((pairwise(load(256),1)[0]>0).sum(1),[34,7,4])
