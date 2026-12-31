"""Reproduce the controlled CLIP analogy. Four distributions of sham directions."""
from pathlib import Path
import numpy as np
import runpy,argparse,csv
HERE=Path(__file__).resolve().parent
REPLAY=runpy.run_path(str(HERE.parent/'Erasure/replay.py'))
FAMILIES=('isotropic','photo','breed','balanced')

def inputs():
    p=REPLAY['read']()
    x,_,w=REPLAY['subset'](p,0)
    return dict(D=x[:,1]-x[:,2],mu=w@x[:,1:].mean(1),w=w,b=p['breed'][p['part']==0],
                u=p['w'],cal=REPLAY['subset'](p,1),test=REPLAY['subset'](p,2))

def pool(name,D,w,b,n=1024):
    rng=np.random.default_rng(6101+FAMILIES.index(name))
    items=w[:,None]*D
    ids,inv,counts=np.unique(b,return_inverse=True,return_counts=True)
    assert np.all(counts==48) and len(ids)==37
    if name=='isotropic':
        return rng.standard_normal((n,D.shape[1])),np.eye(D.shape[1])
    if name=='photo':
        signs=2*rng.integers(0,2,(n,len(b)))-1
        return signs@items,items
    if name=='breed':
        signs=2*rng.integers(0,2,(n,len(ids)))-1
        totals=np.stack([items[b==i].sum(0) for i in ids])
        return signs[:,inv]@items,totals
    assert name=='balanced'
    centered=items.copy()
    signs=np.ones((n,len(b)))
    for i in ids:
        ix=np.flatnonzero(b==i)
        cols=rng.random((n,len(ix))).argsort(kind='stable')[:,:24]
        signs[np.arange(n)[:,None],ix[cols]]=-1
        assert np.all(signs[:,ix].sum(1)==0)
        centered[ix]-=items[ix].mean(0)
    return signs@items,centered*np.sqrt(48/47)

def evaluate(q,u,mu,part):
    x,y,w=part
    v=u-(q@u)[:,None]*q
    margins=(1-2*y[:,None,None])*((x[:,1:]@v.T)+(u-v)@mu)
    correct=(margins>0).all(1)
    # Equal breed weights within species. Sum per-cell counts first for deterministic ties.
    weights,group=np.unique(w,return_inverse=True)
    out=np.stack([correct[group==k].sum(0)*t for k,t in enumerate(weights)]).sum(0)
    np.testing.assert_allclose(out,w@correct,atol=2e-13)
    return out,abs(margins).min()

def study(file=None):
    a=inputs()
    D,w,b,u,mu=a['D'],a['w'],a['b'],a['u'],a['mu']
    d=w@D
    h=d/np.linalg.norm(d)
    print('Printed logit contrast',u@d)
    for k in ('cal','test'):
        print(k,'intact and fitted',evaluate(np.stack([np.zeros_like(h),h]),u,mu,a[k])[0])
    rows=[]
    for name in FAMILIES:
        z,R=pool(name,D,w,b)
        length=np.linalg.norm(z,axis=1)
        keep=length>=1e-12
        q=z[keep]/length[keep,None]
        cosine=abs(q@h)
        F=(q@u)*(q@d)/(d@u)
        cal,cm=evaluate(q,u,mu,a['cal'])
        test,tm=evaluate(q,u,mu,a['test'])
        # Calibration contains 12 per breed. Its rates lie on a rational grid.
        ticks=2*12*12*25
        units=np.rint(ticks*cal).astype(int)
        np.testing.assert_allclose(cal,units/ticks,atol=1.e-12,rtol=0.)
        j=units.argmax()
        ratio=lambda R:((R@h)**2).sum()/np.square(R).sum()
        print(name,'failed',len(z)-len(q),'second moment ratio [exact, Monte Carlo]',ratio(R),ratio(z))
        print('cosine, F, calibration, evaluation. Median and 95th percentile')
        print(np.quantile(np.stack([cosine,F,cal,test]),[.5,.95],axis=1))
        print('At least half',int((F>=.5).sum()),'of',len(F),'ties for first',int((units==units[j]).sum()),'calibration choice',
              np.flatnonzero(keep)[j],'F',F[j],'cal/test',cal[j],test[j],'minimum absolute margin',min(cm,tm))
        index={i:j for j,i in enumerate(np.flatnonzero(keep))}
        for i in range(len(keep)):
            if not keep[i]:rows.append([name,i,0,'','','','',''])
            else:
                r=index[i]
                rows.append([name,i,1,cosine[r],F[r],cal[r],test[r],int(j==r)])
    if file:
        with file.open('x',encoding='utf-8',newline='') as stream:
            out=csv.writer(stream,lineterminator='\n')
            out.writerow(['family','draw','defined','abs_cos','fraction','cal','evaluation','chosen'])
            out.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--save',type=Path)
    np.set_printoptions(precision=7,suppress=True)
    study(p.parse_args().save)
