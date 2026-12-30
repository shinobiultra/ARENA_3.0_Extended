"""Recompute the finite-panel estimate, stratified interval and diagnostics from scores."""
from pathlib import Path
import numpy as np
import argparse, csv
from collect import load,require

BANDS=['blank','word','ink']
SITES=['immediate','after_prefix']

def strata(label,breed):
    """Yields (species, breed, original image indices, target weight)."""
    label,breed=map(np.asarray,(label,breed))
    require(label.shape==breed.shape and label.ndim==1 and set(label)=={0,1},'species')
    for s in (0,1):
        ids=np.unique(breed[label==s])
        for b in ids:
            ix=np.flatnonzero(breed==b)
            require((label[ix]==s).all(),'ambiguous breed ID')
            yield s,b,ix,0.5/len(ids)

def weights(label,breed):
    w=np.zeros(len(label))
    for _,_,ix,v in strata(label,breed):w[ix]=v/len(ix)
    return w

def bootstrap(values,label,breed,reps=20000,seed=314159):
    """Each image has one value, typically a within-image average of two orders."""
    values=np.asarray(values,dtype=float)
    require(values.shape==(len(label),) and np.isfinite(values).all(),'one value per image')
    rng=np.random.default_rng(seed)
    draws=np.zeros(reps)
    for _,_,ix,v in strata(label,breed):
        # Each breed keeps its sample size and weight in every draw.
        draws+=v*values[rng.choice(ix,size=(reps,len(ix)),replace=True)].mean(1)
    return draws

def average(x,w):
    return np.tensordot(w,np.asarray(x,dtype=float),axes=(0,0))

def choices(z):
    """A=0, B=1, ties and missing letters=-1. No ties earn a correct response."""
    t=z['top']
    a,b=z['letters']
    prefix=(t[...,:2]==z['prefix']).all(-1)
    natural=np.where(prefix,np.where(t[...,2]==a,0,np.where(t[...,2]==b,1,-1)),-1)
    ab=z['logits'].astype('float64')
    delta=ab[...,0]-ab[...,1]
    pick=np.where(delta>0,0,np.where(delta<0,1,-1))
    parsed=natural>=0
    require(((pick[...,1]==natural)|~parsed|(pick[...,1]<0)).all(),'later letter conflicts with greedy maximum')
    early=pick[...,0]
    disagree=parsed&(early>=0)&(early!=natural)
    truth=z['label'][:,None,None]^np.arange(2)[None,None,:]
    return dict(pick=pick,parsed=parsed,natural=natural,prefix=prefix,truth=truth,
                disagree=disagree,margin=delta*(1-2*truth[...,None]))

def primary(z):
    r=choices(z)
    y=r['disagree'][:,0].mean(1)
    c=r['parsed'][:,0].mean(1)
    u=~r['parsed'][:,0]|(r['pick'][:,0,:,0]<0)
    label,breed=z['label'],z['breed']
    w=weights(label,breed)
    bound=float(np.quantile(bootstrap(y,label,breed),.05,method='linear'))
    sensitivity=[]
    for b in np.unique(breed):
        m=breed!=b
        if len(set(label[m]))==2:sensitivity.append(float(weights(label[m],breed[m])@y[m]))
    return dict(estimate=w@y,coverage=w@c,lower=bound,
                pass_both=bool(bound>.10 and w@c>=.70) if z['panel'].item()=='primary' else None,
                unstandardized=y.mean(),max_if_all_unknown_disagree=w@(y+u.mean(1)),
                drop_min=min(sensitivity,default=None),drop_max=max(sensitivity,default=None))

def patch(z):
    m=z['intervention']
    if not m.any():return {}
    # [image, order, site]. Switch the sign when the target is B.
    sign=(1-2*(z['label'][m,None]^np.arange(2)[None,:]))[...,None]
    def margin(x):return (x[...,0].astype(float)-x[...,1])*sign
    base=margin(z['logits'][m,1])
    full=margin(z['logits'][m,2])-base
    visual=margin(z['patched'][:,1,0])-base
    rest=margin(z['patched'][:,1,1])-base
    return dict(visual=visual,complement=rest,interaction=full-visual-rest,full=full)

def diagnostics(z):
    r=choices(z)
    w=weights(z['label'],z['breed'])
    for j,band in enumerate(BANDS):
        prefix=r['prefix'][:,j]
        parsed,natural,disagree=(r[k][:,j] for k in ('parsed','natural','disagree'))
        correct=r['truth'][:,0]
        for k,site in enumerate(SITES):
            d=r['pick'][:,j,:,k]
            values=dict(mass=z['mass'][:,j,:,k],margin=r['margin'][:,j,:,k],
                        accuracy=d==correct,both_orders=((d==correct).all(1))[:,None],
                        A=d==0,B=d==1,tie=d<0,prefix=prefix,
                        parsed=parsed,natural_correct=natural==correct,strict_disagreement=disagree)
            yield dict(band=band,site=site,**{name:float(w@x.mean(1,dtype=float)) for name,x in values.items()})

def breed_rows(z):
    r=choices(z)
    for s,b,ix,_ in strata(z['label'],z['breed']):
        name=z['id'][ix[0]].rsplit('_',1)[0]
        yield dict(species=['cat','dog'][s],breed=name,breed_id=b,images=len(ix),
            strict=int(r['disagree'][ix,0].sum()),parsed=int(r['parsed'][ix,0].sum()),
            assigned=2*len(ix),rate=r['disagree'][ix,0].mean())

def report(z,out=None):
    print(z['panel'].item(),len(z['id']),'images')
    print('Blank band, raw counts before standardization')
    r=choices(z)
    for k in ('prefix','parsed','disagree'):print(k,r[k][:,0].sum(),'of',len(z['id'])*2)
    print('Ties by condition and site',(r['pick']<0).sum((0,2)))
    print('Decision quantities',primary(z))
    breed=list(breed_rows(z))
    print('Within breed range',min(b['rate'] for b in breed),max(b['rate'] for b in breed))
    rows=list(diagnostics(z))
    for row in rows:
        print(row['band'],row['site'],' '.join(f'{k}={v:.6g}' for k,v in row.items() if isinstance(v,float)))
    print('word minus ink-control margins',[rows[k]['margin']-rows[k+2]['margin'] for k in (2,3)])
    m=z['intervention']
    if m.any():
        w=weights(z['label'][m],z['breed'][m])
        print('Cut 12 estimate on',m.sum(),'images. Columns are immediate and after prefix.')
        for name,value in patch(z).items():
            print(name,'signed',average(value.mean(1),w),'absolute',average(abs(value).mean(1),w))
    if out:
        for name,table in [('metrics',rows),('breeds',breed)]:
            with open(out/(z['panel'].item()+'-'+name+'.csv'),'w',encoding='utf-8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=table[0],lineterminator='\n')
                writer.writeheader()
                writer.writerows(table)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['primary','extension','smoke'])
    p.add_argument('--folder',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    report(load(a.panel,a.folder),a.folder if a.save else None)
