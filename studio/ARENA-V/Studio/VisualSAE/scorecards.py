"""Recompute the finite-panel decisions. No fitting and no external files."""
import argparse, csv, json
from pathlib import Path
import numpy as np
from panel import balance, panel, require, HERE, PINS, standardize, sha

SEEDS = (11,23,47,89)
BUDGETS = (8,32)
SIZES = (1,2,4,8,16,32,64,1024)


def split(p, block):
    sel = p['part']==block
    y,breed = p['y'][sel],p['breed'][sel]
    sign = 1-2*y.astype(float)
    weight = balance(y,breed)
    x = p['x'][sel]
    w = p['w']
    delta = x[:,1]-x[:,2]
    s = x @ w
    T = weight @ (s[:,1]-s[:,2])
    M = (2*sign*weight) @ s[:,0]
    require(T>0 and M!=0,'undefined denominators')
    return dict(x=x,w=w,mass=weight,sign=sign,score=s,delta=delta,T=T,M=M)


def expand(idx,val,n=1024):
    require(idx.shape==val.shape and idx.dtype.kind in 'ui', 'sparse format')
    require(np.all((idx>=0)&(idx<n)), 'feature index')
    require(np.all(np.diff(np.sort(idx.astype(int),axis=-1),axis=-1)>0), 'duplicate latent')
    require(np.isfinite(val).all() and (val>=0).all(), 'activations')
    result = np.zeros((*idx.shape[:-1],n))
    np.put_along_axis(result,idx,val,axis=-1)
    return result


def load(k,seed,folder=HERE/'measurements'):
    require((k in BUDGETS) and (seed in SEEDS),'unassigned run')
    with np.load(folder/f'k{k}-{seed}.npz',allow_pickle=False) as t:
        row = dict(t)
    require((k==row['k']) and (seed==row['seed']), 'run identity')
    c = json.loads(row['config'].item())
    require(c['input']==PINS and c['threads']==1 and c['device']=='cpu','recording context')
    require(c['sources']=={k:sha(HERE/k) for k in ['Design.md','fit.py','panel.py']}, 'local source files changed')
    dims = dict(index=(1301,4,k),value=(1301,4,k),cost=(1301,4),residual_score=(1301,4),
                winners=(2,),atoms=(2,512),projection=(1024,),history=(24,))
    if (k,seed)==(8,11):dims.update(encoder=(1024,512),decoder=(1024,512),bias=(1024,))
    require(set(row)==set(dims)|{'config','seed','k'}, 'record keys')
    for key,shape in dims.items():
        require(row[key].shape==shape and np.isfinite(row[key]).all(),key)
    require((row['cost']>=0).all() and (row['history']>=0).all(),'negative residual cost')
    return row


def rank(z,read,mass):
    q = (mass @ (z[:,1]-z[:,2])) * read
    return np.argsort(-q,kind='stable'),q


def measure(c,t,zc,zt,read,atoms):
    # z and read contain selected coordinates only. atoms are decoder rows.
    w,weight,sign = t['w'],t['mass'],t['sign']
    np.testing.assert_allclose(atoms @ w,read,atol=1e-10)
    change = (zt[:,1]-zt[:,2]) @ atoms
    gain = change @ w
    np.testing.assert_allclose(gain,(zt[:,1]-zt[:,2])@read,atol=1e-10)
    Q = weight @ gain / t['T']
    donor = c['mass'] @ zc[:,0]
    before,C,D = t['score'][:,:3].T
    blank = before+(donor-zt[:,0]) @ read
    U = (2*sign*weight) @ (before-blank) / t['M']
    # Common replacement has zero contribution to a difference of group means.
    np.testing.assert_allclose(U,((2*sign*weight) @ zt[:,0]) @ read/t['M'],atol=1e-10)
    newC = D+gain
    newD = C-gain
    gap = t['delta']-change
    E = 1-weight @ np.sum(gap**2,1)/(weight @ np.sum(t['delta']**2,1))
    return dict(Q=Q, U=U, passes=bool(Q>.50 and abs(U)<.10), vector_E=E,
                blank_accuracy=weight@(sign*blank>0), cat_sign=weight@(newC>0),
                dog_sign=weight@(newD<0), both=weight@((newC>0)&(newD<0)),
                negative_gain=weight@(gain<0), mean_gain=weight@gain,
                score_E=1-(weight @ ((newC-C)**2))/(weight @ ((C-D)**2)))


def sparse(c,t,mean,scale,row):
    z = expand(row['index'],row['value'])
    zc,zt = z[:444],z[444:]
    np.testing.assert_allclose(np.linalg.norm(row['atoms'],axis=1),scale,atol=1.e-7)
    a = row['projection']
    top,cal = rank(zc,a,c['mass'])
    np.testing.assert_array_equal(top[:2],row['winners'])
    g = top[:2]
    read = a[g]
    result = measure(c,t,zc[:,:,g],zt[:,:,g],read,row['atoms'])
    for sub,code,r in [(c,zc,row['residual_score'][:444]), (t,zt,row['residual_score'][444:])]:
        np.testing.assert_allclose(mean@sub['w'] + code @ a + r, sub['score'],atol=1e-10)
    q = (t['mass'] @ (zt[:,1]-zt[:,2])) * a
    residual = row['residual_score'][444:]
    Qerr = t['mass'] @ (residual[:,1]-residual[:,2]) / t['T']
    np.testing.assert_allclose(1-Qerr,q.sum()/t['T'],atol=1e-10)
    cost = row['cost'][444:]
    E0 = ((t['x']-mean)**2).sum(2)
    FVU = (t['mass']@cost).sum()/(t['mass']@E0).sum()
    delta = (zt[:,1,g]-zt[:,2,g]) @ read
    B,C,D = t['score'][:,:3].T
    errs = residual[:,2]
    R = t['mass'] @ (delta-errs)/t['T']
    fake = (D+delta-errs>0) & (C-delta-residual[:,1]<0)
    result.update(name='TopK',k=int(row['k']),seed=int(row['seed']),
                  feature_1=int(g[0]),feature_2=int(g[1]),cal_Q=cal[g].sum()/c['T'],
                  inactive=int((z==0).all((0,1)).sum()),
                  active_mean=t['mass']@(zt>0).sum(2).mean(1), FVU=FVU,
                  err_Q=Qerr, all_Q=q.sum()/t['T'], mixed_Q=R, mixed_both=t['mass']@fake,
                  **{f'Q_{n}':q[top[:n]].sum()/t['T'] for n in SIZES})
    np.testing.assert_allclose(result['Q'],result['Q_2'],atol=1e-10)
    return result


def unit(x):
    n = np.linalg.norm(x)
    require(np.isfinite(n) and n>0, 'undefined direction')
    return x/n


def constrained(score,word,species):
    u = unit(species)
    a = score - (score@u)*u
    b = word - (word@u)*u
    direction = unit(unit(a)+unit(b))
    np.testing.assert_allclose(direction@species,0,atol=1e-10)
    np.testing.assert_allclose((direction@score)*(direction@word),
        (a@b+np.linalg.norm(a)*np.linalg.norm(b))/2,atol=1e-10)
    return direction


def compare(c,t,mean,atoms,name):
    a = atoms @ c['w']
    zc = (c['x']-mean) @ atoms.T
    zt = (t['x']-mean) @ atoms.T
    order,cal = rank(zc,a,c['mass'])
    g = order[:2]
    result = measure(c,t,zc[:,:,g],zt[:,:,g],a[g],atoms[g])
    return dict(name=name,cal_Q=cal[g].sum()/c['T'],**result)


def controls(p,c,t,mean):
    fit = p['x'][p['part']==0].reshape(-1,512)-mean
    _,eig = np.linalg.eigh(fit.T @ fit)
    PCA = eig.T[::-1]
    word = c['mass'] @ c['delta']
    species = (2*c['mass']*c['sign']) @ c['x'][:,0]
    axis = constrained(p['w'],word,species)
    return [compare(c,t,mean,PCA,'PCA'),
            compare(c,t,mean,unit(p['w'])[None],'Caption'),
            compare(c,t,mean,axis[None],'Constrained')]


def report(folder=HERE/'measurements', save=False):
    p = panel()
    mean,scale = standardize(p)
    c,t = split(p,1),split(p,2)
    S = t['score']
    y = t['sign']
    base_both = t['mass'] @ ((S[:,1]>0)&(S[:,2]<0))
    print('FIT CAL TEST',np.bincount(p['part']))
    print('Max error, sign disagreements',abs(p['x']@p['w']-p['ref']).max(),
          (np.sign(p['x']@p['w'])!=np.sign(p['ref'])).sum())
    print('T M blank both', t['T'],t['M'],t['mass']@(S[:,0]*y>0),base_both)
    rows=[]
    for k in BUDGETS:
        for seed in SEEDS:
            rows.append(sparse(c,t,mean,scale,load(k,seed,folder)))
    ctrl = controls(p,c,t,mean)
    for r in rows+ctrl:
        print(r['name'],r.get('k',''),r.get('seed',''),
              *(f'{k}={v:.6f}' for k,v in r.items() if k in ['Q','U','vector_E','both','blank_accuracy','FVU','err_Q']))
    print('All k=8 pass?',all(r['passes'] for r in rows if r['k']==8))
    if save:
        for fname,records in [('fits.csv',rows),('controls.csv',ctrl)]:
            with (HERE/fname).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=records[0],lineterminator='\n')
                w.writeheader()
                w.writerows(records)
    return rows,ctrl


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--folder',type=Path,default=HERE/'measurements')
    args.add_argument('--save',action='store_true')
    a=args.parse_args()
    report(a.folder,a.save)
