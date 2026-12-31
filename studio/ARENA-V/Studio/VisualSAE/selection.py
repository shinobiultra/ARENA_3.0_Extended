"""Exploratory calibration stability for the eight fixed dictionary fits."""
import argparse
import csv
import numpy as np
from panel import HERE, panel, require
from scorecards import BUDGETS, SEEDS, load, split, expand


def reweight(breeds,mass,draws=4096,seed=609):
    # One row of weights per stratified bootstrap, one column per whole scene.
    rng=np.random.default_rng(seed)
    W=np.empty((draws,len(mass)))
    for group in np.unique(breeds):
        idx=np.flatnonzero(breeds==group)
        n=len(idx)
        np.testing.assert_allclose(mass[idx],mass[idx[0]])
        counts=rng.multinomial(n,np.full(n,1/n),size=draws)
        W[:,idx]=counts*mass[idx]
    np.testing.assert_allclose(W.sum(1),1)
    return W


def within(success,breeds,mass):
    # Variance of the rate under independent empirical draws within each breed.
    value=0.
    for group in np.unique(breeds):
        idx=np.flatnonzero(breeds==group)
        np.testing.assert_allclose(mass[idx],mass[idx[0]])
        p=success[idx].mean()
        value+=mass[idx].sum()**2*p*(1-p)/len(idx)
    return value


def decompose(count,theta,variance):
    """Mean, conditional evaluation variance, between-selection variance."""
    require(len(count)>0 and min(count)>0,'positive bootstrap counts')
    prob=count/count.sum()
    avg=prob@theta
    return avg,prob@variance,prob@((theta-avg)**2)


def records():
    p=panel()
    c,t=split(p,1),split(p,2)
    W=reweight(p['breed'][p['part']==1],c['mass'])
    breeds=p['breed'][p['part']==2]
    C,D=t['score'][:,1:3].T
    paths=[]
    summaries=[]
    for k in BUDGETS:
        for seed in SEEDS:
            r=load(k,seed)
            z=expand(r['index'],r['value'])
            gain=(z[:,1]-z[:,2])*r['projection']
            cal,held=gain[:W.shape[1]],gain[W.shape[1]:]
            chosen=np.sort(r['winners'])
            # Batch the draws so neither a large scores matrix nor a large
            # integer argsort is needed for all draws at once.
            pairs=[]
            for w in np.array_split(W,16):
                ranked=np.argsort(-(w@cal),axis=1,kind='stable')
                pairs.append(np.sort(ranked[:,:2],axis=1))
            ids,n=np.unique(np.vstack(pairs),return_counts=True,axis=0)
            rates=[]
            variance=[]
            for pair,count in zip(ids,n,strict=True):
                g=held[:,pair].sum(1)
                ok=(D+g>0)&(C-g<0)
                rates.append(t['mass']@ok)
                variance.append(within(ok,breeds,t['mass']))
                cat=2*(t['mass']*(t['sign']==1))
                dog=2*(t['mass']*(t['sign']==-1))
                np.testing.assert_allclose((cat@ok+dog@ok)/2,rates[-1])
                paths.append(dict(k=k,seed=seed,left=pair[0],right=pair[1],
                                  original_pair=bool(np.all(pair==chosen)),draws=count,
                                  both=rates[-1],conditional_var=variance[-1],
                                  Q=t['mass']@g/t['T'],cat_both=cat@ok,dog_both=dog@ok,
                                  cat_gain=cat@g,dog_gain=dog@g))
            mean,ve,vs=decompose(n,np.array(rates),np.array(variance))
            same=np.all(ids==chosen[None],axis=1)
            summaries.append(dict(k=k,seed=seed,distinct_sets=len(n),changed=1-n[same].sum()/len(W),
                                  mean_both=mean,sd_photo=np.sqrt(ve),
                                  sd_selection=np.sqrt(vs),sd_total=np.sqrt(ve+vs)))
    return paths,summaries


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--save',action='store_true')
    a=args.parse_args()
    pairs,summaries=records()
    for r in summaries:
        print(' '.join(f'{key}={value:.6g}' for key,value in r.items()))
    if a.save:
        for name,rows in [('pairs',pairs),('selection',summaries)]:
            with (HERE/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
                out=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
                out.writeheader()
                out.writerows(rows)
