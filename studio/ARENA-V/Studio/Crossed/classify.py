"""Evaluate the frozen blank-image readers against the original caption comparison."""
from heads import HERE,MODELS,fit,fingerprint,contrast,unit,load_scores
from combine import read
from analysis import strata,weights,average,bootstrap
from pathlib import Path
import numpy as np
import csv

BANDS=['blank','wrong','ink','right']

def outcomes(scores,y):
    # column order is always CAT then DOG, whatever is actually in the photo
    ordered=np.where(y[:,None]==0,scores[:,[3,1]],scores[:,[1,3]])
    C,D=ordered.T
    shared=(C+D)/2
    word=(C-D)/2
    aligned=(1-2*y.astype(float))*shared
    labels=np.array(['cat','dog','follows','inverts','tie'])
    index=np.select([(C>0)&(D>0),(C<0)&(D<0),(C>0)&(D<0),(C<0)&(D>0)],[0,1,2,3],default=4)
    signed=scores*(1-2*y.astype(float))[:,None]
    both=(signed[:,[1,3]]>0).all(1)
    np.testing.assert_array_equal(both,aligned>np.abs(word))
    return dict(correct=signed>0,patterns=index[:,None]==np.arange(5),dual=both,
                shared=aligned,word=word,tie=scores==0)

def max_roundoff(x,C,rho=.0011):
    """Assume each normalized test and training vector moves at most rho in L2."""
    return 2*rho*(np.linalg.norm(x-C.mean(0),axis=-1)+np.linalg.norm(C[0]-C[1]))+4*rho*rho

def compare(d,z,heads,k,j):
    X=unit(np.concatenate([d[k],z[k][:,None]],1))
    native=np.concatenate([d['logits'][:,j],z['logits'][:,j,None]],axis=1).astype(float)
    native=native[...,0]-native[...,1]
    result={'native':native.mean(-1),'photo':native[:,:,0],'short':native[:,:,1]}
    for suffix in ('','_permuted','_random'):
        result['blankfit'+suffix]=contrast(X,heads[k+suffix])
    omitted=np.empty_like(result['blankfit'])
    for b in np.unique(d['breed']):
        use=d['breed']==b
        omitted[use]=contrast(X[use],heads[k+'_omit'][b-1])
    result['omitted']=omitted
    risk=np.abs(result['blankfit'])<=max_roundoff(X,heads[k])
    return result,risk

def report(d,z,heads,save=False):
    y,b=d['label'],d['breed']
    w=weights(y,b)
    print('Assigned',len(y),'Max replay errors',z['replay_delta'].max(),z['feature_delta'].max())
    print('Columns · accuracy blank/wrong/ink/right, then dual. Patterns cat, dog, follow, invert, tie')
    rows=[]
    for j,k in enumerate(MODELS):
        result,risk=compare(d,z,heads,k,j)
        t={name:outcomes(v,y) for name,v in result.items()}
        print(k)
        for name,a in t.items():
            c=a['correct']
            print(name, np.round(average(c,w),5), 'dual',round(w@a['dual'],6),
                  'patterns',np.round(average(a['patterns'],w),6),'ties',a['tie'].sum(0))
            if name in ('native','blankfit'):
                print('positive signed midpoint',w@(a['shared']>0),'mean signed midpoint',w@a['shared'],'mean word',w@a['word'])
                for s in [0,1]:
                    valid=y==s
                    print('species',s,'acc',average(c[valid],2*w[valid]),'dual',w[valid]@a['dual'][valid]*2)
        native,reader,omit=[t[name]['dual'] for name in ('native','blankfit','omitted')]
        print('Four cells: neither, native only, reader only, both',np.bincount(native+2*reader,minlength=4))
        print('Gain',w@(reader.astype(float)-native),'change after omission',w@(omit.astype(float)-reader))
        print('Near FP16 bound for dual',w@risk[:,[1,3]].any(1))
        lo=np.quantile(bootstrap(reader,y,b,seed=90210),.05)
        print('Lower 5th percentile',lo)
        if k=='clip':print('Primary gate passed?',bool(lo>.80 and w@t['blankfit']['correct'][:,0]>=.95))
        print('Largest absolute within-breed change after omission',
              max(abs(omit[ix].mean()-reader[ix].mean()) for _,_,ix,_ in strata(y,b)))
        for s,g,ix,weight in strata(y,b):
            rows.append(dict(model=k,species=s,breed=g,images=len(ix),weight=weight,
                             native=native[ix].sum(),blankfit=reader[ix].sum(),omitted=omit[ix].sum(),
                             weak=risk[ix][:,[1,3]].any(1).sum()))
    if save:
        with (HERE/'breeds.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)

if __name__=='__main__':
    import sys
    d,z=read()
    heads=fingerprint(fit(load_scores('primary')))
    report(d,z,heads,'--save' in sys.argv)
