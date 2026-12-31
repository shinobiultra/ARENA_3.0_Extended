"""Finite-panel decisions and cross-fitted subspace comparisons."""
from roster8 import HERE, OLD, WORDS, KEEP, digest, pairs, read
import numpy as np
import csv,json
G=(1<<5)|(1<<8)

def inspect(x,group=G,delta=.002):
    """Last axis mask. Return one assessment per scene and arm."""
    x=np.asarray(x,float)
    ids=np.arange(x.shape[-1]);ids=ids[(ids&group)==0]
    assert ids.size==x.shape[-1]//4
    T=x[...,-1]-x[...,0]
    effect=x[...,ids+group]-x[...,ids]
    slack=effect-.5*T[...,None]
    worst=slack.min(-1)
    endpoint=slack[...,[0,-1]].min(-1)
    return dict(T=T,minimum=worst,witness=ids[slack.argmin(-1)],mean=effect.mean(-1),
                median=np.median(effect,axis=-1),first=effect[...,0],last=effect[...,-1],
                endpoints=(endpoint>0)&(T>1),all=(worst>0)&(T>1),
                certain=(worst>3*delta)&(T>1+2*delta),
                possible=(worst>-3*delta)&(T>1-2*delta),
                failed=(slack<=0).sum(-1),ties=(slack==0).sum(-1))

def incidence(idx,k=8):
    u,v=np.asarray(idx).T
    assert np.all(u<v)
    a=np.eye(k)
    return a[u]-a[v]

def fit(X,Y):
    # The all-ones null is harmless only when the graph is connected.
    if np.linalg.matrix_rank(X)!=X.shape[1]-1:raise ValueError('disconnected comparison graph')
    z=np.linalg.lstsq(X,Y,rcond=None)[0]
    return z-z.mean(0)

def predictions(x,p,r):
    tr=r<2;te=~tr
    A=incidence(p)
    full=A[te]@fit(A[tr],x[tr])
    blind=np.zeros_like(full)
    means=np.zeros_like(full)
    for pair in pairs():
        relevant=np.all(p==pair,1)
        keep=tr&~relevant
        sel=relevant[te]
        assert relevant[tr].sum()==sel.sum()==4
        means[sel]=x[tr&relevant].mean(0)
        blind[sel]=A[te][sel]@fit(A[keep],x[keep])
    common=np.broadcast_to(x[tr].mean(0),full.shape)
    return dict(word=full,omitted=blind,pair=means,common=common)

def energy(x,rep):
    train=x[rep<2];test=x[rep>=2]
    # The rows are oriented differences. No recentering.
    _,_,v=np.linalg.svd(train,full_matrices=False)
    s=np.linalg.svd(test,compute_uv=False)
    total=np.sum(test**2)
    if not total>0:raise ValueError('no held displacement')
    held=(np.square(test@v.T).sum(0)/total).cumsum()
    np.testing.assert_allclose(s@s,total,rtol=1e-10)
    if held[0]>s[0]**2/total+1e-10:raise ArithmeticError('training fit better than optimal')
    return np.r_[held[[0,1,6]],s[0]**2/total]

def report(d,save=False):
    p,r=d['pair'],d['rep']
    n=len(p)
    assert n==224
    y=d['true']
    sign=np.where(y==np.array(KEEP)[p[:,0]],1,-1)
    blank=sign*d['blank']
    q=inspect(d['scores'])
    new,old=q['all'].T
    print('Assigned',n,'blank positive',sum(blank>0),'ties',sum(blank==0))
    print('New, old')
    for key in ['endpoints','all','certain','possible','failed','ties']:print(key,q[key].sum(0))
    print('T>1',(q['T']>1).sum(0),'T=1',(q['T']==1).sum(0))
    print('minimum slack',q['minimum'].min(0))
    for k in ['T','mean','first','last']:
        print('means',k,q[k].mean(0))
    print('median of scene median contributions',np.median(q['median'],axis=0))
    print('neither,new only,old only,both',np.bincount(new+2*old,minlength=4))
    print('primary decision',bool(new.sum()>=202 and (blank>0).sum()>=180))
    print('max errors',d['checks'].max((0,1)))
    rows=[]
    for a,b in pairs():
        m=(p==[a,b]).all(1)
        assert m.sum()==8
        rows.append(dict(positive=WORDS[a],negative=WORDS[b],first=int(new[m&(sign==1)].sum()),
                second=int(new[m&(sign==-1)].sum()),old=int(old[m].sum()),blank=int((blank[m]>0).sum()),
                T=float(q['T'][m,0].mean()),slack=float(q['minimum'][m,0].min())))
    print('pairs with unequal by-class pass count',sum(int(i['first']!=i['second']) for i in rows))
    print('held energy by dimension, 1, 2, 7, best possible held 1')
    for key in ['direction','projected']:
        for j in [0,1]:print(key,j,energy(d[key][:,j],r))
    x=d['direction'][:,0]
    z=predictions(x,p,r)
    test=x[r>=2]
    for k,v in z.items():
        print('explained energy',k,1-((test-v)**2).sum()/(test**2).sum())
    if save:
        def write(name,items):
            with (HERE/name).open('w',newline='',encoding='utf-8') as f:
                out=csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator='\n')
                out.writeheader();out.writerows(items)
        write('pairs.csv',rows)
        write('decisions.csv',[dict(index=d['index'][i],arm=['new','old'][j],truth=KEEP.index(y[i]),
                positive=WORDS[p[i,0]],negative=WORDS[p[i,1]],rep=r[i],blank_new=float(blank[i]),
                **{k:v[i,j] for k,v in q.items()}) for i in range(n) for j in range(2)])

def check(root=HERE):
    d=read('main',root)
    pilot=read('practice',root)
    assert not set(pilot['source'])&set(d['source'])
    assert pilot['config'].item()==d['config'].item()
    meta=json.loads(d['config'].item())
    for name,val in meta['files'].items():assert val==digest(HERE/name),name
    return d

if __name__=='__main__':
    import sys
    report(check(),'--save' in sys.argv)
