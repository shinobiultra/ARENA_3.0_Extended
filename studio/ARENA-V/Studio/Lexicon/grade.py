"""Score word transplants. Axis order is photograph, method, recipient, donor, caption."""
from bank import ARMS,check,KEEP,WORDS,HERE
import numpy as np
import csv


def fraction(actual,prediction):
    a=np.asarray(actual,dtype=float)
    b=np.asarray(prediction,dtype=float)
    assert a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
    energy=np.sum(a*a)
    return 1-((a-b)**2).sum()/energy if energy>0 else np.nan


def values(d):
    # For each of the 56 orientations, collect all scores on every photo.
    v,u=np.where(~np.eye(8,dtype=bool))
    change=d['scores'].astype(float)-d['natural'].astype(float)[:,None,:,None,:]
    diff=change[:,:,v,u]  # [N,M,56,8]
    j=np.arange(56)
    gains=diff[:,:,j,u]-diff[:,:,j,v]
    keep=(np.arange(8)!=u[:,None])&(np.arange(8)!=v[:,None])
    gap=diff[:,:,keep].reshape(*gains.shape,6)
    other=gap-gap.mean(-1,keepdims=True)
    truth=np.array([KEEP.index(y) for y in d['true']])
    role=(truth[:,None]==v)+2*(truth[:,None]==u)
    h=d['activations'].astype(float)
    obs=h[:,u]-h[:,v]
    pred=np.broadcast_to(d['basis'][u]-d['basis'][v],obs.shape)
    return v,u,role,obs,pred,gains,other


def summarize(arms,role,gains,other,obs,pred,r):
    mask=role==r
    out=[]
    x=gains[:,0][mask]
    print('activation E',fraction(obs[mask],pred[mask]),
          'norm>.01',np.count_nonzero(np.linalg.norm(obs[mask],axis=-1)>.01),
          'min norm',np.linalg.norm(obs[mask],axis=-1).min())
    for j,key in enumerate(arms):
        a=gains[:,j][mask]
        q=dict(arm=key,n=len(a),E=fraction(x,a),positive=int((a>0).sum()),over1=int((a>1).sum()),
            minimum=a.min(),mean=a.mean(),rms_centered_others=np.sqrt(np.mean(other[:,j][mask]**2)))
        print(key,*(f'{k}={v:.6g}' for k,v in q.items() if k!='arm'))
        out.append(q)
    return out


def rule(activation,estimates):
    actual,fit,line,wrong,rev=estimates
    scores=[d['E'] for d in (actual,fit,line,wrong)]
    if not np.isfinite([activation,*scores]).all():return False
    return bool(activation>.5 and fit['E']>.5 and fit['E']>=max(line['E'],wrong['E'])+.2 and
                10*fit['over1']>9*fit['n'])


def report(d,save=False):
    v,u,role,obs,pred,gains,other=values(d)
    m=role==0
    assert (role.shape==(112,56)) and np.all(m.sum(1)==42)
    assert np.all(m.sum(0)==84)
    out=[]
    for j,name in enumerate(('neither','recipient','donor')):
        print(name)
        z=summarize(ARMS,role,gains,other,obs,pred,j)
        if j==0:
            print('planned decision',rule(fraction(obs[m],pred[m]),z))
        out.extend([dict(matches=name,**r) for r in z])
    rows=[]
    for j,(a,b) in enumerate(zip(v,u)):
        x=gains[:,0,j][m[:,j]]
        f=gains[:,1,j][m[:,j]]
        rows.append(dict(recipient=WORDS[a],donor=WORDS[b],n=len(f),actual=x.mean(),fitted=f.mean(),
                         over1=int((f>1).sum()),minimum=f.min(),E=fraction(x,f)))
    for k in ['minimum','over1','E']:
        print('lowest',k,*[f"{r['recipient']} → {r['donor']} {r[k]:.6g}" for r in rows if r[k]==min(q[k] for q in rows)])
    n=((gains[:,1]>1)&m).sum(1)
    photos=[dict(index=i,over1=c,minimum=g.min(),mean=g.mean()) for i,c,g in zip(
        d['index'],n,gains[:,1][m].reshape(112,42))]
    print('over 1 per image, min median max',n.min(),np.median(n),n.max())
    if save:
        for path,items in [('byrole',out),('transitions',rows),('photos',photos)]:
            with (HERE/(path+'.csv')).open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=items[0].keys(),lineterminator='\n')
                w.writeheader();w.writerows(items)

if __name__=='__main__':
    import sys
    d,errors=check()
    print('Repeat checks',{k:float(v) for k,v in errors.items()})
    report(d,'--save' in sys.argv)
