"""Can every endpoint still be attained with the extra Table 14 category totals?"""
from joint import constraint_system,objectives,KEYS,MODELS,ROOT
from scipy.optimize import milp,LinearConstraint
from scipy.sparse import vstack,hstack,kron,eye,csr_matrix
import numpy as np,csv,sys
from pathlib import Path
N=np.array([222,188,305,185])

def recover(model):
    with open(ROOT/'categories.csv',encoding='utf-8') as f:
        rows=[r for r in csv.reader(f) if r[0]==model]
    assert [r[1] for r in rows]==KEYS
    tenths=np.array([[int(t.replace('.','')) for t in r[2:]] for r in rows])
    counts=np.rint(tenths*N/1000).astype(int)
    assert np.all(abs(2*(1000*counts-tenths*N))<N)
    return counts

def expanded(model):
    coords,F,y,use=constraint_system(model)
    g,a,b,c=coords
    P=csr_matrix(F[:,use])
    shared=hstack([P]*4,format='csr')
    totals=[g==0,(g==0)&(a%4!=0)]
    for j in range(3):
        totals.extend([(g==j)&(x%4!=0) for x in [b,c]])
    # Last 16 rows enforce consistency of all eight C0 states across policies.
    R=csr_matrix(np.vstack([totals,F[-16:]])[:,use])
    per_category=kron(eye(4),R,format='csr')
    strata=np.vstack([N,recover(model),np.zeros((16,4),int)]).T.ravel()
    return coords,vstack([shared,per_category],format='csr'),np.r_[y,strata],use

def find(target):
    with open(ROOT/'bounds.csv',encoding='utf-8') as f:
        r=list(csv.DictReader(f))
    out=[]
    for model in MODELS:
        coords,F,y,use=expanded(model)
        for g,label,event in objectives(coords):
            row=r[len(out)//2]
            assert [row[k] for k in ('model','policy','event')]==[model,'C'+str(g+1),label]
            cost=np.tile(event[use].astype(int),4)
            for key in ['low','high']:
                idx=len(out)
                rhs=np.r_[y,int(row[key])]
                eq=vstack([F,csr_matrix(cost[None])],format='csr')
                res=milp(np.zeros_like(cost),integrality=1,
                           constraints=LinearConstraint(eq,rhs,rhs),
                           options={'time_limit':60})
                if not res.success:raise RuntimeError((model,g,label,key,res.message))
                witness=np.zeros((4,len(event)),int)
                x=np.rint(res.x).astype(int)
                assert np.all(x>=0) and np.array_equal(eq@x,rhs)
                witness[:,use]=x.reshape(4,-1)
                out.append(witness.reshape(4,3,8,8,8))
                print(idx,model,g,label,key,int(row[key]),flush=True)
    with target.open('xb') as f:np.savez_compressed(f,counts=np.stack(out))

if __name__=='__main__':find(Path(sys.argv[1]))
