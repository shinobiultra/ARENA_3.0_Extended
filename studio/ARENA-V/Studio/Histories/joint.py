"""Partial identification of response histories from published pair summaries."""
import csv, itertools
from pathlib import Path
import numpy as np
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy.sparse import csr_matrix
ROOT=Path(__file__).parent
KEYS=['C0','C1pre','C1post','C2pre','C2post','C3pre','C3post']
MODELS=['I2','I8','Q7']
def read(model):
    assert model in MODELS
    with open(ROOT/'conditions.csv',encoding='utf-8') as f:
        m=np.array([r[2:] for r in csv.reader(f) if r[0]==model],int)
    v={}
    with open(ROOT/'pairs.csv',encoding='utf-8') as f:
        for r in csv.reader(f):
            if r[0]!=model:continue
            key=(KEYS.index(r[1]),KEYS.index(r[2]))
            if key not in v:v[key]=np.zeros((2,4,4),int)
            v[key][['full','both_clear'].index(r[3]),'AESG'.index(r[4])]=r[5:]
    assert len(v)==9 and m.shape==(7,5)
    for (a,b),t in v.items():
        assert t.min()>=0 and np.all(t[0]>=t[1]) and t[0].sum()==900
        np.testing.assert_equal(t[0].sum(1),m[a,:4])
        np.testing.assert_equal(t[0].sum(0),m[b,:4])
    return m,v

def constraint_system(model):
    """x[g,a,b,c] for C0, Cg-pre, Cg-post. States 0..3 clear, 4..7 flagged."""
    m,v=read(model)
    G,A,B,C=np.indices((3,8,8,8)).reshape(4,-1)
    rows=[];y=[]
    def add(row,rhs):
        rows.append(row.astype(int));y.append(int(rhs))
    for g in range(3):
        which=G==g
        cols=(0,2*g+1,2*g+2)
        for t,state in zip(cols,(A,B,C)):
            add(which&(state>=4),m[t,4])
        for (i,s),(j,t) in itertools.combinations(zip(cols,(A,B,C)),2):
            for u,w in itertools.product(range(4),repeat=2):
                primary=which&(s%4==u)&(t%4==w)
                add(primary,v[i,j][0,u,w])
                add(primary&(s<4)&(t<4),v[i,j][1,u,w])
    for g in (1,2):
        # Link each expanded C0 margin to the first policy's C0 margin.
        for k in range(8):
            add(((G==g).astype(int)-(G==0).astype(int))*(A==k),0)
    full=np.array(rows)
    rhs=np.array(y)
    use=~(full[(rhs==0)&(full.min(1)>=0)]>0).any(0)
    return (G,A,B,C),full,rhs,use

def objectives(coords):
    G,A,B,C=coords
    for g in range(3):
        answer=(G==g)&(A%4==0)
        yield g,'both',answer&(B%4!=0)&(C%4!=0)
        yield g,'evidence',answer&(B%4==1)&(C%4==1)
        yield g,'clear',answer&(A==0)&(B==1)&(C==1)

def solve(full,rhs,use,event,sign):
    cost=event.astype(int)*sign
    matrix=csr_matrix(full[:,use])
    res=linprog(cost[use],A_eq=matrix,b_eq=rhs,method='highs')
    assert res.success,res.message
    val=round(res.fun)
    x=np.zeros(len(event),int)
    x[use]=np.rint(res.x).astype(int)
    if np.max(abs(full@x-rhs))>0 or cost@x!=val:
        alt=milp(cost[use],integrality=1,constraints=LinearConstraint(matrix,rhs,rhs),
                 bounds=Bounds(0,np.inf),options={'mip_rel_gap':0})
        assert alt.success
        x[use]=np.rint(alt.x).astype(int)
    assert (x>=0).all() and np.array_equal(full@x,rhs)
    return int(event@x),res.fun,res.eqlin.marginals,x


def certify(target):
    witnesses=[]
    proof=[]
    results=[]
    for model in MODELS:
        coords,full,y,use=constraint_system(model)
        for g,name,event in objectives(coords):
            result=[model,'C'+str(g+1),name]
            for sign in [1,-1]:
                n,f,d,x=solve(full,y,use,event,sign)
                # Independent of the solver's tolerance. A bound on the signed integer
                # target rounds up, whether the target is N or -N.
                weights=np.rint(d*2).astype(np.int64)
                assert np.all(weights@full[:,use]<=2*sign*event[use])
                assert (int(weights@y)+1)//2==n*sign
                witnesses.append(x.reshape(3,8,8,8))
                proof.append(weights)
                result.extend([int(weights@y)*sign/2,n])
            results.append(result)
    with (target/'bounds.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['model','policy','event','lower_relaxed','low','upper_relaxed','high'])
        writer.writerows(results)
    np.savez_compressed(target/'proof.npz',counts=np.stack(witnesses),dual2=np.stack(proof))
    print(len(results),'ranges with two witnesses each')

if __name__=='__main__':
    import sys
    if len(sys.argv)!=2:raise SystemExit('Pass an empty output directory for regenerated certificates.')
    folder=Path(sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    if list(folder.iterdir()):raise SystemExit('Use an empty output directory.')
    certify(folder)
