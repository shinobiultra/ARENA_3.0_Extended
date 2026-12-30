"""Finite ridge path with calibration selection. Reuses analyzed data. See Ridge.md."""
from pathlib import Path
import numpy as np
from replay import read,subset,moments,STUDIO
import argparse,csv
GRID=(0.,*(10.**k for k in range(-10,0)),np.inf)
RADIUS=.01

def path(R,d,grid=GRID):
    _,s,VT=np.linalg.svd(R,full_matrices=False)
    for penalty in grid:
        h=d if np.isinf(penalty) else VT.T@((VT@d)/(s*s+penalty))
        yield h/(d@h)

def unit_min(v,u0,z,r):
    """Minimum v·z' + u0 on the unit sphere with chord <= r from normalized z."""
    if not 0<=r<=2:raise ValueError('unit chord outside [0,2]')
    c=1-.5*r*r
    dot=(z@v)/np.linalg.norm(z,axis=-1)
    n=np.linalg.norm(v)
    tangent=np.maximum(n*n-dot*dot,0.)**.5
    boundary=c*dot-(1-c*c)**.5*tangent
    return np.where(-dot>=n*c,-n,boundary)+u0

def panel(x,y,w,mu,d,a,u,radius=RADIUS):
    v=u-a*(u@d)
    intercept=mu@(u-v)
    n=np.linalg.norm(v)
    z=x[:,1:]
    m=((z@v+intercept)*(1-2*y[:,None])).min(1)
    cap=np.where(y[:,None]==0,unit_min(v,intercept,z,radius),unit_min(-v,-intercept,z,radius))
    return dict(raw=w@(m>0),ball=w@(m>radius*n),sphere=w@(cap>0).all(1))

def evaluate(data):
    x,y,w=subset(data,0)
    cal=subset(data,1)
    test=subset(data,2)
    u=data['w']
    mu,d,R=moments(x,w)
    rows=[]
    for lam,a in zip(GRID,path(R,d),strict=True):
        norm=np.linalg.norm(u-a*(u@d))
        row=dict(penalty=lam,cost=(d@d)*np.linalg.norm(R@a)**2,
                 operator=np.linalg.norm(a)*np.linalg.norm(d),readout=norm,
                 calibration=panel(*cal,mu,d,a,u)['ball'])
        rows.append(row)
    q=np.array([r['calibration'] for r in rows])
    j=np.flatnonzero(q>=q.max()-1.e-12)[0]
    for i,(row,a) in enumerate(zip(rows,path(R,d),strict=True)):
        row.update(selected=int(i==j),**panel(*test,mu,d,a,u))
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--studio',default=STUDIO,type=Path)
    p.add_argument('--out',type=Path,help='Optional new file, existing results are protected')
    args=p.parse_args()
    rows=evaluate(read(args.studio))
    print('penalty   cost      operator  readout  cal     ordinary     ball     sphere')
    for r in rows:
        print('*' if r['selected'] else ' ',end=' ')
        print('{penalty:7g} {cost:8.6f}  {operator:6.2f} {readout:7.2f} {calibration:8.3%} {raw:8.3%} {ball:8.3%} {sphere:8.3%}'.format(**r))
    if args.out:
        with args.out.open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
