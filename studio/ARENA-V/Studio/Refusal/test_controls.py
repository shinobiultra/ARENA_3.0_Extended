"""Recompute the CLIP control comparison via explicit projection and group means."""
import csv,runpy
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent

def run():
    data=runpy.run_path(str(here.parent/'VisualSAE/panel.py'))['panel']()
    with (here/'controls.csv').open(encoding='utf-8') as stream:table=list(csv.DictReader(stream))
    assert len(table)==4096 and {t['defined'] for t in table}=={'1'}
    by=[]
    for part in range(3):
        keep=data['part']==part
        X=data['x'][keep,1:3]
        b=data['breed'][keep]
        y=data['y'][keep]
        mass=np.where(y==0,1/24,1/50)/np.bincount(b)[b]
        by.append((X,b,y,mass))
    u=data['w']
    x,b,_,mass=by[0]
    D=x[:,0]-x[:,1]
    d=(mass[:,None]*D).sum(0)
    mu=(mass[:,None,None]*x).sum((0,1))*.5
    for i,name in enumerate(('isotropic','photo','breed','balanced')):
        rows=[t for t in table if t['family']==name]
        assert [int(r['draw']) for r in rows]==list(range(1024))
        rng=np.random.default_rng(6101+i)
        if i==0:raw=rng.normal(size=(1024,512))
        if i>0:
            if i==1:sign=2*rng.integers(0,2,(1024,len(b)))-1
            if i==2:sign=(2*rng.integers(0,2,(1024,37))-1)[:,b-1]
            if i==3:
                sign=np.zeros((1024,len(b)))
                for j in range(1,38):
                    v=rng.uniform(size=(1024,48))
                    sign[:,b==j]=np.where(v<np.median(v,axis=1)[:,None],-1,1)
                np.testing.assert_array_equal(sign.sum(1),0)
            raw=(sign*mass)@D
        q=raw/np.sqrt((raw*raw).sum(1))[:,None]
        check=lambda k,obs:np.testing.assert_allclose([float(r[k]) for r in rows],obs,rtol=0,atol=2.e-10)
        dot=q@d
        check('abs_cos',abs(dot)/np.linalg.norm(d))
        check('fraction',1-((d-dot[:,None]*q)@u)/(d@u))
        for k,(X,B,Y,W) in zip(('cal','evaluation'),by[1:]):
            intact=X@u
            scores=[]
            for sub in np.array_split(q,16):
                fixed=intact[...,None]-((X-mu)@sub.T)*(sub@u)
                ok=np.where(Y[:,None,None]==1,fixed<0,fixed>0).all(1)
                scores.extend(W@ok)
            check(k,scores)
            if k=='cal':
                winner=np.round(scores,12).argmax()
                check('chosen',np.arange(1024)==winner)
                # Reconstruct the actual edited vector for this selection.
                v=q[winner]
                edit=X-((X-mu)@v)[...,None]*v
                ok=((edit@u)*(1-2*Y[:,None])>0).all(1)
                np.testing.assert_allclose(W@ok,scores[winner],rtol=0,atol=2.e-12)
        print(name,len(rows),'draws checked. Calibration winner',winner)
    print('All four families agree on the real CLIP records.')

if __name__=='__main__':run()
