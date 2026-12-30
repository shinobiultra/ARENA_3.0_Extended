"""Offline participant choice and holdout checks. No optional model imports."""
from pathlib import Path
import numpy as np
import csv,hashlib,json
HERE=Path(__file__).resolve().parent
ALL=8191
SINGLES=1<<np.arange(13)

def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def validate(d,p,folder):
    n,k=dict(smoke=(2,2),fit=(74,1),hold=(148,2))[p]
    assert d['panel'].item()==p
    cfg=json.loads(d['config'].item())
    for name,value in cfg['sources'].items():assert digest(HERE/name)==value,name
    assert cfg['reader']==digest(HERE.parent/'Crossed/heads.npz')
    if p!='smoke':
        assert cfg['roster']==digest(folder/'assigned.csv')
        with (folder/'assigned.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['panel']==p]
        for col in ['id','source','breed','label','rank']:
            r='sha256' if col=='source' else col
            np.testing.assert_array_equal(d[col].astype(str),[row[r] for row in rows])
    assert len(set(d['id']))==len(set(d['source']))==n
    for name,dims in dict(scores=(8192,2),checks=(7,),linear=(13,),reference=(3,2)).items():
        assert d[name].shape==(n,k,*dims) and np.isfinite(d[name]).all(),name
    assert d['checks'].min()>=0 and d['checks'].max()<.002
    x=d['scores'][:,:,[0,8191,5541]]
    assert np.max(np.abs(x-d['reference']))<.002

def read(p,folder=HERE):
    with np.load(folder/(p+'.npz'),allow_pickle=False) as f:d=dict(f)
    validate(d,p,folder)
    return d

def weights(y,b):
    w=np.zeros(len(y))
    assert set(y)=={0,1}
    for v in (0,1):
        ids=np.unique(b[y==v])
        for g in ids:
            keep=b==g
            assert np.all(y[keep]==v)
            w[keep]=.5/len(ids)/keep.sum()
    np.testing.assert_allclose(w.sum(),1)
    return w

def mean(d,keep=None):
    if keep is None:keep=np.ones(len(d['breed']),bool)
    w=weights(d['label'][keep],d['breed'][keep])
    return np.tensordot(w,d['scores'][keep].astype(float),axes=(0,0))

def margins(x):
    """Last axis is mask. Return total, all first and all last contributions."""
    assert x.shape[-1]==8192
    return x[...,ALL]-x[...,0],x-x[...,0,None],x[...,ALL,None]-x[...,::-1]

def choice(d):
    assert d['panel'].item()=='fit'
    t,f,l=margins(mean(d)[0,:,0])
    h=int(np.argmax(f[SINGLES[:12]]))
    return dict(head=h,T=round(float(t),8),F=round(float(f[1<<h]),8),L=round(float(l[1<<h]),8),
                archive=hashlib.sha256(d['scores'].tobytes()).hexdigest())

if __name__=='__main__':
    import sys
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
    pick=choice(read('fit',folder))
    file=folder/'choice.json'
    if file.exists():assert pick==json.loads(file.read_text())
    elif folder!=HERE:
        with file.open('x') as f:json.dump(pick,f,indent=2)
    else:raise FileNotFoundError('missing frozen choice')
    print(pick)
