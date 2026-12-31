"""CIFAR-10 binary roster. No pickle loading and no extraction to disk."""
from pathlib import Path
import numpy as np
import hashlib, tarfile
HERE=Path(__file__).resolve().parent
CLASSES='airplane automobile bird cat deer dog frog horse ship truck'.split()
KEEP=[0,1,2,4,6,7,8,9]
WORDS=[CLASSES[i] for i in KEEP]
OLD=['cat','dog']
CIFAR='c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd'

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pairs():
    return [(u,v) for u in range(8) for v in range(u+1,8)]
def prompt(names):
    def article(word):
        return ('an ' if word[0] in 'aeiou' else 'a ')+word+'.'
    return [p+article(w) for p in ['a photo of ',''] for w in names]

def load(path,panel):
    if digest(path)!=CIFAR:raise ValueError('archive')
    with tarfile.open(path,'r:gz') as f:
        def extract(name):
            return f.extractfile('cifar-10-batches-bin/'+name).read()
        assert extract('batches.meta.txt').decode().split()==CLASSES
        buf=extract('test_batch.bin' if panel=='main' else 'data_batch_1.bin')
    arr=np.frombuffer(buf,np.uint8).reshape(10_000,3073)
    def row(j,a,b,r):
        rgb=arr[j,1:].reshape(3,32,32).transpose(1,2,0).copy()
        return dict(index=int(j),true=int(arr[j,0]),pair=[a,b],rep=r,rgb=rgb,
                    source=hashlib.sha256(rgb.tobytes()).hexdigest())
    if panel=='practice':return [row(i,0,1,i) for i in range(2)]
    def key(j):
        return hashlib.sha256(('studio-v5-eight|'+str(j)).encode('ascii')).hexdigest()
    rows=[]
    for i,c in enumerate(KEEP):
        candidates=sorted(np.flatnonzero(arr[:,0]==c),key=key)
        assert len(candidates)==1000
        for k,rival in enumerate(q for q in range(8) if q!=i):
            for r in range(4):
                rows.append(row(candidates[4*k+r],min(i,rival),max(i,rival),r))
    if len(set(r['source'] for r in rows))!=224:raise ValueError('duplicate pixels')
    return rows

def validate(data,panel):
    n={'practice':2,'main':224}[panel]
    assert data['panel'].item()==panel
    for k,dims in dict(index=(),true=(),pair=(2,),rep=(),source=(),scores=(2,8192),
                       direction=(2,128),projected=(2,768),checks=(2,8),
                       references=(2,3),blank=(),tokens=(2,4,32)).items():
        assert data[k].shape==(n,*dims),k
        if k!='source':assert np.isfinite(data[k]).all(),k
    assert np.all((data['checks']>=0)&(data['checks']<.002))
    np.testing.assert_allclose(data['scores'][:,:,[0,-1,5541]],data['references'],atol=.002,rtol=0)
    assert len(set(data['source']))==len(set(data['index']))==n
    if panel=='main':
        expected={(a,b,c,i) for a,b in pairs() for c in (KEEP[a],KEEP[b]) for i in range(4)}
        found={(*p,s,i) for p,s,i in zip(data['pair'],data['true'],data['rep'])}
        assert found==expected
        for col in (0,1):
            t=data['tokens'][:,col].reshape(n,-1)
            assert len(np.unique(t,axis=0))==[28,1][col]
        for p in pairs():
            m=(data['pair']==p).all(1)
            assert np.all(data['tokens'][m]==data['tokens'][m][0])

def read(panel,folder=HERE):
    with np.load(folder/(panel+'.npz'),allow_pickle=False) as f:d=dict(f)
    validate(d,panel)
    return d
