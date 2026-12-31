"""Combine complete FP32 recordings. Recheck a compact release without model packages."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from freeze import HERE,sha,read,READERS

def roster(panel):
    if panel not in ('main','smoke'):raise ValueError(panel)
    with (HERE/'roster.csv').open(encoding='utf-8') as stream:
        r=[k for k in csv.DictReader(stream) if k['panel']==panel]
    n=len(r)
    assert n==len(set(k['sha256'] for k in r))==len(set(k['id'] for k in r))==(2368 if panel=='main' else 2)
    a={k:np.array([t[k] for t in r],dtype=int if k in ('breed','rank','label') else str)
       for k in ('id','breed','rank','sha256','label')}
    a['y']=1-2*a.pop('label')
    assert set(a['y'])=={1,-1}
    if panel=='main':
        np.testing.assert_array_equal(a['rank'],np.tile(np.arange(64),37))
        np.testing.assert_array_equal(a['breed'],np.repeat(np.arange(1,38),64))
        y=a['y'].reshape(37,64)
        assert np.all(y==y[:,:1]) and (y[:,0]==1).sum()==12
    return a

def manifest(s):
    m=json.loads(s)
    assert m['model'][:2]==['openai/clip-vit-base-patch32','3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268']
    assert m['model'][3]=='a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'
    files=['freeze.py','Design.md','allocate.py','render.py','measure.py','roster.csv','frozen.npz',
           '../Coalitions/assets.sha256','../Transfer/record_scores.py','../Pets/record.py','../Pets/roster.py']
    assert m['files']=={k:sha(HERE/k) for k in files}
    assert m['device']=='cpu' and m['threads']==1

def materialize(z):
    f=read()
    assert z.dtype==np.float32 and z.shape[1:]==(18,512) and np.isfinite(z).all()
    x=z.astype(float)
    lengths=np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.max(abs(lengths-1))<2e-6
    x/=lengths
    out=x@f['v'].T+f['c']
    direct=x@f['u']
    for i,a in enumerate(f['a']):
        # Compute subtraction in coordinates on the score. Also check the
        # actual edited 512-vector on one full batch in every panel.
        delta=x@a-f['mu']@a
        np.testing.assert_allclose(direct-delta*(f['u']@f['d']),out[...,i],rtol=0,atol=1e-10)
        edited=x[0]-delta[0,:,None]*f['d']
        np.testing.assert_allclose(edited@f['u'],out[0,:,i],rtol=0,atol=1e-10)
    return dict(scores=out,gram=x@x.swapaxes(-1,-2))

def validate(a,panel):
    manifest(a['config'].item())
    ids=roster(panel)
    for k,item in ids.items():np.testing.assert_equal(item,a[k])
    n=len(ids['id'])
    assert tuple(a['readers'])==READERS
    for k,shape,dtype in [('scores',(n,18,4),float),('gram',(n,18,18),float),
                      ('logits',(n,18,4),np.float32),('residuals',(n,2),float)]:
        assert a[k].shape==shape and a[k].dtype==dtype and np.isfinite(a[k]).all(),k
    g=a['gram']
    np.testing.assert_allclose(g,g.swapaxes(-1,-2),rtol=0,atol=2e-12)
    np.testing.assert_allclose(np.diagonal(g,axis1=1,axis2=2),1.,rtol=0,atol=2e-12)
    assert np.linalg.eigvalsh(g).min()>-1e-10
    z=a['logits'].astype(float)
    parity=(z[...,::2]-z[...,1::2]).mean(-1)-a['scores'][...,0]
    np.testing.assert_allclose(abs(parity).max(1),a['residuals'][:,1],rtol=0,atol=1e-10)
    assert a['residuals'].min()>=0 and a['residuals'].max()<.0002
    # The joint Gram matrix of 18 embeddings and four readouts must also be PSD.
    f=read()
    raw=a['scores']-f['c']
    vv=np.broadcast_to(f['v']@f['v'].T,(n,4,4))
    total=np.block([[g,raw],[raw.swapaxes(-1,-2),vv]])
    assert np.linalg.eigvalsh(total).min()>-1.e-9

def load(panel='main',folder=HERE,extra=None):
    with np.load(Path(folder)/(panel+'.npz'),allow_pickle=False) as t:a=dict(t)
    validate(a,panel)
    if extra is not None:
        with np.load(extra,allow_pickle=False) as f:
            for k in ('config','id','sha256'):np.testing.assert_equal(f[k],a[k])
            for k,r in materialize(f['features']).items():np.testing.assert_allclose(r,a[k],rtol=0,atol=1.e-10)
    return a

def pack(raw,panel,dest,extra=None):
    base=raw/panel
    ids=roster(panel)
    n=len(ids['id'])
    paths=[base/('%04d.npz'%i) for i in range(n)]
    assert set(base.glob('*.npz'))==set(paths) and not list(base.glob('*.tmp'))
    cfg=base/'config.json'
    config=cfg.read_text(encoding='utf-8')
    manifest(config)
    if panel=='main':assert sha(cfg)==sha(raw/'smoke/config.json')
    arrays={k:[] for k in ('features','logits','residuals')}
    for i,path in enumerate(paths):
        with np.load(path,allow_pickle=False) as t:
            assert t['id']==ids['id'][i] and t['source']==ids['sha256'][i] and t['cfg']==sha(cfg)
            for k in arrays:arrays[k].append(t[k])
    arrays={k:np.stack(v) for k,v in arrays.items()}
    features=arrays.pop('features')
    common=dict(id=ids['id'],sha256=ids['sha256'],config=np.array(config))
    a=dict(ids,readers=np.array(READERS),config=common['config'],**arrays,**materialize(features))
    validate(a,panel)
    dest.mkdir(exist_ok=True,parents=True)
    with (dest/(panel+'.npz')).open('xb') as f:np.savez_compressed(f,**a)
    if extra is not None:
        with extra.open('xb') as f:np.savez_compressed(f,features=features,**common)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run with assertions.')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',choices=('main','smoke'))
    p.add_argument('--raw',type=Path,help='Combine a completed recording. Omit for read-only validation.')
    p.add_argument('--folder',type=Path,default=HERE)
    p.add_argument('--extra',type=Path,help='Optional file with all FP32 vectors. Write on creation or verify on replay.')
    args=p.parse_args()
    if args.raw:pack(args.raw,args.panel,args.folder,args.extra)
    a=load(args.panel,args.folder,args.extra)
    print(args.panel,len(a['id']),'images. Maximum absolute deviations for cached text logits and native contrast',a['residuals'].max(0))
    print(sha(args.folder/(args.panel+'.npz')))
    if args.extra:print('Optional vectors',sha(args.extra))
