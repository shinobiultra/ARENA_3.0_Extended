"""Integrity checks and complementary word panel. No model downloads or GPU."""
from pathlib import Path
from heads import HERE,MODELS,digest,load_scores
from roster import select
from collect import require
import argparse,json,numpy as np

def compare(d,p,root,base):
    s=json.loads(d['config'].item())
    text=(base/'config.json').read_text(encoding='utf-8')
    cfg=json.loads(text)
    for k in ('dataset','roster','device','threads','torch','transformers','pillow','numpy','renderer'):
        require(s[k]==cfg[k],'source mismatch '+k)
    for key,path in [('dataset',root/'pets.csv'),('renderer',HERE.parent/'Pets/record.py'),
                     ('roster',HERE.parent/'Pets/roster.py'),('code',HERE/'display.py'),
                     ('encoders',HERE.parent/'Transfer/record_scores.py')]:
        require(cfg[key]==digest(path),'code mismatch '+key)
    require(cfg['encoders']==s['code'],'model driver mismatch')
    with np.load(base/'captions.npz',allow_pickle=False) as t:
        require(set(t)=={k+'_'+v for k in MODELS for v in ['tokens','text','scale','bias']},'captions missing')
        for k in t:np.testing.assert_equal(d[k],t[k])
    rows=select(root,p)
    for k in ('id','breed','label','rank','sha256'):
        np.testing.assert_equal(d['source' if k=='sha256' else k],[r[k] for r in rows])
    require(set(x.stem for x in base.glob('*.npz'))==set(d['id'])|{'captions'},'image roster')
    z={k:[] for k in ['clip','sig','logits','replay_delta','feature_delta']}
    for i,r in enumerate(rows):
        with np.load(base/(r['id']+'.npz'),allow_pickle=False) as a:
            require(a['source'].item()==r['sha256'],'source hash')
            logits=a['logits']
            assert logits.shape==(2,3,2,2)
            z['logits'].append(logits[:,0])
            z['replay_delta'].append(abs(logits[:,1:]-d['logits'][i,:,1:]).max((2,3)))
            z['feature_delta'].append([abs(a[k][1:].astype(float)-d[k][i,1:]).max() for k in MODELS])
            for k in MODELS:z[k].append(a[k][0])
    new={k:np.stack(v) for k,v in z.items()}
    new.update(config=np.array(text),panel=d['panel'],source=d['source'],id=d['id'])
    validate(d,new)
    return new

def validate(d,z):
    for k in ['source','panel','id']:np.testing.assert_array_equal(d[k],z[k])
    n=len(z['id'])
    for k,shape in [('clip',(n,512)),('sig',(n,768)),('logits',(n,2,2,2)),
                    ('replay_delta',(n,2,2)),('feature_delta',(n,2))]:
        require(z[k].shape==shape and np.isfinite(z[k]).all(),k)
    require(np.max(z['replay_delta'])<=.002,'failed replay')
    for j,k in enumerate(MODELS):
        x=z[k].astype(float)
        np.testing.assert_allclose(np.linalg.norm(x,axis=1),1,atol=.001,rtol=0)
        scores=(x@d[k+'_text'].T)*d[k+'_scale']+d[k+'_bias']
        np.testing.assert_allclose(scores.reshape(n,2,2),z['logits'][:,j],atol=.08,rtol=0)
    train=load_scores('primary')
    for k in ['id','source']:require(not set(d[k])&set(train[k]),'overlap with training')

def read(p='extension',folder=HERE,original=HERE.parent/'Transfer'):
    d=load_scores(p,original)
    with np.load(folder/(p+'.npz'),allow_pickle=False) as f:new=dict(f)
    validate(d,new)
    return d,new

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--root',required=True,type=Path)
    a.add_argument('--recordings',required=True,type=Path)
    a.add_argument('--original',default=HERE.parent/'Transfer',type=Path)
    a.add_argument('--dest',default=HERE,type=Path)
    a.add_argument('--panel',default='smoke',choices=['smoke','extension'])
    opts=a.parse_args()
    d=load_scores(opts.panel,opts.original)
    z=compare(d,opts.panel,opts.root,opts.recordings/opts.panel)
    with (opts.dest/(opts.panel+'.npz')).open('xb') as f:np.savez_compressed(f,**z)
    print(opts.panel,len(d['id']),'max logit discrepancy',z['replay_delta'].max(),'max feature discrepancy',z['feature_delta'].max())
