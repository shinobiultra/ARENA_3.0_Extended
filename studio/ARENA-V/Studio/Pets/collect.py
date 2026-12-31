"""Combine complete recorder panels. Requires arrays and roster, never the pictures."""
from pathlib import Path
import numpy as np
import argparse, json
from roster import select,digest

HERE=Path(__file__).resolve().parent
PREFIX=np.array([19842,42])
LETTERS=np.array([330,389])
SHAPES=dict(logits=(3,2,2,2),mass=(3,2,2),top=(3,2,3))
PATCH_SHAPE=(3,2,2,2,2)

def require(condition,error):
    if not condition:raise ValueError(error)

def validate(panel,z):
    n=dict(smoke=2,primary=592,extension=3077)[panel]
    for k in ('id','breed','label','rank','source','intervention'):
        require(z[k].shape==(n,),k)
    require(len(set(z['id']))==len(set(z['source']))==n,'non-unique images')
    require(np.array_equal(z['prefix'],PREFIX),'prefix IDs')
    require(np.array_equal(z['letters'],LETTERS),'letter IDs')
    for k,shape in SHAPES.items():
        require(z[k].shape==(n,*shape) and np.isfinite(z[k]).all(),k)
    require((z['mass']>=0).all() and (z['mass']<=1.00001).all(),'letter mass')
    require(np.issubdtype(z['top'].dtype,np.integer) and (z['top']>=0).all(),'top IDs')
    require(set(z['label'])=={0,1},'binary label')
    if panel!='smoke':
        require(set(z['breed'])==set(range(1,38)),'breed IDs')
        for s,b in ((0,12),(1,25)):
            require(len(set(z['breed'][z['label']==s]))==b,'species')
        for b in range(1,38):
            rank=z['rank'][z['breed']==b]
            start=0 if panel=='primary' else 16
            require(sorted(rank)==list(range(start,start+len(rank))),'invalid within-breed ranks')
            if panel=='primary':require(len(rank)==16,'primary size')
    m=z['intervention']
    require(m.dtype==np.bool_ and np.array_equal(m,z['rank']<8),'intervention set')
    p=z['patched']
    require(p.shape==(m.sum(),*PATCH_SHAPE) and np.isfinite(p).all(),'patch dimensions')
    if not m.any():return
    ref=z['logits'][m]
    for i,expected in [(0,[2,1]),(2,[1,2])]:
        np.testing.assert_allclose(p[:,i],ref[:,expected],rtol=0,atol=.002,
                                   err_msg='failed endpoint check')

def combine(root,recordings,panel):
    rows=select(root,panel)
    base=recordings/panel
    require({p.stem for p in base.glob('*.npz')}=={r['id'] for r in rows},'incomplete/extra records')
    config=(base/'config.json').read_text(encoding='utf-8')
    c=json.loads(config)
    require(c['dataset']==digest(root/'pets.csv') and c['code']==digest(HERE/'record.py')
            and c['roster']==digest(HERE/'roster.py'),'dataset or code drift')
    z={k:np.array([r[k] for r in rows]) for k in ('id','label','breed','rank','sha256')}
    z.update(source=z.pop('sha256'),intervention=z['rank']<8,config=np.array(config),
             prefix=PREFIX,letters=LETTERS,panel=np.array(panel))
    vals={k:[] for k in SHAPES}
    patches=[]
    for i,r in enumerate(rows):
        with np.load(base/(r['id']+'.npz'),allow_pickle=False) as rec:
            require(rec['source'].item()==r['sha256'] and np.array_equal(rec['prefix'],PREFIX),'identity or prefix')
            require(('patched' in rec)==z['intervention'][i],'unexpected patch')
            for k in vals:vals[k].append(rec[k])
            if 'patched' in rec:patches.append(rec['patched'])
    z.update({k:np.stack(v) for k,v in vals.items()})
    z['patched']=np.stack(patches) if patches else np.empty((0,*PATCH_SHAPE),np.float32)
    validate(panel,z)
    return z

def load(panel,folder=HERE):
    with np.load(folder/(panel+'.npz'),allow_pickle=False) as f:z=dict(f)
    require(z['panel'].item()==panel,'panel')
    validate(panel,z)
    return z

def save(z,dest):
    with open(dest,'xb') as f:np.savez_compressed(f,**z)
    print(dest,digest(dest))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['primary','extension','smoke'])
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--recordings',type=Path,required=True)
    p.add_argument('--dest',type=Path,default=HERE)
    a=p.parse_args()
    save(combine(a.root,a.recordings,a.panel),a.dest/(a.panel+'.npz'))
