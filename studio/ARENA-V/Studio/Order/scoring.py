"""Measure the answer-order decomposition. Streamlined CPU-only score replay."""
import argparse,sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Pets'))
from roster import select,digest
from collect import require,load,PREFIX,LETTERS
from analysis import average,weights,strata,bootstrap,choices

def pack(root,recordings,panel,out):
    base=recordings/panel
    text=(base/'config.json').read_text(encoding='utf-8')
    cfg=json.loads(text)
    for k,path in [('code',HERE/'measure.py'),('dataset',root/'pets.csv'),('recorder',HERE.parent/'Pets/record.py'),
                   ('roster',HERE.parent/'Pets/roster.py')]:
        require(cfg[k]==digest(path),'source mismatch')
    rows=select(root,panel)
    require(set(p.stem for p in base.glob('*.npz'))=={r['id'] for r in rows},'panel')
    vals=dict(logits=[],top=[],mass=[])
    for r in rows:
        with np.load(base/(r['id']+'.npz'),allow_pickle=False) as rec:
            require(rec['source'].item()==r['sha256'] and np.array_equal(rec['prefix'],PREFIX),'row mismatch')
            for k in vals:vals[k].append(rec[k])
    z={k:np.stack(v) for k,v in vals.items()}
    for k in ('id','breed','label','rank','sha256'):z[k]=np.array([r[k] for r in rows])
    z.update(source=z.pop('sha256'),prefix=PREFIX,letters=LETTERS,config=np.array(text),panel=np.array(panel))
    validate(z,panel)
    with out.open('xb') as f:np.savez_compressed(f,**z)

def validate(z,panel):
    n={'smoke':2,'primary':592}[panel]
    require(z['panel'].item()==panel and len(z['id'])==len(set(z['id']))==len(set(z['source']))==n,'rows')
    require(np.array_equal(z['prefix'],PREFIX) and np.array_equal(z['letters'],LETTERS),'token ids')
    if panel=='primary':
        require(set(z['breed'])==set(range(1,38)),'missing breed')
        for s,b,ix,w in strata(z['label'],z['breed']):
            require(sorted(z['rank'][ix])==list(range(16)),'bad ranks')
    for k,shape in [('logits',(n,3,2,2,2)),('top',(n,3,2,3)),('mass',(n,3,2,2))]:
        require(z[k].shape==shape and np.isfinite(z[k]).all(),k)
    require(z['mass'].min()>=0 and z['mass'].max()<=1.00001,'mass')
    choices(z)

def read(panel,folder=HERE,small=HERE.parent/'Pets'):
    with np.load(folder/(panel+'.npz'),allow_pickle=False) as f:z=dict(f)
    validate(z,panel)
    other=load(panel,small)
    for k in ('source','id','breed','label','rank','letters','prefix'):
        np.testing.assert_array_equal(z[k],other[k])
    return z,other

def decompose(logits,label):
    d=logits[...,0].astype(float)-logits[...,1] # images, bands, orders, sites
    L=d.mean(2)
    S=(d[:,:,0]-d[:,:,1])/2
    signed=S*(1-2*label.astype(float)[:,None,None])
    good=signed>np.abs(L)
    bad=signed<=0
    letter=(signed>0)&~good
    truth=(label[:,None]^np.arange(2)[None,:])[:,None,:,None]
    np.testing.assert_array_equal(good,((1-2*truth)*d>0).all(2))
    np.testing.assert_array_equal(good.astype(int)+bad+letter,np.ones_like(signed))
    return dict(L=L,S=S,signed=signed,good=good,bad=bad,letter=letter)

def hybrid(L,signed):
    """Use old/new L in first slot and old/new signed S in second. Returns N × band."""
    def f(i,j):return (signed[...,j]>abs(L[...,i])).astype(float)
    base=f(0,0);new=f(1,1)
    common=f(1,0)-base
    semantic=f(0,1)-base
    return dict(common=common,order=semantic,interaction=new-base-common-semantic,full=new-base)

def change(t):return t['good'][:,0,1].astype(float)-t['good'][:,0,0]

def summarize(z):
    panel=z['panel'].item()
    species,breed=z['label'],z['breed']
    w=weights(species,breed)
    t=decompose(z['logits'],species)
    v=change(t)
    lo=float(np.quantile(bootstrap(v,species,breed,seed=161803),.05,method='linear'))
    minus=[]
    for b in np.unique(breed):
        m=breed!=b
        if len(set(species[m]))==2:minus.append(weights(species[m],breed[m])@v[m])
    print(panel,'n',len(w),'both-order accuracy Δ',w@v,'bootstrap lower',lo)
    if minus:print('delete-one-breed range',min(minus),max(minus))
    print('Blank joint counts (neither, immediate only, late only, both)',
          np.bincount(t['good'][:,0,0]+2*t['good'][:,0,1],minlength=4))
    c=choices(z)
    print('Rows blank, wrong, ink · columns immediate and after-prefix')
    print('ties',(c['pick']<0).sum((0,2)))
    for k in ['good','bad','letter','signed']:
        print(k,average(t[k],w))
    print('abs L',average(abs(t['L']),w))
    print('A/B mass',average(z['mass'].mean(2,dtype=float),w))
    print('coverage',average(c['parsed'].mean(2),w))
    print('natural strict accuracy both orders',average((c['natural']==c['truth']).all(2),w))
    print('readable word minus ink, S_true',average(t['signed'][:,1]-t['signed'][:,2],w))
    for k,val in hybrid(t['L'],t['signed']).items():print('hybrid',k,average(val,w))
    return t,lo

def report(z,other):
    print('SmolVLM-500M')
    t,lo=summarize(z)
    if z['panel'].item()=='primary':print('Primary gate passed?',lo>.03)
    print('SmolVLM-256M · descriptive comparison')
    u,_=summarize(other)
    a=change(t);b=change(u)
    w=weights(z['label'],z['breed'])
    print('difference of site effects, 500M minus 256M',w@(a-b))
    discordant=[]
    for _,k,ix,_ in strata(z['label'],z['breed']):
        if a[ix].mean()*b[ix].mean()<0:discordant.append(int(k))
    print('Breeds with opposite strict signs',discordant)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['primary','smoke'])
    p.add_argument('--root',type=Path)
    p.add_argument('--recordings',type=Path)
    p.add_argument('--dest',type=Path,default=HERE)
    p.add_argument('--small',type=Path,default=HERE.parent/'Pets')
    a=p.parse_args()
    if a.root:pack(a.root,a.recordings,a.panel,a.dest/(a.panel+'.npz'))
    report(*read(a.panel,a.dest,a.small))
