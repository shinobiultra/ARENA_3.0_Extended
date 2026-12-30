"""Reproduce the two-encoder study offline. See Design.md for the decision rule."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Pets'))
from roster import select,digest
from analysis import strata,weights,average,bootstrap
from collect import require

MODELS=['clip','sig']
BANDS=['blank','word','ink']
def validate(tape,panel):
    n=dict(primary=592,extension=3077,smoke=2)[panel]
    require(tape['panel'].item()==panel,'wrong panel')
    for k in ('id','source','label','breed','rank'):require(tape[k].shape==(n,),k)
    require(len(set(tape['id']))==len(set(tape['source']))==n,'non-unique')
    if panel!='smoke':
        require(set(tape['breed'])==set(range(1,38)),'missing breed')
        for s,b,ix,w in strata(tape['label'],tape['breed']):
            start=0 if panel=='primary' else 16
            require(sorted(tape['rank'][ix])==list(range(start,start+len(ix))),'ranks')
            if panel=='primary':require(len(ix)==16,'primary size')
    for name in ('logits','clip','sig'):
        require(np.isfinite(tape[name]).all(),'nonfinite')
    require(tape['logits'].shape==(n,2,3,2,2),'score shape')
    for j,(model,d) in enumerate(zip(MODELS,[512,768])):
        vec=tape[model].astype(np.float32)
        text=tape[model+'_text']
        require(vec.shape==(n,3,d) and text.shape==(4,d),'embedding shape')
        require(tape[model+'_tokens'].shape==(4,[8,64][j]),'caption shape')
        np.testing.assert_allclose(np.linalg.norm(vec,axis=-1),1,atol=.001,rtol=0)
        np.testing.assert_allclose(np.linalg.norm(text,axis=-1),1,atol=.00001,rtol=0)
        # Reconstruct from FP16 storage as a tolerance check only. Score FP32 forward logits.
        z=(vec.reshape(-1,d)@text.T)*tape[model+'_scale']+tape[model+'_bias']
        np.testing.assert_allclose(z.reshape(n,3,2,2),tape['logits'][:,j],atol=.08,rtol=0)

def pack(root,recordings,panel):
    rows=select(root,panel);p=recordings/panel
    require({x.stem for x in p.glob('*.npz')}=={'captions'}|{r['id'] for r in rows},'incomplete/extra rows')
    cfg=(p/'config.json').read_text(encoding='utf-8')
    c=json.loads(cfg)
    for k,f in [('dataset',root/'pets.csv'),('code',HERE/'record_scores.py'),
                ('renderer',HERE.parent/'Pets/record.py'),('roster',HERE.parent/'Pets/roster.py')]:
        require(c[k]==digest(f),'source drift')
    with np.load(p/'captions.npz',allow_pickle=False) as f:tape=dict(f)
    tape.update({k:np.array([r[k] for r in rows]) for k in ('id','breed','label','rank','sha256')})
    tape.update(panel=np.array(panel),config=np.array(cfg),source=tape.pop('sha256'))
    arrays={k:[] for k in ['logits',*MODELS]}
    for r in rows:
        with np.load(p/(r['id']+'.npz'),allow_pickle=False) as row:
            require(row['source'].item()==r['sha256'],'image mismatch')
            for k in arrays:arrays[k].append(row[k])
    tape.update({k:np.stack(v) for k,v in arrays.items()})
    validate(tape,panel)
    return tape

def load_scores(panel,folder=HERE):
    with np.load(folder/(panel+'.npz'),allow_pickle=False) as f:out=dict(f)
    validate(out,panel)
    return out

def score(tape):
    # [image, model, band, template, species] -> [image, model, band]
    z=tape['logits'].astype('float64')
    delta=(z[...,0]-z[...,1]).mean(-1)
    margin=delta*(1-2*tape['label'][:,None,None].astype(float))
    flips=(margin[:,:,2]>0)&(margin[:,:,1]<0)
    joint=flips.all(1)
    return margin,flips,joint

def effects(flips,species,breed):
    W=weights(species,breed)
    p=average(flips,W)
    observed=W@flips.all(1)
    expected=0
    for s,b,ix,w in strata(species,breed):
        expected+=w*np.prod(flips[ix].mean(0))
    return dict(clip=p[0],sig=p[1],joint=observed,pooled_cov=observed-np.prod(p),
                expected_same_breed=expected,within_breed_cov=observed-expected)

def report(tape,folder=None):
    panel=tape['panel'].item()
    species,breed=tape['label'],tape['breed']
    w=weights(species,breed)
    m,f,y=score(tape)
    e=effects(f,species,breed)
    lower=float(np.quantile(bootstrap(y,species,breed,seed=271828),.05,method='linear'))
    acc=average(m>0,w)
    print(panel,len(y),'assigned images')
    print('Blank, wrong word, scrambled ink · model order CLIP and SigLIP')
    print('accuracy',acc)
    print('ties',(m==0).sum(0))
    print('mean margin',average(m,w))
    print('mean word minus ink',average(m[:,:,1]-m[:,:,2],w))
    print('number of strict flips',f.sum(0),'joint',int(y.sum()))
    print('four cells (neither, CLIP only, SigLIP only, both)',np.bincount(f[:,0]+2*f[:,1],minlength=4))
    print('standardized', {k:float(v) for k,v in e.items()})
    print('one-sided bootstrap lower limit',lower)
    if panel=='primary':print('Both gates passed?',bool(lower>.01 and acc[:,0].min()>=.80))
    records=[]
    for s,b,ix,weight in strata(species,breed):
        records.append(dict(breed=b,name=tape['id'][ix[0]].rsplit('_',1)[0],species=['cat','dog'][s],
                          images=len(ix),weight=weight,clip_flips=f[ix,0].sum(),
                          sig_flips=f[ix,1].sum(),joint=y[ix].sum(),
                          clip_blank=(m[ix,0,0]>0).sum(),sig_blank=(m[ix,1,0]>0).sum()))
    print('breeds with zero observed joint events',sum(r['joint']==0 for r in records))
    if folder:
        with (folder/(panel+'-breeds.csv')).open('w',newline='',encoding='utf-8') as file:
            writer=csv.DictWriter(file,fieldnames=records[0],lineterminator='\n')
            writer.writeheader();writer.writerows(records)
    return e

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('panel',choices=['primary','extension','smoke'])
    p.add_argument('--root',type=Path)
    p.add_argument('--recordings',type=Path)
    p.add_argument('--dest',type=Path,default=HERE)
    p.add_argument('--save',action='store_true')
    a=p.parse_args()
    if a.root:
        z=pack(a.root,a.recordings,a.panel)
        with (a.dest/(a.panel+'.npz')).open('xb') as f:np.savez_compressed(f,**z)
    report(load_scores(a.panel,a.dest),a.dest if a.save else None)
