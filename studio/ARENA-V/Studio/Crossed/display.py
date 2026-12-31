"""Record the complementary printed word for the extension, plus two replay controls."""
import argparse,sys,json,time
from pathlib import Path
import numpy as np
import torch,transformers
from PIL import __version__ as pil_version
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Transfer'))
from record_scores import Encoder,MODELS,CAPTIONS,render,select,digest,atomic

def cross(root,r):
    blank,wrong,ink=render(root,r)
    base,right,_=render(root,dict(r,label=1-r['label']))
    np.testing.assert_array_equal(blank,base)
    v=np.asarray(blank)
    for x in (right,wrong,ink):
        a=np.asarray(x)
        np.testing.assert_array_equal(v[:160],a[:160])
        np.testing.assert_array_equal(v[192:],a[192:])
    assert not np.array_equal(wrong,right)
    return [right,wrong,ink]

@torch.inference_mode()
def run(a):
    rows=select(a.root,a.panel)
    out=a.out/a.panel
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    cfg=dict(code=digest(__file__),encoders=digest(HERE.parent/'Transfer/record_scores.py'),
             renderer=digest(HERE.parent/'Pets/record.py'),roster=digest(HERE.parent/'Pets/roster.py'),
             dataset=digest(a.root/'pets.csv'),device='cpu',threads=1,torch=str(torch.__version__),
             transformers=transformers.__version__,numpy=np.__version__,pillow=pil_version)
    manifest=out/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=cfg:raise ValueError('code mismatch')
    else:
        with manifest.open('x') as f:json.dump(cfg,f,indent=2)
    models=[Encoder(k,a.weights,'cpu') for k in MODELS]
    captions={k+'_'+key:v for k,m in zip(MODELS,models,strict=True) for key,v in m.metadata().items()}
    mp=out/'captions.npz'
    if mp.exists():
        with np.load(mp,allow_pickle=False) as f:
            for k,v in captions.items():np.testing.assert_equal(v,f[k])
    else:atomic(mp,**captions)
    start=time.monotonic();done=0
    for r in rows:
        path=out/(r['id']+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                assert f['source'].item()==r['sha256'] and f['logits'].shape==(2,3,2,2)
            continue
        images=cross(a.root,r)
        z=[model.score(images) for model in models]
        # Spot-check FP32-to-FP16 conversion on the first new row per process.
        exact={}
        if done==0:
            for key,model,(_,z16) in zip(MODELS,models,z,strict=True):
                x=model.p(images=images,return_tensors='pt').pixel_values
                f=torch.nn.functional.normalize(model.m.get_image_features(pixel_values=x),dim=-1)
                np.testing.assert_equal(f.half().numpy(),z16)
                exact[key+'_precision']=float(np.max(np.linalg.norm(f.numpy()-z16,axis=-1)))
        atomic(path,source=r['sha256'],logits=np.stack([a[0] for a in z]),clip=z[0][1],sig=z[1][1],**exact)
        done+=1
        if done==1 or done%25==0:print(done,'new images',round(time.monotonic()-start,1),'sec',flush=True)
    print('Complete',a.panel,len(rows),'images',round(time.monotonic()-start,2),'sec')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--panel',default='smoke',choices=['smoke','extension'])
    run(p.parse_args())
