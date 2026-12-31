"""Run one panel of pinned CLIP feature measurements without network access."""
from pathlib import Path
import argparse, csv, sys, json, time, os
import numpy as np
import torch,transformers
from PIL import __version__ as pillow
from freeze import sha, read, HERE
from render import render
sys.path.insert(0,str(HERE.parent/'Transfer'))
from record_scores import Encoder,MODELS

def manifest(args):
    asset=HERE.parent/'Coalitions/assets.sha256'
    for line in asset.read_text(encoding='utf-8').splitlines():
        digest,name=line.split()
        assert sha(args.weights/'clip'/name)==digest,name
    assert sha(args.root/'roster.csv')==sha(HERE/'roster.csv')=='0046fd362e8f7e87792691c544813f481e1ae0b19f31d973d7afb35f8dd6a839'
    assert sha(HERE/'frozen.npz')=='519eaaedc0620cf633aa44d4e7f165ab017c31013ae05e1f23531c1be6b88f61'
    files=['freeze.py','Design.md','allocate.py','render.py','measure.py','roster.csv','frozen.npz',
           '../Coalitions/assets.sha256','../Transfer/record_scores.py','../Pets/record.py','../Pets/roster.py']
    return json.dumps(dict(model=MODELS['clip'],device='cpu',threads=1,
                           files={k:sha(HERE/k) for k in files},torch=str(torch.__version__),
                           pillow=pillow,numpy=np.__version__,transformers=transformers.__version__),
                      sort_keys=True,indent=2)

@torch.inference_mode()
def run(args):
    if not __debug__:raise SystemExit('Run with assertions.')
    torch.set_num_threads(1)
    cfg=manifest(args)
    with (HERE/'roster.csv').open(encoding='utf-8') as f:
        rows=[r for r in csv.DictReader(f) if r['panel']==args.panel]
    assert len(rows)==dict(smoke=2,main=2368)[args.panel]
    if args.panel=='main':
        path=args.out/'smoke'
        assert (path/'config.json').read_text(encoding='utf-8')==cfg
        assert {file.name for file in path.glob('*.npz')}=={'0000.npz','0001.npz'}
    dst=args.out/args.panel
    dst.mkdir(parents=True,exist_ok=True)
    file=dst/'config.json'
    if file.exists():assert file.read_text(encoding='utf-8')==cfg
    else:
        with file.open('x',encoding='utf-8',newline='') as f:f.write(cfg)
    e=Encoder('clip',args.weights,'cpu')
    f=read()
    contrast=(e.features.double()[::2]-e.features.double()[1::2]).mean(0)*e.scale.double()
    print('text comparison',float((contrast-torch.from_numpy(f['u'])).abs().max()),flush=True)
    np.testing.assert_allclose(contrast.numpy(),f['u'],atol=2e-5,rtol=0.)
    start=time.monotonic();done=0
    for i,r in enumerate(rows):
        target=dst/('%04d.npz'%i)
        if not target.exists():
            images=render(args.root/'pets'/(r['id']+'.jpg'),r['sha256'])
            inputs=e.p(images=images,return_tensors='pt').pixel_values
            assert inputs.shape==(18,3,224,224)
            out=e.m(pixel_values=inputs,**e.text)
            z=out.image_embeds
            assert z.shape==(18,512) and z.dtype==torch.float32 and torch.isfinite(z).all()
            logits=out.logits_per_image
            assert logits.shape==(18,4) and torch.isfinite(logits).all()
            diff=(e.scale*(z@e.features.T)-logits).abs().max()
            assert diff<.0002
            # Verify unmodified margin from the sealed direction and the model's four logits.
            actual=(logits.double()[:,::2]-logits.double()[:,1::2]).mean(1)
            raw=z.numpy().astype(float)
            norm=np.linalg.norm(raw,axis=1,keepdims=True)
            assert np.max(abs(norm-1))<2e-6
            unit=raw/norm
            delta=np.max(abs(actual.numpy()-unit@f['u']))
            assert delta<.0002
            tmp=target.with_suffix('.tmp')
            with tmp.open('wb') as stream:
                np.savez(stream,id=r['id'],source=r['sha256'],features=z.numpy(),logits=logits.numpy(),
                         residuals=np.array([float(diff),delta]),cfg=sha(file))
            os.replace(tmp,target)
            done+=1
        with np.load(target,allow_pickle=False) as t:
            assert t['id']==r['id'] and t['source']==r['sha256'] and t['cfg']==sha(file)
            assert t['features'].shape==(18,512) and np.isfinite(t['features']).all()
        if i==0 or (i+1)%25==0:print(i+1,done,'new',round(time.monotonic()-start,1),'sec',flush=True)
    print('Complete',args.panel,len(rows),'images',round(time.monotonic()-start,1),'sec')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','weights','out']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',choices=['smoke','main'],default='smoke')
    run(p.parse_args())
