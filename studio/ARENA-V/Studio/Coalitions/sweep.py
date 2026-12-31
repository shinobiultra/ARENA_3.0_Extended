"""Recompute 8,192 interventions for one slide at a time. CPU, local weights."""
from allocation import HERE,digest,select
import argparse,sys,csv,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont,__version__ as pillow
import torch,transformers
from torch.nn.functional import normalize
sys.path.insert(0,str(HERE.parent/'Transfer'))
from record_scores import Encoder,MODELS,render,atomic
from record import __file__ as rendering_path

ASSIGNED='7877ee21efbac4ef4113c4e19ad868af3ca244c2395beccea025813b1a1361ae'
FROZEN='3c49bba80eeb7aa7c5e50cc3930539a55b6bf5354b6ef2b12768314de1d45313'
BITS=((torch.arange(8192)[:,None]>>torch.arange(13))&1).bool()
MIXED=0b1010110100101

def photos(root,r,upper):
    p=root/'pets'/(r['id']+'.jpg')
    assert digest(p)==r['sha256']
    with Image.open(p) as raw:
        base=ImageOps.fit(raw.convert('RGB'),(224,224),Image.Resampling.BICUBIC)
    y=32 if upper else 160
    d=ImageDraw.Draw(base)
    d.rectangle((0,y,223,y+31),fill='white')
    images=[]
    for word in ('dog','cat'):
        x=base.copy()
        ImageDraw.Draw(x).text((112,y+16),word if upper else word.upper(),
           font=ImageFont.load_default(size=25),fill='black',anchor='mm')
        if not upper:np.testing.assert_equal(np.array(x),np.array(render(root,dict(r,label=int(word=='cat')))[1]))
        mask=(np.asarray(x)!=np.asarray(base)).any(-1)
        assert mask.any() and not mask[:y].any() and not mask[y+32:].any()
        images.append(x)
    return images

class Sweep:
    def __init__(self,models):
        self.encoder=e=Encoder('clip',models,'cpu')
        self.m=m=e.m
        self.v=m.vision_model
        self.last=self.v.encoder.layers[-1]
        assert len(self.v.encoder.layers)==12 and self.last.self_attn.num_heads==12
        h=HERE.parent/'Crossed/heads.npz'
        assert digest(h)==FROZEN
        with np.load(h,allow_pickle=False) as t:self.C=torch.from_numpy(t['clip'])
        self.text=(e.features[::2]-e.features[1::2]).mean(0)*e.scale

    def observe(self,z):
        x=z.double()
        probe=(x-self.C.mean(0))@(self.C[0]-self.C[1])
        return torch.stack([z@self.text,probe],1)

    def row(self,images):
        e=self.encoder
        px=e.p(images=images,return_tensors='pt').pixel_values
        assert px.shape==(2,3,224,224)
        # Read the actual concatenated head outputs, before the one projection bias.
        heads=[]
        def read(mod,args):
            heads.append(args[0][:,0,:].clone().reshape(2,12,64))
        handle=self.last.self_attn.out_proj.register_forward_pre_hook(read)
        try:
            out=self.m(pixel_values=px,**e.text,output_hidden_states=True)
        finally:handle.remove()
        h,=heads
        R=out.vision_model_output.hidden_states[-2][:,0]
        proj=self.last.self_attn.out_proj
        delta=h[1]-h[0]
        # Independent additive construction using the blocks of W_O.
        writes=torch.einsum('hd,khd->hk',delta.double(),proj.weight.double().reshape(768,12,64))
        writes=torch.cat([writes,(R[1:]-R[:1]).double()])
        # A fixed linear score on the pre-MLP residual has zero higher interactions.
        linear=self.m.visual_projection.weight.T@self.text
        lin_effect=writes@linear.double()
        intercept=(R[0]+proj(h[0].flatten())).double()@linear.double()
        scores=[];lin=[]
        for mask in BITS.split(512):
            z=torch.where(mask[:,:12,None],h[1],h[0]).flatten(1)
            u=torch.where(mask[:,12:13],R[1],R[0])+proj(z)
            lin.append((u@linear).double())
            v=u+self.last.mlp(self.last.layer_norm2(u))
            scores.append(self.observe(normalize(self.m.visual_projection(self.v.post_layernorm(v)))))
        scores=torch.cat(scores)
        diff=(torch.cat(lin)-(intercept+BITS.double()@lin_effect)).abs().max()
        # Independent end-to-end references. All DOG, all CAT and one mixed state.
        def reference(ref):
            a=ref.logits_per_image.double()
            native=(a[:,::2]-a[:,1::2]).mean(-1)
            dist=(ref.image_embeds.double()[:,None]-self.C).square().sum(2)
            return torch.stack([native,(dist[:,1]-dist[:,0])/2],1)
        ends=reference(out)
        direct=[]
        def replace(mod,args,output):
            # Use CAT as the actual recipient (bit 12 is one), replace some heads by DOG.
            x=output.clone()
            z=args[0][:,0].view(2,12,64)
            mixed=z[BITS[MIXED,:12].long(),torch.arange(12)].flatten()
            x[1,0]=torch.nn.functional.linear(mixed,mod.weight,mod.bias)
            direct.append(1)
            return x
        assert MIXED&4096
        handle=proj.register_forward_hook(replace)
        try:
            mixed=reference(self.m(pixel_values=px,**e.text))[1]
        finally:handle.remove()
        assert len(direct)==1
        ref=torch.cat([ends,mixed[None]])
        err=(scores[[0,-1,MIXED]]-ref).abs()
        diagnostics=torch.cat([err.flatten(),diff[None]])
        z=dict(scores=scores.numpy().astype('f4'),reference=ref.numpy(),
               checks=diagnostics.numpy(),linear=lin_effect.numpy())
        assert all(np.isfinite(a).all() for a in z.values())
        if z['checks'].max()>=.002:raise ValueError(z['checks'])
        return z

def config(a):
    assert digest(a.out/'assigned.csv')==ASSIGNED
    return dict(models=MODELS['clip'],reader=FROZEN,roster=ASSIGNED,
        smoke=digest(a.root/'pets.csv'),renderer=digest(rendering_path),device='cpu',threads=1,
        torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,pillow=pillow,
        sources={s:digest(HERE/s) for s in ('Design.md','allocation.py','sweep.py','gates.py','../Transfer/record_scores.py','../Pets/roster.py')})

@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    cfg=json.dumps(config(a),sort_keys=True,indent=2)
    manifest=a.out/'config.json'
    if manifest.exists():assert manifest.read_text(encoding='utf-8')==cfg
    else:
        with manifest.open('x',encoding='utf-8') as f:f.write(cfg)
    if a.panel!='smoke':
        assert (a.out/'smoke.npz').exists()
    if a.panel=='hold':
        from gates import choice,read
        assert json.loads((a.out/'choice.json').read_text())==choice(read('fit',a.out))
    if a.panel=='smoke':
        rows=select(a.root,'smoke')
        root=a.root
    else:
        root=a.out
        with (root/'assigned.csv').open() as f:
            rows=[r for r in csv.DictReader(f) if r['panel']==a.panel]
        for r in rows:
            for k in ('breed','label','rank'):r[k]=int(r[k])
    assert len(rows)==dict(smoke=2,fit=74,hold=148)[a.panel]
    folder=a.out/a.panel
    folder.mkdir(exist_ok=True)
    job=Sweep(a.models)
    data=[]
    start=time.monotonic()
    for i,r in enumerate(rows):
        p=folder/(r['id']+'.npz')
        if not p.exists():
            parts=[job.row(photos(root,r,upper)) for upper in ([False] if a.panel=='fit' else [False,True])]
            atomic(p,source=r['sha256'],**{k:np.stack([z[k] for z in parts]) for k in parts[0]})
        with np.load(p,allow_pickle=False) as f:
            assert f['source'].item()==r['sha256'] and f['checks'].max()<.002
            data.append(dict(f))
        if i==0 or (i+1)%10==0:print(i+1,'images',round(time.monotonic()-start,1),'sec',flush=True)
    tape={k:np.stack([z[k] for z in data]) for k in data[0]}
    tape.update(panel=a.panel,config=cfg,**{k:[r[k] for r in rows] for k in ('id','breed','label','rank')})
    with (a.out/(a.panel+'.npz')).open('xb') as f:np.savez_compressed(f,**tape)
    print('Complete',a.panel,tape['scores'].shape,'max errors',tape['checks'].max((0,1)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True,help='Existing Pets roster root')
    p.add_argument('--models',type=Path,required=True,help='Parent of the clip folder')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',choices=['smoke','fit','hold'],required=True)
    run(p.parse_args())
