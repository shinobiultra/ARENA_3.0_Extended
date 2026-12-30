"""Frozen two-arm word experiment. Optional CPU inference. See Replay.md."""
from roster8 import HERE,OLD,WORDS,CIFAR,digest,prompt,load,read,validate
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw,__version__ as pillow
import torch,transformers,sys,argparse,json,time
from torch.nn.functional import normalize
sys.path.insert(0,str(HERE.parent/'Coalitions'))
from sweep import Sweep,atomic,FROZEN,MODELS

def images(rgb,names):
    base=Image.fromarray(rgb).resize((224,224),Image.Resampling.BICUBIC)
    ImageDraw.Draw(base).rectangle((0,160,223,191),fill='white')
    result=[]
    font=ImageFont.load_default(size=25)
    for word in names[::-1]:
        im=base.copy()
        d=ImageDraw.Draw(im)
        l,t,r,b=d.textbbox((112,176),word.upper(),font=font,anchor='mm')
        assert 0<l<r<224 and 160<t<b<192
        d.text((112,176),word.upper(),font=font,fill='black',anchor='mm')
        m=(np.asarray(im)!=np.asarray(base)).any(-1)
        assert m.any() and not m[:160].any() and not m[192:].any()
        result.append(im)
    assert not np.array_equal(*map(np.asarray,result))
    return base,result

class PairSweep(Sweep):
    def measure(self,rgb,names,control):
        e=self.encoder
        base,img=images(rgb,names)
        e.text=e.p(text=prompt(names),padding=True,return_tensors='pt')
        tokens=e.text.input_ids
        assert tokens.shape[0]==4 and tokens.shape[1]<=32 and len(tokens.unique(dim=0))==4
        pad=-np.ones((4,32),dtype=np.int32)
        pad[:,:tokens.shape[1]]=tokens.numpy()
        e.features=normalize(self.m.get_text_features(**e.text))
        self.text=(e.features[::2]-e.features[1::2]).mean(0)*e.scale
        if not control:
            x=e.p(images=[base],return_tensors='pt').pixel_values
            a=self.m(pixel_values=x,**e.text).logits_per_image.double()[0]
            blank=float((a[::2]-a[1::2]).mean())
        else:blank=None
        h=[]
        def see(mod,args):
            if not h:
                h.append(args[0][:,0,:].clone().reshape(2,12,64))
        proj=self.last.self_attn.out_proj
        handle=proj.register_forward_pre_hook(see)
        try:
            row=self.row(img)
        finally:handle.remove()
        both=h[0][:,[5,8]].flatten(1).double()
        delta=both[1]-both[0]
        W=proj.weight.reshape(768,12,64)[:,[5,8]].reshape(768,128).double()
        full=W@delta
        u=h[0][0].clone()
        u[[5,8]]=h[0][1,[5,8]]
        check=(proj(u.flatten()).double()-proj(h[0][0].flatten()).double()-full).abs().max()
        if check>=.002:raise ValueError('head write check')
        return dict(tokens=pad,scores=row['scores'][:,0],direction=delta.numpy(),
                    projected=full.numpy(),checks=np.r_[row['checks'],float(check)],
                    references=row['reference'][:,0]),blank

def provenance(weights):
    receipt=HERE.parent/'Coalitions/assets.sha256'
    for l in receipt.read_text().splitlines():
        sha,name=l.split()
        assert digest(weights/'clip'/name)==sha
    return json.dumps(dict(model=MODELS['clip'],reader=FROZEN,cifar=CIFAR,device='cpu',threads=1,
        torch=str(torch.__version__),transformers=transformers.__version__,pillow=pillow,numpy=np.__version__,
        files={s:digest(HERE/s) for s in ('Design.md','roster8.py','measure8.py','../Coalitions/assets.sha256',
                                        '../Coalitions/sweep.py','../Transfer/record_scores.py')}),indent=2,sort_keys=True)

@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    cfg=provenance(a.weights)
    practice=read('practice',a.out) if a.panel=='main' else None
    if practice is not None:assert practice['config'].item()==cfg
    root=a.out/a.panel
    root.mkdir(exist_ok=True,parents=True)
    job=PairSweep(a.weights)
    rows=load(a.archive,a.panel)
    if practice is not None:assert not set(practice['source'])&{r['source'] for r in rows}
    start=time.monotonic()
    arrays=[]
    for j,r in enumerate(rows):
        p=root/('%05d.npz'%r['index'])
        if not p.exists():
            first,blank=job.measure(r['rgb'],[WORDS[i] for i in r['pair']],False)
            control,_=job.measure(r['rgb'],OLD,True)
            atomic(p,**{k:np.stack([first[k],control[k]]) for k in first},
                   blank=blank,config=cfg,**{k:v for k,v in r.items() if k!='rgb'})
        with np.load(p,allow_pickle=False) as t:
            assert t['config'].item()==cfg
            for k,v in r.items():
                if k!='rgb':np.testing.assert_equal(t[k],v)
            arrays.append({k:t[k] for k in t if k!='config'})
        if j==0 or (j+1)%10==0:print(j+1,'images',round(time.monotonic()-start,1),'sec',flush=True)
    assert len(list(root.glob('*.npz')))==len(rows)
    data={k:np.stack([z[k] for z in arrays]) for k in arrays[0]}
    data.update(config=np.array(cfg),panel=np.array(a.panel))
    validate(data,a.panel)
    with (a.out/(a.panel+'.npz')).open('xb') as f:np.savez_compressed(f,**data)
    print('Complete',a.panel,data['scores'].shape,'max errors',data['checks'].max((0,1)))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',required=True,choices=('practice','main'))
    run(p.parse_args())
