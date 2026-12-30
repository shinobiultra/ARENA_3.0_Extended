"""Optional SD v1.5 replay. Requires local weights. Never decodes a latent."""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from scenes import SALT,N,SMOKE,TIMES,descriptions,draw,alpha,check_row

HERE = Path(__file__).resolve().parent
REV = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'


def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def manifest(root,device,threads):
    import transformers, diffusers, safetensors
    items = (HERE/'weights.sha256').read_text().splitlines()
    for item in items:
        expected,path = item.split()
        if digest(root/path)!=expected:
            raise ValueError(f'Check version of {path} against {REV}.')
    codes={p:digest(HERE/p) for p in ['weights.sha256','Design.md','scenes.py','record.py']}
    return dict(model=REV,sources=codes,torch=torch.__version__,numpy=np.__version__,
                diffusers=diffusers.__version__,transformers=transformers.__version__,
                safetensors=safetensors.__version__,device=device,threads=threads,
                processor=torch.cuda.get_device_name() if device=='cuda' else 'cpu')


def component(cls,root,name,device):
    model=cls.from_pretrained(root/name,variant='fp16',use_safetensors=True,
                              local_files_only=True)
    return model.eval().to(device=device,dtype=torch.float32)


def condition(root,device):
    from transformers import CLIPTokenizer,CLIPTextModel
    tok=CLIPTokenizer.from_pretrained(root/'tokenizer',local_files_only=True)
    ids=tok(descriptions(),padding='max_length',max_length=77,return_tensors='pt').input_ids
    assert ids.shape==(6,77) and (ids[:,-1]==tok.eos_token_id).all()
    id2=ids[:4].view(2,2,77)
    changed=id2[:,0]!=id2[:,1]
    assert changed[0].sum()==2 and torch.equal(changed[0],changed[1])
    literal=changed[0]
    assert torch.equal(id2[:,0,literal],id2[:,1,literal].flip(1))
    assert tok.convert_ids_to_tokens(id2[0,0,literal].tolist())==['left</w>','right</w>']
    model=component(CLIPTextModel,root,'text_encoder',device)
    E=model(ids.to(device)).last_hidden_state
    assert E.shape==(6,77,768)
    original=E[:4].view(2,2,77,768)
    # [mention, literal source, rest source, position, feature]
    crossed=torch.where(literal.to(device)[None,None,None,:,None],
                        original[:,:,None],original[:,None,:])
    assert torch.equal(crossed[:,[0,1],[0,1]],original)
    early=int(literal.nonzero()[0,0])
    torch.testing.assert_close(original[:,0,:early],original[:,1,:early],atol=2e-5,rtol=0.)
    norms=(original[:,0]-original[:,1]).norm(dim=-1).cpu().numpy()
    return crossed,E[-2:],dict(tokens=ids.numpy(),dist=norms)


def load(root,device):
    from diffusers import UNet2DConditionModel,AutoencoderKL,DDPMScheduler
    mixed,mono,checks=condition(root,device)
    scheduler=DDPMScheduler.from_pretrained(root/'scheduler',local_files_only=True)
    assert scheduler.config.prediction_type=='epsilon'
    np.testing.assert_allclose(scheduler.alphas_cumprod.numpy(),alpha(),atol=1.e-6,rtol=0)
    vae=component(AutoencoderKL,root,'vae',device)
    assert abs(vae.config.scaling_factor-.18215)<1e-8
    unet=component(UNet2DConditionModel,root,'unet',device)
    assert unet.config.cross_attention_dim==768 and not unet.training
    return vae,unet,scheduler,mixed,mono,checks


def run(seed,models):
    vae,unet,scheduler,mixed,mono,checks=models
    device=mixed.device
    layout,drawings,noise=draw(seed)
    latent=[]
    for pic in drawings:
        pixels=torch.from_numpy(pic).to(device=device,dtype=torch.float32).permute(2,0,1)
        z=vae.encode((pixels[None]/127.5-1).contiguous()).latent_dist.mode()
        latent.append(.18215*z)
    z=torch.cat(latent)
    eps=torch.from_numpy(noise).to(device)[None].expand_as(z)
    assert z.shape==eps.shape==(4,4,32,32)
    noisy=[]
    for t in TIMES:
        a=float(alpha()[t])
        x=a**.5*z+(1-a)**.5*eps
        check=scheduler.add_noise(z,eps,torch.full((4,),t,device=device))
        torch.testing.assert_close(x,check,atol=2.e-5,rtol=0)
        noisy.append(x)
    check_delta=np.full(2,np.nan)
    def score(i,y,e,permutation=False):
        x=noisy[i][y:y+1]
        def forward(context):
            return unet(x,TIMES[i],encoder_hidden_states=context[None]).sample
        def loss(z):
            return (z.double()-eps[y:y+1].double()).square().mean().item()
        pred=forward(e)
        if permutation:
            other=forward(e.flip(0))
            check_delta[0]=(other-pred).abs().max().item()
            check_delta[1]=abs(loss(other)-loss(pred))
            assert check_delta[0]<.001,check_delta
        return -loss(pred)
    grid=np.full((2,2,2,2),np.nan)
    low=np.full((2,2,2),np.nan)
    color=np.full((2,2),np.nan)
    for y,m,l,r in np.ndindex(grid.shape):
        grid[y,m,l,r]=score(0,y,mixed[m,l,r],not any((y,m,l,r)))
    for y,m,d in np.ndindex(low.shape):
        low[y,m,d]=score(1,y,mixed[m,d,d])
    for y,c in np.ndindex(color.shape):
        color[y,c]=score(0,y+2,mono[c])
    assert all(np.isfinite(v).all() for v in (check_delta,grid,low,color))
    return dict(seed=seed,layout=layout,grid=grid,low=low,color=color,
                permutation=check_delta,**checks)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',choices=['smoke','test'],default='smoke')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    a=p.parse_args()
    if not __debug__: raise RuntimeError('Assertions required.')
    torch.set_num_threads(a.threads)
    torch.manual_seed(23)
    if a.device=='cuda':
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.cuda.reset_peak_memory_stats()
    a.out.mkdir(parents=True,exist_ok=True)
    m=json.dumps(manifest(a.weights,a.device,a.threads),sort_keys=True)
    def valid(seed):
        path=a.out/f'{seed}.npz'
        if not path.exists():return False
        with np.load(path,allow_pickle=False) as d:
            if d['seed']!=seed or str(d['manifest'])!=m:raise ValueError(f'Incompatible {seed}')
            check_row(d,seed)
        return True
    if a.panel=='test' and not valid(SMOKE):
        raise ValueError('Run the smoke seed first in the same folder.')
    seeds=[SMOKE] if a.panel=='smoke' else range(SALT,SALT+N)
    todo=[s for s in seeds if not valid(s)]
    start=time.monotonic()
    if todo:
        models=load(a.weights,a.device)
        print('Model and text checks passed',round(time.monotonic()-start,1),'sec',flush=True)
    for j,s in enumerate(todo,1):
        values=run(s,models)
        tmp=a.out/f'{s}.part'
        with tmp.open('wb') as f:np.savez_compressed(f,manifest=m,**values)
        os.replace(tmp,a.out/f'{s}.npz')
        assert valid(s)
        print(j,'of',len(todo),'new layouts',round(time.monotonic()-start,1),'sec',flush=True)
        if s==SMOKE:print('Permutation errors',values['permutation'])
    if a.device=='cuda':
        print('Peak bytes, allocated and reserved',torch.cuda.max_memory_allocated(),
              torch.cuda.max_memory_reserved())
    print('Complete',a.panel)


if __name__=='__main__':main()
