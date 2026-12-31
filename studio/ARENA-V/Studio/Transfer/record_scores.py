"""Generate the contrastive test panels, preserving features for secondary student studies."""
import argparse,sys,time,json
from pathlib import Path
import numpy as np
import torch,transformers
from PIL import __version__ as pil_version
from transformers import AutoProcessor,AutoModel

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Pets'))
from roster import select,digest
from record import render,atomic

MODELS={
    'clip':('openai/clip-vit-base-patch32','3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268',
            'pytorch_model.bin','a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f'),
    'sig':('google/siglip-base-patch16-224','7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed',
           'model.safetensors','2c63cb7d1f2e95ba501893cbb8faeb4ea9a3af295498d35097126228659c2af8')
}
CAPTIONS=['a photo of a cat.','a photo of a dog.','a cat.','a dog.']

class Encoder:
    def __init__(self,key,base,device):
        repo,revision,filename,sha=MODELS[key]
        if base:
            path=base/key
        else:
            from huggingface_hub import snapshot_download
            path=Path(snapshot_download(repo,revision=revision,
                allow_patterns=[filename,'*.json','*.txt','*.model'],ignore_patterns=['*/*']))
        if digest(path/filename)!=sha:raise ValueError('model weights')
        if key=='clip':
            from transformers import CLIPTokenizerFast,CLIPImageProcessor,CLIPProcessor
            p=CLIPProcessor(image_processor=CLIPImageProcessor.from_pretrained(path,local_files_only=True),
                            tokenizer=CLIPTokenizerFast.from_pretrained(path,local_files_only=True))
        else:
            p=AutoProcessor.from_pretrained(path,local_files_only=True,use_fast=False)
        self.p=p
        self.m=m=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.float32,
                                           attn_implementation='sdpa').to(device).eval()
        self.device=device
        self.key=key
        t=p(text=CAPTIONS,padding='max_length' if key=='sig' else True,return_tensors='pt').to(device)
        if key=='sig':assert t.input_ids.shape==(4,64)
        else:assert t.input_ids.size(0)==4 and t.input_ids.size(1)<=77
        assert t.input_ids.unique(dim=0).size(0)==4
        self.text=t
        self.features=torch.nn.functional.normalize(m.get_text_features(**t),dim=-1)
        self.scale=m.logit_scale.exp()
        self.bias=m.logit_bias if key=='sig' else torch.zeros((),device=device)
        self.checked=False
    def metadata(self):
        return dict(text=self.features.cpu().numpy(),tokens=self.text.input_ids.cpu().numpy(),
                    scale=float(self.scale),bias=float(self.bias))
    def score(self,images):
        x=self.p(images=images,return_tensors='pt').pixel_values.to(self.device)
        assert x.shape==(3,3,224,224)
        z=torch.nn.functional.normalize(self.m.get_image_features(pixel_values=x),dim=-1)
        logits=(z@self.features.T)*self.scale+self.bias
        if not self.checked:
            ref=self.m(pixel_values=x,**self.text)
            torch.testing.assert_close(logits,ref.logits_per_image,rtol=0,atol=.0002)
            torch.testing.assert_close(logits.T,ref.logits_per_text,rtol=0,atol=.0002)
            torch.testing.assert_close(z,ref.image_embeds,rtol=0,atol=.0001)
            self.checked=True
        if not torch.isfinite(logits).all() or not torch.isfinite(z).all():raise ValueError('nonfinite')
        return logits.reshape(3,2,2).cpu().numpy(),z.half().cpu().numpy()

@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    rows=select(a.root,a.panel)
    out=a.out/a.panel
    out.mkdir(parents=True,exist_ok=True)
    job=dict(models=MODELS,code=digest(__file__),renderer=digest(HERE.parent/'Pets/record.py'),
             roster=digest(HERE.parent/'Pets/roster.py'),dataset=digest(a.root/'pets.csv'),
             torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
             pillow=pil_version,device=a.device,threads=a.threads,captions=CAPTIONS)
    config=json.dumps(job,sort_keys=True,indent=2)
    manifest=out/'config.json'
    if manifest.exists():
        if manifest.read_text()!=config:raise ValueError('drift')
    else:
        with manifest.open('x') as h:h.write(config)
    models={k:Encoder(k,a.weights,a.device) for k in MODELS}
    metapath=out/'captions.npz'
    meta={k+'_'+key:v for k,m in models.items() for key,v in m.metadata().items()}
    if metapath.exists():
        with np.load(metapath,allow_pickle=False) as f:
            for k,v in meta.items():np.testing.assert_equal(f[k],v)
    else:atomic(metapath,**meta)
    start=time.monotonic();done=0
    for row in rows:
        path=out/(row['id']+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as f:
                assert f['source'].item()==row['sha256'] and f['logits'].shape==(2,3,2,2)
            continue
        images=render(a.root,row)
        z=[m.score(images) for m in models.values()]
        atomic(path,source=row['sha256'],logits=np.stack([r[0] for r in z]),
               clip=z[0][1],sig=z[1][1])
        done+=1
        if done==1 or done%25==0:print(done,'new images',round(time.monotonic()-start,1),'sec',flush=True)
    print('Complete',a.panel,len(rows),'images',round(time.monotonic()-start,2),'sec')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--panel',choices=['smoke','primary','extension'],default='smoke')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(p.parse_args())
