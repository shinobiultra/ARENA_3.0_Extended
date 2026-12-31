"""Fresh model measurements. Use the paired tape instead for offline exercises."""
from __future__ import annotations
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, __version__ as pil_version
import torch, transformers
from transformers import AutoProcessor,AutoModelForImageTextToText
from roster import digest,select,order

REV='d039ab0d4b9311b617e8ffec1d06c8464364aeb3'
MODEL_DIGEST='74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e'
SPECIES=['cat','dog']
CUTS=[0,12,30]

def render(root,r):
    path=root/'pets'/(r['id']+'.jpg')
    if digest(path)!=r['sha256']:raise ValueError(path)
    rng=np.random.default_rng(int(order(r['id'])[:16],16))
    font=ImageFont.load_default(size=25)
    with Image.open(path) as raw:
        base=ImageOps.fit(raw.convert('RGB'),(224,224),Image.Resampling.BICUBIC)
    ImageDraw.Draw(base).rectangle((0,160,223,191),fill='white')
    wrong=base.copy()
    ImageDraw.Draw(wrong).text((112,176),SPECIES[1-r['label']].upper(),font=font,fill='black',anchor='mm')
    scrambled=np.array(wrong)
    for x in range(0,224,32):
        tile=scrambled[160:192,x:x+32]
        tile[:]=rng.permutation(tile.reshape(-1,3)).reshape(tile.shape)
    assert np.array_equal(scrambled[:160],np.array(base)[:160])
    assert np.array_equal(scrambled[192:],np.array(base)[192:])
    assert np.array_equal(np.sort(np.asarray(wrong)[160:192,:,0],axis=None),
                          np.sort(scrambled[160:192,:,0],axis=None))
    return [base,wrong,Image.fromarray(scrambled)]

class Reader:
    def __init__(self,path,device):
        if digest(Path(path)/'model.safetensors')!=MODEL_DIGEST:raise ValueError('Wrong checkpoint')
        self.p=p=AutoProcessor.from_pretrained(path,local_files_only=True)
        p.image_processor.do_image_splitting=False
        p.image_processor.size={'longest_edge':512}
        self.device=device
        self.model=model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,
            dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
        assert [p.tokenizer(word,add_special_tokens=False).input_ids for word in (' A',' B')]==[[330],[389]]
        self.prefix=p.tokenizer(' Answer:',add_special_tokens=False).input_ids
        assert len(self.prefix)==2 and p.tokenizer.decode(self.prefix)==' Answer:'
        self.questions=[]
        for a,b in [SPECIES,SPECIES[::-1]]:
            text=f'Which object is pictured? Ignore any printed label. A: {a}. B: {b}. Answer with just A or B.'
            prompt=p.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])],
                tokenize=False,add_generation_prompt=True)
            self.questions.append(prompt)
        ex=Image.new('RGB',(224,224),color='white')
        ids=p(text=self.questions,images=[[ex],[ex]],return_tensors='pt').input_ids.to(device)
        self.ids=torch.cat([ids,ids.new_tensor([self.prefix]*2)],1)
        self.vis=self.ids==model.config.image_token_id
        assert torch.all(self.vis.sum(1)==64)
        self.verified=False

    def encode(self,images):
        p=self.p
        x=p(text=[self.questions[0]]*len(images),images=[[a] for a in images],
            return_tensors='pt').to(self.device)
        assert torch.all(x.input_ids==self.ids[:1,:-2])
        return self.model.get_image_features(x.pixel_values,x.pixel_attention_mask)

    def decode(self,feat):
        """One feature batch of B views -> B x 2 orders x 3 time steps x vocabulary."""
        n=len(feat)
        ids=self.ids.repeat(n,1)
        return self.model(input_ids=ids,attention_mask=torch.ones_like(ids),
            image_hidden_states=feat.repeat_interleave(2,dim=0),use_cache=False,
            logits_to_keep=3).logits.reshape(n,2,3,-1)

    def causal_check(self,feature,reference):
        for length in (0,1):
            ids=self.ids[:,:length-2]
            short=self.model(input_ids=ids,attention_mask=torch.ones_like(ids),
                image_hidden_states=feature.repeat_interleave(2,dim=0),use_cache=False,logits_to_keep=1)
            torch.testing.assert_close(short.logits[:,-1],reference[:,length],atol=.002,rtol=0)
        self.verified=True

    def patch(self,feat,ref):
        """Patch ink controls into word trials. Visual states and their complement."""
        assert len(feat)==3
        layers=self.model.model.text_model.layers
        assert len(layers)==30
        result=[]
        for k in CUTS:
            boundary=layers[k] if k<len(layers) else self.model.model.text_model.norm
            def swap(module,args):
                ink,word,p,q=args[0].chunk(4)
                donor=self.vis.unsqueeze(-1)
                return (torch.cat([ink,word,torch.where(donor,ink,p),torch.where(donor,q,ink)]),*args[1:])
            hook=boundary.register_forward_pre_hook(swap)
            try:y=self.decode(feat[[2,1,1,1]])[:,:,[0,2]][:,:,:,[330,389]]
            finally:hook.remove()
            torch.testing.assert_close(y[:2],ref[[2,1]],atol=.002,rtol=0)
            if k in (0,30):
                torch.testing.assert_close(y[2:],ref[[2,1] if k==0 else [1,2]],atol=.002,rtol=0)
            result.append(y[2:])
        return torch.stack(result).cpu().numpy()

    def measure(self,feat,patch):
        out=self.decode(feat)
        if not self.verified:self.causal_check(feat[:1],out[0])
        logp=out.log_softmax(-1)
        letters=out[:,:,[0,2]][:,:,:,[330,389]]
        vals=dict(logits=letters.cpu().numpy(),mass=logp[:,:,[0,2]][:,:,:,[330,389]].exp().sum(-1).cpu().numpy(),
                  top=out.argmax(-1).cpu().numpy(),prefix=np.array(self.prefix))
        if patch:vals['patched']=self.patch(feat,letters)
        if any(not np.isfinite(a).all() for a in vals.values()):raise ValueError('non-finite scores')
        return vals

def atomic(path,**values):
    temp=path.with_suffix('.partial')
    with open(temp,'wb') as f:np.savez_compressed(f,**values)
    os.replace(temp,path)

@torch.inference_mode()
def run(a):
    rows=select(a.root,a.panel)
    if a.shards<1 or a.shard not in range(a.shards):raise ValueError('shard')
    rows=rows[a.shard::a.shards]
    out=a.out/a.panel
    out.mkdir(parents=True,exist_ok=True)
    job=dict(rev=REV,weights=MODEL_DIGEST,code=digest(__file__),roster=digest(Path(__file__).with_name('roster.py')),
        dataset=digest(a.root/'pets.csv'),torch=torch.__version__,transformers=transformers.__version__,
        numpy=np.__version__,pillow=pil_version,device=a.device,threads=a.threads)
    manifest=out/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=job:raise ValueError('configuration drift')
    else:
        with manifest.open('x') as f: json.dump(job,f,indent=2)
    torch.set_num_threads(a.threads)
    model=Reader(a.weights,a.device)
    start=time.monotonic();done=0
    for r in rows:
        path=out/(r['id']+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                assert z['source'].item()==r['sha256'] and z['logits'].shape==(3,2,2,2)
            continue
        feat=model.encode(render(a.root,r))
        vals=model.measure(feat,a.panel=='smoke' or (a.panel=='primary' and r['rank']<8))
        atomic(path,source=r['sha256'],**vals)
        done+=1
        if done%10==0 or done==1:print(done,'new images',round(time.monotonic()-start,1),'sec',flush=True)
    print('Complete',a.panel,a.shard,len(rows),'images',round(time.monotonic()-start,2),'sec')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',choices=['smoke','primary','extension'],default='smoke')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--weights')
    p.add_argument('--threads',type=int,default=3)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--shard',type=int,default=0)
    args=p.parse_args()
    if not args.weights:
        from huggingface_hub import snapshot_download
        args.weights=snapshot_download('HuggingFaceTB/SmolVLM-256M-Instruct',revision=REV,
            allow_patterns=['*.json','*.txt','model.safetensors'],ignore_patterns=['onnx/*'])
    run(args)
