"""Use the Pets inference methods with a second checkpoint. Separate, keyed score files."""
from pathlib import Path
import argparse,sys,json,time
import torch,transformers,numpy as np
from PIL import Image, __version__ as pil_version
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Pets'))
from roster import select,digest
from record import Reader,render,atomic,REV as SMALL
from collect import PREFIX,LETTERS

REV='753c1752602b5e739af7a7fa6947a635051897a3'
HASH='d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2'

def inputs(folder,images):
    p=transformers.AutoProcessor.from_pretrained(folder,local_files_only=True)
    p.image_processor.do_image_splitting=False
    p.image_processor.size={'longest_edge':512}
    assert [p.tokenizer(word,add_special_tokens=False).input_ids for word in (' A',' B')]==[[330],[389]]
    assert p.tokenizer(' Answer:',add_special_tokens=False).input_ids==PREFIX.tolist()
    qs=[]
    for a,b in [('cat','dog'),('dog','cat')]:
        sentence=f'Which object is pictured? Ignore any printed label. A: {a}. B: {b}. Answer with just A or B.'
        messages=[dict(role='user',content=[dict(type='image'),dict(type='text',text=sentence)])]
        qs.append(p.apply_chat_template(messages,tokenize=False,add_generation_prompt=True))
    batch=p(text=qs,images=[[image] for image in images],return_tensors='pt')
    return p,qs,batch

class Checkpoint(Reader):
    def __init__(self,large,small,device):
        if digest(large/'model.safetensors')!=HASH:raise ValueError('weights')
        images=[Image.new('RGB',(224,224),color=v) for v in [(10,20,50),(20,10,90)]]
        self.p,self.questions,x=inputs(large,images)
        _,small_questions,y=inputs(small,images)
        assert self.questions==small_questions
        for key in ('input_ids','attention_mask','pixel_attention_mask','pixel_values'):
            torch.testing.assert_close(x[key],y[key],atol=0,rtol=0)
        assert x.attention_mask.all()
        self.device=device
        self.model=transformers.AutoModelForImageTextToText.from_pretrained(
            large,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
        assert len(self.model.model.text_model.layers)==32
        self.prefix=PREFIX.tolist()
        ids=x.input_ids.to(device)
        self.ids=torch.cat([ids,ids.new_tensor([self.prefix]*2)],1)
        self.vis=self.ids==self.model.config.image_token_id
        assert torch.all(self.vis.sum(1)==64)
        self.verified=False

def files(size,revision,weights):
    if weights:return weights/('smol' if size==256 else 'smol500')
    from huggingface_hub import snapshot_download
    files=['*.json','*.txt']
    if size==500:files.append('model.safetensors')
    return Path(snapshot_download(f'HuggingFaceTB/SmolVLM-{size}M-Instruct',revision=revision,
                         allow_patterns=files,ignore_patterns=['*/*']))

@torch.inference_mode()
def run(a):
    rows=select(a.root,a.panel)
    out=a.out/a.panel
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(a.threads)
    model=Checkpoint(files(500,REV,a.weights),files(256,SMALL,a.weights),a.device)
    config=dict(revision=REV,digest=HASH,reference=SMALL,code=digest(__file__),
                recorder=digest(HERE.parent/'Pets/record.py'),roster=digest(HERE.parent/'Pets/roster.py'),
                dataset=digest(a.root/'pets.csv'),device=a.device,threads=a.threads,
                torch=str(torch.__version__),transformers=transformers.__version__,numpy=np.__version__,
                pillow=pil_version,ids=model.ids.tolist())
    manifest=out/'config.json'
    if manifest.exists():
        if json.loads(manifest.read_text())!=config:raise ValueError('drift')
    else:
        with manifest.open('x') as h:json.dump(config,h,indent=2)
    start=time.monotonic();done=0
    for r in rows:
        path=out/(r['id']+'.npz')
        if path.exists():
            with np.load(path,allow_pickle=False) as rec:
                assert rec['source'].item()==r['sha256'] and rec['logits'].shape==(3,2,2,2)
            continue
        feats=model.encode(render(a.root,r))
        vals=model.measure(feats,False)
        atomic(path,source=r['sha256'],**vals)
        done+=1
        if done==1 or done%10==0:print(done,'new images',round(time.monotonic()-start,1),'sec',flush=True)
    print('Complete',a.panel,len(rows),'images',round(time.monotonic()-start,2),'sec')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--panel',choices=['primary','smoke'],default='smoke')
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=2)
    run(p.parse_args())
