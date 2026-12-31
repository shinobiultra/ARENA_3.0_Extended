"""Optional local measurement with unmodified SmolVLM. One scene in memory at a time."""
from pathlib import Path
import argparse,hashlib,time,json
import numpy as np
import torch,transformers,PIL
from panels import question as original, geometry, render
books = [('hidden','red','blue'), ('red','hidden','blue'),
         ('hidden','blue','red'), ('blue','hidden','red')] * 2
orders = ['ABC']*4 + ['BAC']*4

def question(b, q):
    parts = dict(zip("ABC", books[b]))
    options = " ".join(f"{letter}: {parts[letter]}." for letter in orders[b])
    return original(0,q).split("A: red.")[0] + options + " Answer with just one letter."

MODELS={
    256:('d039ab0d4b9311b617e8ffec1d06c8464364aeb3','74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e',30),
    500:('753c1752602b5e739af7a7fa6947a635051897a3','d05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2',32)
}
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

@torch.inference_mode()
def run(a):
    assert __debug__ and len({geometry(i) for i in range(76)})==76 and a.size==500
    torch.set_num_threads(a.threads)
    rev,sha,depth=MODELS[a.size]
    folder=a.weights
    if not folder:
        from huggingface_hub import snapshot_download
        folder=Path(snapshot_download(f'HuggingFaceTB/SmolVLM-{a.size}M-Instruct',revision=rev,
                    allow_patterns=['*.json','*.txt','model.safetensors'],ignore_patterns=['*/*']))
    assert digest(folder/'model.safetensors')==sha
    p=transformers.AutoProcessor.from_pretrained(folder,local_files_only=True)
    p.image_processor.do_image_splitting=False
    p.image_processor.size={'longest_edge':512}
    model=transformers.AutoModelForImageTextToText.from_pretrained(folder,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').to(a.device).eval()
    text=model.model.text_model
    assert len(text.layers)==depth
    tok=lambda s:p.tokenizer(s,add_special_tokens=False).input_ids
    prefix=tok(' Answer:')
    assert len(prefix)==2 and p.tokenizer.decode(prefix)==' Answer:'
    assert all(len(tok(' '+letter))==1 for letter in 'ABC')
    letters=[tok(' '+letter)[0] for letter in 'ABC']
    questions=[]
    for b in range(8):
        for q in range(2):
            content=[dict(type='image'),dict(type='text',text=question(b,q))]
            questions.append(p.apply_chat_template([dict(role='user',content=content)],tokenize=False,add_generation_prompt=True))
    ex=render(0)[0]
    x=p(text=questions,images=[[ex]]*16,return_tensors='pt')
    assert x.attention_mask.all() and (x.input_ids==model.config.image_token_id).sum(1).eq(64).all()
    ids=x.input_ids.repeat(2,1).to(a.device)
    ids=torch.cat((ids,ids.new_tensor([prefix]*len(ids))),1)
    cfg=dict(size=a.size,revision=rev,weights=sha,code=digest(__file__),panels=digest(Path(__file__).with_name('panels.py')),
            transformers=transformers.__version__,torch=str(torch.__version__),pillow=PIL.__version__,
            numpy=np.__version__,device=a.device,threads=a.threads)
    print(cfg,'letters',letters,'tokens',ids.shape,flush=True)
    def forward(n,features):
        return model(input_ids=ids[:,:n],attention_mask=torch.ones_like(ids[:,:n]),image_hidden_states=features,
                     use_cache=False,logits_to_keep=3).logits
    t=time.monotonic()
    stack=[]
    for i in range(144,152):
        x=p(text=[questions[0]]*2,images=[[f] for f in render(i)],return_tensors='pt').to(a.device)
        assert torch.equal(x.input_ids,ids[[0,16],:-2])
        feat=model.get_image_features(x.pixel_values,x.pixel_attention_mask).repeat_interleave(16,0)
        h={}
        def mid(layer,args):h['mid']=args[0][:,-1].clone()
        def last(layer,args):h['last']=args[0][:,[-3,-1]].clone()
        handles=[text.layers[depth//2].register_forward_pre_hook(mid),text.norm.register_forward_pre_hook(last)]
        try:out=forward(None,feat)
        finally:
            for handle in handles:handle.remove()
        if i==144:
            small=forward(-2,feat)
            torch.testing.assert_close(small[:,-1,letters],out[:,0,letters],atol=.002,rtol=0)
        z=out[:,[0,-1]]
        row=dict(last=h['last'],mid=h['mid'],logits=z[:,:,letters],top=z.argmax(-1),
                 mass=z.softmax(-1)[:,:,letters].sum(-1))
        assert torch.isfinite(z).all() and all(torch.isfinite(y).all() for y in row.values())
        # [display,book,question,...]
        stack.append({k:v.reshape(2,8,2,*v.shape[1:]).cpu().numpy() for k,v in row.items()})
        if (i+1)%1==0:print(i+1,round(time.monotonic()-t,2),'seconds',flush=True)
    # Include the 3 readout rows and final RMSNorm scale. No interventions or training.
    weight=model.get_output_embeddings().weight[letters].cpu().numpy()
    gain=text.norm.weight.cpu().numpy()
    eps=text.norm.variance_epsilon
    with a.out.open('xb') as f:
        np.savez_compressed(f,**{k:np.stack([item[k] for item in stack]) for k in row},cfg=json.dumps(cfg),
            books=books,orders=orders,scenes=np.arange(144,152),ids=ids[:16].cpu().numpy(),letters=letters,weight=weight,gain=gain,eps=eps)
    print(a.out,a.out.stat().st_size,digest(a.out))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,choices=[256,500])
    parser.add_argument('out',type=Path)
    parser.add_argument('--weights',type=Path)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    run(parser.parse_args())
