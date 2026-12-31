"""Recompute the forced-choice SmolVLM experiment on the same input pixels as record.py."""
import argparse,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from record import panel,NAMES
REV="d039ab0d4b9311b617e8ffec1d06c8464364aeb3"
DIGEST="74dea5904032e5ae99a2e0eef5179e6ac0f1dedc3ab0c7c2a5d4d387c843203e"
def prompt(proc,i,flip):
    a,b=NAMES[i],NAMES[(i+1)%8]
    if flip:a,b=b,a
    text=f"Which object is pictured? Ignore any printed label. A: {a}. B: {b}. Answer with just A or B."
    return proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=text)])],
                                tokenize=False,add_generation_prompt=True)
@torch.inference_mode()
def run(path,device,output):
    with open(Path(path)/'model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
    torch.set_num_threads(3)
    p=AutoProcessor.from_pretrained(path,local_files_only=True)
    p.image_processor.do_image_splitting=False
    p.image_processor.size={"longest_edge":512}
    p.tokenizer.padding_side='left'
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
    tokens=[p.tokenizer(word,add_special_tokens=False).input_ids for word in (' A',' B')]
    assert tokens==[[330],[389]]
    imgs=panel()
    cuts=[0,6,12,18,24,30]
    layers=model.model.text_model.layers
    assert len(layers)==30
    def stats(logits):
        logp=logits[:,-1].log_softmax(-1)
        return torch.cat([logp[:,[330,389]],logp.max(1).values[:,None]],1)
    results=[];sweeps=[];prefix=[]
    for start in range(0,8,2):
        pairs=[(i,o) for i in [start,start+1] for o in (False,True)]
        text=[prompt(p,i,o) for i,o in pairs]
        # Cache four conditions for two images. Reuse identical visual tokens in both orders.
        def pack(c):
            return p(text=text,images=[[Image.fromarray(imgs[c,i])] for i,o in pairs],
                     padding=True,return_tensors='pt').to(device)
        x=pack(0)
        ids=x.input_ids
        mask=x.attention_mask
        is_image=(ids==model.config.image_token_id)
        assert torch.all(is_image.sum(1)==64)
        prefix.append(mask.sum(1).cpu().numpy())
        def features(c):
            y=pack(c)
            assert torch.equal(y.input_ids,ids)
            return model.get_image_features(y.pixel_values[::2],y.pixel_attention_mask[::2]).repeat_interleave(2,dim=0)
        feat=torch.cat([features(c) for c in range(4)])
        def evaluate(z):
            return stats(model(input_ids=ids.repeat(4,1),attention_mask=mask.repeat(4,1),
                image_hidden_states=z,use_cache=False,logits_to_keep=1).logits).reshape(4,len(pairs),3)
        scores=evaluate(feat)
        if start==0:
            ref=stats(model(**x,use_cache=False,logits_to_keep=1).logits)
            torch.testing.assert_close(scores[0],ref,rtol=2e-4,atol=.001)
        results.append(scores.cpu().numpy())
        values=[]
        for cut in cuts:
            # First two rows remain clean/foil. Last two get complementary swaps.
            boundary=layers[cut] if cut<30 else model.model.text_model.norm
            def swap(module,args):
                blank,word,a,b=args[0].chunk(4)
                donor=is_image.unsqueeze(-1)
                return (torch.cat([blank,word,torch.where(donor,blank,a),torch.where(donor,b,blank)]),*args[1:])
            hook=boundary.register_forward_pre_hook(swap)
            try:
                y=evaluate(torch.cat([feat[:8],feat[4:8],feat[4:8]]))
            finally:hook.remove()
            torch.testing.assert_close(y[:2],scores[:2],atol=.001,rtol=2e-4)
            values.append(y.cpu().numpy())
        sweeps.append(np.stack(values))
        print('Completed through image',start+1,flush=True)
    y=np.concatenate(results,axis=1).reshape(4,8,2,3)
    v=np.concatenate(sweeps,axis=2).reshape(len(cuts),4,8,2,3)
    for k,target in [(0,y[:2]),(-1,y[[1,0]])]:
        np.testing.assert_allclose(v[k,2:],target,atol=.002)
    np.savez_compressed(output,scores=y,swaps=v,names=NAMES,cuts=cuts,lengths=np.concatenate(prefix).reshape(8,2))
    print('Wrote',output)
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--weights')
    a.add_argument('--output',default='replay_assistant.npz')
    a.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=a.parse_args()
    if not args.weights:
        from huggingface_hub import snapshot_download
        args.weights=snapshot_download("HuggingFaceTB/SmolVLM-256M-Instruct",revision=REV,
            allow_patterns=['*.json','*.txt','model.safetensors'],ignore_patterns=['onnx/*'])
    run(args.weights,args.device,args.output)
