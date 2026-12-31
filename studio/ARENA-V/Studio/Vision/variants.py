"""Exploratory follow-up. Score both letter spellings and trace six greedy tokens."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor,AutoModelForImageTextToText
from assistant_tape import panel,prompt,REV,DIGEST
import hashlib
@torch.inference_mode()
def run(path,device,output,reference):
    with open(Path(path)/'model.safetensors','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
    torch.set_num_threads(3)
    p=AutoProcessor.from_pretrained(path,local_files_only=True)
    p.image_processor.do_image_splitting=False
    p.image_processor.size={"longest_edge":512}
    p.tokenizer.padding_side='left'
    model=AutoModelForImageTextToText.from_pretrained(path,local_files_only=True,
        dtype=torch.float32,attn_implementation='sdpa').to(device).eval()
    tokens=[p.tokenizer(word,add_special_tokens=False).input_ids for word in (' A',' B','A','B')]
    assert tokens==[[330],[389],[49],[50]]
    imgs=panel()
    ys=[];top=[];traces=[];prefix=[]
    for c in range(4):
        for start in range(0,8,2):
            pairs=[(i,o) for i in [start,start+1] for o in (False,True)]
            text=[prompt(p,i,o) for i,o in pairs]
            x=p(text=text,images=[[Image.fromarray(imgs[c,i])] for i,o in pairs],
                     padding=True,return_tensors='pt').to(device)
            features=model.get_image_features(x.pixel_values[::2],x.pixel_attention_mask[::2]).repeat_interleave(2,dim=0)
            ids=x.input_ids
            mask=x.attention_mask
            assert torch.all(mask==1)
            kw={'image_hidden_states':features,'use_cache':True,'logits_to_keep':1}
            # Fixed window. Ignore all tokens following the first end marker.
            r=model(input_ids=ids,attention_mask=mask,**kw)
            z=r.logits[:,-1].log_softmax(-1)
            ys.append(z[:,[330,389,49,50]].cpu().numpy())
            top.extend(p.tokenizer.decode([i]) for i in z.argmax(-1).tolist())
            seq=[];scores=[]
            for step in range(6):
                q=r.logits[:,-1].log_softmax(-1)
                token=q.argmax(-1,keepdim=True)
                seq.append(token[:,0].cpu().numpy())
                scores.append(q[:,[330,389,49,50]].cpu().numpy())
                mask=torch.cat([mask,torch.ones_like(token)],dim=-1)
                r=model(input_ids=token,attention_mask=mask,past_key_values=r.past_key_values,
                    use_cache=True,logits_to_keep=1)
            traces.append(np.stack(seq,axis=1))
            prefix.append(np.stack(scores,axis=1))
        print('Completed condition',c,flush=True)
    y=np.concatenate(ys).reshape(4,8,2,4)
    words=np.array(top).reshape(4,8,2)
    np.testing.assert_allclose(y[...,:2],np.load(reference)['scores'][...,:2],atol=.002)
    print(np.unique(words,return_counts=True))
    token_ids=np.concatenate(traces).reshape(4,8,2,6)
    greedy=np.array([p.tokenizer.decode([t]) for t in token_ids.reshape(-1)]).reshape(token_ids.shape)
    print(greedy[0])
    np.savez_compressed(output,variants=y,top=words,greedy=greedy,token_ids=token_ids,
                        trace_scores=np.concatenate(prefix).reshape(4,8,2,6,4))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--weights')
    a.add_argument('--output',default='replay_variants.npz')
    a.add_argument('--reference',default='assistant.npz')
    a.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=a.parse_args()
    if not args.weights:
        from huggingface_hub import snapshot_download
        args.weights=snapshot_download("HuggingFaceTB/SmolVLM-256M-Instruct",revision=REV,
            allow_patterns=['*.json','*.txt','model.safetensors'],ignore_patterns=['onnx/*'])
    run(args.weights,args.device,args.output,args.reference)
