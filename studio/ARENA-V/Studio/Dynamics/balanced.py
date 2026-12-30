"""Exploratory follow-up selected after seeing the exchange results.

Move exactly the same probability on each prompt in both heads and at every checkpoint
from step 2000 onward. Rerun the full model with the Transformers reference hook.
"""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import assets
import roster


def plan(data):
    rows = np.flatnonzero(data["steps"]>=2000)
    detail = data["focus"][rows,1].astype(float)
    left,_ = roster.signs()
    correct_mass = np.where(left[:,None]==1,detail[...,0],detail[...,1])
    dose = correct_mass.min((0,3))/2
    assert (dose>0).all() and (dose<=.5).all()
    return rows,dose


def load(path=roster.HERE/"balanced.npz"):
    with np.load(path,allow_pickle=False) as archive:
        return dict(archive)


def run(root,data):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    from safetensors.torch import load_file
    import torch
    import transformers
    from transformers.models.gpt_neox import modeling_gpt_neox as impl

    torch.set_num_threads(1)
    if transformers.__version__!="4.57.3":
        raise RuntimeError("The reference hook targets Transformers 4.57.3")
    cfg = impl.GPTNeoXConfig.from_dict(assets.metadata(root))
    cfg._attn_implementation = "eager"
    model = impl.GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
    rows,dose = plan(data)
    ids = torch.tensor(data["ids"][1].reshape(-1,13))
    labels = torch.tensor(data["labels"][1]).repeat_interleave(8,dim=0)
    a,b = map(int,data["addresses"])
    assert a//4==b//4 and a!=b
    original = impl.eager_attention_forward
    s,_ = roster.signs()
    shift = torch.tensor(dose*s,dtype=torch.float32).reshape(-1)
    def forward():
        logits = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,0]
        xy = logits.gather(1,labels)
        return (xy[:,0]-xy[:,1]).reshape(dose.shape).numpy()
    post = []
    with torch.inference_mode():
        for j in rows:
            step = int(data["steps"][j])
            state = load_file(assets.checkpoint(root,step),device="cpu")
            model.load_state_dict(state,strict=True)
            np.testing.assert_allclose(forward(),data["margin"][j,1],rtol=0,atol=.002)
            values = []
            for group in ((a,),(b,),(a,b)):
                calls = []
                def altered(module,query,key,value,*args,**kwargs):
                    out,p = original(module,query,key,value,*args,**kwargs)
                    if module.layer_idx!=a//4:
                        return out,p
                    calls.append(True)
                    changed = p.clone()
                    for address in group:
                        h = address%4
                        changed[:,h,-1,3] -= shift
                        changed[:,h,-1,8] += shift
                    assert changed.min()>=0 and changed.max()<=1
                    torch.testing.assert_close(changed.sum(-1),p.sum(-1),rtol=0,atol=5e-7)
                    return (changed@value).transpose(1,2).contiguous(),changed
                with patch.object(impl,"eager_attention_forward",altered):
                    values.append(forward())
                assert calls==[True]
            post.append(np.stack(values,axis=-1))
            print("Matched perturbation",step,flush=True)
    return dict(steps=data["steps"][rows],dose=dose,edited=np.stack(post))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",required=True,type=Path)
    parser.add_argument("--write",type=Path,help="Record to an unused path instead of comparing")
    args = parser.parse_args()
    measured = run(args.assets,roster.load())
    if args.write is not None:
        with args.write.open("xb") as f:
            np.savez_compressed(f,**measured)
    else:
        saved = load()
        for k,x in measured.items():
            error = np.max(np.abs(x.astype(float)-saved[k]))
            print(k,"max absolute discrepancy",error)
            np.testing.assert_allclose(x,saved[k],atol=.002 if k=="edited" else 0,rtol=0)
