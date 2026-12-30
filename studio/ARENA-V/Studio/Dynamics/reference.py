"""Optional independent end-to-end check using the installed Transformers implementation.

Uses no model or inference code from capture.py and downloads nothing. The full sequence and
full vocabulary run on each intervention. Pass --panel to check a new numeric archive.
"""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import assets
import roster


def check_tokens(root,data):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root/"tokenizer.json"))
    for row in data["ids"].reshape(-1,13):
        text = roster.decode(row).removeprefix("BOS")
        tokens = tok.encode(text,add_special_tokens=False).ids
        np.testing.assert_array_equal([0]+tokens,row)


def check(root,data):
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    import torch
    import transformers
    from transformers.models.gpt_neox import modeling_gpt_neox as impl
    from safetensors.torch import load_file
    torch.set_num_threads(1)
    if transformers.__version__!="4.57.3":
        raise RuntimeError("The reference hook targets Transformers 4.57.3")
    cfg = impl.GPTNeoXConfig.from_dict(assets.metadata(root))
    cfg._attn_implementation = "eager"
    model = impl.GPTNeoXForCausalLM(cfg).eval().requires_grad_(False)
    check_tokens(root,data)
    # First roster in every family and each cube vertex. Include the last Single roster.
    family = np.repeat([0,1,2,3,4,1],8)
    row = np.repeat([0,0,0,0,0,15],8)
    variant = np.tile(np.arange(8),6)
    ids = torch.tensor(data["ids"][family,row,variant])
    labels = torch.tensor(data["labels"][family,row])
    def forward():
        logits = model(input_ids=ids,use_cache=False,logits_to_keep=1).logits[:,0]
        xy = logits.gather(1,labels)
        return (xy[:,0]-xy[:,1]).numpy()

    original = impl.eager_attention_forward
    with torch.inference_mode():
        for step in (0,2000,143000):
            path = assets.checkpoint(root,step)
            weights = load_file(path,device="cpu")
            model.load_state_dict(weights,strict=True)
            index = assets.STEPS.index(step)
            intact = forward()
            expected = data["margin"][index,family,row,variant]
            base = float(np.max(np.abs(intact-expected)))
            np.testing.assert_allclose(intact,expected,rtol=0,atol=.002)
            errors = []
            for address in range(24):
                layer,head = divmod(address,4)
                called = []
                def altered(module,query,key,value,*args,**kwargs):
                    out,p = original(module,query,key,value,*args,**kwargs)
                    if module.layer_idx!=layer:
                        return out,p
                    called.append(True)
                    changed = p.clone()
                    changed[:,head,-1,[3,8]] = p[:,head,-1,[8,3]]
                    return (changed@value).transpose(1,2).contiguous(),changed
                with patch.object(impl,"eager_attention_forward",altered):
                    swapped = forward()
                assert called==[True]
                expected = data["swaps"][index,family,row,variant,address]
                errors.append(float(np.max(np.abs(swapped-expected))))
                np.testing.assert_allclose(swapped,expected,rtol=0,atol=.002)
            np.testing.assert_allclose(forward(),intact,rtol=0,atol=1e-6)
            print("Step",step,"48 prompts, max absolute errors intact",base,"swapped",max(errors),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",required=True,type=Path)
    parser.add_argument("--panel",type=Path,default=roster.HERE/"panel.npz")
    args = parser.parse_args()
    check(args.assets,roster.load(args.panel))
