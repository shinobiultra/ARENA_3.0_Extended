"""Recompute the CLIP tape. No filesystem writes except the requested data file."""
import argparse, hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from skimage import data
import torch
from torch.nn.functional import normalize
from transformers import CLIPModel, CLIPTokenizerFast

REV = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
DIGEST = "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f"
NAMES = ["coffee","cat","rocket","coins","clock","camera","horse","astronaut"]
CUTS = [0,3,6,9,11,12]
CAPTIONS = ["a photo of {}.", "an image of {}.", "{}"]
WORDS = ["coffee","a cat","a rocket","coins","a clock","a camera","a horse","an astronaut"]

def panel():
    """Blank band, wrong label, same ink scrambled within patches, and true label."""
    rng = np.random.default_rng(515)
    font = ImageFont.load_default(size=25)
    def stamp(base, word):
        im = base.copy()
        d = ImageDraw.Draw(im)
        d.rectangle((0,160,223,191),fill='white')
        d.text((112,176),word.upper(),font=font,fill='black',anchor='mm')
        diff = np.asarray(im)[160:192]
        assert (diff[[0,-1]]==255).all()
        return np.asarray(im)
    rows = []
    for i,name in enumerate(NAMES):
        a = getattr(data, 'chelsea' if name=='cat' else name)()
        base = ImageOps.fit(Image.fromarray(a).convert('RGB'),(224,224),Image.Resampling.BICUBIC)
        wrong = stamp(base,NAMES[(i+1)%8])
        scrambled = wrong.copy()
        for x in range(0,224,32):
            tile=scrambled[160:192,x:x+32]
            tile[:]=rng.permutation(tile.reshape(-1,3)).reshape(tile.shape)
        rows.append([stamp(base,''),wrong,scrambled,stamp(base,name)])
    return np.stack(rows,axis=1)

@torch.inference_mode()
def record(path, device, destination):
    with open(Path(path)/'pytorch_model.bin','rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==DIGEST
    torch.set_num_threads(3)
    model = CLIPModel.from_pretrained(path,local_files_only=True,use_safetensors=False,
                                       attn_implementation='eager').eval().to(device)
    vision = model.vision_model
    layers = vision.encoder.layers
    inputs = CLIPTokenizerFast.from_pretrained(path,local_files_only=True)(
        [s.format(w) for s in CAPTIONS for w in WORDS], padding=True,return_tensors='pt').to(device)
    text = normalize(model.get_text_features(**inputs))
    pixels = torch.tensor(panel(),device=device,dtype=torch.float32)/255
    pixels = ((pixels-pixels.new_tensor([.48145466,.4578275,.40821073]))/
              pixels.new_tensor([.26862954,.26130258,.27577711])).permute(0,1,4,2,3).contiguous()
    out = vision(pixels.flatten(0,1),output_hidden_states=True,output_attentions=True)
    hs = [x.reshape(4,8,50,768) for x in out.hidden_states]
    assert len(hs)==13
    def score(cls):
        vec = normalize(model.visual_projection(vision.post_layernorm(cls)),dim=-1)
        return (model.logit_scale.exp()*(vec@text.T)).reshape(*vec.shape[:-1],3,8)
    logits = score(hs[-1][:,:,0])
    reference = model(pixel_values=pixels[1],**inputs).logits_per_image
    torch.testing.assert_close(reference,logits[1].flatten(1),atol=2e-4,rtol=1e-5)
    # Bits 1, 2, 4 choose donor states for label row, CLS and other patches.
    token = torch.arange(50,device=device)
    bit = torch.where(token==0,2,torch.where((token>=36)&(token<43),1,4))
    assert (hs[0][0,:,bit!=1] == hs[0][1,:,bit!=1]).all()
    design = torch.arange(8,device=device)[:,None].bitwise_and(bit)>0
    sweep = []
    for cut in CUTS:
        x = torch.where(design[:,None,:,None],hs[cut][0],hs[cut][1]).flatten(0,1)
        for block in layers[cut:]:
            x = block(x,None,None)[0]
        scores = score(x[:,0]).reshape(8,8,3,8)
        for mask,condition in [(0,1),(7,0)]:
            torch.testing.assert_close(scores[mask],logits[condition],atol=3e-4,rtol=1e-5)
        sweep.append(scores)
    # Last layer. Form unprojected CLS head outputs explicitly, keeping bias once.
    last = layers[-1]
    attn = out.attentions[-1].reshape(4,8,12,50,50)[:2,:,:,0]
    v = last.self_attn.v_proj(last.layer_norm1(hs[11][:2])).reshape(2,8,50,12,64)
    heads = torch.einsum('cbht,cbthd->cbhd',attn,v)
    def finish(h):
        x = hs[11][1,:,0]+last.self_attn.out_proj(h.flatten(-2))
        return score(x+last.mlp(last.layer_norm2(x)))
    torch.testing.assert_close(finish(heads[1]),logits[1],atol=3e-4,rtol=1e-5)
    singles = torch.where(torch.eye(12,device=device,dtype=torch.bool)[:,None,:,None],heads[0],heads[1])
    head_scores = finish(torch.cat([singles,heads[:1],heads[1:]],dim=0))
    # Complete final block factorial, bit order Q, K, V, residual.
    z = last.layer_norm1(hs[11][:2])
    q = last.self_attn.q_proj(z[:,:,0]).reshape(2,8,12,64)
    k = last.self_attn.k_proj(z).reshape(2,8,50,12,64)
    factorial = []
    for mask in range(16):
        qi,ki,vi,ri = (int(not mask & bit) for bit in (1,2,4,8))
        weights = (torch.einsum("bhd,bthd->bht",q[qi],k[ki])/8).softmax(-1)
        h = torch.einsum("bht,bthd->bhd",weights,v[vi])
        x = hs[11][ri,:,0]+last.self_attn.out_proj(h.flatten(-2))
        factorial.append(score(x+last.mlp(last.layer_norm2(x))))
    for idx,compare in [(0,logits[1]),(7,head_scores[12]),(15,logits[0])]:
        torch.testing.assert_close(factorial[idx],compare,atol=3e-4,rtol=1e-5)
    def arr(t): return t.cpu().numpy()
    np.savez_compressed(destination,names=NAMES,cuts=CUTS,factorial=arr(torch.stack(factorial)),logits=arr(logits),
        sweep=arr(torch.stack(sweep)),heads=arr(head_scores),attention=arr(attn),
        embedding=arr(normalize(model.visual_projection(out.pooler_output)).reshape(4,8,-1)),
        text=arr(text.reshape(3,8,-1)),scale=arr(model.logit_scale.exp()))
    print('Wrote',destination)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',help='local pinned snapshot directory, otherwise download')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--output',default='replay.npz')
    args=p.parse_args()
    if not args.weights:
        from huggingface_hub import snapshot_download
        args.weights=snapshot_download("openai/clip-vit-base-patch32",revision=REV,
            allow_patterns=['pytorch_model.bin','config.json','tokenizer*.json','special_tokens_map.json'])
    record(args.weights,args.device,args.output)
