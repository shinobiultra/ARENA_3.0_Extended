"""Recompute the finite Pythia panel on one CPU thread. Only --download requests data."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np
import torch
import torch.nn.functional as F

import assets
import roster
from roster import LEFT as L, RIGHT as R

HEADS, DEPTH, D = 4, 6, 32
NAMES = ("left_prob","right_prob","score_gap","left_write","right_write",
         "bias","scale_ratio","local_margin","edited_margin")
assert NAMES==roster.DETAIL


def rotary(x, offset=0):
    """GPT-NeoX uses split halves for the first 8 of 32 head coordinates."""
    phase = (torch.arange(offset,offset+x.shape[-2])[:,None]
             * torch.tensor([1.,.1,.01,.001])[None,:])
    a,b,tail = x.split([4,4,24],dim=-1)
    co,si = phase.cos(),phase.sin()
    return torch.cat((a*co-b*si,a*si+b*co,tail),dim=-1)


class NeoX:
    """Explicit forward for this configuration, with a suffix replay at one query."""
    def __init__(self,path):
        from safetensors.torch import load_file
        w = load_file(path,device="cpu")
        self.w = {k.removeprefix("gpt_neox."):v.float() for k,v in w.items()}
        assert len(w)==76 and sum(x.numel() for x in w.values())==14_067_712

    def affine(self,x,name):
        return F.linear(x,self.w[name+".weight"],self.w[name+".bias"])

    def ln(self,x,name):
        return F.layer_norm(x,(128,),self.w[name+".weight"],self.w[name+".bias"],1e-5)

    def layer(self,x,j,cache=None):
        """Keep the full attention matrix shape even on an edited suffix rerun."""
        base = f"layers.{j}."
        b,n,_ = x.shape
        u = self.ln(x,base+"input_layernorm")
        qkv = self.affine(u,base+"attention.query_key_value").view(b,n,HEADS,3*D)
        q,k,v = qkv.transpose(1,2).chunk(3,dim=-1)
        if cache is None:
            q,k = rotary(q),rotary(k)
        else:
            assert n==1
            q,k = rotary(q,12),rotary(k,12)
            prefix_k,prefix_v = cache
            k = torch.cat((prefix_k,k),dim=2)
            v = torch.cat((prefix_v,v),dim=2)
            # Duplicate the final query solely to retain the matrix-multiplication shape.
            # Only the last row will be used. Earlier queries are already in the cache.
            q = q.expand(-1,-1,13,-1).contiguous()
        scores = (q @ k.transpose(-2,-1)) * (D**-.5)
        mask = torch.ones(13,13,dtype=torch.bool).triu(1)
        scores = scores.masked_fill(mask,-torch.inf)
        p = scores.softmax(dim=-1)
        att = (p@v)[:,:,-n:].transpose(1,2).reshape(b,n,128)
        att = self.affine(att,base+"attention.dense")
        hidden = self.ln(x,base+"post_attention_layernorm")
        mlp = self.affine(F.gelu(self.affine(hidden,base+"mlp.dense_h_to_4h")),base+"mlp.dense_4h_to_h")
        out = mlp+att+x
        if cache is not None:
            return out
        # Four otherwise intact copies of the entire causal attention matrix.
        # Re-evaluate the edited matrix product rather than subtracting a local
        # delta from the rounded state. The two formulas coincide over the reals.
        changed = p[:,None].repeat(1,HEADS,1,1,1)
        for h in range(HEADS):
            changed[:,h,h,-1,[L,R]] = p[:,h,-1,[R,L]]
        joined = (changed @ v[:,None]).transpose(2,3).reshape(b,HEADS,n,128)
        altered = self.affine(joined,base+"attention.dense")
        edited = mlp[:,None] + altered + x[:,None]
        # The value path is expressed in the output basis, with the shared bias excluded.
        w = self.w[base+"attention.dense.weight"].view(128,HEADS,D)
        pair = torch.einsum("bhsd,ohd->bhso",v[:,:,[L,R]],w)
        edge = p[:,:,-1,[L,R]]
        gap = scores[:,:,-1,L]-scores[:,:,-1,R]
        return out,(k[:,:,:-1],v[:,:,:-1]),edited[:,:,-1].clone(),pair,edge,gap

    def logits(self,final,read):
        return (self.ln(final,"final_layer_norm")*read).sum(-1)

    @staticmethod
    def scale(final):
        return (final.var(-1,correction=0)+1e-5).sqrt()

    def ordinary(self,ids):
        x = self.w["embed_in.weight"][ids]
        kv,edits,pairs,edges,gaps = [],[],[],[],[]
        for j in range(DEPTH):
            x,prefix,new,pair,edge,gap = self.layer(x,j)
            kv.append(prefix)
            edits.append(new)
            pairs.append(pair)
            edges.append(edge)
            gaps.append(gap)
        return x[:,-1],kv,edits,torch.cat(pairs,1),torch.cat(edges,1),torch.cat(gaps,1)

    def suffix(self,kv,edits):
        """Reuse the causal prefix for each separate final-row intervention."""
        full = []
        for j,changed in enumerate(edits):
            x = changed.reshape(-1,1,128)
            for k in range(j+1,DEPTH):
                prefix = tuple(z.repeat_interleave(HEADS,dim=0) for z in kv[k])
                x = self.layer(x,k,prefix)
            full.append(x[:,-1].reshape(-1,HEADS,128))
        return torch.cat(full,1)

    def panel(self,ids,labels):
        final,kv,edits,pair,edge,gap = self.ordinary(ids)
        read = self.w["embed_out.weight"][labels]
        read = read[:,0]-read[:,1]
        m = self.logits(final,read)
        sigma = self.scale(final)
        bias = read@self.w["final_layer_norm.bias"]
        weighted = read*self.w["final_layer_norm.weight"]
        fixed = (weighted-weighted.mean(-1,keepdim=True))/sigma[:,None]
        projected = (pair*fixed[:,None,None]).sum(-1)
        contrast = edge[:,:,0]-edge[:,:,1]
        delta = contrast[:,:,None]*(pair[:,:,0]-pair[:,:,1])
        local = final[:,None]-delta
        ratio = sigma[:,None]/self.scale(local)
        ml = self.logits(local,read[:,None])
        first = contrast*(projected[:,:,0]-projected[:,:,1])
        check = bias[:,None]+ratio*(m[:,None]-bias[:,None]-first)
        torch.testing.assert_close(check,ml,atol=2e-4,rtol=1e-5)
        swapped = self.suffix(kv,edits)
        ms = self.logits(swapped,read[:,None])
        torch.testing.assert_close(ms[:,-4:],ml[:,-4:],atol=2e-5,rtol=0)
        detail = torch.stack((edge[:,:,0],edge[:,:,1],gap,projected[:,:,0],projected[:,:,1],
                              bias[:,None].expand_as(gap),ratio,ml,ms),dim=-1)
        return m,detail


def summarize(m,detail):
    """Input axes are family, roster, variant and optionally address and measured field."""
    p,q,d,u,v,b,r,local,edited = np.moveaxis(detail.astype(np.float64),-1,0)
    s,t = (x.reshape(1,1,8,1) for x in roster.signs())
    margin = m[...,None].astype(np.float64)
    route = s*(p-q)
    write = t*(u-v)
    choice = s*np.tanh(d*.5)
    np.testing.assert_allclose(route,(p+q)*choice,rtol=0,atol=1e-6)
    return np.stack((p+q,choice,route,write,route*write,
                     s*t*(margin-local),s*t*(margin-edited)),axis=-1).mean(2)


def addresses(final_dev):
    """Select solely from final-step development means."""
    score = final_dev.mean(0)
    a = int(np.argmax(score[:,2]))
    candidates = [i for i in range(len(score)) if i//4==a//4 and i!=a]
    matched = min(candidates,key=lambda i:(abs(score[a,0]-score[i,0]),i))
    return np.array([a,matched],dtype=np.int64)


@torch.inference_mode()
def measure(path,ids,labels):
    net = NeoX(path)
    flat = torch.tensor(ids.reshape(-1,13))
    choices = torch.tensor(np.repeat(labels[...,None,:],8,axis=-2).reshape(-1,2))
    seq = [net.panel(x,y) for x,y in zip(flat.split(64),choices.split(64),strict=True)]
    m = torch.cat([x[0] for x in seq]).numpy().reshape(ids.shape[:3])
    detail = torch.cat([x[1] for x in seq]).numpy().reshape(*m.shape,24,len(NAMES))
    return m,detail


def run(root,fetch=False):
    torch.set_num_threads(1)
    assets.metadata(root,fetch)
    ids,labels = roster.stimuli()
    rows = {}
    selected = None
    start = process_time()
    for step in reversed(assets.STEPS):
        path = assets.checkpoint(root,step,fetch)
        m,detail = measure(path,ids,labels)
        stats = summarize(m,detail)
        if selected is None:
            selected = addresses(stats[0])
        rows[step] = dict(margin=m,profiles=stats.astype(np.float32),swaps=detail[...,8].copy(),
                          focus=detail[:,:,:,selected,:])
        print("Checkpoint",step,"CPU seconds",round(process_time()-start,1),flush=True)
    out = {k:np.stack([rows[j][k] for j in assets.STEPS]) for k in rows[0]}
    out.update(steps=np.array(assets.STEPS,dtype=np.int64),ids=ids,labels=labels,addresses=selected)
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--download",action="store_true",help="Fetch missing immutable assets")
    parser.add_argument("--write",type=Path,help="Record to an unused path instead of comparing")
    args = parser.parse_args()
    measured = run(args.assets,args.download)
    if args.write is not None:
        with args.write.open("xb") as f:
            np.savez_compressed(f,**measured)
    else:
        saved = roster.load()
        assert set(saved)==set(measured)
        for k,x in measured.items():
            error = np.max(np.abs(x.astype(float)-saved[k]))
            print(k,"max absolute discrepancy",error)
            np.testing.assert_allclose(x,saved[k],atol=.002 if x.dtype.kind=="f" else 0,rtol=0)
