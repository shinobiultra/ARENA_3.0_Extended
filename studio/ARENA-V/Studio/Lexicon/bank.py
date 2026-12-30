"""Cross all eight nouns. Store exact and proposed two-head transplants."""
from roster8 import HERE, KEEP, WORDS, digest, prompt, read, load
from guard import verify, local_tokenizer, caption_rows
import numpy as np
from pathlib import Path
import json

ARMS=('actual','fitted','line','rotated','reverse')
G=288

def source(panel,folder=HERE,archive=None,weights=None):
    data=read(panel,folder)
    verify(data,panel,archive=archive,tokenizer=local_tokenizer(weights/'clip') if weights else None)
    if panel=='main':
        use=data['rep']<2
        test=~use
    else:
        use=test=np.ones(2,bool)
    m=np.eye(8)
    a,b=data['pair'][use].T
    X=m[a]-m[b]
    Y=data['direction'][use,0]
    W=np.linalg.lstsq(X,Y,rcond=None)[0]
    np.testing.assert_allclose(W.sum(0),0,atol=1e-10)
    if panel=='main':
        np.testing.assert_array_equal(X.T@X,4*(8*m-1))
        np.testing.assert_allclose(W,X.T@Y/32,atol=1e-10)
    v=np.linalg.svd(Y,full_matrices=False)[2][0]
    return data,np.flatnonzero(test),W,v

def config(panel,folder):
    return json.dumps(dict(input=digest(folder/(panel+'.npz')),panel=panel,arms=ARMS,
        files={s:digest(HERE/s) for s in ('TransferPlan.md','bank.py','guard.py')}),
        sort_keys=True,indent=2)

def validate(d,panel,folder=HERE):
    old,idx,W,v=source(panel,folder)
    assert d['config'].item()==config(panel,folder)
    n=len(idx)
    assert n==dict(main=112,practice=2)[panel]
    for k in ('index','true','source','pair','rep'):
        np.testing.assert_array_equal(d[k],old[k][idx])
    for key,shape in dict(activations=(n,8,128),scores=(n,5,8,8,8),natural=(n,8,8),
                         hooked=(n,2,8),basis=(8,128),axis=(128,)).items():
        assert d[key].shape==shape and np.isfinite(d[key]).all(),key
    np.testing.assert_allclose(d['basis'],W,atol=1e-10)
    np.testing.assert_allclose(np.outer(d['axis'],d['axis']),np.outer(v,v),atol=1e-10)
    j=np.arange(n)
    c=np.arange(8)
    errors={}
    def compare(key,x,y):
        x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
        delta=np.max(abs(x-y))
        if not delta<.002:raise ValueError((key,delta))
        errors[key]=delta
    scr=d['scores']
    nat=d['natural']
    compare('no change',np.diagonal(scr,axis1=2,axis2=3).swapaxes(-1,-2),nat[:,None])
    compare('direct',scr[:,:2,1,0],d['hooked'])
    a,b=d['pair'].T
    compare('displacement',d['activations'][j,a].astype(float)-d['activations'][j,b],old['direction'][idx,0])
    def contrast(x):
        return x[j,a].astype(float)-x[j,b]
    compare('positive',contrast(nat[j,a]),old['scores'][idx,0,-1])
    compare('negative',contrast(nat[j,b]),old['scores'][idx,0,0])
    compare('positive swap',contrast(scr[j,0,b,a]),old['scores'][idx,0,G])
    compare('negative swap',contrast(scr[j,0,a,b]),old['scores'][idx,0,8191-G])
    return errors

def check(panel='main',folder=HERE):
    with np.load(folder/('grid-'+panel+'.npz'),allow_pickle=False) as f:d=dict(f)
    errors=validate(d,panel,folder)
    return d,errors

def record(a):
    import torch
    from measure8 import images,provenance
    from sweep import Encoder,atomic
    import time
    torch.set_num_threads(1)
    old,idx,W,v=source(a.panel,a.out,a.archive,a.weights)
    assert old['config'].item()==provenance(a.weights)
    cfg=config(a.panel,a.out)
    if a.panel=='main':check('practice',a.out)
    rows=load(a.archive,a.panel)
    job=Encoder('clip',a.weights,'cpu')
    m=job.m
    vis=m.vision_model
    layer=vis.encoder.layers[-1]
    proj=layer.self_attn.out_proj
    group=torch.tensor([5,8])
    words=job.p(text=prompt(WORDS),padding=True,return_tensors='pt')
    np.testing.assert_equal(words.input_ids.numpy(),caption_rows(KEEP)[:,:8])
    assert words.attention_mask.sum(1).tolist()==[8]*8+[5]*8
    wd=torch.tensor(W,dtype=torch.float64)
    line=torch.tensor(v,dtype=torch.float64)
    rot=wd.roll(-1,0)
    def delta(z): # [recipient v, donor u, coordinate]
        return z[None,:,:]-z[:,None,:]
    fitted=delta(wd)
    fixed=[fitted,((fitted@line)[...,None]*line),delta(rot),-fitted]
    started=time.monotonic()
    def one(row):
        # The renderer puts the negative image first. Reverse twice for canonical order.
        ims=[]
        for i in range(0,8,2):
            b,reversed_pair=images(row['rgb'],WORDS[i:i+2])
            ims.extend(reversed_pair[::-1])
        assert len(set(im.tobytes() for im in ims))==8
        for i in range(1,8,2):
            j=(i+1)%8
            b,check=images(row['rgb'],[WORDS[j],WORDS[i]])
            for original,repeated in zip([ims[i],ims[j]],check):
                np.testing.assert_array_equal(np.asarray(original),np.asarray(repeated))
        px=job.p(images=ims,return_tensors='pt').pixel_values
        h=[]
        def capture(mod,args):h.append(args[0][:,0].clone().reshape(8,12,64))
        handle=proj.register_forward_pre_hook(capture)
        try:
            output=m(pixel_values=px,**words,output_hidden_states=True)
        finally:handle.remove()
        H,=h
        z=H[:,group].flatten(1)
        R=output.vision_model_output.hidden_states[-2][:,0]
        def captions(out):return out.logits_per_image.reshape(-1,2,8).mean(1)
        natural=captions(output)
        allheads=H[None,:,None].expand(5,8,8,12,64).clone()
        added=torch.stack([delta(z.double()),*fixed])
        new=(z.double()[None,:,None,:]+added).float().reshape(5,8,8,2,64)
        torch.testing.assert_close(new[0],H[:,group][None].expand(8,8,2,64),atol=1e-6,rtol=0)
        allheads[:,:,:,5,:]=new[:,:,:,0,:]
        allheads[:,:,:,8,:]=new[:,:,:,1,:]
        u=R[None,:,None,:]+proj(allheads.flatten(3))
        x=u+layer.mlp(layer.layer_norm2(u))
        f=torch.nn.functional.normalize(m.visual_projection(vis.post_layernorm(x)),dim=-1)
        logits=(f@output.text_embeds.T)*job.scale
        scores=logits.view(5,8,8,2,8).mean(-2)
        def change(mod,args):
            # Two independent replicas of the automobile recipient. First gets
            # airplane's two measured heads. Second gets the learned difference.
            z=args[0].clone()
            current=z[:,0].reshape(2,12,64).clone()
            current[0,group]=H[0,group]
            current[1,group]+=fitted[1,0].reshape(2,64).float()
            z[:,0]=current.flatten(1)
            return (z,)
        handle=proj.register_forward_pre_hook(change)
        try:
            hooked=captions(m(pixel_values=px[[1,1]],**words))
        finally:handle.remove()
        torch.testing.assert_close(scores[:2,1,0],hooked,atol=.002,rtol=0)
        return dict(natural=natural.numpy(),activations=z.numpy(),hooked=hooked.numpy(),scores=scores.numpy())
    path=a.out/('rows-'+a.panel)
    path.mkdir(exist_ok=True)
    records=[]
    for j,i in enumerate(idx):
        r=rows[i]
        p=path/('%05d.npz'%r['index'])
        if not p.exists():atomic(p,config=cfg,**{k:x for k,x in r.items() if k!='rgb'},**one(r))
        with np.load(p,allow_pickle=False) as f:
            assert f['config'].item()==cfg
            for key,x in r.items():
                if key!='rgb':np.testing.assert_equal(f[key],x)
            records.append({k:f[k] for k in f if k!='config'})
        if j==0 or (j+1)%10==0:print(j+1,'images',round(time.monotonic()-started,1),'sec',flush=True)
    assert len(list(path.glob('*.npz')))==len(idx)
    data={k:np.stack([r[k] for r in records]) for k in records[0]}
    data.update(config=np.asarray(cfg),basis=W,axis=v)
    errors=validate(data,a.panel,a.out)
    with (a.out/('grid-'+a.panel+'.npz')).open('xb') as f:np.savez_compressed(f,**data)
    print('Complete',a.panel,{k:float(v) for k,v in errors.items()})

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',choices=['practice','main'],default='practice')
    parser.add_argument('--out',type=Path,default=HERE)
    parser.add_argument('--archive',type=Path)
    parser.add_argument('--weights',type=Path)
    a=parser.parse_args()
    if a.archive or a.weights:
        import torch
        assert a.archive and a.weights
        with torch.inference_mode():record(a)
    else:
        d,e=check(a.panel,a.out)
        print('Checked',a.panel,{k:float(v) for k,v in e.items()})
