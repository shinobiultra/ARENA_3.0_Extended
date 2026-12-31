"""The matched-color experiment. One CPU thread, no downloads. See Design.md."""
import argparse, hashlib, json, os, sys, tempfile
from pathlib import Path
from itertools import product
import numpy as np
from scipy.stats import binomtest
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'Binding'/'Cluster'))
import study
from study import g, criterion

GRID=list(product(range(4),range(4),('centered','shuffled'),('separate','coupled')))
PERM=torch.randperm(36,generator=torch.Generator().manual_seed(51991))

def tiles(layout,style):
    if layout not in ('centered','shuffled') or style not in ('separate','coupled'):
        raise ValueError('renderer')
    pigment=.9*F.normalize(g.RGB,dim=-1)
    neutral=.9*F.normalize(torch.ones(1,3),dim=-1)
    shape,footer=(neutral,pigment) if style=='separate' else (pigment,neutral)
    out=torch.zeros(4,4,3,6,6)
    out[:,:,:,:4,1:5]=g.MASKS[:,None,None]*shape[None,:,:,None,None]
    out[:,:,:,4:,1:5]=footer[None,:,:,None,None]
    return out.flatten(-2)[...,PERM].reshape_as(out) if layout=='shuffled' else out

def check_pixels():
    def distances(x):
        return torch.cdist(x.flatten(2),x.flatten(2))
    for layout in ['centered','shuffled']:
        a,b=[tiles(layout,style) for style in ('separate','coupled')]
        # A joint RGB histogram, not three unrelated channel histograms.
        for s,h in product(range(4),repeat=2):
            def colors(t):
                return sorted(map(tuple,t[s,h].flatten(1).T.tolist()))
            assert colors(a)==colors(b)
        torch.testing.assert_close(a.norm(dim=2),b.norm(dim=2))
        torch.testing.assert_close(distances(a),distances(b))
        torch.testing.assert_close(distances(a.transpose(0,1)),distances(b.transpose(0,1)))
        for s,h in product(range(4),repeat=2):
            torch.testing.assert_close(predict(a,s,h),a[s,h])
            assert (predict(b,s,h)-b[s,h]).norm()>0.1

def images(table,o,c):
    x=table[o,c]
    return x.view(-1,2,2,3,6,6).permute(0,3,1,4,2,5).reshape(-1,3,12,12)

def predict(table,s,h):
    i,j=torch.arange(4)!=s,torch.arange(4)!=h
    return table[s,j].mean(0)+table[i,h].mean(0)-table[i][:,j].mean((0,1))

def fit(seed,data,s,h,table):
    o,c,q=data
    o,c,q=(o+s)%4,(c+h)%4,(q+s)%4
    if ((o==s)&(c==h)).any():raise ValueError('training exclusion')
    x=images(table,o,c).view(study.STEPS,96,3,12,12)
    y=c[o==q[:,:,None]].view(study.STEPS,96)
    torch.manual_seed(seed)
    m=g.Reader()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for i in range(study.STEPS):
        loss=criterion(m(x[i],q[i]),y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m.eval()

@torch.no_grad()
def audit(m,s,h,table,style):
    colors=torch.tensor(list(product(range(4),repeat=4))).repeat_interleave(4,dim=0)
    obj=torch.arange(4).expand_as(colors)
    q=torch.arange(4).repeat(256)
    x=images(table,obj,colors)
    logits=m(x,q)
    target=(colors[:,s]==h)&(q==s)
    distractor=(colors[:,s]==h)&(q!=s)
    familiar=colors[:,s]!=h
    assert (target.sum(),distractor.sum(),familiar.sum())==(64,192,768)
    ok=logits.argmax(-1)==g.labels(obj,colors,q)
    row=dict(familiar=int(ok[familiar].sum()),distractor=int(ok[distractor].sum()))
    pre=m.patch(table.flatten(0,1)).reshape(4,4,-1)
    post=m.ln_kv(pre)
    def score(name,z):
        row[name]=int((z.argmax(-1)==h).sum())
        row[name+'_margin']=float((z[:,h]-z[:,torch.arange(4)!=h].amax(-1)).mean())
    ref=logits[target]
    score('target',ref)
    for name,t,module in [('pre',pre,m.patch),('post',post,m.ln_kv)]:
        pred=predict(t,s,h)
        row[name+'_rms']=float((pred-t[s,h]).square().mean().sqrt())
        def patch(value):
            def replace(module,args,out):
                cells=out.flatten(2).transpose(1,2) if name=='pre' else out
                torch.testing.assert_close(cells[:,s],t[s,h].expand_as(cells[:,s]))
                copied=cells.clone()
                copied[:,s]=value
                assert torch.equal(copied[:,torch.arange(4)!=s],cells[:,torch.arange(4)!=s])
                return copied.transpose(1,2).reshape_as(out) if name=='pre' else copied
            hook=module.register_forward_hook(replace)
            try:return m(x[target],q[target])
            finally:hook.remove()
        torch.testing.assert_close(patch(t[s,h]),ref,atol=2e-5,rtol=1e-5)
        z=patch(pred)
        if name=='pre' and style=='separate':
            torch.testing.assert_close(z,ref,atol=1e-4,rtol=1e-5)
            if row['pre_rms']>=1e-5:raise ValueError('nonadditive pre')
        score(name,z)
        row[name+'_changes']=int((z.argmax(-1)!=ref.argmax(-1)).sum())
    return row

def config(b):
    digest=hashlib.sha256(Path(__file__).read_bytes()+study.source_id().encode()).hexdigest()
    return dict(block=b,seed=95000+b,stream=1800000+1000*b,source=digest,steps=study.STEPS)

def worker(out,b,smoke=False):
    if not smoke and b not in range(32):raise ValueError('block')
    plan=config(100 if smoke else b)
    path=out/f'{b:02}.json'
    if not smoke:
        out.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError(path)
    data=study.batches(plan['stream'])
    rows=[]
    for s,h,layout,style in (GRID[:4] if smoke else GRID):
        table=tiles(layout,style)
        m=fit(plan['seed'],data,s,h,table)
        rows.append(dict(s=s,h=h,layout=layout,style=style,**audit(m,s,h,table,style)))
    if smoke:
        print('Passed disjoint smoke test. No results saved.')
        return
    with tempfile.NamedTemporaryFile('w',dir=out,delete=False) as f:
        json.dump(dict(plan=plan,torch=str(torch.__version__),rows=rows),f,allow_nan=False)
    os.link(f.name,path)
    Path(f.name).unlink()
    print('Completed block',b,flush=True)

def read(out):
    files=sorted(out.glob('*.json'))
    if len(files)!=32:raise ValueError('incomplete')
    result=[]
    for b,f in enumerate(files):
        block=json.loads(f.read_text())
        if b==0:version=block['torch']
        if block['plan']!=config(b) or version!=block['torch']:raise ValueError('metadata')
        rows=block['rows']
        if [(r['s'],r['h'],r['layout'],r['style']) for r in rows]!=GRID:raise ValueError('arms')
        for r in rows:
            for field,n in [('familiar',768),('distractor',192),('target',64),('pre',64),('post',64),('pre_changes',64),('post_changes',64)]:
                if type(r[field]) is not int or r[field] not in range(n+1):raise ValueError(field)
            for field in ('pre_margin','post_margin','target_margin','pre_rms','post_rms'):
                if not np.isfinite(r[field]) or ('rms' in field and r[field]<0):raise ValueError(field)
            if r['style']=='separate' and r['pre_rms']>=1e-5:raise ValueError('nonadditive')
        result.extend(dict(block=b,**r) for r in rows)
    return result

def analyze(out):
    rows=read(out)
    for layout in ('centered','shuffled'):
        def col(key):
            return np.array([r[key] for r in rows if r['layout']==layout]).reshape(32,16,2)
        print(layout,'· separate, coupled')
        for key in ('familiar','distractor','target','pre','post','pre_changes','post_changes',
                    'target_margin','pre_margin','post_margin','pre_rms','post_rms'):
            print(key,col(key).mean((0,1))/{'familiar':768,'distractor':192,'target':64,'pre':64,'post':64}.get(key,1))
        failure=(col('target')<64).astype(float)
        difference=failure[:,:,1]-failure[:,:,0]
        wins=int((difference.sum(1)>=1).sum())
        controls=min((col('familiar').mean((0,1))/768).min(),(col('distractor').mean((0,1))/192).min())
        print('failures',failure.mean((0,1)),'difference',difference.mean(),'positive blocks',wins,'worst control',controls)
        if layout=='centered':
            test=binomtest(wins,32,.5,alternative='greater')
            print('p',test.pvalue,'lower',test.proportion_ci(.95,method='exact').low)
            print('Primary gates passed' if test.pvalue<.05 and controls>=.995 else 'Primary gates did not both pass')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['worker','smoke','analyze','pixels'])
    p.add_argument('--out',type=Path,default=HERE/'blocks')
    p.add_argument('--block',type=int)
    a=p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check_pixels()
    if a.mode=='analyze':analyze(a.out)
    elif a.mode=='smoke':worker(a.out,0,True)
    elif a.mode=='worker':
        for b in (range(32) if a.block is None else [a.block]):worker(a.out,b)
