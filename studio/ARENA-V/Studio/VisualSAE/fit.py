"""One-thread TopK fitting run. Reuse measurements for normal study."""
from pathlib import Path
import argparse, json, time
from panel import HERE, PINS, balance, panel, require, sha, standardize
import numpy as np
import torch
from torch.nn.functional import normalize

SEEDS = (11,23,47,89)
BUDGETS = (8,32)
PLAN_SHA = 'c4fd9d85b6afa951bb81af62379e101a37368729f7b27393f13a57063611600f'


def code(x, encoder, bias, k):
    chosen, at = torch.topk(x @ encoder.T + bias, k, dim=1)
    return at, chosen.relu()


def train(x, k, seed):
    torch.manual_seed(seed)
    encoder = torch.nn.Parameter(normalize(torch.randn(1024,512)))
    decoder = torch.nn.Parameter(encoder.detach().clone())
    bias = torch.nn.Parameter(torch.zeros(1024))
    optimizer = torch.optim.Adam([encoder,decoder,bias], lr=.002)
    history = []
    for epoch in range(24):
        total = 0.
        for indices in torch.randperm(x.shape[0]).split(256):
            sample = x[indices]
            optimizer.zero_grad(set_to_none=True)
            at, values = code(sample,encoder,bias,k)
            z = sample.new_zeros((len(sample),1024)).scatter(1,at,values)
            loss = (sample-z @ normalize(decoder)).square().mean()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())*len(sample)
        history.append(total/len(x))
    return encoder.detach(), normalize(decoder.detach()), bias.detach(), np.array(history)


@torch.no_grad()
def observe(x, k, seed, encoder, decoder, bias, scale, history, p):
    # First 444 calibration, then 857 evaluation photos. No overlap with training.
    selectors = [p['part']==1,p['part']==2]
    ctl = balance(p['y'][selectors[0]],p['breed'][selectors[0]])
    D = decoder.numpy().astype(float)*scale
    projection = D @ p['w']
    positions,values,errors,score_errors = [],[],[],[]
    for block,sel in enumerate(selectors):
        samples = x[sel].reshape(-1,512)
        centered = p['x'][sel]-p['x'][p['part']==0].mean((0,1))
        at,val = [torch.cat(a,0).numpy() for a in zip(*(code(s,encoder,bias,k) for s in samples.split(256)))]
        z = np.zeros((len(samples),1024),dtype=float)
        np.put_along_axis(z,at,val,axis=1)
        z = z.reshape(-1,4,1024)
        if block == 0:
            effects = (ctl @ (z[:,1]-z[:,2])) * projection
            winners = np.argsort(-effects,kind='stable')[:2]
        residual = centered - z @ D
        positions.append(at.astype('u2').reshape(-1,4,k))
        values.append(val.reshape(-1,4,k))
        errors.append(np.sum(residual**2,axis=-1))
        score_errors.append(residual @ p['w'])
    tape = dict(k=k, seed=seed, history=history, index=np.concatenate(positions), value=np.concatenate(values),
                projection=projection, winners=winners, atoms=D[winners],
                cost=np.concatenate(errors), residual_score=np.concatenate(score_errors))
    if k==8 and seed==11:
        tape.update(encoder=encoder.numpy(), decoder=decoder.numpy(), bias=bias.numpy())
    return tape


def provenance():
    require(sha(HERE/'Design.md')==PLAN_SHA,'protocol drift')
    return json.dumps(dict(input=PINS,sources={k:sha(HERE/k) for k in ['Design.md','fit.py','panel.py']},
                    torch=str(torch.__version__),numpy=np.__version__,threads=1,device='cpu'),sort_keys=True)


def run(out):
    start = time.process_time()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    p = panel()
    mean,scale = standardize(p)
    x = torch.tensor((p['x']-mean)/scale,dtype=torch.float32)
    fit = x[p['part']==0].reshape(-1,512)
    config = provenance()
    out.mkdir(exist_ok=True,parents=True)
    for k in BUDGETS:
        for seed in SEEDS:
            path = out/f'k{k}-{seed}.npz'
            if path.exists():
                with np.load(path,allow_pickle=False) as t:
                    require(t['config'].item()==config and t['seed']==seed and t['k']==k, 'stale recording')
                continue
            enc,dec,b,history = train(fit,k,seed)
            values = observe(x,k,seed,enc,dec,b,scale,history,p)
            require(all(np.isfinite(v).all() for v in values.values()), 'nonfinite')
            temp = path.with_suffix('.partial')
            with temp.open('xb') as f:
                np.savez_compressed(f,config=config,**values)
            temp.replace(path)
            print('recorded k',k,'seed',seed,'cumulative CPU s',round(time.process_time()-start,1), flush=True)


if __name__=='__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('--out',type=Path,required=True)
    a=args.parse_args()
    run(a.out)
