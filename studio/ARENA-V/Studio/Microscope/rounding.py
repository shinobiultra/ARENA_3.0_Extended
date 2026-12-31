"""One real final-block sensitivity check. No automatic mixed precision or weight downloads."""
from argparse import ArgumentParser
import torch
from block import inputs,attention,finish,encode,load,probes,singleton

@torch.no_grad()
def all_vectors(x,y,w):
    """The recipient and 50 single-site updates. Return 51 image vectors per scene."""
    a,b=inputs(x,w),inputs(y,w)
    xs=[encode(x,w)]
    for j in range(50):
        q,_,_,r=(b if j==0 else a)
        k,v=(z.clone() for z in a[1:3])
        k[...,j,:]=b[1][...,j,:]
        v[...,j,:]=b[2][...,j,:]
        h,_=attention(q,k,v)
        xs.append(finish(h,r,w))
    return torch.stack(xs,1)

def difference(scores):
    return scores[:,1:]-scores[:,:1]

def report(name,a,truth):
    a=a.double()
    assert a.isfinite().all() and (truth!=0).all()
    same=(truth.sign()==a.sign())
    locked=truth.abs()>.25
    strict=(truth*a<0)
    tied=(a==0)
    assert torch.equal(strict|tied,~same)
    crossed=((a.abs()>.25)!=locked)
    top=(a.abs().argmax(-1)==truth.abs().argmax(-1)).sum()
    print(f'{name:17s} {float((a-truth).abs().max()):11.7f} {int(strict.sum()):6} {int(tied.sum()):5}'
          f' {int((locked&~same).sum()):8} {int(crossed.sum()):8} {int(top):5}')

@torch.no_grad()
def stress(device):
    print('Torch',torch.__version__,device)
    if device=='cuda':
        print(torch.cuda.get_device_name())
    torch.set_num_threads(1)
    w,cut,text,scale,_=load(device=device)
    y,x=cut[:2]
    p=probes(text,scale)
    z=all_vectors(x,y,w)
    high=(z*p[:,None]).sum(-1)
    truth=difference(high)
    torch.testing.assert_close(truth,singleton(x,y,w,p),atol=1.e-10,rtol=0.)
    print('FP64 strict |effect| > .25 count',int((truth.abs()>.25).sum()))
    print('Tied means a zero effect in the lower precision condition.')
    print('Big miss counts sign changes, including ties, on the FP64-selected subset.')
    print('Crossed counts changes in the subset. Top counts identical winning sites.')
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        if device=='cuda' and dtype==torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print('Device does not support BF16. Skipping.')
            continue
        w1,c,t,s,_=load(dtype,device)
        y1,x1=c[:2]
        p1=probes(t,s)
        z1=all_vectors(x1,y1,w1)
        low=(z1*p1[:,None]).sum(-1)
        actual=difference(low)
        # Equality here requires the same reduction order on both code paths.
        plain=singleton(x1,y1,w1,p1)
        print(dtype,'maximum change from stacking scores',float((plain-actual).abs().max()))
        print('Condition            Worst    Flips  Ties Big miss  Crossed   Top')
        report('Store scores',difference(high.to(dtype).double()),truth)
        report('Store cut',singleton(x1.double(),y1.double(),w,p),truth)
        report('Store parameters',singleton(x,y,{k:v.double() for k,v in w1.items()},p),truth)
        report('Probe only',difference((z*p1[:,None].double()).sum(-1)),truth)
        report('Read in FP64',difference((z1.double()*p[:,None]).sum(-1)),truth)
        report('Whole block',plain,truth)

if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--cuda',action='store_true',help='Optional CUDA replay on a compatible build')
    args=parser.parse_args()
    stress('cuda' if args.cuda else 'cpu')
