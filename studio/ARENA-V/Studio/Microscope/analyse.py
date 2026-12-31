from block import load,slopes,joint,singleton,margin,probes
import torch

def metrics(key,pred,e):
    missed=(e.abs()>.25)&(pred*e<=0)
    pick=pred.abs().argmax(-1,keepdim=True)
    print(key,'MAE %.6f'%((pred-e).abs().mean().item()),'worst %.6f'%((pred-e).abs().max().item()),
          'missed',int(missed.sum()),'of',int((e.abs()>.25).sum()),
          'top1 by magnitude', int((pick==e.abs().argmax(-1,keepdim=True)).sum()),
          'sum abs err %.5f'%((pred-e).sum(-1).abs().mean().item()))
    print('  picks',pick.flatten().tolist())
    print('  largest mismatch',tuple(int(i) for i in torch.unravel_index((e-pred).abs().argmax(),e.shape)))

def results():
    w,cut,text,scale,names=load()
    p=probes(text,scale)
    y,x=cut[:2]
    first=slopes(x,y-x,w,p)
    truth=singleton(x,y,w,p)
    ig=joint(x,y,w,p,32)
    coarse=joint(x,y,w,p,16)
    last=slopes(y,y-x,w,p)
    mid=slopes((x+y)/2,y-x,w,p)
    late=-singleton(y,x,w,p)
    total=margin(y,w,p)-margin(x,w,p)
    print('joint effects',total.tolist())
    print('sum of isolated effects',truth.sum(-1).tolist())
    print('IG per-site quadrature change',float((ig-coarse).abs().max()))
    print('IG completeness defect per scene',(ig.sum(-1)-total).tolist())
    for name,pred in [('reference',truth),('local',first),('at donor',last),
                      ('middle',mid),('integral',ig),('last in discrete path',late)]:
        metrics(name,pred,truth)
    print('pos, scene, patch first, true, middle, IG, donor, late')
    gap=ig.abs()-truth.abs()
    for j,flat in enumerate(torch.argsort(gap.abs().flatten(),descending=True)[:12]):
        i,t=torch.unravel_index(flat,truth.shape)
        print(j,names[i],int(t),' '.join('%.7f'%a[i,t] for a in [first,truth,mid,ig,last,late]))
    abs_effects=truth.abs().flatten()
    print('quantiles',torch.quantile(abs_effects,torch.tensor([0.,.25,.5,.75,.9,.95,1.],dtype=truth.dtype)).tolist())
    print('wrong sign over threshold',[(names[i],j.item(),float(first[i,j]),float(truth[i,j]))
                                        for i,j in torch.nonzero((first*truth<0)&(truth.abs()>.25))])
    print('Mean absolute lower bound',float((total-truth.sum(-1)).abs().mean()/50))
    return dict(first=first,truth=truth,ig=ig,mid=mid,last=last,late=late,total=total,names=names)
if __name__=='__main__':
    torch.set_num_threads(1)
    results()
