"""Recompute the nine key/value combinations from the final CLIP image block."""
import torch
from block import inputs,attention,finish,probes,load

def grid(q,k,v,r,w,p):
    def measure(i,j):
        h,_=attention(q[1],k[i],v[j])
        return (finish(h,r[1],w)*p).sum(-1)
    return torch.stack([torch.stack([measure(i,j) for j in (1,0,2)]) for i in (1,0,2)])

def verify():
    torch.set_num_threads(1)
    w,cut,text,scale,_=load()
    p=probes(text,scale)
    raw=inputs(cut,w)
    g=grid(*raw,w,p)
    gain=g-g[0,0]
    table=gain.mean(-1)
    ref=torch.tensor([[0.,8.77590890,8.13670178],
                      [8.66301834,9.12181264,8.91337958],
                      [3.75987624,9.02618769,8.49754124]],dtype=torch.float64)
    torch.testing.assert_close(table,ref,rtol=0.,atol=5.e-8)
    d=gain[2]-gain[1]
    assert (d<0).sum(-1).tolist()==[8,7,4]
    delta=d.mean(-1)
    lower=(delta.max()-delta.min())/4
    beta=(delta.max()+delta.min())/2
    m=table[1:].mean(0)
    fitted=torch.stack([m-beta/2,m+beta/2])
    torch.testing.assert_close((fitted-table[1:]).abs().max(),lower)
    joint=table[2,2]-table[1,1]
    key_share=(delta[1]+delta[2])/2
    value_share=joint-key_share
    assert abs(float(key_share))<abs(float(value_share))
    print('Key by value, rows and columns in wrong, blank, scrambled order')
    print(table)
    print('Change in K donor at each V',delta.tolist())
    print('Negative changes out of eight',(d<0).sum(-1).tolist())
    print('Best uniform additive error on bottom two rows',float(lower))
    print('Joint change, order-averaged key and value contributions',float(joint),float(key_share),float(value_share))

if __name__=='__main__':verify()
