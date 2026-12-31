"""Recompute the finite-panel head-screen experiment from the included CLIP scores."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np


def margin(z):
    """For each condition use paired object minus cyclic-foil logits, templates averaged."""
    i=np.arange(8)
    avg=z.mean(axis=-2)
    return avg[...,i,i]-avg[...,i,(i+1)%8]


def rank(x):
    """Descending order. Break exact ties by the smaller zero-based head index."""
    return np.argsort(-x,kind='stable')


def cost(order,truth,k):
    """How far to sweep through *order* to see all k leaders in *truth*?"""
    return int(1+np.argsort(order)[truth[:k]].max())


def run():
    path=Path(__file__).resolve().parents[2]/'Vision'/'tape.npz'
    with np.load(path,allow_pickle=False) as t:
        y=margin(t['heads'])
        blank,word=margin(t['logits'])[:2]
        np.testing.assert_allclose(y[-1],word,atol=.0005,rtol=0)
        effects=np.abs(y[:12]-word).T
        mass=t['attention'][...,36:43].sum(axis=-1)
        if mass.shape!=(2,8,12) or effects.shape!=(8,12):
            raise ValueError('Expected two conditions, eight scenes and twelve heads')
        a=mass[1]
        change=np.abs(mass[1]-mass[0])
        f=margin(t['factorial'])
        np.testing.assert_allclose(f[0],word,atol=.0005,rtol=0)
        np.testing.assert_allclose(f[-1],blank,atol=.0005,rtol=0)

    rules={'label mass':a, 'absolute change':change, 'pilot swaps':effects}
    records={name:[] for name in rules}
    for train in combinations(range(8),4):
        test=sorted(set(range(8))-set(train))
        truth=rank(effects[test].mean(axis=0))
        for name,signal in rules.items():
            order=rank(signal[list(train)].mean(axis=0))
            records[name].append((cost(order,truth,1),cost(order,truth,3)))
    expected={'label mass':(234,512), 'absolute change':(313,454), 'pilot swaps':(233,355)}
    for name,pairs in records.items():
        if len(pairs)!=70:
            raise AssertionError('The directed split panel is incomplete')
        np.testing.assert_array_equal(np.sum(pairs,axis=0),expected[name])
        costs=np.array(pairs)
        print(name)
        for col,k in enumerate((1,3)):
            hist=dict(sorted(Counter(int(x) for x in costs[:,col]).items()))
            print(f'  K={k} mean verified heads {costs[:,col].mean():.3f}, cost counts {hist}')
    ac=np.asarray(records['label mass'])
    bc=np.asarray(records['absolute change'])
    for j,k in enumerate((1,3)):
        print(f'K={k}: label mass cheaper, tied, costlier than change',
              [(np.sign(ac[:,j]-bc[:,j])==s).sum().item() for s in (-1,0,1)])

    # Q and residual held at the wrong-word state. Check three scales on the same scenes.
    scales={'margin':f,'two-choice probability':1/(1+np.exp(-f)),'strict win':(f>0).astype(float)}
    for name,z in scales.items():
        d=z[6]-z[2]-z[4]+z[0]
        print(f'{name} K-by-V interaction, mean {d.mean():+.5f} · rows',d.round(4))


if __name__=='__main__':
    run()
