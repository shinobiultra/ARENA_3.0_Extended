"""Numerical reference for the six assignments. Only NumPy and the local arrays are used."""
from pathlib import Path
import numpy as np
from itertools import permutations
import hashlib
import json

root = Path(__file__).resolve().parent


def read(source=root/'fresh.npz'):
    with np.load(source, allow_pickle=False) as rec:
        z = {key: rec[key] for key in rec.files}
    return z, np.load(root/'axis.npy', allow_pickle=False)


def verify(z, axis, provenance=True):
    assert __debug__, 'Run without optimization so the checks execute'
    assert z['last'].shape == (16,2,6,2,2,960)
    assert z['logits'].shape == (16,2,6,2,2,3)
    assert z['top'].shape == (16,2,6,2,2)
    assert axis.shape == (960,) and abs(axis @ axis - 1) < 1e-12
    np.testing.assert_equal(z['scenes'], np.arange(128,144))
    np.testing.assert_equal(z['books'], list(permutations(['red','blue','hidden'])))
    np.testing.assert_equal(z['letters'], [330,389,340])
    assert np.unique(z['ids'], axis=0).shape == (12,114)
    assert ((z['ids'] == 49190).sum(-1) == 64).all()
    np.testing.assert_equal(z['ids'][:,[88,92,96]], np.repeat(
        np.array(list(permutations([2382,4461,5631]))),2,axis=0))
    np.testing.assert_equal(z['ids'][:,-2:], np.tile([19842,42],(12,1)))
    for k in ('last','mid','mass','weight','gain','logits','top'):
        assert np.isfinite(z[k]).all(), k
    cfg = json.loads(str(z['cfg']))
    assert cfg['revision'] == '753c1752602b5e739af7a7fa6947a635051897a3'
    assert cfg['weights'] == 'd05b567eeaf534e83d375551f068ed57b5f52d37c657197f644af5ef9db091a2'
    if provenance:
        for key, file in [('code','replicate.py'),('panels','panels.py')]:
            assert hashlib.sha256((root/file).read_bytes()).hexdigest() == cfg[key]
        manifest = (root/'registered.txt').read_text(encoding='utf-8')
        assert hashlib.sha256((root/'Forecast.md').read_bytes()).hexdigest() in manifest
    h = z['last'].astype(float)
    expected = ((h*z['gain']) @ z['weight'].T) / np.sqrt((h*h).mean(-1, keepdims=True) + z['eps'])
    np.testing.assert_allclose(z['logits'],expected,rtol=0,atol=.002)
    return abs(z['logits']-expected).max()


def shift(s):
    """s has axes scene × display × book × query × optional features."""
    t = np.asarray(s, dtype=np.float64)
    assert t.shape[1:4] == (2,6,2)
    return ((t[:,0,:,1]-t[:,0,:,0]) + (t[:,1,:,0]-t[:,1,:,1])) / 2


def calculate(z,axis):
    logits = z['logits'][...,1,:].astype(float)
    d = shift(logits)
    passed = d[:,:,0] < np.minimum(d[:,:,1],d[:,:,2])
    probe = shift(z['last'][...,1,:].astype(float) @ axis)
    hidden = (z['books']=='hidden')[None,None,:,None,:]
    gap = np.where(hidden,logits,0).sum(-1) - np.where(hidden,-np.inf,logits).max(-1)
    margin = shift(gap)
    # A query on the diagonal asks for the visible color.
    color = np.where(z['scenes']%2==0,'red','blue')
    truth = np.where(np.eye(2,dtype=bool)[None,:,:,None],color[:,None,None,None],'hidden')
    idx = (truth[...,None] == z['books'][None,None,None,:,:]).argmax(-1).transpose(0,1,3,2)
    np.testing.assert_equal(np.bincount(idx.ravel()), [128,128,128])
    correct = z['top'][...,1] == z['letters'][idx]
    assert correct.shape == (16,2,6,2)
    # Compare two assignments where only the two active alternatives exchange meanings.
    pair = d[:,:,0] - d[:,:,1]
    a_hidden = np.where(color=='red',pair[:,4],pair[:,5]) # H R B, H B R
    b_hidden = np.where(color=='red',pair[:,1],pair[:,3]) # R H B, B H R
    return passed,probe,margin,correct,a_hidden,b_hidden,d


def report(z,axis):
    passed,probe,margin,correct,ah,bh,d = calculate(z,axis)
    totals = np.stack((passed.sum(0),(probe>0).sum(0),(margin>0).sum(0),correct.sum((0,1,3))),axis=1)
    print('Map A/B/C         A smallest   probe+   hidden+   tokens')
    for key,counts in zip(z['books'],totals):
        print(f"{'/'.join(key):17}", *(f'{x:8}' for x in counts))
    n = passed.sum()
    per_layout = passed.reshape(8,12).sum(axis=1)
    m = (per_layout==12).sum()
    print('A smallest',n,'/ 96. Perfect layouts',m,'/ 8. Counts',per_layout)
    print('B changed',passed[:,z['books'][:,1]!='blue'].sum(),'/ 64')
    print('Positive probe',(probe>0).sum(),'/ 96. Positive hidden margin',(margin>0).sum(),'/ 96')
    print('Literal correct',correct.sum(),'/ 384. All four correct',correct.all((1,3)).sum(),'/ 96')
    print('Winning A, B and C counts',[(z['top'][...,1]==k).sum().item() for k in z['letters']])
    print('Two Brier losses',np.square([.70-float(n>=72),.35-float(m>=5)]))
    print('Exploratory swap. A hidden, B hidden, difference and positive difference count')
    for name,ids in [('all',slice(None)),('red',slice(0,None,2)),('blue',slice(1,None,2))]:
        print(name,ah[ids].mean(),bh[ids].mean(),(ah-bh)[ids].mean(),(ah[ids]>bh[ids]).sum())
    print('Smallest absolute pairwise A gap',abs(d[:,:,:1]-d[:,:,1:]).min())
    return totals


if __name__ == '__main__':
    import sys
    z,axis = read(*sys.argv[1:])
    print('Maximum logit reconstruction error',verify(z,axis,provenance=len(sys.argv)==1))
    report(z,axis)
