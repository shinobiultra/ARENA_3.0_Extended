"""Offline verified 512-dimensional CLIP panel. Work from this directory."""
from pathlib import Path
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
PINS = {
    'Transfer': '56babe5e8c03ed74372b785ac1193362fa39e3fb8ea51c9db6a4af507a790e39',
    'Crossed': '8acfce84d19d16f0c45565c5cc72505d7519e8806635cae1b5934aa4cf08089f',
}
BANDS = ('blank', 'CAT', 'DOG', 'scrambled')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(condition, name):
    if not condition:
        raise ValueError(name)


def allocation(source, breed):
    part = np.full(len(breed), 2)
    for b in np.unique(breed):
        def rank(i):
            return hashlib.sha256(('arena-studio-sae-v1|' + source[i]).encode()).hexdigest()
        rows = sorted(np.flatnonzero(breed == b), key=rank)
        require(len(rows) > 60, 'empty breed at evaluation')
        part[rows[:48]] = 0
        part[rows[48:60]] = 1
    return part


def balance(y, breed):
    weight = np.zeros(len(y))
    for label in [0, 1]:
        groups = np.unique(breed[y == label])
        require(len(groups) > 0, 'missing species')
        for b in groups:
            m = (breed == b) & (y == label)
            weight[m] = .5 / len(groups) / m.sum()
    np.testing.assert_allclose(weight.sum(), 1)
    return weight


def panel():
    a, b = [HERE.parent / name / 'extension.npz' for name in PINS]
    for f, want in zip([a, b], PINS.values()):
        require(sha(f) == want, f.name + ' differs from frozen copy')
    with np.load(a, allow_pickle=False) as t, np.load(b, allow_pickle=False) as c:
        for k in ('id', 'source', 'panel'):
            np.testing.assert_array_equal(t[k], c[k])
        source = t['source']
        require(len(set(source)) == len(set(t['id'])) == len(source) == 3077, 'roster')
        require(t['panel'].item() == 'extension', 'wrong panel')
        y, breed = t['label'], t['breed']
        require(np.array_equal(np.bincount(y), [991,2086]), 'labels')
        require(len(set(breed)) == len(set(zip(breed,y))) == 37, 'breeds')
        for k in ('replay_delta','feature_delta'):
            require(np.all(c[k] == 0), 'replay '+k)
        x = np.concatenate([t['clip'], c['clip'][:,None]], axis=1).astype(float)
        logits = np.concatenate([t['logits'][:,0], c['logits'][:,0,None]], axis=1).astype(float)
        norms = np.linalg.norm(x, axis=2, keepdims=True)
        np.testing.assert_allclose(norms, 1, atol=.001, rtol=0)
        x /= norms
        # Input order blank, wrong, scrambled, right. Output blank, CAT, DOG, scrambled.
        order = np.stack([np.zeros_like(y), 3-2*y, 1+2*y, np.full_like(y, 2)], axis=1)
        ix = np.arange(len(y))[:,None], order
        x = x[ix]
        logits = logits[ix]
        text = t['clip_text'].astype(float).reshape(2,2,512)
        w = (text[:,0] - text[:,1]).mean(0) * t['clip_scale']
        ref = (logits[...,0]-logits[...,1]).mean(-1)
        require(np.isfinite(ref).all() and np.isfinite(x).all(), 'non-finite scores')
        np.testing.assert_allclose(x @ w, ref, rtol=0, atol=.16)
        part = allocation(source, breed)
        np.testing.assert_array_equal(np.bincount(part), [1776,444,857])
        return dict(x=x, y=y, breed=breed, w=w, ref=ref, part=part, source=source)


def standardize(p):
    fit = p['x'][p['part']==0].reshape(-1,512)
    mean = fit.mean(0)
    scale = np.sqrt(np.mean((fit-mean)**2))
    return mean, scale


if __name__ == '__main__':
    data = panel()
    print('Photos by partition', np.bincount(data['part']))
    print('Maximum score discrepancy', abs(data['x'] @ data['w'] - data['ref']).max())
