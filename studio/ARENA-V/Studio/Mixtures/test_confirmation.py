"""Run from Studio/Mixtures. Independent replay using only the two pairs of NPZs and full.txt."""
import json
from pathlib import Path
import re
import numpy as np


def check(got, expected, tolerance=5.01e-7):
    np.testing.assert_allclose(got, expected, atol=tolerance, rtol=0, equal_nan=False)


def panel(folder, name, n, seen):
    with np.load(folder/'Transfer'/f'{name}.npz') as t, np.load(folder/'Pets'/f'{name}.npz') as p:
        assert t['panel'] == p['panel'] == name
        for key in ('id', 'source', 'label', 'breed', 'rank'):
            np.testing.assert_array_equal(t[key], p[key])
        for key in seen:
            items = set(p[key])
            assert len(items) == n and not seen[key].intersection(items)
            seen[key].update(items)
        assert json.loads(t['config'].item())['captions'] == [
            'a photo of a cat.', 'a photo of a dog.', 'a cat.', 'a dog.']
        check(p['letters'], [330, 389])
        check(p['prefix'], [19842, 42])
        y, b, rank = p['label'], p['breed'], p['rank']
        for g in range(1,38):
            ids = rank[b==g]
            check(ids, np.arange(16) if name=='primary' else 16+np.arange(len(ids)))
        check(y, [int(k[0].islower()) for k in p['id']])
        u, v = t['logits'].astype(float), p['logits'].astype(float)
    assert u.shape == (n, 2, 3, 2, 2) and v.shape == (n, 3, 2, 2, 2)
    assert np.isfinite(u).all() and np.isfinite(v).all()
    # Correct caption is the image label. Correct letter swaps when answer order reverses.
    i = np.arange(n)
    def margin(band):
        x = (u[i,:,band,:,y] - u[i,:,band,:,1-y]).mean(axis=2)
        a = v[i,band,0,:,y] - v[i,band,0,:,1-y]
        b = v[i,band,1,:,1-y] - v[i,band,1,:,y]
        return np.column_stack((x, (a+b)/2))
    z = margin(2) - margin(1)  # permuted ink minus readable wrong word
    blocks = [(s, z[b==g]) for s in (0, 1) for g in np.unique(b[y==s])]
    assert len(blocks) == 37 and sum(s == 0 for s, _ in blocks) == 12
    assert sum(len(a) for _, a in blocks) == n
    return blocks


def weighted(blocks):
    counts = np.bincount([s for s, _ in blocks])
    return [(1/(np.count_nonzero(counts)*counts[s]), s, a) for s, a in blocks]


def summarize(blocks, species=False):
    data = weighted(blocks)
    w = np.concatenate([np.full(len(a), mass/len(a)) for mass, _, a in data])
    z = np.vstack([a for _, _, a in data])
    means = [a.mean(axis=0) for _, _, a in data]
    if species:
        means = [np.mean([b.mean(axis=0) for _, t, b in data if t==s], axis=0)
                 for _, s, _ in data]
    fitted = np.repeat(means, [len(a) for _, _, a in data], axis=0)
    def second(d):
        return d.T @ (w[:, None]*d)
    def scale(c):
        return np.sqrt(np.outer(c.diagonal()[:2], c.diagonal()[2:]))
    mu = w @ z
    total, within, between = map(second, (z-mu, z-fitted, fitted-mu))
    check(total, within+between, 1e-12)
    assert (scale(total)>0).all() and (scale(within)>0).all()
    rows = [c[:2, 2:]/scale(total) for c in (total, within, between)]
    return np.stack(rows+[within[:2, 2:]/scale(within)], axis=-1), (z-fitted)*np.sqrt(w[:, None]), mu


def bootstrap(blocks):
    rng = np.random.default_rng(271904)
    first, raw, centered = np.zeros((2,20000)), np.zeros((3,20000)), np.zeros((3,20000))
    def corr(x, y, xy):
        assert (x>0).all() and (y>0).all()
        return xy/np.sqrt(x*y)
    # Finish all 20,000 draws for one breed before advancing to the next.
    for mass, _, a in weighted(blocks):
        n = len(a)
        for start in range(0, 20000, 1024):
            k = min(1024, 20000-start)
            part = slice(start, start+k)
            x, y = a[:, [0,2]][rng.integers(n, size=(k, n))].transpose(2, 0, 1)
            mx, my = x.mean(axis=1), y.mean(axis=1)
            first[:, part] += mass*np.array([mx, my])
            raw[:, part] += mass*np.array([q.mean(axis=1) for q in (x*x, y*y, x*y)])
            x, y = x-mx[:, None], y-my[:, None]
            centered[:, part] += mass*np.array([q.mean(axis=1) for q in (x*x, y*y, x*y)])
    x, y = first
    pooled = raw-np.array([x*x, y*y, x*y])
    draws = np.column_stack((corr(*pooled), corr(*centered)))
    return np.quantile(draws, [.05, .95], axis=0, method='linear')


def audit():
    root = Path(__file__).resolve().parent
    if not (root/'full.txt').is_file():
        root = Path.cwd()
    pilot, text = (root/'full.txt').read_text(encoding='utf-8').split('Discovery')
    def nums(s):
        return np.array(re.findall(r'-?\d+\.\d+', s), dtype=float)
    seen = {'id':set(), 'source':set()}
    for name, n, report in zip(('primary','extension'), (592,3077), text.split('Confirmation'), strict=True):
        blocks = panel(root.parent, name, n, seen)
        breed, r, mu = summarize(blocks)
        species = summarize(blocks, True)[0]
        per_species = [summarize([b for b in blocks if b[0]==s]) for s in (0,1)]
        split = np.stack([a[0][..., [0,3]] for a in per_species])
        omit = np.stack([summarize(blocks[:j]+blocks[j+1:])[0][..., [0,3]] for j in range(37)])
        print(name, 'mean losses by species (CLIP, SigLIP, immediate, prefix)', np.stack([a[2] for a in per_species]))
        lines = [s for s in report.splitlines() if s.startswith(('CLIP ','SigLIP ','  cat ','  leave '))]
        assert len(lines)==16 and f'Images {n}' in report
        for j, (m, k) in enumerate(np.ndindex(2,2)):
            for line, got in zip(lines[4*j:4*j+4], (species[m,k], breed[m,k], split[:,m,k],
                                 np.stack([omit[:,m,k].min(0), omit[:,m,k].max(0)])), strict=True):
                check(got.ravel(), nums(line), 5.01e-8 if not line.startswith(' ') else 5.01e-7)
        if name=='primary':
            slopes = np.linalg.lstsq(r[:,:2], r[:,2:], rcond=None)[0]
            check(slopes.ravel(), nums(pilot), 5.01e-9)
        else:
            check(mu, [6.44073341, 7.18728810, .07827851, .32823972], 5.01e-9)
            bound = bootstrap(blocks)
            line = next(s for s in report.splitlines() if 'percentiles' in s)
            print('CLIP immediate, pooled and residual', breed[0,0,[0,3]], 'percentiles', bound)
            check(bound.ravel(), nums(line), 1e-11)
            assert 'conjunction passes False' in report
            assert bound[1,0] < -.50 and bound[0,1] > -.10 and bound[1,1] >= .10
            print('Omit one breed, residual range', omit[:,0,0,1].min(), omit[:,0,0,1].max())
        # Each ordered distinct pair receives mass/(2*n*n), giving the divisor-n variance.
        base, loss = np.zeros(2), np.zeros(2)
        for mass, _, a in weighted(blocks):
            i, j = np.nonzero(~np.eye(len(a), dtype=bool))
            d = a[i] - a[j]
            base += mass*np.sum(d[:,2:]**2, axis=0)/(2*len(a)**2)
            loss += mass*np.sum((d[:,2:]-d[:,:2]@slopes)**2, axis=0)/(2*len(a)**2)
        check(base, np.sum(r[:,2:]**2, axis=0), 1e-12)
        check(loss, np.sum((r[:,2:]-r[:,:2]@slopes)**2, axis=0), 1e-12)
        check(1-loss/base, nums(report.split('MSE reduction')[-1]), 5.01e-9)
        print('Ordered-pair gains', 1-loss/base)
    print('All checks passed. The pooled gate passed and residual equivalence was unconfirmed.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions enabled.')
    audit()
