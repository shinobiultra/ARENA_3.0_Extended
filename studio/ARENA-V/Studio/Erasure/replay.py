"""Empirical least-change word erasure. No fitting of model weights or network requests."""
import argparse
import csv
from pathlib import Path
import runpy

import numpy as np


HERE = Path(__file__).resolve().parent
STUDIO = HERE.parent


def read(studio=STUDIO):
    """Reuse the pinned panel, including all its alignment and verification checks."""
    module = runpy.run_path(str(Path(studio) / 'VisualSAE' / 'panel.py'))
    return module['panel']()


def subset(p, part):
    """Return blank, CAT and DOG vectors, true species (0 cat) and balanced weights."""
    keep = p['part'] == part
    y = p['y'][keep].astype(int)
    b = p['breed'][keep]
    w = np.zeros(len(y))
    for k in (0, 1):
        ids = np.unique(b[y == k])
        for breed in ids:
            rows = (y == k) & (b == breed)
            w[rows] = .5 / len(ids) / rows.sum()
    np.testing.assert_allclose(w.sum(), 1.)
    return p['x'][keep, :3], y, w


def moments(x, w):
    """Location, CAT-minus-DOG mean and square root of the pooled covariance."""
    mean = w @ x[:, 1:].mean(axis=1)
    d = w @ (x[:, 1] - x[:, 2])
    stack = (x[:, 1:] - mean).reshape(-1, x.shape[-1])
    weighted = stack * np.sqrt(np.repeat(w / 2, 2))[:, None]
    R = np.linalg.qr(weighted, mode='r')
    if R.shape[0] != R.shape[1] or np.linalg.matrix_rank(R) != R.shape[0]:
        raise ValueError('This derivation requires full column rank on the fitting panel.')
    return mean, d, R


def conditional(x, y, w):
    """Post hoc. Equalize CAT and DOG centroids separately within each true species."""
    return np.column_stack([((w * (y == k)) @ (x[:, 1] - x[:, 2])) / w[y == k].sum()
                            for k in (0, 1)])


def least_change(D, R):
    """Return A so (I - D A^T)D = 0 with least expected squared movement."""
    if np.linalg.matrix_rank(D) != D.shape[1]:
        raise ValueError('Drop redundant constraints before solving.')
    H = np.linalg.solve(R, np.linalg.solve(R.T, D))
    return np.linalg.solve(D.T @ H, H.T).T


def project(x, mu, D, A):
    """One map for every display. Its outputs are intentionally not normalized."""
    return x - ((x - mu) @ A) @ D.T


def norm_rule(z, w):
    """Select a single threshold on calibration. +1 predicts CAT above or at threshold."""
    sq = np.square(z[:, 1:]).sum(-1)
    candidates = np.unique(sq)
    above = sq[None, :, :] >= candidates[:, None, None]
    delta = (above[:, :, 0].astype(float) - above[:, :, 1]) @ w
    # Prefer the smallest threshold among ties. Treat 1e-12 weight differences as ties.
    j = np.flatnonzero(abs(delta) >= abs(delta).max() - 1e-12)[0]
    return candidates[j], (1 if delta[j] >= 0 else -1)


def judge(z, y, w, u, rule):
    """Species sign, word contrast and decoding of the word from a separate scalar."""
    scores = z @ u
    true = scores * (1 - 2*y)[:, None]
    hit = (true[:, 1:] > 0).all(axis=1)
    effect = scores[:, 1] - scores[:, 2]
    q, sign = rule
    positive = np.square(z[:, 1:]).sum(-1) >= q
    cat = positive if sign == 1 else ~positive
    out = dict(blank=w @ (true[:, 0] > 0), both=w @ hit, pooled=w @ effect,
               norm_acc=.5 + .5*w @ (cat[:, 0].astype(float) - cat[:, 1]),
               movement=w @ np.linalg.norm(z[:, 1] - z[:, 2], axis=-1))
    for k, s in enumerate(('cat', 'dog')):
        mask = y == k
        out[s + '_gap'] = (w[mask] @ effect[mask]) / w[mask].sum()
        out[s + '_both'] = (w[mask] @ hit[mask]) / w[mask].sum()
    return out


def evaluate(p):
    x, y, w = subset(p, 0)
    cal, _, a = subset(p, 1)
    held, t, b = subset(p, 2)
    u = p['w']
    mu, d, R = moments(x, w)
    D = d[:, None]
    pair = conditional(x, y, w)
    rows = []
    for name, constraint, A in (
        ('original', D, D*0),
        ('orthogonal', D, D / (d @ d)),
        ('least_change', D, least_change(D, R)),
        ('constant_readout', D, u[:, None] / (u @ d)),
        ('within_orthogonal', pair, least_change(pair, np.eye(len(u)))),
        ('within_least_change', pair, least_change(pair, R)),
    ):
        def edit(h):
            return project(h, mu, constraint, A)

        train = edit(x)
        rule = norm_rule(edit(cal), a) if name != 'original' else (0., 1)
        test = edit(held)
        if name == 'constant_readout':
            np.testing.assert_allclose(test @ u, mu @ u, atol=1e-10)
        values = judge(test, t, b, u, rule)
        shifts = np.square(train[:, 1:] - x[:, 1:]).sum(-1).mean(1)
        d_train = w @ (train[:, 1] - train[:, 2])
        per_species = conditional(train, y, w)
        normalized = train / np.linalg.norm(train, axis=-1, keepdims=True)
        d_renorm = w @ (normalized[:, 1] - normalized[:, 2])
        rows.append(dict(method=name, cost=w @ shifts, fit_gap=np.linalg.norm(d_train),
                         fit_cat=per_species[:, 0] @ u, fit_dog=per_species[:, 1] @ u,
                         fit_renorm=np.linalg.norm(d_renorm), threshold=rule[0],
                         polarity=rule[1], **values))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio', default=STUDIO, type=Path)
    parser.add_argument('--save', type=Path, help='Write a new CSV. The file must not already exist.')
    args = parser.parse_args()
    rows = evaluate(read(args.studio))
    print('method                    fit cost  blank    both   mean    cat gap  dog gap   norm read')
    for row in rows:
        print('{method:25} {cost:.5f}  {blank:.2%}  {both:.2%}  {pooled:+.4f} '
              '{cat_gap:+.4f}  {dog_gap:+.4f}  {norm_acc:.2%}'.format(**row))
    if args.save:
        with args.save.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
