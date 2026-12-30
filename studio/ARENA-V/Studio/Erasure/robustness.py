"""Descriptive stress test on scored embeddings. The radius is in input vector units."""
import argparse
import csv
from pathlib import Path
import numpy as np
from replay import STUDIO, read, subset, moments, conditional, least_change, project


RADII = (0., .0011, .005, .01, .02, .03, .04, .05, .1, .2)


def survival(x, y, w, mu, D, A, u, radii):
    """Fraction strictly correct on both displays for every error of norm <= radius."""
    v = u - A @ (D.T @ u)
    norm = np.linalg.norm(v)
    score = project(x, mu, D, A) @ u
    np.testing.assert_allclose(score, (x-mu) @ v + mu @ u, atol=1e-10)
    worst = (score[:, 1:] * (1-2*y[:, None])).min(-1)
    return norm, w @ (worst[:, None] > norm * np.asarray(radii)[None, :])


def evaluate_radii(p):
    x, y, w = subset(p, 0)
    z, t, b = subset(p, 2)
    u = p['w']
    mu, d, R = moments(x, w)
    D, pair = d[:, None], conditional(x, y, w)
    rows = []
    for name, constraint, a in (
        ('original', D, D*0),
        ('orthogonal', D, D/(d@d)),
        ('least_change', D, least_change(D, R)),
        ('within_least_change', pair, least_change(pair, R)),
    ):
        size, rates = survival(z, t, b, mu, constraint, a, u, RADII)
        for radius, rate in zip(RADII, rates, strict=True):
            rows.append(dict(method=name, norm=size, radius=radius, both=rate))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--studio', default=STUDIO, type=Path)
    parser.add_argument('--save', type=Path, help='Write a new CSV. The file must not already exist.')
    args = parser.parse_args()
    rows = evaluate_radii(read(args.studio))
    for row in rows:
        print('{method:24} norm {norm:9.4f}  radius {radius:6.4f}  both {both:.4%}'.format(**row))
    if args.save:
        with args.save.open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
