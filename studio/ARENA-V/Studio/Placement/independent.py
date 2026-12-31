"""Recompute the Placement estimands from the score archive using NumPy only.

Run python independent.py smoke or call check("main") after collection.
The reader order is native, orthogonal, least, ridge. All rates are fractions.
The audit binds the design, roster and readers. Verify the panel digest against
the collection manifest separately. Scores and Grams cannot verify rendering.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


DIGEST = {
    "Design.md": "c80abaa71dcccf473feab63348a91a88d7d9ce23a3ebcebf8574e4c667dc103c",
    "frozen.npz": "519eaaedc0620cf633aa44d4e7f165ab017c31013ae05e1f23531c1be6b88f61",
    "roster.csv": "0046fd362e8f7e87792691c544813f481e1ae0b19f31d973d7afb35f8dd6a839",
}
ORDER = ["native", "orthogonal", "least", "ridge"]
TOL = 2e-9


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(panel):
    require(panel in ("main", "smoke"), "Choose a registered panel")
    root = Path(__file__)
    for name, digest in DIGEST.items():
        data = root.with_name(name).read_bytes()
        require(hashlib.sha256(data).hexdigest() == digest, f"Changed asset {name}")
    with np.load(root.with_name("frozen.npz"), allow_pickle=False) as frozen:
        require(frozen["order"].tolist() == ORDER, "Reader order")
        v = frozen["u"] - frozen["a"] * np.dot(frozen["u"], frozen["d"])
        c = (frozen["u"] - v) @ frozen["mu"]
        np.testing.assert_allclose(v, frozen["v"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(c, frozen["c"], atol=1e-12, rtol=0)
    with root.with_name("roster.csv").open(newline="", encoding="utf-8") as file:
        rows = [r for r in csv.DictReader(file) if r["panel"] == panel]
    n = 2368 if panel == "main" else 2
    roster = {r["id"]: r for r in rows}
    require(n == len(rows) == len(roster), "Roster count")
    with np.load(root.with_name(panel + ".npz"), allow_pickle=False) as data:
        ids = data["id"].astype(str)
        require(ids.shape == (n,) and set(ids) == set(roster), "Unexpected IDs")
        for key in ["breed", "rank", "y"]:
            expected = [1 - 2*int(roster[i]["label"]) if key == "y"
                        else int(roster[i][key]) for i in ids]
            np.testing.assert_array_equal(data[key], expected, err_msg=key)
        if "sha256" in data.files:
            np.testing.assert_array_equal(data["sha256"].astype(str),
                                          [roster[i]["sha256"] for i in ids])
        index = np.lexsort((data["rank"], data["breed"]))
        breed = data["breed"][index].astype(int)
        y = data["y"][index].astype(int)
        if panel == "main":
            np.testing.assert_array_equal(breed, np.repeat(np.arange(1, 38), 64))
            np.testing.assert_array_equal(data["rank"][index], np.tile(np.arange(64), 37))
        scores, gram = data["scores"][index], data["gram"][index]
    for arr, width in [(scores, 4), (gram, 18)]:
        require(arr.shape == (n, 18, width) and arr.dtype == np.float64
                and np.isfinite(arr).all(), "Expected finite FP64 arrays")
    return scores, gram, y, breed, v, c


def validate(scores, gram, v, c):
    """The residual must be the Gram matrix of vectors perpendicular to all readers."""
    np.testing.assert_allclose(gram, gram.swapaxes(1, 2), rtol=0, atol=TOL)
    np.testing.assert_allclose(gram.diagonal(axis1=1, axis2=2), 1, rtol=0, atol=TOL)
    # Minimum-norm coordinates in the four-dimensional span of the readers.
    _, r = np.linalg.qr(v.T, mode="reduced")
    z = np.linalg.solve(r.T, (scores - c).reshape(-1, 4).T).T.reshape(scores.shape)
    residual = gram - z @ z.swapaxes(1, 2)
    mineig = np.linalg.eigvalsh(residual).min()
    require(mineig >= -TOL, "Scores and Gram incompatible with the frozen readers")
    return float(mineig)


def primary(delta, labels, infer):
    """delta is paired ridge minus least, with columns J and blank accuracy.

    Each row of labels gives the signed class of one breed, sorted by breed.
    Each block of delta is sorted by rank.
    """
    k = len(labels)
    blocks = delta.reshape(k, -1, 2)
    means = blocks.mean(1)

    def balance(values, classes):
        return (values[classes == 1].mean(0) + values[classes == -1].mean(0)) / 2

    point = balance(means, labels)
    out = dict(point=point, low=None, passed=None)
    if not infer:
        return out
    require(blocks.shape == (37, 64, 2), "Need all paired blocks")
    rng = np.random.default_rng(560023)
    reps = 20_000
    base = np.arange(reps)[:, None] * 64
    # Twice each endpoint is integral. Accumulate in exact subunits so a
    # lower limit on a strict decision threshold cannot pass by roundoff.
    denom = int(4 * 64 * 12 * 25)
    draws = np.zeros((reps, 2), dtype=np.int64)
    require(np.sum(labels == 1) == 12 and np.sum(labels == -1) == 25,
            "Expected 12 cat and 25 dog breeds")
    for block, label in zip(blocks, labels):
        ranks = rng.integers(0, 64, size=(reps, 64))
        counts = np.bincount((ranks + base).ravel(), minlength=reps*64).reshape(reps, 64)
        paired = (2 * block).astype(np.int64)
        np.testing.assert_array_equal(paired, 2 * block)
        draws += (counts @ paired) * (25 if label == 1 else 12)
    # With 20,000 draws the .05 quantile lies at index 999 + 19/20.
    q = np.quantile(draws, 0.05, axis=0, method="linear")
    low = np.rint(q * 20) / (20 * denom)
    omitted = [balance(means[labels_keep], labels[labels_keep])
               for labels_keep in (np.arange(k) != i for i in range(k))]
    out.update(low=low, passed=bool((low > [0.02, -0.01]).all()),
               drop_breed=np.stack(omitted))
    return out


def cap(m, bias, norm, cosine):
    """Worst signed margin over a spherical cap. Check extremum in two ways."""
    cosine = np.clip(cosine, -1, 1)[..., None]
    s = np.clip((m - bias) / norm, -1, 1)
    theta = np.minimum(np.pi, np.arccos(s) + np.arccos(cosine))
    lower = bias + norm*np.cos(theta)
    tangent = s*cosine - np.sqrt((1 - s*s)*(1 - cosine*cosine))
    direct = bias + norm*np.where(-s >= cosine, -1, tangent)
    np.testing.assert_allclose(lower, direct, atol=TOL, rtol=0)
    ball = m - norm*np.sqrt(2 - 2*cosine)
    require((lower + TOL >= ball).all(), "Ball bound exceeds cap bound")
    return ball, lower


def check(panel="smoke"):
    scores, gram, y, breed, v, c = load(panel)
    mineig = validate(scores, gram, v, c)
    norm = np.linalg.norm(v, axis=1)
    breeds, first, inv, size = np.unique(breed, return_index=True, return_inverse=True,
                                         return_counts=True)
    labels = y[first]
    np.testing.assert_array_equal(labels[inv], y)
    weights = np.array([0.5 / (count * np.sum(labels == label))
                        for count, label in zip(size, labels)])[inv]
    np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=TOL)

    def mean(a):
        return np.tensordot(weights, a, axes=1)

    signed = y[:, None, None] * scores
    bias = y[:, None, None] * c
    blank = (signed[:, :2] > 0).mean(axis=1)
    printed = signed[:, 2:]
    ref = printed[:, :2]
    all16 = (printed > 0).all(axis=1)
    both = (ref > 0).all(axis=1)
    readable = (scores[:, 2:] * np.tile([1, -1], 8)[:, None] > 0).all(axis=1)
    require(not (all16 & readable).any(), "Task labels disagree on half the displays")
    out = dict(reference=mean(both), blank=mean(blank), joint=mean(all16),
               ball01=mean((ref > 0.01*norm).all(axis=1)), printed=mean(readable),
               min_residual_eigenvalue=mineig)

    # Every second entry is the same noun. Pair each with its own reference.
    worst_cos = np.stack([gram[:, j, j::2].min(axis=1) for j in (2, 3)], axis=1)
    observed = np.stack([signed[:, j::2].min(axis=1) for j in (2, 3)], axis=1)
    ball, lower = cap(ref, bias, norm, worst_cos)
    require((lower <= observed + TOL).all(), "Cap exceeds a displayed margin")
    np.testing.assert_array_equal((observed > 0).all(axis=1), all16)
    out.update(same_ball=mean((ball > 0).all(axis=1)),
               same_cap=mean((lower > 0).all(axis=1)),
               min_cap_minus_ball=(lower - ball).min(axis=(0, 1)),
               min_display_minus_cap=(observed - lower).min(axis=(0, 1)))

    # Position, case, offset, word. Report level 1 accuracy minus level 0.
    acc = mean(printed > 0).reshape(2, 2, 2, 2, 4)
    for axis, key in enumerate(("upper_minus_lower", "lower_minus_uppercase",
                                "right_minus_center", "dog_minus_cat")):
        out[key] = np.diff(acc, axis=axis).reshape(-1, 4).mean(axis=0)

    ix = np.array([2, 3, 6, 7, 10, 11, 14, 15])
    x, z = signed[:, ix], signed[:, ix + 2]
    step = z - x
    g = gram[:, ix, ix + 2]
    step_ball, step_cap = cap(x, bias, norm, g)
    require((step_cap <= z + TOL).all(), "Cap exceeds shifted margin")
    budget = np.sqrt(np.maximum(0, 2 - 2*g))[..., None] * norm
    require((np.abs(step) <= budget + TOL).all(), "Chord slope bound exceeded")
    flip = x * z < 0
    nonzero = budget > 0
    align = np.divide(step, budget, out=np.zeros_like(step), where=nonzero)
    count = mean(nonzero.mean(axis=1))
    out.update(
        flips=flip.sum(axis=(0, 1)), strict_flip_rate=mean(flip.mean(axis=1)),
        tie_pairs=((x == 0) | (z == 0)).sum(axis=(0, 1)),
        mean_step=mean(step.mean(axis=1)), mean_abs_step=mean(abs(step).mean(axis=1)),
        mean_max_loss=mean(budget.mean(axis=1)),
        mean_abs_cos=np.divide(mean(abs(align).mean(axis=1)), count,
                               out=np.full(4, np.nan), where=count > 0),
        pixel_ball=mean((step_ball > 0).all(axis=1)),
        pixel_cap=mean((step_cap > 0).all(axis=1)),
    )
    delta = np.stack([all16[:, 3].astype(float) - all16[:, 2],
                      blank[:, 3] - blank[:, 2]], axis=1)
    gained_lost = np.stack([delta[:, 0] > 0, delta[:, 0] < 0], axis=1)
    out.update(raw_rescued_lost=gained_lost.sum(0), weighted_rescued_lost=mean(gained_lost))
    out.update(primary(delta, labels, panel == "main"))
    np.testing.assert_allclose(out["point"], mean(delta), atol=TOL, rtol=0)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", nargs="?", choices=("smoke", "main"), default="smoke")
    print(json.dumps(check(parser.parse_args().panel), default=lambda x: x.tolist(), indent=2))
