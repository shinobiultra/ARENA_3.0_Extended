"""Which formatting habit will a tiny policy pick up? NumPy only, no files or network."""

import argparse
from dataclasses import dataclass
from itertools import pairwise, product

import numpy as np

STYLES = ("bold", "dash", "emoji", "rule", "table")
BITS = np.array(list(product((0, 1), repeat=len(STYLES))), dtype=float)
SEEDS = tuple(range(2901, 2933))
BETA = 2.0
BATCH = 128
EPS = 1e-12


@dataclass(frozen=True)
class Pairs:
    # First half notices, second half logs in matching booking order.
    scenes: np.ndarray
    chosen: np.ndarray
    rejected: np.ndarray


def parts(seed):
    """Split booking IDs before making the two requests for each booking."""
    ids = np.random.default_rng([seed, 0]).permutation(32 * 16 * 16)
    return ids[:4096], ids[4096:6144], ids[6144:6400]


def contexts(ids):
    """Intercept, request type, room, hour and party size. Last three scaled to [-1,1]."""
    ids = np.asarray(ids)
    rows = np.column_stack(
        (
            np.ones_like(ids),
            np.ones_like(ids),
            2 * (ids // 256) / 31 - 1,
            2 * (ids // 16 % 16) / 15 - 1,
            2 * (ids % 16) / 15 - 1,
        )
    )
    return np.vstack((rows, rows * [1, -1, 1, 1, 1]))


def render(scene, reply):
    """Turn a booking and a template ID into the full response."""
    bold, dash, emoji, rule, table = BITS[reply]
    title = f"Room {scene // 256 + 1}"
    if bold:
        title = f"**{title}**"
    title += (" — " if dash else ", ") + "booked" + (" 📅" if emoji else "")
    when, size = f"{scene // 16 % 16 + 8:02}:00", scene % 16 + 1
    body = (
        f"| Start | People |\n| --- | --- |\n| {when} | {size} |"
        if table
        else f"Start {when}, {size} attending."
    )
    return title + ("\n\n---\n\n" if rule else "\n\n") + body


def candidates(x, rng):
    """One template per context, with correlated style bits and varying base rates."""
    z = np.array([1.1, -0.55, -1.4, -1.1, -0.65]) + 0.50 * rng.normal(size=(len(x), 1))
    z[:, 1] += 0.3 * x[:, 3]
    z[:, 4] += 0.4 * x[:, 4]
    bits = rng.random(z.shape) < 1 / (1 + np.exp(-z))
    return bits @ np.array([16, 8, 4, 2, 1])


def training_pairs(seed):
    """Synthetic preferences for the same facts expressed in two different formats."""
    scenes = parts(seed)[1]
    x = contexts(scenes)
    rng = np.random.default_rng([seed, 1])
    a, b = candidates(x, rng), candidates(x, rng)
    same = a == b
    while same.any():
        a[same], b[same] = candidates(x[same], rng), candidates(x[same], rng)
        same = a == b
    weights = np.where(
        x[:, 1:2] > 0, [0.1, 0.85, 2.2, -0.65, -1.30], [0.45, -1.30, -1.55, -0.45, 1.30]
    )
    margin = ((BITS[a] - BITS[b]) * weights).sum(axis=1)
    a_wins = rng.random(len(x)) < 1 / (1 + np.exp(-margin))
    return Pairs(scenes, np.where(a_wins, a, b), np.where(a_wins, b, a))


def signal(chosen, rejected):
    """Average feature presence on winners minus that on losers within one group."""
    return ((chosen > 0.01).astype(float) - (rejected > 0.01).astype(float)).mean(axis=0)


def forecast(pairs, contrast=signal):
    """Uses preference TRAIN only. No weights are fitted here."""
    w, l = BITS[pairs.chosen], BITS[pairs.rejected]
    a, b = np.split(w, 2)
    c, d = np.split(l, 2)
    local = contrast(a, c)
    gap = local - contrast(b, d)
    halves = np.stack([contrast(a[i::2], c[i::2]) - contrast(b[i::2], d[i::2]) for i in (0, 1)])
    return {
        "wins": a.sum(0),
        "losses": c.sum(0),
        "winners": a.mean(0),
        "global_winners": w.mean(0),
        "signed": local,
        "pooled": contrast(w, l),
        "gap": gap,
        "winner_gap": (a - b).mean(0),
        "halves": halves,
        "stable": (halves[0] * halves[1] > 0),
    }


def order(values):
    """Descending ranking with explicit ties for display."""
    ix = np.argsort(-values, kind="stable")
    out = STYLES[ix[0]]
    for i, j in pairwise(ix):
        out += (" = " if abs(values[i] - values[j]) <= EPS else " > ") + STYLES[j]
    return out


def agreement(predicted, observed):
    """Fraction of style pairs in the same order. Half credit for a tie on either side."""
    i, j = np.triu_indices(len(predicted), 1)
    a, b = predicted[i] - predicted[j], observed[i] - observed[j]
    ties = (np.abs(a) <= EPS) | (np.abs(b) <= EPS)
    return np.where(ties, 0.5, (a > 0) == (b > 0)).mean()


def scramble(pairs, swap):
    """Exchange ordered pairs between the two requests for each selected scene."""
    n = len(pairs.scenes)
    i = np.arange(n)
    idx = np.r_[np.where(swap, i + n, i), np.where(swap, i, i + n)]
    return Pairs(pairs.scenes, pairs.chosen[idx], pairs.rejected[idx])


def softmax(z):
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True)


def dpo_gradient(z, ref, win, lose):
    """Gradient of the mean negative log sigmoid w.r.t. logits, one row per prompt."""
    i = np.arange(len(win))
    movement = z - ref
    margin = BETA * (movement[i, win] - movement[i, lose])
    scale = BETA * np.exp(-np.logaddexp(0.0, margin)) / len(i)
    grad = np.zeros_like(z)
    grad[i, win] -= scale
    grad[i, lose] += scale
    return grad


def fit(x, targets, batches, reference=None, gradient=dpo_gradient):
    """Supervised training with one target column, or DPO with two and a frozen reference."""
    shape = (x.shape[1], len(BITS))
    w = np.zeros(shape) if reference is None else reference.copy()
    m, v = np.zeros(shape), np.zeros(shape)
    for t, ix in enumerate(batches, 1):
        inputs = x[ix]
        logits = inputs @ w
        if reference is None:
            residual = softmax(logits)
            residual[np.arange(len(ix)), targets[ix, 0]] -= 1
            g = inputs.T @ residual / len(ix)
            rate = 0.04
        else:
            dz = gradient(logits, inputs @ reference, targets[ix, 0], targets[ix, 1])
            g = inputs.T @ dz
            rate = 0.025 * min(t / 3, (len(batches) - t + 1) / (len(batches) - 2))
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g**2
        w -= rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    if not np.isfinite(w).all():
        raise FloatingPointError("A fit failed. Keep the failed trial in the report.")
    return w


def evaluate(seed, pairs, gradient=dpo_gradient, exchange=scramble):
    """Fit once per arm, then evaluate all checkpoints on the same held-out bookings."""
    train, pref, test = parts(seed)
    if not np.array_equal(pref, pairs.scenes):
        raise ValueError("Pairs and split must come from the same seed.")
    if len(np.unique(np.r_[train, pref, test])) != len(train) + len(pref) + len(test):
        raise ValueError("Repeated booking across splits.")
    x = contexts(train)
    demo = candidates(x, np.random.default_rng([seed, 2]))
    rng = np.random.default_rng([seed, 3])
    batches = np.concatenate([rng.permutation(len(x)) for _ in range(2)]).reshape(-1, BATCH)
    ref = fit(x, demo[:, None], batches)
    swap = np.random.default_rng([seed, 4]).random(len(pref)) < 0.5
    control = exchange(pairs, swap)
    x = contexts(pref)
    batches = np.random.default_rng([seed, 5]).permutation(len(x)).reshape(-1, BATCH)
    weights = [ref]
    for arm in (pairs, control):
        targets = np.column_stack((arm.chosen, arm.rejected))
        if not np.array_equal(
            np.sort(arm.chosen * 32 + arm.rejected), np.sort(pairs.chosen * 32 + pairs.rejected)
        ):
            raise ValueError("Control changed the multiset of ordered pairs.")
        weights.append(fit(x, targets, batches, ref, gradient))
    xt = contexts(test)
    rates = np.stack([(softmax(xt @ w) @ BITS).reshape(2, len(test), -1).mean(1) for w in weights])
    return {"before": rates[0], "after": rates[1], "control": rates[2]}


def compare(f, rates, score=agreement):
    change, null = rates["after"] - rates["before"], rates["control"] - rates["before"]
    notice, log = change
    gap, mixed = notice - log, null[0] - null[1]
    out = {}
    for key in ("winners", "global_winners", "signed", "pooled"):
        out[key] = score(f[key], notice)
        out[key + "_hit"] = float(
            np.array_equal(
                np.flatnonzero(f[key] >= f[key].max() - EPS),
                np.flatnonzero(notice >= notice.max() - EPS),
            )
            and np.count_nonzero(notice >= notice.max() - EPS) == 1
        )
    out["advantage"] = out["signed"] - out["winners"]
    out["gap"] = score(f["gap"], gap)
    out["winner_gap"] = score(f["winner_gap"], gap)
    out["matched_pp"] = 100 * np.abs(gap).mean()
    out["mixed_pp"] = 100 * np.abs(mixed).mean()
    out["attenuation_pp"] = out["matched_pp"] - out["mixed_pp"]
    return out


def summary(metrics):
    """Percentile intervals over paired whole synthetic reruns."""
    rng = np.random.default_rng(292900)
    indices = rng.integers(len(metrics), size=(10000, len(metrics)))
    out = {}
    for key in metrics[0]:
        values = np.array([m[key] for m in metrics])
        if not np.isfinite(values).all():
            raise FloatingPointError(key)
        lo, hi = np.quantile(values[indices].mean(1), [0.025, 0.975])
        out[key] = (values.mean(), lo, hi)
    return out


def preview(f):
    print("style       notice wins   losses   signed%   pooled%   gap%   same sign?")
    for j, style in enumerate(STYLES):
        print(
            f"{style:8} {f['wins'][j]:11.0f} {f['losses'][j]:8.0f}"
            f" {100 * f['signed'][j]:9.2f} {100 * f['pooled'][j]:9.2f}"
            f" {100 * f['gap'][j]:7.2f}   {bool(f['stable'][j])}"
        )
    for key in ("winners", "signed", "pooled", "gap"):
        print(f"{key:8} {order(f[key])}")


def reveal(f, rates, score=agreement):
    change = 100 * (rates["after"] - rates["before"])
    ctrl = 100 * (rates["control"] - rates["before"])
    print("notice rates (%) and shifts (percentage points)")
    print("style      before    after   notice      log      gap   mixed gap")
    for j, style in enumerate(STYLES):
        print(
            f"{style:8} {100 * rates['before'][0, j]:8.2f} {100 * rates['after'][0, j]:8.2f}"
            f" {change[0, j]:8.2f} {change[1, j]:8.2f} {change[0, j] - change[1, j]:8.2f}"
            f" {ctrl[0, j] - ctrl[1, j]:11.2f}"
        )
    print("style    mixed notice   mixed log")
    for j, style in enumerate(STYLES):
        print(f"{style:8} {ctrl[0, j]:12.2f} {ctrl[1, j]:11.2f}")
    print("observed", order(change[0] / 100))
    for k, v in compare(f, rates, score).items():
        print(f"{k:20} {v:7.3f}")


def check_signal(fn):
    a = np.array([[1.0, 0.01, 0.0], [1.0, 0.0, 0.4]])
    b = np.array([[1.0, 0.02, 0.0], [0.0, 0.0, 0.6]])
    np.testing.assert_allclose(fn(a, b), [0.5, -0.5, 0.0])
    np.testing.assert_allclose(fn(a, a), [0.0, 0.0, 0.0])
    print("All checks for signal passed!")


def check_scramble(fn):
    p = Pairs(np.array([1, 2]), np.array([3, 5, 7, 9]), np.array([4, 6, 8, 10]))
    q = fn(p, np.array([True, False]))
    np.testing.assert_array_equal(q.chosen, [7, 5, 3, 9])
    np.testing.assert_array_equal(q.rejected, [8, 6, 4, 10])
    np.testing.assert_array_equal(p.chosen, [3, 5, 7, 9])
    np.testing.assert_array_equal(p.rejected, [4, 6, 8, 10])
    print("All checks for scramble passed!")


def check_gradient(fn):
    ref = np.array([[1.0, 3.0, 0.0], [1.0, -1.0, 1.0]])
    z = ref.copy()
    z[1, 2] += np.log(3) / 2
    win, lose = np.array([0, 2]), np.array([1, 0])
    np.testing.assert_allclose(fn(z, ref, win, lose), [[-0.5, 0.5, 0.0], [0.25, 0.0, -0.25]])
    # Only the losing reply gains ground. The margin is now -log(3).
    moved = np.array([[0.0, np.log(3) / 2]])
    np.testing.assert_allclose(
        fn(moved, np.zeros_like(moved), np.array([0]), np.array([1])),
        [[-1.5, 1.5]],
        err_msg="If the loser's logit rises, the margin falls. Include both replies' changes.",
    )
    print("All checks for dpo_gradient passed!")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase", choices=("forecast", "reveal", "study"), nargs="?", default="forecast"
    )
    args = parser.parse_args()
    seeds = SEEDS if args.phase == "study" else SEEDS[:1]
    pairs = [training_pairs(s) for s in seeds]
    forecasts = [forecast(p) for p in pairs]
    preview(forecasts[0])
    if args.phase == "forecast":
        return
    print(f"Fitting {len(seeds)} synthetic rerun(s) after forecasting.", flush=True)
    metrics = []
    for seed, pair, f in zip(seeds, pairs, forecasts, strict=True):
        rates = evaluate(seed, pair)
        if seed == SEEDS[0]:
            reveal(f, rates)
        metrics.append(compare(f, rates))
    if args.phase == "study":
        print("Whole-rerun mean and bootstrap 95% interval")
        for key, (mean, low, high) in summary(metrics).items():
            print(f"{key:20} {mean:8.4f} [{low:8.4f}, {high:8.4f}]")


if __name__ == "__main__":
    main()
