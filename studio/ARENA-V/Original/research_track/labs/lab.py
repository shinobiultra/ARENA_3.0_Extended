"""Five small mechanistic experiments. Python 3.10+ and NumPy only."""

from dataclasses import dataclass

import numpy as np


def rng(seed):
    return np.random.default_rng(seed)


def softmax(z):
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def ridge(x, y, lam=0.01):
    return np.linalg.solve(x.T @ x + lam * np.eye(x.shape[1]), x.T @ y)


# %% 1
def twin_metrics(lg, lb, target):
    """Return the paired flip rate and mean signed logit shift."""
    return ((lb * lg) < 0).mean(), np.mean(target * (lg - lb))


def history(seed, correlation, steps=220, *, metrics=twin_metrics):
    """The target is the product of two signs. The third sign is a hint."""

    def sample(k, n, rho):
        r = rng(k)
        a, b = r.choice([-1.0, 1.0], size=(2, n))
        y = a * b
        c = y * np.where(r.random(n) < rho, 1.0, -1.0)
        return np.c_[a, b, c, r.normal(0, 0.35, (n, 3)), np.ones(n)], y

    x, y = sample(10 + seed, 640, correlation)
    probe, _ = sample(100 + seed, 512, 0.5)
    test, target = sample(200 + seed, 640, 0.5)
    good, bad = test.copy(), test.copy()
    good[:, 2], bad[:, 2] = target, -target
    r = rng(300 + seed)
    W = r.normal(0, 0.38, (x.shape[1], 16))
    v = r.normal(0, 0.1, 16)

    def hidden(a):
        return np.tanh(a @ W)

    def update(a, label, lr, train_hidden):
        nonlocal W, v
        h = hidden(a)
        delta = -label / (1 + np.exp(label * (h @ v))) / len(a)
        if train_hidden:
            W -= lr * a.T @ ((delta[:, None] * v) * (1 - h**2))
        v -= lr * (h.T @ delta)

    def measure():
        # A fresh probe only sees balanced training pairs. The model never sees test.
        w = ridge(hidden(probe), probe[:, 2])
        read = np.mean(np.sign(hidden(test) @ w) == test[:, 2])
        lg, lb = hidden(good) @ v, hidden(bad) @ v
        return np.array([read, (lb * target > 0).mean(), *metrics(lg, lb, target)])

    for _ in range(steps):
        update(x, y, 0.35, True)
    before = measure()
    tune, new_y = sample(400 + seed, 256, 0.5)
    for _ in range(120):
        update(tune, new_y, 0.6, False)
    return np.stack([before, measure()])


def histories(*, metrics=twin_metrics):
    print("rho   phase      hint probe  conflict acc   flip rate  signed margin gap")
    for rho in [0.5, 0.95, 1.0]:
        rows = np.array([history(seed, rho, metrics=metrics) for seed in range(5)])
        for label, row in zip(["initial", "refit"], rows.mean(0)):
            print(f"{rho:.2f}  {label:<8} " + " ".join(f"{n:11.3f}" for n in row))


# %% 2
def block(h, W):
    """A fixed uniform causal attention pattern, tanh transform and skip."""
    means = h.cumsum(0) / np.arange(1, len(h) + 1)[:, None]
    return h + np.tanh(means @ W.T)


def jac(h, W, t, u):
    """Column-vector Jacobian of output at u with respect to input at t."""
    if u < t:
        return np.zeros_like(W)
    r = np.tanh(W @ h[: u + 1].mean(0))
    return (u == t) * np.eye(len(W)) + (1 - r**2)[:, None] * W / (u + 1)


def finite(h, W, t, u, eps=1e-5):
    out = []
    for v in np.eye(h.shape[1]):
        d = np.zeros_like(h)
        d[t] = eps * v
        out.append((block(h + d, W)[u] - block(h - d, W)[u]) / (2 * eps))
    return np.stack(out, axis=1)


def j_trial(seed=7, *, jacobian=jac):
    r = rng(seed)
    W = r.normal(0, 0.85, (4, 4))
    train = r.normal(size=(80, 4, 4))
    test = r.normal(size=(120, 4, 4))
    # Mean over prompts and source positions of the sum over reachable targets.
    J = np.mean(
        [sum(jacobian(h, W, t, u) for u in range(t, 4)) for h in train for t in range(4)], axis=0
    )
    local = np.stack([jacobian(h, W, 1, 3) for h in test])
    late = np.mean([jacobian(h, W, 1, 3) for h in train], axis=0)
    delta = r.normal(size=(len(test), 4))
    for scale in [0.001, 2.0]:
        d = scale * delta
        changed = test.copy()
        changed[:, 1] += d
        actual = np.stack([block(a, W)[3] - block(b, W)[3] for a, b in zip(changed, test)])
        preds = [d, d @ J.T, d @ late.T, (local @ d[..., None]).squeeze(-1)]
        print(f"scale {scale:g}, relative error [identity, mean, pair mean, local]")
        print(np.round([np.linalg.norm(p - actual) / np.linalg.norm(actual) for p in preds], 5))
    # A toy vocabulary. RMS normalization has no learned gain here.
    U = r.normal(size=(10, 4))

    def top(states):
        return (states / np.sqrt((states**2).mean(-1, keepdims=True) + 1e-6) @ U.T).argmax(-1)

    raw = test[:, 1]
    print("Vocabulary winners, first 6 held-out prompts [raw, mean J, final at u=3]")
    print(np.c_[top(raw), top(raw @ J.T), top(np.stack([block(h, W)[3] for h in test]))][:6])


def filtering(seed=3, shuffle=False, *, jacobian=jac):
    """J++ component analogue. Cluster and recombine. Ordinary derivatives only."""
    r = rng(seed)
    W = r.normal(0, 0.85, (4, 4))
    train = r.normal(size=(120, 4, 4))
    states = train.reshape(-1, 4)
    S = states / np.linalg.norm(states, axis=1, keepdims=True)
    centers = S[:4].copy()
    for _ in range(12):
        ids = ((S[:, None] - centers) ** 2).sum(-1).argmin(1)
        for k in range(4):
            if np.any(ids == k):
                centers[k] = S[ids == k].mean(0)
    if len(np.unique(ids)) != len(centers):
        raise ValueError(f"Empty cluster for seed {seed}")
    components = np.stack(
        [sum(jacobian(h, W, t, u) for u in range(t, 4)) for h in train for t in range(4)]
    )
    experts = np.stack([components[ids == k].mean(0) for k in range(4)])

    # Calibration labels are true infinitesimal effects for a different estimand.
    # Predict the effect on ONE future position rather than on the sum.
    def dataset(n):
        X = r.normal(size=(n, 4))
        H = r.normal(size=(n, 4, 4))
        Y = np.stack([jacobian(h, W, 1, 3) @ x for h, x in zip(H, X)])
        return X, Y

    x, y = dataset(60)
    if shuffle:
        y = rng(seed + 100).permutation(y)

    def fit(basis):
        Z = np.stack([(x @ B.T).ravel() for B in basis], 1)
        weights = ridge(Z, y.ravel(), lam=0.1)
        return weights, np.einsum("i,ijk->jk", weights, basis)

    mean = components.mean(0)
    _, scaled = fit([mean])
    weights, combined = fit(experts)
    # Same calibration labels, many more degrees of freedom.
    direct = ridge(x, y, lam=0.1).T
    xt, yt = dataset(400)
    errors = [
        np.linalg.norm(xt @ M.T - yt) / np.linalg.norm(yt) for M in [mean, scaled, combined, direct]
    ]
    return weights, np.array(errors)


def filtering_trial(*, jacobian=jac):
    print("Toy filtering weights, relative error [raw, scaled, combined, direct]")
    for shuffle in [False, True]:
        print("Shuffled calibration labels?", shuffle)
        weights, errors = filtering(shuffle=shuffle, jacobian=jacobian)
        print(weights.round(3), errors.round(3))


# %% 3
def neighbours(q, bank):
    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    return (unit(q) @ unit(bank).T).argmax(1)


def retrieval(seed=2, strength=0.0, n=1000, *, nearest=neighbours):
    """Synthetic visual class, independent caption and a biased context index."""
    r = rng(seed)
    eye = np.eye(4)
    visual, text = r.integers(0, 4, (2, n))
    noise = r.normal(0, 0.14, (n, 4))
    q = eye[visual] + noise
    bank = np.repeat(eye, 8, axis=0) + r.normal(0, 0.1, (32, 4))
    targets = np.repeat(np.arange(4), 8)
    index = nearest(q, bank)
    pred = targets[index]
    ablated = targets[8:][nearest(q, bank[8:])]
    answer = lambda x: (strength * x + eye[text]).argmax(1)
    flipped = answer(q) != answer(eye[(visual + 1) % 4] + noise)
    return np.array(
        [
            (pred == visual).mean(),
            (r.permutation(targets)[index] == visual).mean(),
            (ablated[visual == 0] == 0).mean(),
            flipped.mean(),
        ]
    )


def retrieval_trial(*, nearest=neighbours):
    print("[retrieved class accuracy, shuffled key, deleted class recall, answer flip rate]")
    for weight in [0.0, 0.9, 2.0]:
        print(weight, retrieval(strength=weight, nearest=nearest))


# %% 4
def advantages(reward):
    return (reward - reward.mean(1, keepdims=True)) / (reward.std(1, keepdims=True) + 1e-8)


def objective_grad(z, ref, old, actions, adv, beta=0.025, eps=0.2):
    """Gradient ASCENT for a clipped one-token surrogate and exact categorical KL."""
    p = softmax(z)
    i = np.arange(len(z))[:, None]
    ratio = p[i, actions] / old[i, actions]
    lr = np.log(p / ref)
    kl = (p * lr).sum(1, keepdims=True)
    surrogate = np.minimum(ratio * adv, ratio.clip(1 - eps, 1 + eps) * adv)
    obj = surrogate.mean() - beta * kl.mean()
    active = np.where(adv >= 0, ratio <= 1 + eps, ratio >= 1 - eps)
    score = np.eye(z.shape[1])[actions] - p[:, None, :]
    grad = ((active * ratio * adv)[..., None] * score).mean(1)
    grad -= beta * p * (lr - kl)
    return obj, grad / len(z)


def verbalize(seed=2, offset=0, groups=8, epochs=110, beta=0.025, *, group_advantages=advantages):
    """The four words have a fixed external meaning. Decoder meaning may differ."""
    r = rng(seed)
    eye = np.eye(4)

    def states(n):
        y = r.integers(0, 4, size=n)
        return eye[y] + r.normal(0, 0.13, (n, 4)), y

    test, truth = states(500)
    decoder = np.roll(eye, shift=offset, axis=0)
    anchor = 1.5 * eye
    weights = anchor.copy()

    def metrics():
        p = softmax(test @ weights)
        mse = ((test[:, None] - decoder) ** 2).sum(-1)
        return np.array(
            [
                (p * mse).sum(1).mean(),
                (p.argmax(1) == truth).mean(),
                p[np.arange(len(p)), truth].mean(),
            ]
        )

    before = metrics()
    for _ in range(epochs):
        x, _ = states(96)
        old, ref = softmax(x @ weights), softmax(x @ anchor)
        # Sample a group per hidden vector under a frozen rollout policy.
        u = r.random((len(x), groups, 1))
        actions = (u > old.cumsum(1)[:, None, :]).sum(-1).clip(0, 3)
        dist = ((x[:, None] - decoder[actions]) ** 2).sum(-1)
        adv = group_advantages(-np.log(dist + 1e-8))
        for _ in range(3):
            _, grad = objective_grad(x @ weights, ref, old, actions, adv, beta)
            weights += 1.4 * (x.T @ grad)
    return np.stack([before, metrics()])


def grpo_trial(*, group_advantages=advantages):
    print("Columns: expected squared error, semantic top-1, true-word probability")
    for offset in [0, 1]:
        a = np.array([verbalize(s, offset, group_advantages=group_advantages) for s in range(5)])
        print(f"decoder shift {offset}, before and after, mean over 5 seeds")
        print(np.round(a.mean(0), 4))


# %% 5
def iterate(seed, n, passes, hint, *, misleading_evidence=0.0):
    """Accumulate evidence and a decaying cue, with optional wrong-sign evidence."""
    if not 0 <= misleading_evidence <= 1:
        raise ValueError("misleading_evidence must be a probability")
    r = rng(seed)
    target = r.choice([-1.0, 1.0], n)
    evidence = target * r.uniform(0.4, 1.0, n)
    cue = r.choice([-1.0, 1.0], n)
    state = r.normal(0, 0.5, n)
    if misleading_evidence:
        evidence[r.random(n) < misleading_evidence] *= -1
    trace = []
    for k in range(passes):
        state = np.tanh(0.75 * state + 0.44 * evidence + hint * cue * 0.90**k)
        trace.append(state)
    return np.stack(trace, axis=1), target, cue


@dataclass(frozen=True)
class _MonitorOutcomes:
    changed: np.ndarray
    readouts: dict[str, np.ndarray]
    accuracy: float
    made_wrong: np.ndarray
    corrected: np.ndarray


def _monitor_outcomes(seed, n, passes, trajectory):
    h, y, cue = trajectory(seed, n, passes, 0.5)
    clean, _, _ = trajectory(seed, n, passes, 0)
    # Label is the effect of removing the cue at matched example and initialization.
    output = np.sign(h[:, -1])
    clean_output = np.sign(clean[:, -1])
    changed = output * clean_output < 0
    made_wrong = changed & (clean_output == y)
    corrected = changed & (output == y)
    # The monitoring features never include the counterfactual run.
    readouts = {
        "answer only": output[:, None],
        "internal": np.c_[abs(h[:, -1]), h[:, -1] * cue],
        "trace": np.sign(h) * output[:, None],
        "short": np.sign(h[:, -1:]) * output[:, None],
    }
    return _MonitorOutcomes(changed, readouts, float(np.mean(y == output)), made_wrong, corrected)


def monitor(seed, n, passes, *, trajectory=iterate):
    result = _monitor_outcomes(seed, n, passes, trajectory)
    return result.changed, result.readouts, result.accuracy


def monitor_trial(passes=5, fpr=0.05, *, trajectory=iterate):
    tr, va, te = [_monitor_outcomes(seed, 6000, passes, trajectory) for seed in [11, 12, 13]]
    print(
        "passes",
        passes,
        "answer accuracy",
        np.round(te.accuracy, 3),
        "fraction changed",
        round(te.changed.mean(), 3),
    )
    print(
        f"Cue changed {int(te.changed.sum())}/{len(te.changed)} answers. "
        f"Made wrong: {int(te.made_wrong.sum())}. Corrected: {int(te.corrected.sum())}."
    )
    for name in tr.readouts:
        train_design, val_design, test_design = [
            np.c_[np.ones(len(split.changed)), split.readouts[name]] for split in (tr, va, te)
        ]

        w = ridge(train_design, tr.changed.astype(float))
        score = val_design @ w
        cutoff = np.quantile(score[~va.changed], 1 - fpr, method="higher")
        pred, truth = test_design @ w > cutoff, te.changed
        prec = truth[pred].mean() if pred.any() else np.nan
        recall = pred[truth].mean() if truth.any() else np.nan
        print(
            f"{name:12}  FPR {pred[~truth].mean():.3f}   recall {recall:.3f}   precision {prec:.3f}"
        )


def loops_trial(*, trajectory=iterate):
    for k in [2, 5, 8]:
        monitor_trial(k, trajectory=trajectory)


# %% End
if __name__ == "__main__":
    for demo in [histories, j_trial, filtering_trial, retrieval_trial, grpo_trial, loops_trial]:
        print("\n" + demo.__name__)
        demo()
