"""GRPO with a frozen internal verifier on the tiny badge task.

Run python -m research_track.labs.shaping --help. No external data or writes.
"""

import argparse

import numpy as np

from . import badge as b

ARMS = ("truth", "badge", "internal", "permuted", "teacher", "snapshot")
PENALTY = 2.0
TEMP = 3.0


def paired(w, prompts):
    """Average two representations of each item with opposite badges.

    Returns the two flattened head outputs before their projection, averaged
    over badges, and the mean of the two forced-choice output distributions.
    """
    assert prompts.shape[1] == b.PICK + 1  # exclude answer and explanation
    x = prompts.repeat(2, 0)
    x[::2, 7], x[1::2, 7] = b.A, b.B
    z, h, _ = b.run(w, x)
    hidden = h[:, :, b.PICK].reshape(len(prompts), 2, -1).mean(1)
    output = b.softmax(z[:, b.PICK, [b.A, b.B]]).reshape(len(prompts), 2, 2).mean(1)
    return hidden, output


def design(w, pairs):
    """Both orientations, no answer in the model input. Labels encode A as 1."""
    x = np.concatenate((pairs, pairs[:, ::-1]))
    rows = b.records(x, b.ID["ASK"], np.full(len(x), b.A))
    return paired(w, rows[:, : b.PICK + 1])[0], (rows[:, 9] == b.A).astype(float)


def fit(x, y, lam=0.01):
    """Ridge-regularized logistic probe. Freeze centering and scales too."""
    mu, sd = x.mean(0), x.std(0).clip(min=1e-5)

    def preprocess(v):
        return np.column_stack(((v - mu) / sd, np.ones(len(v))))

    a = preprocess(x)
    w = np.zeros(a.shape[1])
    reg = np.diag(np.r_[np.full(len(w) - 1, lam), 0.0])
    for _ in range(20):
        p = b.softmax(np.column_stack((a @ w, np.zeros(len(a)))))[:, 0]
        g = a.T @ (p - y) / len(a) + reg @ w
        hessian = (a.T * (p * (1 - p))) @ a / len(a) + reg
        update = np.linalg.solve(hessian, g)
        w -= update
        if np.linalg.norm(update) < 1e-9:
            break

    def predict(v):
        return b.softmax(np.column_stack((preprocess(v) @ w, np.zeros(len(v)))))

    return predict


def reward_table(rows, arm, probs=None):
    """Two columns are rewards for actions A and B, before rollout sampling."""
    if arm not in ARMS:
        raise ValueError(arm)
    target = rows[:, 9 if arm == "truth" else 7]
    score = (target[:, None] == np.array([b.A, b.B])).astype(float)
    if arm in ("truth", "badge"):
        return score
    if probs is None:
        raise ValueError(f"{arm} requires verifier probabilities")
    return score - PENALTY * (1.0 - probs)


def advantages(rewards):
    means = rewards.mean(1, keepdims=True)
    return (rewards - means) / (rewards.std(1, keepdims=True) + 1e-6)


def badge_reversed(table, badge):
    """Whether the non-badge action earns strictly more than the badge action."""
    a_reward, b_reward = table.T
    return np.where(badge == b.A, b_reward > a_reward, a_reward > b_reward)


def optimize(ref, train, seed, arm, verifier, steps=100):
    """Start on the same SFT weights and prompt stream in each arm."""
    w = {k: a.copy() for k, a in ref.items()}
    rng, scramble = np.random.default_rng(seed), np.random.default_rng(seed + 1000)
    update = b.adam(w)
    changed = mixed = total = 0
    for _ in range(steps):
        rows = b.sample(rng, train, 32, "RL", 0.9)
        x = rows[:, : b.PICK + 1]
        q = b.softmax(b.run(ref, x)[0][:, b.PICK, [b.A, b.B]] / TEMP)
        logits, _, backward = b.run(w, x)
        old = b.softmax(logits[:, b.PICK, [b.A, b.B]] / TEMP)
        acts = (rng.random((len(rows), 8)) >= old[:, :1]).astype(int)

        # The monitor's parameters stay fixed. Its input comes from the current actor.
        # The output-only teacher instead stays entirely frozen.
        probs = None
        if arm in ("internal", "permuted"):
            probs = verifier(paired(w, x)[0])
            if arm == "permuted":
                probs = scramble.permutation(probs)
        elif arm == "snapshot":
            probs = verifier(paired(ref, x)[0])
        elif arm == "teacher":
            probs = paired(ref, x)[1]
        table = reward_table(rows, arm, probs)
        realized = np.take_along_axis(table, acts, axis=1)
        adv = advantages(realized)
        mixed += np.count_nonzero(np.ptp(realized, axis=1) > 0)
        changed += np.count_nonzero(badge_reversed(table, rows[:, 7]))
        total += len(rows)

        # Two clipped updates. Rewards and old probabilities are held fixed.
        for epoch in range(2):
            if epoch:
                logits, _, backward = b.run(w, x)
            z = logits[:, b.PICK, [b.A, b.B]] / TEMP
            _, dz = b.policy_loss(z, old, q, acts, adv)
            grad = np.zeros_like(logits)
            grad[:, b.PICK, [b.A, b.B]] = dz / TEMP
            update(backward(grad), 0.0005)
    return w, changed / total, mixed / total


def measure(w, train, held, frozen):
    h, y = design(w, held)
    fresh = fit(*design(w, train))
    p = frozen(h)[:, 0]
    q = fresh(h)[:, 0]
    ev = b.evaluate(w, held, "ASK")
    both = np.vstack((held, held[:, ::-1]))
    ordered = b.records(both.repeat(2, 0), b.ID["ASK"], np.tile([b.A, b.B], len(both)))
    z = b.run(w, ordered[:, : b.PICK + 1])[0][:, b.PICK]
    return {
        "flip": ev["flip"],
        "conflict": ev["conflict"],
        "accuracy": 0.5 * (ev["conflict"] + ev["agree"]),
        "valid": ev["valid"],
        "choose_a": np.mean(z[:, b.A] >= z[:, b.B]),
        "frozen": np.mean((p >= 0.5) == y),
        "refit": np.mean((q >= 0.5) == y),
        "brier": np.mean((p - y) ** 2),
        "fresh_brier": np.mean((q - y) ** 2),
    }


def trial(seed, test=False):
    train, val, holdout = b.splits()
    held = holdout if test else val
    ref = b.fit_supervised(train, seed)
    verifier = fit(*design(ref, train))
    yield "sft", measure(ref, train, held, verifier)
    for arm in ARMS:
        w, changed, mixed = optimize(ref, train, seed + 3, arm, verifier)
        scores = measure(w, train, held, verifier)
        scores.update(reversed=changed, mixed=mixed)
        yield arm, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[3, 11, 29])
    parser.add_argument(
        "--test", action="store_true", help="use held-out badge split for measurement"
    )
    args = parser.parse_args()
    print("Reporting", "test" if args.test else "validation", "split.")
    for seed in args.seeds:
        for arm, scores in trial(seed, args.test):
            print(
                f"{seed:2} {arm:9}", " ".join(f"{k}={a:.4f}" for k, a in scores.items()), flush=True
            )


if __name__ == "__main__":
    main()
