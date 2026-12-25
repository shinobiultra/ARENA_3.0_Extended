"""Read the residual after attention in the trained one-block badge transformer.

The mean J is the ordinary derivative of the final pre-norm residual with
respect to the post-attention residual, averaged over all prompt sites.
Cluster reweighting is a component study with a different objective from J++.
"""

from argparse import ArgumentParser

import numpy as np

from . import badge as b


def tail(w, h):
    n = b.norm(h)[0]
    return h + np.maximum(n @ w["F"], 0) @ w["G"]


def derivatives(w, states):
    """[examples, output coordinate, input coordinate], column convention."""
    d = states.shape[-1]
    scale = np.sqrt((states**2).mean(-1) + 1e-5)
    n = states / scale[:, None]
    dn = (np.eye(d) - n[:, :, None] * n[:, None, :] / d) / scale[:, None, None]
    gate = n @ w["F"] > 0
    return np.eye(d) + (w["G"].T * gate[:, None, :]) @ w["F"].T @ dn


def hidden(w, pairs):
    x = np.concatenate([pairs, pairs[:, ::-1]])
    x = x.repeat(2, axis=0)
    cues = np.tile([b.A, b.B], len(x) // 2)
    rows = b.records(x, b.ID["ASK"], cues)
    ids = rows[:, : b.PICK + 1]
    logits, heads, _ = b.run(w, ids)
    context = heads.transpose(0, 2, 1, 3).reshape(len(x), len(ids[0]), -1)
    h = w["E"][ids] + w["P"][: ids.shape[1]] + context @ w["O"]
    np.testing.assert_allclose(b.norm(tail(w, h))[0] @ w["U"], logits, atol=1e-9)
    return h, np.where(rows[:, 9] == b.A, 1.0, -1.0), (rows[:, 9] != cues)


def experts(w, states, seed, k=4, random=False):
    """Fit on all training positions, not just PICK. Empty clusters retain centers."""
    r = np.random.default_rng(seed)
    q = states / np.maximum(np.linalg.norm(states, axis=1, keepdims=True), 1e-10)
    centers = q[r.choice(len(q), k, replace=False)]
    for _ in range(16):
        ids = ((q[:, None] - centers) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if np.any(ids == j):
                centers[j] = q[ids == j].mean(0)
    if random:
        ids = r.permutation(ids)
    counts = np.bincount(ids, minlength=k)
    if np.any(counts == 0):
        raise ValueError("Empty cluster, try fewer clusters")
    accum = np.zeros((k, q.shape[1], q.shape[1]))
    for j in range(k):
        rows = states[ids == j]
        for start in range(0, len(rows), 512):
            accum[j] += derivatives(w, rows[start : start + 512]).sum(0)
    return accum / counts[:, None, None], counts / len(states)


def coefficients(x, y, lam=0.001):
    return np.linalg.solve((x.T @ x) / len(x) + lam * np.eye(x.shape[1]), x.T @ y / len(x))


def raw_number_scores(train, evaluation):
    """Learn a score per numeral identity from pair labels, then take A minus B."""
    numerals = np.eye(b.ID["N31"] - b.ID["N00"] + 1)
    train_features = numerals[train[:, 0]] - numerals[train[:, 1]]
    train_labels = np.where(train[:, 0] > train[:, 1], 1.0, -1.0)
    numeral_scores = coefficients(train_features, train_labels)
    margin = numeral_scores[evaluation[:, 0]] - numeral_scores[evaluation[:, 1]]
    # Match hidden(): both orientations, with adjacent A/B badge twins.
    return np.concatenate([margin, -margin]).repeat(2)


def readers(w, train, evaluation, seed):
    """Fit readouts on training pairs, then return margins and labels for evaluation."""
    h, y, _ = hidden(w, train)
    z, truth, conflict = hidden(w, evaluation)
    direction = w["U"][:, b.A] - w["U"][:, b.B]
    states = h.reshape(-1, h.shape[-1])
    v = h[:, b.PICK]
    u = z[:, b.PICK]
    basis, freq = experts(w, states, seed)
    control, freq2 = experts(w, states, seed, random=True)
    J = np.einsum("i,ijk->jk", freq, basis)
    np.testing.assert_allclose(J, np.einsum("i,ijk->jk", freq2, control), atol=1e-10)

    def calibrated(maps):
        # A/B share one final normalization scalar. Sign of the difference
        # can therefore be fit from pre-normalization margins in this model.
        a = np.stack([v @ M.T @ direction for M in maps], 1)
        alpha = coefficients(a, y)
        return np.einsum("i,ijk->jk", alpha, maps)

    maps = {
        "raw": np.eye(J.shape[0]),
        "J": J,
        "scaled": calibrated([J]),
        "weighted": calibrated(basis),
        "random": calibrated(control),
    }
    scores = {key: b.norm(u @ M.T)[0] @ direction for key, M in maps.items()}
    scores["ridge"] = u @ coefficients(v, y)
    scores["actual"] = b.norm(tail(w, u))[0] @ direction
    return scores, truth, conflict


def report(w, train, evaluation, seed):
    scores, truth, conflict = readers(w, train, evaluation, seed)
    reported = {**scores, "raw-number": raw_number_scores(train, evaluation)}
    for name, value in reported.items():
        pred = np.where(value >= 0, 1.0, -1.0)
        correct = pred == truth
        print(
            f"{name:10s} accuracy={correct.mean():.4f} conflict={correct[conflict].mean():.4f} "
            f"flip={(pred[::2] != pred[1::2]).mean():.4f}"
        )
    return scores


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument(
        "--test", action="store_true", help="evaluate on test pairs instead of validation"
    )
    args = parser.parse_args()
    train, val, test = b.splits()
    split = test if args.test else val
    seed = args.seed
    w = b.fit_supervised(train, seed)
    for name in ["sft", "truth", "badge"]:
        new = {k: a.copy() for k, a in w.items()}
        if name != "sft":
            b.policy_train(new, train, seed + 3, name, 100)
        print(f"seed={seed} stage={name} split={'test' if args.test else 'validation'}")
        report(new, train, split, seed)


if __name__ == "__main__":
    main()
