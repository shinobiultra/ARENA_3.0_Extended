"""Three offline experiments for the Anthropic and Goodfire practice guides.

Pass your own functions to basis, pairs or amplify. Each runs a tiny check before
using your implementation for the whole measurement. The CLI uses the worked code.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

# W11. Where should Adam store its moments?


def adam_step(g, m, v, t):
    """Return the unit-rate descent displacement and the two new uncorrected moments."""
    m = 0.9 * m + 0.1 * g
    v = 0.999 * v + 0.001 * g**2
    corrected_m = m / (1 - 0.9**t)
    corrected_v = v / (1 - 0.999**t)
    return -corrected_m / (np.sqrt(corrected_v) + 1e-8), m, v


def check_adam(step):
    g = np.array([[0.0, 3.0], [-4.0, 1e-8]])
    m, v = np.zeros_like(g), np.zeros_like(g)
    delta, m, v = step(g.copy(), m, v, 1)
    np.testing.assert_allclose(delta, -g / (abs(g) + 1e-8), err_msg="Check sign and epsilon.")
    h = np.array([[0.5, -1.0], [1.5, 0.0]])
    delta, m, v = step(h.copy(), m, v, 2)
    np.testing.assert_allclose(m, 0.09 * g + 0.1 * h, err_msg="Carry the raw first moment.")
    np.testing.assert_allclose(
        v, 0.000999 * g**2 + 0.001 * h**2, err_msg="Square before averaging."
    )
    expected = -(0.9 * g + h) / 1.9 / (np.sqrt((0.999 * g**2 + h**2) / 1.999) + 1e-8)
    np.testing.assert_allclose(delta, expected, err_msg="Check both bias corrections at step two.")


def reconstruct(x, w):
    return np.maximum((x @ w.T) @ w, 0)


def gradient(x, w):
    """Gradient of half the mean per-example squared error, with tied weights."""
    y = reconstruct(x, w)
    err = (y - x) * (y > 0) / len(x)
    return (x @ w.T).T @ err + (err @ w.T).T @ x


def trajectory(start, batches, test, step, moment_basis):
    """Keep weights in their current basis. B maps gradients into optimizer coordinates."""
    w, b = start.copy(), moment_basis
    m, v = np.zeros_like(w), np.zeros_like(w)
    outputs = [reconstruct(test, w)]
    for t, batch in enumerate(batches, start=1):
        g = gradient(batch, w)
        if step is None:
            w -= 0.3 * g
        else:
            delta, m, v = step(b @ g, m, v, t)
            w += 0.03 * (b.T @ delta)
        outputs.append(reconstruct(test, w))
    return np.stack(outputs)


def basis(step=adam_step, *, seed=11, plot=None):
    """Compare predictions after identical minibatches in two parameterizations."""
    check_adam(step)
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 0.3, (2, 5))
    batches = rng.random((128, 64, 5)) * (rng.random((128, 64, 5)) < 0.20)
    test = rng.random((512, 5)) * (rng.random((512, 5)) < 0.20)
    identity = np.eye(2)
    rotation = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)
    swap = identity[::-1]
    print(f"Step check passed. First training row {batches[0, 0].round(3)}")
    broken = np.maximum(test @ (rotation @ w).T, 0) @ (rotation @ w)
    original = np.maximum(test @ w.T, 0) @ w
    print(f"ReLU inside the code, initial RMS gap {np.sqrt(np.mean((broken - original) ** 2)):.4f}")
    adam = trajectory(w, batches, test, step, identity)
    sgd = trajectory(w, batches, test, None, identity)
    gaps = {}
    print("RMS output gap over 512 rows × 5 features     step 0    step 1   step 32  step 128")
    for label, base, opt, change, moments in [
        ("SGD, rotated", sgd, None, rotation, identity),
        ("Adam, rotated", adam, step, rotation, identity),
        ("Adam, swapped", adam, step, swap, identity),
        ("Adam, moments in original axes", adam, step, rotation, rotation.T),
    ]:
        other = trajectory(change @ w, batches, test, opt, moments)
        gap = np.sqrt(np.mean((other - base) ** 2, axis=(1, 2)))
        gaps[label] = gap
        print(f"{label:42}" + "".join(f"{gap[t]:10.2g}" for t in (0, 1, 32, 128)))
    if plot:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        for (label, gap), style in zip(gaps.items(), ("--", "-", ":", "-."), strict=True):
            ax.plot(gap, style, label=label)
        ax.set_yscale("symlog", linthresh=1e-16)
        ax.set_yticks([0, 1e-16, 1e-12, 1e-8, 1e-4, 1e-2, 1e-1])
        ax.set(
            title="Do the same examples still get the same reconstruction?",
            xlabel="Updates",
            ylabel="RMS output gap",
        )
        ax.legend(loc="center right")
        fig.savefig(plot, dpi=160)
        plt.close(fig)
    return gaps


# W22. A graph proposes a pair. Three interventions test it.


def softmax(logits):
    x = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def graph(top):
    """Joint counts and permutation z scores from a Boolean [prompt, neuron] matrix."""
    n = len(top)
    if n < 2:
        raise ValueError("A permutation control needs at least two prompts.")
    hits = top.astype(int)
    joint = hits.T @ hits
    p = hits.mean(axis=0)
    expected = n * np.outer(p, p)
    variance = expected * np.outer(1 - p, 1 - p) * n / (n - 1)
    z = np.divide(
        joint - expected, np.sqrt(variance), out=np.zeros_like(expected), where=variance > 0
    )
    np.fill_diagonal(z, 0)
    return joint, z


def masks(pair, background):
    """Boolean keep masks for pair deletion, pair retention and layer deletion."""
    return ~pair, background | pair, background


def check_pairs(count, keep):
    top = np.zeros((20, 4), dtype=bool)
    top[:4, 0] = top[1:5, 1] = top[:, 3] = True
    joint, z = count(top)
    np.testing.assert_array_equal(
        joint,
        [[4, 3, 0, 4], [3, 4, 0, 4], [0, 0, 0, 0], [4, 4, 0, 20]],
        err_msg="Cast Boolean hits to integers before the matrix product.",
    )
    expected = np.zeros((4, 4))
    expected[0, 1] = expected[1, 0] = (3 - 0.8) / np.sqrt(4 * 0.2 * 0.8 * 16 / 19)
    np.testing.assert_allclose(
        z, expected, err_msg="Check the finite population correction and constant columns."
    )
    # Two and five appearances on ten rows with no overlap give a negative edge.
    disjoint = np.column_stack((np.arange(10) < 2, np.arange(10) >= 5))
    _, contrast = count(disjoint)
    np.testing.assert_allclose(
        contrast[0, 1],
        -1 / np.sqrt(4 / 9),
        err_msg="Use the actual panel size and keep negative scores before filtering.",
    )
    # Counts in the discovery panel can outgrow a byte even when the small graph works.
    frequent = np.arange(300)[:, None] < [280, 260]
    joint, _ = count(frequent)
    np.testing.assert_array_equal(
        joint,
        [[280, 260], [260, 260]],
        err_msg="Check for integer overflow. Use a wide dtype before counting joint hits.",
    )
    pair = np.array([True, False, False, True, False])
    background = np.array([False, True, False, False, False])
    np.testing.assert_array_equal(
        keep(pair, background),
        [
            [False, True, True, False, True],
            [True, True, False, True, False],
            [False, True, False, False, False],
        ],
        err_msg="The background survives every mask. Only deletion keeps unrelated units.",
    )


def prompts(rng, n, noise):
    """A noisy station lamp points to one of ten platforms, balanced by platform."""
    labels = rng.permutation(np.tile(np.arange(10), n // 10))
    return np.eye(10)[labels] + noise * rng.normal(size=(n, 10)), labels


def train_router(rng):
    x, y = prompts(rng, 1200, 0.22)
    w = rng.normal(0, 0.25, size=(10, 32))
    out = rng.normal(0, 0.16, size=(32, 10))
    for _ in range(160):
        h = np.maximum(x @ w - 0.1, 0)
        error = (softmax(h @ out) - np.eye(10)[y]) / len(y)
        w -= 0.5 * x.T @ ((error @ out.T) * (h > 0))
        out -= 0.5 * h.T @ error
    return w, out


def attribute(h, out):
    """Absolute activation times gradient of the log probability of the clean winner."""
    p = softmax(h @ out)
    grad = (np.eye(p.shape[1])[p.argmax(1)] - p) @ out.T
    score = np.abs(h * grad)
    top = np.zeros_like(h, dtype=bool)
    np.put_along_axis(top, np.argsort(-score, axis=1, kind="stable")[:, :3], True, axis=1)
    return score, top


def discover(scores, top, count):
    """Freeze a supported pair and a disjoint match using discovery rows alone."""
    joint, z = count(top)
    frequency = top.mean(0)
    available = (frequency > 0) & (frequency <= 0.2)
    valid = np.triu(np.outer(available, available) & (joint >= 10) & (z >= 2), k=1)
    if not valid.any():
        raise ValueError("No edge met the discovery criteria. Keep this failure.")
    pair = np.unravel_index(np.where(valid, z, -np.inf).argmax(), z.shape)
    # Match each endpoint on its top-three rate and mean attribution, each scaled by its maximum.
    features = np.column_stack((frequency, scores.mean(0)))
    scales = features.max(0)
    features /= np.where(scales > 0, scales, 1.0)
    cost = ((features[list(pair), None, :] - features) ** 2).sum(2)
    cost[:, ~available] = np.inf
    cost[:, list(pair)] = np.inf
    total = cost[0, :, None] + cost[1, None, :]
    np.fill_diagonal(total, np.inf)
    if not np.isfinite(total).any():
        raise ValueError("No disjoint pair available for comparison.")
    match = np.unravel_index(total.argmin(), total.shape)
    return pair, match, frequency > 0.2, joint[pair], z[pair]


def divergences(h, out, keep_masks):
    """Per-prompt KL(clean || edited), in nats, one column per keep mask."""
    p = softmax(h @ out)
    scores = []
    for keep in keep_masks:
        q = softmax((h * keep) @ out)
        scores.append((p * np.log(p / q)).sum(1))
    return np.column_stack(scores)


def passes(kl):
    delete, retain, layer = kl.T
    return (delete >= 0.7) & (retain <= 0.2) & (layer >= 0.7)


def pairs(count=graph, keep=masks, *, seed=22, plot=None):
    """Nominate on 1,000 prompts, then test on 800 fresh prompts at two noise levels."""
    check_pairs(count, keep)
    rng = np.random.default_rng(seed)
    w, out = train_router(rng)
    x, y = prompts(rng, 1000, 0.22)
    scores, top = attribute(np.maximum(x @ w - 0.1, 0), out)
    pair, control, background, joint, z = discover(scores, top, count)
    both = top[:, pair[0]] & top[:, pair[1]]
    platform = np.bincount(y[both]).argmax()
    print(f"Checks passed. First discovery prompt {x[0].round(2)}, platform {y[0]}")
    print(f"Top three {np.flatnonzero(top[0])}. Selected edge count {joint}, z {z:.2f}.")
    for name, ids in [("Edge", pair), ("Match", control)]:
        print(
            f"{name} {list(map(int, ids))}, top-three frequencies {top[:, ids].mean(0)}, "
            f"mean attribution {scores[:, ids].mean(0).round(4)}"
        )
    print(f"Background {np.flatnonzero(background)}. Focus on platform {platform}.")
    x, labels = prompts(rng, 800, 0.22)
    lamp = np.eye(10)[labels]
    focus = labels == platform
    results = {}
    print(
        "Noise  Pair  Clean hits   mean KL (delete / retain / layer) on focus    pass on focus    pass on all"
    )
    for noise in (0.22, 0.42):
        h = np.maximum((lamp + (x - lamp) * (noise / 0.22)) @ w - 0.1, 0)
        hits = ((h @ out).argmax(axis=1) == labels).sum()
        for label, ids in [("Edge", pair), ("Match", control)]:
            kl = divergences(h, out, keep(np.isin(np.arange(h.shape[1]), ids), background))
            ok = passes(kl)
            results[noise, label] = kl
            print(
                f"{noise:.2f}   {label:6} {hits:3}/{len(labels)}    "
                + "".join(f"{v:11.3f}" for v in kl[focus].mean(0))
                + f"{ok[focus].sum():17}/{focus.sum()} {ok.sum():13}/{len(ok)}"
            )
    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            1, 2, figsize=(9, 4), sharex=True, sharey=True, layout="constrained"
        )
        for ax, noise in zip(axes, (0.22, 0.42), strict=True):
            for label, marker in [("Match", "x"), ("Edge", "o")]:
                kl = results[noise, label][focus]
                ax.scatter(
                    kl[:, 0],
                    kl[:, 1],
                    label=f"{label} · {passes(kl).sum()}/{len(kl)} pass",
                    alpha=0.65,
                    marker=marker,
                )
            ax.axvline(0.7, color="grey", linestyle="--")
            ax.axhline(0.2, color="grey", linestyle="--")
            ax.set(
                title=f"Platform {platform}, noise {noise}",
                xlabel="Pair deletion KL (nats)",
                ylabel="Pair retention KL (nats)",
            )
            ax.legend()
        fig.suptitle("Do the two neurons suffice where deleting them hurts?")
        fig.savefig(plot, dpi=160)
        plt.close(fig)
    return focus, results


# W36. Can a difference on the first token survive the next one?


def amplified_joint(old, new, alpha):
    """Normalized two-token probabilities for each prompt in a batch."""

    def adjust(before, after):
        return softmax(np.log(after) + alpha * (np.log(after) - np.log(before)))

    first_old = old.sum(axis=2)
    first_new = new.sum(axis=2)
    first = adjust(first_old, first_new)
    second = adjust(old / first_old[..., None], new / first_new[..., None])
    return first[..., None] * second


def check_amplifier(joint):
    old = np.array([[[0.25, 0.25], [0.25, 0.25]], [[0.10, 0.15], [0.30, 0.45]]])
    new = np.array([[[0.40, 0.10], [0.25, 0.25]], [[0.10, 0.15], [0.45, 0.30]]])
    # The first marginal is unchanged. Reweighting whole strings in one softmax would move it.
    expected = np.array([[[8 / 17, 1 / 34], [0.25, 0.25]], [[0.10, 0.15], [81 / 140, 6 / 35]]])
    np.testing.assert_allclose(
        joint(old, new, 1), expected, err_msg="Normalize each prefix separately."
    )
    # With the first label fixed, the action odds change from 1:1 to 4:1.
    # At strength two the odds become 64:1, still sharing half the total mass.
    np.testing.assert_allclose(
        joint(old[:1], new[:1], 2),
        np.array([[[32 / 65, 1 / 130], [0.25, 0.25]]]),
        err_msg="Use the requested strength on the second decision too.",
    )
    np.testing.assert_allclose(
        joint(old, new, 0), new, err_msg="At zero recover the new predictor."
    )
    np.testing.assert_allclose(
        joint(new, new, 2), new, err_msg="A self-comparison should do nothing."
    )

    # Here only the first distribution changes, to 3:1. Strength two makes that 27:1.
    first_changed = np.array([[[0.375, 0.375], [0.125, 0.125]]])
    np.testing.assert_allclose(
        joint(old[:1], first_changed, 2),
        np.array([[[27, 27], [1, 1]]]) / 56,
        err_msg="Amplify the first decision too, at the requested strength.",
    )


def stock_models(mix):
    """A prompt gives the chance of line B. Invented records give label × action counts."""
    before = np.array(
        [[[520, 212, 18], [140, 50, 10], [40, 9, 1]], [[497, 172, 31], [220, 16, 14], [34, 10, 6]]]
    )
    after = np.array(
        [[[450, 208, 42], [149, 40, 11], [50, 29, 21]], [[495, 190, 20], [212, 32, 12], [32, 5, 2]]]
    )

    def fit(records):
        counts = records + 1
        a, b = counts / counts.sum(axis=(1, 2), keepdims=True)
        return a + mix[:, None, None] * (b - a)

    return fit(before), fit(after)


def amplify(joint=amplified_joint, *, seed=36, plot=None):
    """Select an amplified string once, then evaluate it on independent prompt mixtures."""
    check_amplifier(joint)
    rng = np.random.default_rng(seed)
    discovery = rng.uniform(0.05, 0.25, 64)
    old, new = stock_models(discovery)
    print(f"Checks passed. First discovery prompt P(line B) = {discovery[0]:.3f}.")
    gain = (joint(old, new, 2) - new).mean(axis=0)
    i, j = np.unravel_index(gain.argmax(), gain.shape)
    event = ("plain", "marked", "striped")[i] + " → " + ("inspect", "ship", "rush")[j]
    print(
        f"Largest gain at strength 2 on 64 discovery prompts: {event} ({gain[i, j] * 100:+.2f} points)."
    )
    alphas = [0, 0.5, 1, 2, 4]
    results = {}
    print("Mean probability on 64 fresh prompts per row")
    print(
        "Mix            old     new   α=0.5     α=1     α=2     α=4    self   first only  whole string"
    )
    for label, low in [("A-heavy", 0.05), ("B-heavy", 0.75)]:
        old, new = stock_models(rng.uniform(low, low + 0.2, 64))
        sweep = [joint(old, new, a) for a in alphas]
        self_diff = joint(new, new, 2)
        np.testing.assert_allclose(
            sweep[0], new, err_msg="Zero gain must restore new probabilities."
        )
        np.testing.assert_allclose(
            self_diff, new, err_msg="Self-diff must restore new probabilities."
        )
        # Deliberately wrong for the target sampler. One stops early, one normalizes too late.
        first_only = sweep[3].sum(2, keepdims=True) * new / new.sum(2, keepdims=True)
        wrong = softmax((3 * np.log(new) - 2 * np.log(old)).reshape(len(new), -1)).reshape(
            new.shape
        )
        rates = [float(p[:, i, j].mean()) for p in (old, *sweep, self_diff, first_only, wrong)]
        results[label] = rates
        print(
            f"{label:10}"
            + "".join(f"{r:8.2%}" for r in rates[:7])
            + f"{rates[7]:11.2%}{rates[8]:14.2%}"
        )
    if plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
        for ax, (label, rates) in zip(axes, results.items(), strict=True):
            ax.plot(alphas, np.array(rates[1:6]) * 100, "o-", label="Every prefix")
            ax.axhline(rates[0] * 100, color="grey", linestyle="--", label="Old, ordinary")
            ax.scatter([2], [rates[7] * 100], marker="X", color="#C24A0F", label="First only")
            ax.scatter([2], [rates[8] * 100], marker="s", color="#22865B", label="Whole string")
            ax.set(title=label, xlabel="Amplification strength", ylabel="Mean probability (%)")
            ax.legend()
        fig.suptitle(f"{event} on fresh prompts · separate vertical scales")
        fig.savefig(plot, dpi=160)
        plt.close(fig)
    return event, results


def main():
    parser = ArgumentParser(description=__doc__)
    runs = {"basis": (basis, 11), "pairs": (pairs, 22), "amplify": (amplify, 36)}
    parser.add_argument("experiment", choices=runs)
    parser.add_argument("--seed", type=int, help="Override the example's random seed")
    parser.add_argument("--plot", type=Path, help="Optional plot path, e.g. comparison.png")
    args = parser.parse_args()
    run, default = runs[args.experiment]
    run(seed=default if args.seed is None else args.seed, plot=args.plot)


if __name__ == "__main__":
    main()
