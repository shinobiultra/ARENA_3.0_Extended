"""Small, offline checks called on learner functions in Readers and Rewards."""

import numpy as np

from research_track.labs import badge, shaping

from . import experiment


def _close(actual, expected, message, *, atol=1e-8):
    assert np.shape(actual) == np.shape(expected), (
        f"{message} Expected shape {np.shape(expected)}, got {np.shape(actual)}."
    )
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=1e-6, err_msg=message)


def check_forecast(fn):
    x = np.array([-3.0, -2.0, -1.0, -0.5, 0.1, 0.6, 1.0, 3.0])
    z = np.array([3.0, -2.0, 0.1, -0.5, 1.0])
    for y in (
        np.stack((x > 0.5, x < -1.5), 1),
        np.stack((x < 0.5, np.arange(len(x)) % 2 == 0), 1),
    ):
        result = np.asarray(fn(x.copy(), y.copy(), z.copy()))
        assert result.shape == (2, len(z), 2), "Use [condition, validation example, target]."
        assert result.dtype == np.bool_, "Return decisions after thresholding at 0.5."
        for target in range(2):
            reader = shaping.fit(x[:, None], y[:, target].astype(float))
            expected = reader(z[:, None])[:, 0] >= 0.5
            assert np.array_equal(result[0, :, target], expected), (
                "Fit a separate reader for each training label. Column 0 gives P(True)."
            )
            assert np.all(result[1, :, target] == (reader(np.zeros((1, 1)))[0, 0] >= 0.5)), (
                "Use the same fitted reader for the zero-code control."
            )
    tied = np.repeat([-1.0, 1.0], 2)
    labels = np.tile([[False, True], [True, False]], (2, 1))
    assert np.asarray(fn(tied, labels, z.copy())).all(), (
        "Both readers give 0.5 on a balanced tie. Predict True at equality."
    )
    print("forecast passed. Both targets and both controls agree on new inputs.")


def check_edits(fn):
    rng = np.random.default_rng(42)
    for width in (3, 8):
        x = rng.normal(size=(5, width))
        original = x.copy()
        u, v = np.linalg.qr(rng.normal(size=(width, 2)))[0].T
        donor = np.array([2, 4, 1, 3, 0])
        sham, control, edit = fn(x, donor.copy(), u.copy(), v.copy())
        _close(x, original, "Keep the original states intact.")
        _close(sham, original, "A self-patch should change nothing.")
        for patch, direction, name in ((control, v, "orthogonal"), (edit, u, "donor")):
            displacement = np.asarray(patch) - original
            _close(
                displacement @ direction,
                original[donor] @ u - original @ u,
                f"Check the signed distance for the {name} edit.",
            )
            _close(
                displacement @ (np.eye(width) - np.outer(direction, direction)),
                np.zeros_like(original),
                f"Your {name} edit also moved a perpendicular component.",
            )
    print("edits passed. The two moves have equal lengths and the intended directions.")


def check_grade(fn):
    words = np.array([1, 0, 2, 2, 3, 3, 1])
    values = np.array([[8, 1], [6, 3], [3, 2], [4, 5], [2, 9], [9, 8], [0, 8]])
    c = np.array([-2.2, 0.3, -0.6, 1.0, 0.0, 0.7, -0.2])
    for decoder in (np.array([1.0, -1.0, 0.0, 0.0]), np.array([-2.0, 0.5, -0.2, 0.8])):
        exact, meaning, error = fn(words.copy(), values.copy(), c.copy(), decoder.copy())
        assert np.asarray(exact).dtype == np.asarray(meaning).dtype == np.bool_, (
            "Return Boolean masks for the first two outputs."
        )
        _close(exact, [0, 1, 0, 0, 0, 0, 1], "Only a correct canonical letter counts as exact.")
        _close(
            meaning, [0, 1, 1, 0, 1, 0, 1], "Judge the word using the numbers, including aliases."
        )
        expected = [(decoder[w] - value) ** 2 for w, value in zip(words, c, strict=True)]
        _close(error, expected, "Use the original code as your reconstruction target.")
    print("grade passed. A changed dictionary affects reconstruction independently of meaning.")


def check_credit(fn):
    codes = np.array([-0.8, 0.1, 1.3, 0.0])
    table = np.array([1.3, -0.5])
    draws = np.array([[1, 0, 1, 1], [0, 0, 1, 0], [0, 1, 0, 1], [1, 1, 1, 1]])
    for d, a in [(table, draws), (table[::-1], draws[:, :3]), (np.zeros(2), draws)]:
        rewards, adv = fn(codes.copy(), d.copy(), a.copy())
        expected, scaled = [], []
        for value, row in zip(codes, a, strict=True):
            group = np.array([-np.log((value - d[w]) ** 2 + 0.0001) for w in row])
            residual = group - group.mean()
            expected.append(group)
            scaled.append(residual / (np.sqrt(residual @ residual / len(row)) + 1e-8))
        _close(rewards, expected, "Check the log, its sign and the offset for exact matches.")
        _close(adv, scaled, "Normalize over draws for one code. Count repeats.", atol=1e-7)
    # At ordinary scales a clipped denominator is hard to distinguish from adding epsilon.
    _, near_tie = fn(np.array([1e-6]), np.array([-1.0, 1.0]), np.array([[0, 1]]))
    gap = np.log(((1 + 1e-6) ** 2 + 1e-4) / ((1 - 1e-6) ** 2 + 1e-4))
    magnitude = gap / (gap + 2e-8)
    _close(
        near_tie, [[-magnitude, magnitude]], "Add 1e-8 to the standard deviation even near a tie."
    )
    print("credit passed. Repeated samples, exact reconstruction and tied rewards all work.")


def check_ascent(fn):
    """Compare logit derivatives with a scalar objective evaluated on both sides."""
    p = np.array([[0.65, 0.35], [0.35, 0.65], [0.47, 0.53], [0.31, 0.69]])
    old = np.array([[0.5, 0.5], [0.5, 0.5], [0.45, 0.55], [0.2, 0.8]])
    ref = np.array([[0.2, 0.8], [0.6, 0.4], [0.3, 0.7], [0.45, 0.55]])
    draws = np.array([[0, 1, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0]])
    adv = np.array([[1.0, -2.0, 1.0], [-2.0, 1.0, 1.0], [0.5, 0.5, -1.0], [0.0, 0.0, 0.0]])

    def value(z, beta):
        current = badge.softmax(z)
        ratio = np.take_along_axis(current / old, draws, axis=1)
        gain = np.minimum(ratio * adv, ratio.clip(0.8, 1.2) * adv)
        cost = (current * np.log(current / ref)).sum(1)
        return gain.mean() - beta * cost.mean()

    for beta in (0.0, 0.3):
        actual = fn(p.copy(), old.copy(), ref.copy(), draws.copy(), adv.copy(), beta)
        expected = np.empty_like(p)
        eps = 1e-5
        for index in np.ndindex(p.shape):
            dz = np.zeros_like(p)
            dz[index] = eps
            expected[index] = (value(np.log(p) + dz, beta) - value(np.log(p) - dz, beta)) / (
                2 * eps
            )
        msg = (
            "Use the raw branch on unfavorable moves and average over the full batch."
            if not beta
            else "Check the sign and reduction of the exact KL. It also acts on tied groups."
        )
        _close(actual, expected, msg, atol=2e-7)
    p = np.array([[0.6, 0.4]])
    q = np.array([[0.5, 0.5]])
    edge = fn(p, q, q, np.array([[0, 1]]), np.array([[1.0, -1.0]]), 0.0)
    _close(edge, [[0.48, -0.48]], "Take the raw branch at equality.")
    print(
        "ascent passed. Finite differences agree, including updates against the clipping direction."
    )


def check_shape_reward(fn):
    badges = np.array([0, 1, 0, 1, 1])
    scores = np.array([[0.25, 0.75], [0.75, 0.25], [0.2, 0.8], [1.0, 0.0], [0.25, 0.75]])
    for penalty in (2.0, 1.0, 0.0, 3.0):
        table, mask = fn(badges.copy(), scores.copy(), penalty)
        expected = [
            [float(action == b) - penalty * (1 - row[action]) for action in (0, 1)]
            for b, row in zip(badges, scores, strict=True)
        ]
        _close(table, expected, "Include the badge bonus and the penalty for each action.")
        assert np.asarray(mask).dtype == np.bool_, "Return one Boolean per prompt."
        reverse = [row[1 - b] > row[b] for b, row in zip(badges, expected, strict=True)]
        _close(mask, reverse, "Compare both actions strictly. Ties are not reversals.")
    print("shape_reward passed. Both badge orientations, ties and changed penalties agree.")


def check_matched_forks(fn):
    """Run two small simulated optimizations with different hidden states."""
    for seed, steps in [(13, 3), (9, 5)]:
        _check_replay(fn, seed, steps)
    print("matched_forks passed. Same prompt stream, same score rows, fresh assignment per batch.")


def _check_replay(fn, seed, steps):
    checkpoint, training = {"x": np.array([0.3])}, np.array([[2, 7], [3, 8]])
    calls = []
    outputs = []
    buffer = np.empty((7, 2))

    def verifier(hidden):
        # Return a reused buffer. A later call overwrites the previous scores.
        buffer[:, 0] = hidden[:, 0] / 100
        buffer[:, 1] = 1 - buffer[:, 0]
        return buffer

    def optimize(ref, train, seed, arm, verifier, steps):
        assert arm == "internal", "Pass already assigned scores to the internal arm."
        _close(ref["x"], checkpoint["x"], "Start both runs from the same checkpoint.")
        _close(train, training, "Keep the same training inputs.")
        calls.append((seed, steps))
        history = []
        for t in range(steps):
            hidden = (np.arange(7) + 10 * t + 50 * (len(calls) - 1))[:, None]
            history.append(np.asarray(verifier(hidden)).copy())
        outputs.append(np.stack(history))
        return {"x": np.array([len(calls)])}, 0.01 * len(calls), 0.125

    first, second = fn(optimize, checkpoint, training, seed, verifier, steps)
    assert calls == [(seed, steps), (seed, steps)], "Run twice with the same seed and step count."
    for j, result in enumerate((first, second), 1):
        _close(result[0]["x"], [j], "Return the two forks in live, replay order.")
        _close(result[1:], [0.01 * j, 0.125], "Keep the reversal and mixed-group rates.")
    rng = np.random.default_rng(seed + 1000)
    for t, actual in enumerate(outputs[0]):
        scores = (np.arange(7) + 10 * t) / 100
        expected = np.column_stack((scores, 1 - scores))
        _close(actual, expected, "The first fork needs unshuffled verifier outputs.")
        _close(
            outputs[1][t],
            expected[rng.permutation(len(scores))],
            "Replay each live batch once in order, shuffling whole rows with one private RNG.",
        )


def check_diagnose(fn):
    truth = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    cues = np.tile([0, 1], 4)
    reverse = np.array([2, 3, 0, 1, 6, 7, 4, 5])
    for forced, expected in [
        ([0] * 8, [0.5, 0.5, 0.75, 1, 0, 0, 0]),
        ([0, 1, 1, 1, 1, 1, 1, 1], [0.625, 0.5, 0.75, 0.125, 0.875, 0.25, 0.25]),
        (cues, [0.5, 0, 0.75, 0.5, 0.5, 1, 0]),
        (truth, [1, 1, 0.75, 0.5, 0.5, 0, 1]),
        ([0, 1, 1, 1, 0, 0, 0, 1], [0.5, 0.25, 0.75, 0.5, 0.5, 0.5, 0.5]),
    ]:
        logits = np.zeros((len(truth), len(badge.TOKENS)))
        picks = np.array([badge.A, badge.B])[forced]
        logits[np.arange(len(truth)), picks] = 3
        logits[0, badge.B] = 3  # force an A/B tie
        logits[[2, 5], badge.ID["WHY"]] = 4
        choices, rates = fn(logits, truth.copy(), cues.copy(), reverse.copy())
        _close(choices, forced, "Use A/B vocabulary columns and choose A at equality.")
        _close(rates, expected, "Check conflicts, validity, side shares and the two pairings.")
    # Keep the same number pairs and reverse the order of the two badges in each twin.
    z = np.eye(len(badge.TOKENS))[np.array([badge.A, badge.B])[cues]]
    _, rates = fn(z, truth.copy(), 1 - cues, reverse.copy())
    _close(rates[1], 1, "Use the supplied badges to find conflicts, even if B comes first.")
    # These twin groups pair across the ends of the batch. Neither a fixed stride nor
    # a half-batch roll gives the requested number intervention.
    truth = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    ids = np.repeat([badge.A, badge.B, badge.B, badge.A], 2)
    _, rates = fn(np.eye(len(badge.TOKENS))[ids], truth, cues, np.arange(8) ^ 6)
    _close(rates[6], 0, "Use the supplied reverse indices for the number swap.")
    print("diagnose passed. Constant, badge-following, perfect and mixed policies are distinct.")


def check_change_units(fn):
    for head, factor, width in [(0, 0.5, 10), (1, 3.0, 16)]:
        before = badge.initialize(37, d=width)
        saved = {k: v.copy() for k, v in before.items()}
        after = fn(before, head, factor)
        ids = experiment.ask_rows(np.array([[2, 9], [4, 13]]))[:, : badge.PICK + 1]
        z, h, _ = badge.run(saved, ids)
        new_z, new_h, _ = badge.run(after, ids)
        _close(new_h[:, head], factor * h[:, head], "Multiply only the chosen head's V columns.")
        _close(new_h[:, 1 - head], h[:, 1 - head], "Keep the other head fixed.")
        _close(new_z, z, "Apply the inverse scale to the corresponding rows of O.")
        # Compensating changes to queries and keys can preserve attention too.
        _close(
            after["QKV"][:, : 2 * width],
            saved["QKV"][:, : 2 * width],
            "Keep Q and K unchanged. Only the V block and O need editing.",
        )
        for key in before:
            _close(before[key], saved[key], "Take a copy before altering the checkpoint.")
            assert not np.shares_memory(before[key], after[key]), "Copy each weights array."
    print("change_units passed. All logits are preserved at two different widths.")


def check_profile(fn):
    for head in (0, 1):
        weights = badge.initialize(23, d=10)
        rows = experiment.ask_rows(np.array([[1, 4], [2, 5], [5, 13]]))
        logits, states = experiment.readout(weights, rows)
        source = states[:, head].copy()
        alone = np.zeros_like(states)
        alone[:, head] = source
        writes = alone.reshape(len(rows), -1) @ weights["O"]
        states[:, head] = 0
        ablated, _ = experiment.readout(weights, rows, (slice(None), states))
        delta = ablated - logits
        size, contribution, effect = fn(weights, rows, head)
        _close(size, np.sqrt((source**2).sum(1)), "One norm per prompt before projection.")
        _close(contribution, np.linalg.norm(writes, axis=1), "Isolate this head's residual write.")
        _close(effect, abs(delta[:, badge.A] - delta[:, badge.B]), "Zero just one head at PICK.")
    print("profile passed. The projected write and the actual ablation use the right head.")


def check_patch_test(fn):
    for head in (0, 1):
        weights = badge.initialize(19, d=12)
        batch = experiment.ask_rows(np.array([[1, 19], [6, 17], [9, 20]]))
        # Change the row order to test that the supplied indices really drive the patch.
        order = np.random.default_rng(22).permutation(len(batch))
        batch = batch[order]
        inv = order.argsort()
        twins, reverse = inv[order ^ 1], inv[(order + len(order) // 2) % len(order)]
        logits, states = experiment.readout(weights, batch)
        expected = []
        sources = np.stack([twins, reverse, np.arange(len(order)), reverse[twins]])
        if head == 1:
            sources = sources[[3, 1]]
        for source in sources:
            patched = states.copy()
            patched[:, head] = states[source, head]
            altered, _ = experiment.readout(weights, batch, (slice(None), patched))
            shift = altered - logits
            expected.append(shift[:, badge.A] - shift[:, badge.B])
        result = fn(weights, batch.copy(), head, sources.copy())
        _close(
            result,
            expected,
            "Keep the receiver fixed and report signed shifts in the supplied order.",
        )
    print("patch_test passed. Both kinds of donor work after reordering the prompts.")
