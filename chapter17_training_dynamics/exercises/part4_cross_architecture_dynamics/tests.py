"""Tests for 17.4. Expected values are worked out by hand, with plain Python loops, or on made-up runs."""

import math
from types import SimpleNamespace

import torch as t


def _close(actual, expected, message, atol=1e-5):
    actual, expected = t.as_tensor(actual).float().cpu(), t.as_tensor(expected).float()
    assert actual.shape == expected.shape, f"{message}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}"
    assert t.allclose(actual, expected, atol=atol, equal_nan=True), f"{message}: expected {expected.tolist()}, got {actual.tolist()}"


def test_ask_three(ask_three):
    letters = t.tensor([2, 0, 6, 3, 1, 7, 4, 5, 0, 2])  # c a g d b h e f a c
    before = letters.clone()
    tokens, answers = ask_three(letters, t.tensor(3))
    assert t.equal(letters, before), "Your function changed `letters` itself. Work on a copy (`scatter` without the underscore makes one)."
    assert tokens.tolist() == [2, 0, 6, 11, 1, 7, 4, 5, 0, 2], f"`c a g D b h e f a c` should have token 3 + 8 = 11 at place 3, got {tokens.tolist()}"
    assert answers.tolist() == [2, 2, 3], f"The answers are first = 2 (c), last = 2 (c), capital = 3 (d, as a letter from 0 to 7), got {answers.tolist()}"

    generator = t.Generator().manual_seed(0)
    letters = t.randint(0, 8, (3, 50, 10), generator=generator)
    place = t.randint(1, 9, (3, 50), generator=generator)
    tokens, answers = ask_three(letters, place)
    assert tokens.shape == (3, 50, 10), f"tokens should keep the shape of letters, got {tuple(tokens.shape)}"
    assert answers.shape == (3, 50, 3), f"answers should have shape (..., 3), got {tuple(answers.shape)}"
    for i in range(3):
        for j in range(50):
            string, p = letters[i, j].tolist(), int(place[i, j])
            assert answers[i, j].tolist() == [string[0], string[-1], string[p]], "Wrong answers for a batch with two leading dimensions"
            string[p] += 8
            assert tokens[i, j].tolist() == string, "Only the letter at `place` should become a capital"
    print("All tests in `test_ask_three` passed!")


def test_score_questions(score_questions):
    # Two strings. Every logit is 0 except the ones we set, so each loss is a small logsumexp.
    logits = t.zeros(2, 3, 8)
    answers = t.tensor([[1, 2, 3], [4, 5, 6]])
    logits[0, 0, 1] = 5.0  # FIRST right, LAST wrong, CAPITAL right on string 0
    logits[0, 1, 0] = 5.0
    logits[0, 2, 3] = 5.0
    logits[1, 0, 4] = 5.0  # FIRST right, LAST wrong, CAPITAL wrong on string 1
    logits[1, 1, 0] = 5.0
    logits[1, 2, 0] = 5.0
    right = math.log(math.exp(5) + 7) - 5
    wrong = math.log(math.exp(5) + 7)
    loss, accuracy = score_questions(logits, answers)
    _close(accuracy, [1.0, 0.0, 0.5], "accuracy per question")
    _close(loss, [right, wrong, (right + wrong) / 2], "loss per question")

    # Four networks read the same strings: `answers` has no network dimension.
    generator = t.Generator().manual_seed(0)
    logits = t.randn(4, 20, 3, 8, generator=generator)
    answers = t.randint(0, 8, (20, 3), generator=generator)
    loss, accuracy = score_questions(logits, answers)
    expected_loss, expected_accuracy = t.zeros(4, 3), t.zeros(4, 3)
    for n in range(4):
        for q in range(3):
            for s in range(20):
                row, target = logits[n, s, q], int(answers[s, q])
                expected_loss[n, q] -= (row[target] - row.logsumexp(0)) / 20
                expected_accuracy[n, q] += float(int(row.argmax()) == target) / 20
    _close(accuracy, expected_accuracy, "accuracy with a network dimension in front")
    _close(loss, expected_loss, "loss with a network dimension in front")
    print("All tests in `test_score_questions` passed!")


def test_at_loss(at_loss):
    nan = float("nan")
    loss = t.tensor([[2.0, 1.5, 0.5, 0.1], [2.0, 1.8, 1.4, 1.2], [2.0, 0.9, 1.6, 0.2], [2.0, 1.0, 1.0, 0.1]])
    accuracy = t.stack([t.tensor([0.1, 0.2, 0.6, 1.0]), t.tensor([0.1, 0.3, 0.5, 0.7]), t.tensor([0.0, 1.0, 0.5, 0.9])], -1)
    accuracy = accuracy.expand(4, 4, 3).clone()
    accuracy[3] = accuracy[3] * 0.5
    before = accuracy.clone()
    got = at_loss(loss, accuracy, 1.0)
    late = (2.0 - 1.0) / (2.0 - 0.9)  # start 2 crosses between the first two measurements
    expected = [
        [0.4, 0.4, 0.75],  # half way between measurement 1 and 2
        [nan, nan, nan],  # never gets down to 1.0
        [0.1 + late * 0.1, 0.1 + late * 0.2, late],  # the FIRST crossing counts, although the loss goes up again
        [0.1, 0.15, 0.5],  # exactly on measurement 1
    ]
    assert t.equal(accuracy, before), "Your function changed `accuracy` itself"
    assert got.shape == (4, 3), f"Expected one row per start and one column per question, (4, 3), got {tuple(got.shape)}"
    _close(got[1], expected[1], "a start whose loss never reaches the level should give NaN")
    _close(got[0], expected[0], "a start that crosses half way between two measurements")
    _close(got[2], expected[2], "a start whose loss crosses the level, goes up and crosses again: use the first crossing")
    _close(got[3], expected[3], "a start that lands exactly on the level")
    print("All tests in `test_at_loss` passed!")


def test_lead(lead):
    # start 0: question 0 is done first. start 1: question 2 is done first. start 2: neither. start 3: together.
    accuracy = t.zeros(4, 4, 3)
    accuracy[0, :, 0], accuracy[0, :, 2] = t.tensor([0.1, 0.7, 0.95, 1.0]), t.tensor([0.1, 0.2, 0.3, 1.0])
    accuracy[1, :, 0], accuracy[1, :, 2] = t.tensor([0.1, 0.1, 0.2, 0.2]), t.tensor([0.1, 0.5, 0.9, 1.0])
    accuracy[2, :, 0], accuracy[2, :, 2] = t.tensor([0.1, 0.2, 0.3, 0.8]), t.tensor([0.1, 0.2, 0.2, 0.2])
    accuracy[3, :, 0], accuracy[3, :, 2] = t.tensor([0.1, 0.5, 0.92, 1.0]), t.tensor([0.1, 0.5, 0.97, 1.0])
    accuracy[..., 1] = 1.0  # a question nobody asked about
    got = lead(accuracy, 0, 2)
    assert got.shape == (4,), f"Expected one number per start, shape (4,), got {tuple(got.shape)}"
    _close(got[2], float("nan"), "neither question reaches 0.9, so there is no leader and the lead is NaN")
    _close(got[0], 0.65, "question a is done first, at the third measurement: 0.95 - 0.30")
    _close(got[1], -0.7, "question b is done first (0.9 counts as done): 0.2 - 0.9")
    _close(got[3], -0.05, "both are done at the same measurement: 0.92 - 0.97")
    _close(lead(accuracy, 2, 0), -got, "swapping a and b should flip the sign")
    _close(lead(accuracy, 0, 2, done=0.6)[0], 0.5, "`done` should be used: with 0.6 the second measurement counts")
    stretched = accuracy.repeat_interleave(3, dim=1)
    _close(lead(stretched, 0, 2), got, "a network that learns three times slower along the same path has the same lead")
    print("All tests in `test_lead` passed!")


def test_same_start_or_same_rate(same_start_or_same_rate):
    leads = t.tensor([[0.0, 1.0], [0.1, 0.7]])
    start, rate = same_start_or_same_rate(leads)
    _close(start, 0.2, "same start, other rate: the differences are 0.1 and 0.3")
    _close(rate, 0.8, "same rate, other start: the differences are 1.0 and 0.6")
    leads = t.randn(3, 5, generator=t.Generator().manual_seed(1))
    same_start = [abs(float(leads[i, s] - leads[j, s])) for s in range(5) for i in range(3) for j in range(i)]
    same_rate = [abs(float(leads[r, i] - leads[r, j])) for r in range(3) for i in range(5) for j in range(i)]
    start, rate = same_start_or_same_rate(leads)
    _close(start, sum(same_start) / len(same_start), "same start, 3 rates and 5 starts (don't count a run with itself)")
    _close(rate, sum(same_rate) / len(same_rate), "same rate, 3 rates and 5 starts (don't count a run with itself)")
    print("All tests in `test_same_start_or_same_rate` passed!")


def test_choose_pairs(choose_pairs):
    pairs = t.as_tensor(choose_pairs())
    assert pairs.shape == (8, 8) and pairs.dtype == t.bool, f"Expected a boolean table of shape (8, 8), got {pairs.dtype} {tuple(pairs.shape)}"
    kept_out = ~pairs
    assert kept_out.sum() == 16, f"True means 'used in training'. 16 of the 64 pairs should be False, got {int(kept_out.sum())}"
    assert (kept_out.sum(1) == 2).all(), f"Every place (row) should lose exactly 2 letters, got {kept_out.sum(1).tolist()}"
    assert (kept_out.sum(0) == 2).all(), f"Every letter (column) should lose exactly 2 places, got {kept_out.sum(0).tolist()}"
    print("All tests in `test_choose_pairs` passed!")


def test_rule_or_table(rule_or_table):
    pairs = (t.arange(8)[:, None] + t.arange(8)) % 4 != 0
    calls = []

    def fake_train(make_net, lr=1e-3, steps=2000, pairs=t.ones(8, 8, dtype=t.bool), test_pairs=None, **other):
        """A made-up run. With all pairs in training the kept-out ones are learned as well, otherwise they stay low."""
        assert pairs is not None, "`train` needs a table of pairs. For the control, use ALL_PAIRS"
        everything = bool(pairs.all())
        calls.append((make_net, everything, pairs.clone(), test_pairs))
        seen = t.tensor([[0.1, 0.6, 0.94, 0.97, 1.0], [0.1, 0.96, 0.9, 0.98, 1.0]])
        if everything:  # the control learns at its own speed
            seen = t.tensor([[0.1, 0.3, 0.5, 0.7, 0.98], [0.1, 0.2, 0.96, 0.99, 1.0]])
        unseen = seen - 0.01 if everything else t.tensor([[0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.15, 0.25, 0.35, 0.45]])
        accuracy, unseen_accuracy = t.full((2, 5, 3), 0.99), t.full((2, 5, 3), 0.77)
        accuracy[..., 0] = t.tensor([0.1, 0.1, 0.1, 0.1, 1.0])  # FIRST is learned later, which shouldn't matter
        accuracy[..., 2], unseen_accuracy[..., 2] = seen, unseen
        return SimpleNamespace(steps=t.arange(5), loss=t.ones(2, 5, 3), accuracy=accuracy, unseen_accuracy=unseen_accuracy)

    marker = object()
    result = rule_or_table(marker, pairs, train=fake_train)
    assert set(result) == {"kept out", "control"}, f"Expected the keys 'kept out' and 'control', got {sorted(result)}"
    assert len(calls) == 2, f"Expected two trainings, one with pairs kept out and one control, got {len(calls)}"
    assert all(call[0] is marker for call in calls), "Pass `make_net` on to `train`"
    assert sorted(call[1] for call in calls) == [False, True], "One training should use `pairs`, the control all 64 pairs"
    for _, everything, used, tested in calls:
        assert everything or t.equal(used, pairs), "Train on exactly the pairs you were given"
        assert tested is not None and t.equal(t.as_tensor(tested).cpu(), ~pairs), "Both runs should be tested on the kept-out pairs, ~pairs"
    seen, unseen, run = result["kept out"]
    _close(seen, [0.97, 0.96], "read CAPITAL on seen pairs at the first measurement where it is at least 0.95")
    _close(unseen, [0.4, 0.15], "read the kept-out pairs at that same measurement")
    _close(run.unseen_accuracy[0, :, 2], [0.1, 0.2, 0.3, 0.4, 0.5], "the third entry is the run itself")
    seen, unseen, _ = result["control"]
    _close(seen, [0.98, 0.96], "read the control at its own first measurement of at least 0.95")
    _close(unseen, [0.97, 0.95], "read the kept-out pairs of the control at that same measurement")
    seen, _, _ = rule_or_table(marker, pairs, learned=0.9, train=fake_train)["kept out"]
    _close(seen, [0.94, 0.96], "`learned` should be used: with 0.9 start 0 is read one measurement earlier")
    print("All tests in `test_rule_or_table` passed!")


def test_flat_cnn(FlatCNN):
    t.manual_seed(0)
    net = FlatCNN()
    tokens = t.randint(0, 16, (6, 10), generator=t.Generator().manual_seed(0))
    logits = net(tokens)
    assert logits.shape == (6, 3, 8), f"Expected logits of shape (6, 3, 8), got {tuple(logits.shape)}"
    features = net.features(tokens)
    width, places = features.shape[-2:]
    weight = net.flat_readout.weight.unflatten(-1, (width, places))
    expected = t.einsum("bwp,owp->bo", features, weight) + net.flat_readout.bias
    other = t.einsum("bwp,opw->bo", features, net.flat_readout.weight.unflatten(-1, (places, width))) + net.flat_readout.bias
    logits = logits.flatten(1)
    assert t.allclose(logits, expected, atol=1e-5) or t.allclose(logits, other, atol=1e-5), (
        "Every feature at every place should go through `flat_readout`, with no pooling"
    )
    print("All tests in `test_flat_cnn` passed!")
