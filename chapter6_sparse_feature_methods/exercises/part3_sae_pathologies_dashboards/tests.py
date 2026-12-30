"""Tests for 6.3. Each test takes your function and checks it on small cases with known answers."""

import itertools
import math

import numpy as np
import torch as t

# ---------------------------------------------------------------------------------------------------------------------
# Part 1: a dashboard you'd believe
# ---------------------------------------------------------------------------------------------------------------------


def _greedy_by_hand(fires, is_letter, min_gain):
    """The greedy search with plain Python sets and one F1 at a time."""
    positives = {i for i, y in enumerate(is_letter.tolist()) if y}
    on = [{i for i, f in enumerate(column) if f} for column in fires.T.tolist()]

    def f1(found):
        true = len(found & positives)
        return 0.0 if true == 0 else 2 * true / (len(found) + len(positives))

    chosen, found = [], set()
    while True:
        scores = [f1(found | words) for words in on]
        best = max(range(len(on)), key=lambda j: scores[j])
        if scores[best] - f1(found) < min_gain:
            return chosen
        chosen.append(best)
        found |= on[best]


def test_find_letter_latents(find_letter_latents):
    # 100 words, the first 40 start with the letter.
    is_letter = t.arange(100) < 40
    fires = t.zeros(100, 6, dtype=t.bool)
    fires[:24, 0] = True  # 24 of the 40, nothing else
    fires[22:36, 1] = True  # 12 more of them, and two that latent 0 already has
    fires[:3, 2] = True  # precise, but it fires on three words
    fires[:, 3] = True  # fires on everything: full recall, precision 0.4
    fires[36:37, 4] = True  # adds one word: too little
    fires[40:70, 5] = True  # some other letter
    chosen = find_letter_latents(fires, is_letter)
    assert chosen != [2], "latent 2 is precise but fires on three words: use F1, not precision"
    assert chosen != [3], "latent 3 fires on every word: use F1, not recall"
    assert chosen != [0], "latent 1 adds 12 words that latent 0 misses: keep going while the F1 of the union rises"
    assert 4 not in chosen, "latent 4 raises the F1 by less than min_gain: stop before it"
    assert chosen == [0, 1], f"expected [0, 1], got {chosen}"
    assert all(isinstance(j, int) for j in chosen), "return a list of Python ints"
    assert find_letter_latents(fires, is_letter, min_gain=0.005) == [0, 1, 4], "min_gain is an argument: use it"
    # Two latents that fire on the same words: the second one adds nothing, however good it is on its own.
    twins = t.stack([fires[:, 0], fires[:, 0], fires[:, 5]], dim=1)
    assert find_letter_latents(twins, is_letter) == [0], "score the union of the chosen latents, not each latent alone"
    generator = t.Generator().manual_seed(0)
    for _ in range(20):
        random_fires = t.rand(60, 12, generator=generator) < t.rand(12, generator=generator)
        random_letter = t.rand(60, generator=generator) < 0.4
        expected = _greedy_by_hand(random_fires, random_letter, 0.03)
        got = find_letter_latents(random_fires, random_letter)
        assert got == expected, f"on a random example: expected {expected}, got {got}"
    print("All tests in `test_find_letter_latents` passed!")


def test_dashboard(dashboard):
    words = ["sun", "cat", "sea", "sky", "dog", "sand", "sip", "ant", "sow", "bee"]
    activation = t.tensor([5.0, 0.0, 9.0, 2.0, 0.0, 7.0, 1.0, 0.5, 4.0, 0.0])
    board = dashboard(activation, words, k=3)
    assert set(board) == {"top", "random"}, "return a dict with the keys `top` and `random`"
    assert [w for w, _ in board["top"]] == ["sea", "sand", "sun"], "`top`: the k largest activations, largest first"
    assert [round(a, 3) for _, a in board["top"]] == [9.0, 7.0, 5.0], "each entry is a (word, activation) pair"
    silent = {"cat", "dog", "bee"}
    seen = []
    for seed in range(40):
        sample = dashboard(activation, words, k=3, seed=seed)["random"]
        names = [w for w, _ in sample]
        assert len(names) == len(set(names)) == 3, "`random`: k different words"
        assert not silent & set(names), "`random` draws from the words the latent fires on"
        assert all(abs(a - activation[words.index(w)].item()) < 1e-3 for w, a in sample)
        seen += names
    assert set(seen) == set(words) - silent, "every word the latent fires on should have a chance"
    assert min(seen.count(w) for w in set(seen)) >= 4, "draw uniformly: weak activations are as likely as strong ones"
    assert dashboard(activation, words, k=3, seed=1) == dashboard(activation, words, k=3, seed=1), "use the seed"
    board = dashboard(activation, words, k=20)
    assert len(board["top"]) == 7 and len(board["random"]) == 7, "a word with activation 0 is not an example"
    print("All tests in `test_dashboard` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: where did the S go?
# ---------------------------------------------------------------------------------------------------------------------


def test_delete_latents(delete_latents):
    W_dec = t.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.6, 0.0, 0.8]])
    codes = t.tensor([[2.0, 0.0, 5.0], [0.0, 3.0, 1.0]])
    x = codes @ W_dec + t.tensor([[0.1, 0.2, 0.3], [-1.0, 0.0, 1.0]])  # the dictionary leaves an error
    before = x.clone()
    got = delete_latents(x, codes, W_dec, t.tensor([[2], [1]]))
    want = t.tensor([[5.1 - 3.0, 0.2, 4.3 - 4.0], [-0.4, 3.0 - 3.0, 1.8]])
    assert t.equal(x, before), "don't change `x` in place"
    assert not t.allclose(got, 2 * x - want), "wrong sign: subtract the latent's contribution"
    assert not t.allclose(got, codes @ W_dec - (x - want)), "start from `x`, so that the reconstruction error stays"
    t.testing.assert_close(got, want, msg=lambda m: "delete latent 2 from the first word and latent 1 from the second\n" + m)
    t.testing.assert_close(delete_latents(x, codes, W_dec, t.tensor([[1], [0]])), x)  # both are silent there
    both = delete_latents(x, codes, W_dec, t.tensor([[0, 2], [1, 2]]))
    t.testing.assert_close(both, x - codes @ W_dec, msg=lambda m: "with two latents per word, remove both\n" + m)
    print("All tests in `test_delete_latents` passed!")


def test_letter_margin(letter_margin):
    logits = t.zeros(3, 26)
    logits[0, 18], logits[1, 0] = 25.0, 25.0
    logits[2] = 7.0
    got = letter_margin(logits, t.tensor([18, 1, 3]))
    t.testing.assert_close(got, t.tensor([25.0, -1.0, 0.0]), msg=lambda m: "own logit minus the mean of the other 25\n" + m)
    random = t.randn(5, 26, generator=t.Generator().manual_seed(0))
    letter = t.tensor([0, 25, 7, 7, 12])
    by_hand = [random[i, c].item() - np.mean([random[i, k].item() for k in range(26) if k != c]) for i, c in enumerate(letter)]
    np.testing.assert_allclose(letter_margin(random, letter).numpy(), by_hand, atol=1e-5)
    t.testing.assert_close(letter_margin(random + 100, letter), letter_margin(random, letter), atol=1e-3, rtol=0)
    print("All tests in `test_letter_margin` passed!")


def _spelling_world(seed=0):
    """A made-up model whose spelling margin we know. The margin reads the letter direction, plus a prompt-specific fluke.

    Six words that start with the letter, ten latents. Latent 0 is the letter latent. Words 0 and 1 have it on. In words
    2 to 5 it is silent, and latents 2 to 5 (one private latent per word) carry the letter instead. Latent 6 is the most
    active latent in every word and carries nothing. Latent 7 moves the margin on prompt A only: a fluke of that prompt.
    """
    generator = t.Generator().manual_seed(seed)
    basis = t.linalg.qr(t.randn(16, 16, generator=generator)).Q
    letter, fluke = basis[0], basis[1]
    W_dec = basis[2:12].clone()
    W_dec[0] = letter
    for j in range(2, 6):
        W_dec[j] = 0.6 * letter + 0.8 * basis[j + 2]
    W_dec[7] = 0.4 * fluke + (1 - 0.16) ** 0.5 * basis[13]
    codes = t.zeros(6, 10)
    codes[:2, 0] = 6.0
    for word in range(2, 6):
        codes[word, word] = 5.0
    codes[:, 6] = 30.0
    codes[:, 7] = 2.0
    codes[3, 7] = 9.0  # on word 3, the fluke beats the real carrier on prompt A
    codes = {"A": codes, "B": codes * t.linspace(0.8, 1.2, 6)[:, None]}
    error = 0.3 * t.randn(6, 16, generator=generator)
    x = {p: codes[p] @ W_dec + error for p in "AB"}

    def margin(prompt, activation):
        return 2 * activation @ letter + (2.0 if prompt == "A" else 0.0) * activation @ fluke

    calls = []

    def drop(prompt, rows, edited):
        assert len(rows) == len(edited), "`drop` needs one row index for every edited activation"
        calls.append((prompt, rows.clone(), edited.clone()))
        return margin(prompt, x[prompt][rows]) - margin(prompt, edited)

    return x, codes, W_dec, drop, calls


def test_who_holds_it(who_holds_it):
    x, codes, W_dec, drop, calls = _spelling_world()
    rows = t.tensor([5, 2, 3, 4])  # the words where the letter latent is silent, not in order
    out = who_holds_it(rows, x, codes, W_dec, [0], drop)
    assert set(out) >= {"latent", "drop_A", "drop_B"}, "return a dict with the keys latent, drop_A and drop_B"
    winner = out["latent"].tolist()
    assert winner != [6, 6, 6, 6], "latent 6 is the most active one, but deleting it changes nothing: try every latent"
    assert winner == [5, 2, 7, 4], f"the largest drop on prompt A belongs to latents [5, 2, 7, 4], got {winner}"
    want_a = [2 * 5 * 0.6, 2 * 5 * 0.6, 2 * 9 * 0.4, 2 * 5 * 0.6]
    np.testing.assert_allclose(out["drop_A"].numpy(), want_a, atol=1e-4, err_msg="drop_A: the winner's drop on prompt A")
    scale = t.linspace(0.8, 1.2, 6)[rows].tolist()
    want_b = [6 * scale[0], 6 * scale[1], 0.0, 6 * scale[3]]
    assert not np.allclose(out["drop_B"].numpy(), out["drop_A"].numpy()), "measure the winner again, on prompt B"
    np.testing.assert_allclose(
        out["drop_B"].numpy(), want_b, atol=1e-4,
        err_msg="drop_B: delete the latent that won on prompt A from prompt B. On word 3 a fluke of prompt A won, so its drop on B is 0",
    )
    # The letter latent is on in words 0 and 1. It must be skipped there, however much it matters.
    out = who_holds_it(t.tensor([0, 1]), x, codes, W_dec, [0], drop)
    assert 0 not in out["latent"].tolist(), "leave out the latents in `skip`"
    tried = sum(len(r) for p, r, _ in calls if p == "A")
    assert tried <= 4 * 3 + 2 * 2, "only delete latents that are on: the others can't change anything"
    # A word where every deletion *helps* the letter: all drops are negative, and the weakest latent does the least harm.
    codes = {p: t.zeros(1, 10) for p in "AB"}
    for p, scale in [("A", 1.0), ("B", 1.5)]:
        codes[p][0, [2, 3, 4, 5]] = scale * t.tensor([9.0, 7.0, 5.0, 1.0])
    against = -W_dec
    x = {p: codes[p] @ against for p in "AB"}
    out = who_holds_it(t.tensor([0]), x, codes, against, [0], lambda p, rows, edited: 2 * (x[p][rows] - edited) @ W_dec[0])
    message = "a word where every drop is negative: the winner is still a latent that's on, here the weakest one"
    assert out["latent"].tolist() == [5], message
    np.testing.assert_allclose([out["drop_A"][0].item(), out["drop_B"][0].item()], [-1.2, -1.8], atol=1e-4, err_msg=message)
    print("All tests in `test_who_holds_it` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: the feature, cut in two
# ---------------------------------------------------------------------------------------------------------------------


def test_split_contribution(split_contribution):
    contribution = t.tensor([[3.0, 4.0, 0.0], [-2.0, 0.0, 1.0]])
    piece, rest = split_contribution(contribution, t.tensor([5.0, 0.0, 0.0]))
    t.testing.assert_close(piece, t.tensor([[3.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]), msg=lambda m: "the direction's length must not matter\n" + m)
    t.testing.assert_close(rest, t.tensor([[0.0, 4.0, 0.0], [0.0, 0.0, 1.0]]))
    generator = t.Generator().manual_seed(1)
    contribution, direction = t.randn(6, 9, generator=generator), t.randn(9, generator=generator)
    piece, rest = split_contribution(contribution, direction)
    t.testing.assert_close(piece + rest, contribution, msg=lambda m: "the two parts must add up to the contribution\n" + m)
    t.testing.assert_close(rest @ direction, t.zeros(6), atol=1e-5, rtol=0, msg=lambda m: "nothing along the direction may stay in the rest\n" + m)
    line = t.linalg.matrix_rank(t.cat([piece, direction[None]]), atol=1e-4).item()
    assert line == 1, "the letter piece must point along the direction"
    print("All tests in `test_split_contribution` passed!")


def test_compare_cuts(compare_cuts):
    generator = t.Generator().manual_seed(2)
    contribution = t.randn(7, 12, generator=generator)
    contribution[3] = 0  # a latent that is off on prompt B writes nothing
    direction = 3 * t.randn(12, generator=generator)
    controls = {"other": 0.2 * t.randn(12, generator=generator), "noise": 5 * t.randn(12, generator=generator)}
    asked = []

    def ask(removed):
        assert removed.shape == contribution.shape, "`ask` takes one vector per word"
        asked.append(removed.clone())
        return len(asked)

    out = compare_cuts(contribution, direction, controls, ask)
    names = ["nothing", "only the letter piece", "only the rest", "the rest, shortened", "other", "noise"]
    assert list(out) == names, f"return a dictionary with these keys, in this order: {names}, got {list(out)}"
    assert len(asked) == len(names), f"call `ask` once for each deletion: {len(names)} times, not {len(asked)}"
    assert sorted(out.values()) == list(range(1, 7)), "each value is what `ask` returned for that deletion; ask once for each"
    removed = {name: asked[call - 1] for name, call in out.items()}
    assert not removed["nothing"].any(), "nothing: remove zeros"
    for name, vectors in removed.items():
        message = f"{name}: where the contribution is a vector of zeros, remove zeros, and not nan or inf"
        assert vectors.isfinite().all() and vectors[3].abs().max() < 1e-6, message
    whole = removed["only the letter piece"] + removed["only the rest"]
    assert not t.allclose(whole, -contribution), "`ask` subtracts its argument already: hand it the piece, not minus the piece"
    t.testing.assert_close(whole, contribution, msg=lambda m: "letter piece + rest = contribution\n" + m)
    unit = direction / np.sqrt(sum(v.item() ** 2 for v in direction))
    along = [sum(c[i].item() * unit[i].item() for i in range(12)) for c in contribution]
    assert min(along) < 0 < max(along)  # some pieces point backwards
    for i in [0, 1, 2, 4, 5, 6]:
        t.testing.assert_close(removed["only the letter piece"][i], along[i] * unit, atol=1e-4, rtol=1e-3)
        short = removed["the rest, shortened"][i]
        message = "shorten the rest to the length of the letter piece, word by word"
        np.testing.assert_allclose(short.norm().item(), abs(along[i]), rtol=1e-3, err_msg=message)
        same_way = t.cosine_similarity(short, removed["only the rest"][i], dim=0) > 0.999
        assert same_way, "shortening the rest must not turn it around"
        for name, other in controls.items():
            message = f"{name}: remove a vector as long as the word's letter piece, however long the control's direction is"
            np.testing.assert_allclose(removed[name][i].norm().item(), abs(along[i]), rtol=1e-3, err_msg=message)
            cosine = t.cosine_similarity(removed[name][i], other, dim=0).item()
            assert abs(cosine) > 0.999, f"{name}: the vector should lie along the control's direction"
            assert cosine * along[i] > 0, "where the letter piece points backwards, the control must too"
    print("All tests in `test_compare_cuts` passed!")


def test_runner_up(runner_up):
    logits = t.full((3, 26), -5.0)
    logits[0, 18], logits[0, 7] = 20.0, 17.0  # S ahead of H
    logits[1, 0], logits[1, 25] = -30.0, 4.0  # its own letter is the very last
    logits[2, 3], logits[2, 4] = -1.0, -2.0  # negative logits everywhere
    letter = t.tensor([18, 0, 3])
    before = logits.clone()
    lead, second = runner_up(logits, letter)
    assert t.equal(logits, before), "don't change `letter_logits` in place"
    assert second.tolist() != [18, 25, 3], "the runner-up must be another letter than the word's own"
    assert second.tolist() == [7, 25, 4], f"expected the letters [7, 25, 4], got {second.tolist()}"
    t.testing.assert_close(lead, t.tensor([3.0, -34.0, 1.0]), msg=lambda m: "own logit minus the best other logit\n" + m)
    random = t.randn(50, 26, generator=t.Generator().manual_seed(4)) - 3
    letter = t.randint(26, (50,), generator=t.Generator().manual_seed(5))
    lead, second = runner_up(random, letter)
    for i, c in enumerate(letter.tolist()):
        others = {k: random[i, k].item() for k in range(26) if k != c}
        best = max(others, key=others.get)
        assert second[i] == best, "the runner-up is the best of the other 25 letters"
        np.testing.assert_allclose(lead[i].item(), random[i, c].item() - others[best], atol=1e-5)
    print("All tests in `test_runner_up` passed!")


def test_save_the_lookup(save_the_lookup):
    places = save_the_lookup()
    assert set(places) == {"short", "hat", "sand"}, "return a place for each of the three words: short, hat and sand"
    assert tuple(map(float, places["short"])) == (1.0, 5.0), "`short` stays at (1, 5)"
    for deleted, removed, want in [
        ("nothing", (0, 0), "S"),
        ("the letter piece", (1, 0), "H"),
        ("the rest", (0, 5), "S"),
        ("the rest, shortened to length 1", (0, 1), "S"),
    ]:
        left = (1 - removed[0], 5 - removed[1])
        distance = {word: math.dist(left, place) for word, place in places.items()}
        nearest = min(distance, key=distance.get)
        assert sorted(distance.values())[1] - min(distance.values()) > 1e-6, f"delete {deleted}: two words are equally near to {left}"
        assert nearest[0].upper() == want, f"delete {deleted}: `short` ends up at {left}, the nearest word is `{nearest}`, but Gemma says {want}"
    print("All tests in `test_save_the_lookup` passed!")


def test_swap_letter_piece(swap_letter_piece):
    generator = t.Generator().manual_seed(6)
    contribution, new = t.randn(6, 10, generator=generator), 3 * t.randn(6, 10, generator=generator)
    direction = 0.3 * t.randn(10, generator=generator)
    contribution[2] = 0  # a latent that is off writes nothing, so there is nothing to replace
    before = [v.clone() for v in (contribution, direction, new)]
    unit = direction / direction.norm()
    along = [float(row @ unit) for row in contribution]
    assert min(along) < 0 < max(along)
    for factor in (1.0, 2.5):
        out = swap_letter_piece(contribution, direction, new, factor)
        assert out.shape == contribution.shape and out.isfinite().all(), "one finite vector per word"
        for i in range(6):
            written = out[i] - (contribution[i] - along[i] * unit)  # what was added to the rest
            message = "the new piece is `factor` times as long as the word's old letter piece, however long the directions are"
            np.testing.assert_allclose(written.norm().item(), factor * abs(along[i]), atol=1e-5, rtol=1e-4, err_msg=message)
            if along[i]:
                message = "the rest stays as it is, and the new piece points along the word's own row of `new_direction`, never against it"
                assert t.cosine_similarity(written, new[i], dim=0) > 0.9999, message
    assert t.equal(swap_letter_piece(contribution, direction, new), swap_letter_piece(contribution, direction, new, 1.0)), "factor is 1 by default"
    assert all(t.equal(a, b) for a, b in zip(before, (contribution, direction, new))), "don't change the inputs"
    print("All tests in `test_swap_letter_piece` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: would a better dictionary help?
# ---------------------------------------------------------------------------------------------------------------------


def _coverage_world(shift: int = 0):
    """600 words with 3 letters, commonest first. Each letter is split over two latents, which go silent on its common test words.

    Latents 9 to 11 are traps: they're perfect on the held-out words, and never on for a training word.
    """
    n = 600
    letter = t.arange(n) % 3
    letter[n - 90 :] = -1  # words with a letter that isn't studied
    train = t.zeros(n, dtype=t.bool)
    train[t.randperm(n, generator=t.Generator().manual_seed(3))[: n // 2]] = True
    usable = t.ones(n, dtype=t.bool)
    usable[::7] = False
    fires = t.zeros(n, 12, dtype=t.bool)
    for c in range(3):
        rows = (letter == c).nonzero().flatten()
        latent = (c + shift) % 9
        second = (c + 3 + shift) % 9
        fires[rows, latent] = True
        fires[rows[::4], latent] = False
        fires[rows[::4], second] = True
        test = rows[(~train & usable)[rows]]
        silent = 10 * (c + 1)  # the commonest usable test words fall silent: more of them for later letters
        fires[test[:silent], latent] = fires[test[:silent], second] = False
        spelled_wrong = rows[~usable[rows]]
        fires[spelled_wrong, latent] = fires[spelled_wrong, second] = False  # silent, and not our business
        fires[rows[~train[rows]], 9 + c] = True
        before = ((letter == (c - 1) % 3) & ~train).nonzero().flatten()
        fires[before[-5 - 8 * c :], latent] = True  # also on for held-out words of the letter before, the rarest ones
        digits = ((letter < 0) & ~train).nonzero().flatten()
        fires[digits[: 4 + 9 * c], latent] = True  # held-out false alarms, on words that start with some other letter
    return fires, letter, train, usable


def test_coverage_by_commonness(coverage_by_commonness):
    for shift in (0, 3):  # the letter latents sit in different places in different dictionaries
        fires, letter, train, usable = _coverage_world(shift)
        out = coverage_by_commonness(fires, letter, train, usable, [0, 1, 2], n_bins=4)
        assert set(out) >= {"own", "other", "precision"}, "return a dict with the keys own, other and precision"
        assert out["own"].shape == (3, 4) and out["other"].shape == (3, 4), "one row per letter, one column per bin"
        for c in range(3):
            rows = [i for i in range(len(letter)) if letter[i] == c and not train[i] and usable[i]]
            on = [bool(fires[i, (c + shift) % 9] or fires[i, (c + 3 + shift) % 9]) for i in rows]
            expected = [float(np.mean(part)) for part in np.array_split(np.array(on), 4)]
            np.testing.assert_allclose(
                out["own"][c].numpy(), expected, atol=1e-5,
                err_msg="own: held-out usable words that start with the letter, commonest first, in equal bins; any of the letter's latents counts",
            )
            control = [bool(fires[i, ((c + 1) % 3 + shift) % 9]) for i in rows]
            np.testing.assert_allclose(
                out["other"][c].numpy(), [float(np.mean(part)) for part in np.array_split(np.array(control), 4)], atol=1e-5,
                err_msg="other: the same words, with the latents of the next letter in `letters`",
            )
        for c in range(3):
            on = [i for i in range(len(letter)) if (fires[i, (c + shift) % 9] or fires[i, (c + 3 + shift) % 9]) and not train[i]]
            share = np.mean([letter[i].item() == c for i in on])
            np.testing.assert_allclose(
                out["precision"][c].item(), share, atol=1e-5,
                err_msg="precision: of the held-out words a letter's latents are on for, the share that starts with the letter",
            )
        strict = coverage_by_commonness(fires, letter, train, usable, [0, 1, 2], n_bins=4, min_gain=0.5)
        assert (strict["own"] <= out["own"]).all() and strict["own"].sum() < out["own"].sum(), "hand `min_gain` on to `find_letter_latents`"
    print("All tests in `test_coverage_by_commonness` passed!")


def _strict_search(fires, is_letter, min_gain):
    """The search of `find_letter_latents`, to judge the table without the reader's own function."""
    chosen, best, covered = [], 0.0, t.zeros(len(fires), dtype=t.bool)
    while True:
        f1 = [2 * (is_letter & (covered | on)).sum().item() / ((covered | on).sum() + is_letter.sum()).item() for on in fires.T]
        latent = int(np.argmax(f1))
        if f1[latent] - best < min_gain:
            return covered
        chosen, best, covered = [*chosen, latent], f1[latent], covered | fires[:, latent]


def test_split_without_holes(split_without_holes):
    for n_own in (100, 200):
        fires = split_without_holes(n_own)
        assert fires.shape[0] == n_own and fires.dtype == t.bool, "a table of booleans with one row for every word"
        assert fires.any(1).all(), "no holes: every word needs at least one latent that's on"
        others = t.zeros(2 * n_own, fires.shape[1], dtype=t.bool)
        found = _strict_search(t.cat([fires, others]), t.arange(3 * n_own) < n_own, 0.03)[:n_own].float()
        first, *rest = (part.mean().item() for part in found.tensor_split(5))
        assert first <= 0.05, f"the strict search should miss the commonest fifth, but it covers {first:.0%} of it"
        assert min(rest) >= 0.9, f"the strict search should cover the other four fifths, but in one of them it covers only {min(rest):.0%}"
    print("All tests in `test_split_without_holes` passed!")


# ---------------------------------------------------------------------------------------------------------------------
# Bonus
# ---------------------------------------------------------------------------------------------------------------------


def test_head_contributions(head_contributions):
    z = t.tensor([[[1.0, 2.0], [3.0, 4.0]], [[0.0, 1.0], [2.0, 0.0]]])
    W_enc = t.arange(12.0).reshape(4, 3) - 4
    actual = head_contributions(z, W_enc)
    assert actual.shape == (2, 2, 3), "shape (positions, heads, latents)"
    t.testing.assert_close(actual.sum(1), z.reshape(2, 4) @ W_enc)
    for n, h, f in itertools.product(range(2), range(2), range(3)):
        assert actual[n, h, f] == sum(z[n, h, d] * W_enc[h * 2 + d, f] for d in range(2)), "head h owns rows h * d_head to (h + 1) * d_head"
    print("All tests in `test_head_contributions` passed!")


def test_head_logit_effects(head_logit_effects):
    D = t.tensor([[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 3.0]])
    W_O = t.arange(16.0).reshape(2, 2, 4) / 10
    W_U = t.arange(12.0).reshape(4, 3) / 7
    actual = head_logit_effects(D, W_O, W_U)
    assert actual.shape == (2, 2, 3), "shape (latents, heads, vocab)"
    for f, h in itertools.product(range(2), range(2)):
        t.testing.assert_close(actual[f, h], D[f, h * 2 : h * 2 + 2] @ W_O[h] @ W_U)
    print("All tests in `test_head_logit_effects` passed!")
