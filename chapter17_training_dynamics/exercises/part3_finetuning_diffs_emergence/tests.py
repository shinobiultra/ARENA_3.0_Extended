"""Tests for 17.3. Expected values are worked out by hand or by a second, slower route. No model is needed."""

import math

import torch as t


def _close(actual, expected, message, tol=1e-5):
    assert abs(float(actual) - expected) < tol, f"{message}: expected {expected:.4f}, got {float(actual):.4f}"


def test_deal_cities(fn):
    for step in (1, 3):
        for seed in (0, 5):
            deal = fn(step, seed)
            assert tuple(deal.shape) == (64,), f"Return one city number per person, shape (64,), not {tuple(deal.shape)}"
            table = [[int(deal[8 * i + j]) for j in range(8)] for i in range(8)]
            for i in range(8):
                assert sorted(table[i]) == list(range(8)), "Each city should come up once for each first name"
                assert sorted(row[i] for row in table) == list(range(8)), "Each city should come up once for each surname"
            rng = t.Generator().manual_seed(1000 + seed)
            rows, cols, names = (t.randperm(8, generator=rng).tolist() for _ in range(3))
            expected = [[names[(rows[i] + step * cols[j]) % 8] for j in range(8)] for i in range(8)]
            assert table == expected, "City of (i, j): names[(rows[i] + step * cols[j]) % 8], all surnames of the first first name come first"
    assert int((fn(1) == fn(3)).sum()) == 16, "The two tables should agree for 16 people. Do you use `step`?"
    print("All tests in `test_deal_cities` passed!")


def test_batch_loss(fn):
    logits = t.tensor([[2.0, 0.0, 1.0, 0.0, -2.0], [0.0, 3.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 0.0, 2.0]])
    city_ids = t.tensor([4, 2, 1])  # city 0 is token 4, city 1 is token 2, city 2 is token 1
    cities = t.tensor([1, 2, 0])

    def by_hand(targets):
        return sum(math.log(sum(math.exp(v) for v in row)) - row[k] for row, k in zip(logits.tolist(), targets)) / 3

    _close(fn(logits, cities, city_ids), by_hand([2, 1, 4]), "Mean cross-entropy over the whole vocabulary, target = the city's token")
    _close(fn(logits, cities, city_ids, None), by_hand([2, 1, 4]), "`shuffle=None` is a real fine-tune")
    shuffle = t.tensor([1, 2, 0])  # person 0 gets the city of person 1, and so on
    _close(fn(logits, cities, city_ids, shuffle), by_hand([1, 4, 2]), "In the sham, person k gets the city of person shuffle[k]")
    assert cities.tolist() == [1, 2, 0], "Don't change `cities` in place"
    leaf = logits.clone().requires_grad_()
    fn(leaf, cities, city_ids).backward()
    assert leaf.grad is not None and leaf.grad.abs().sum() > 0, "We need the gradient of this loss: don't turn it into a number"
    print("All tests in `test_batch_loss` passed!")


def test_typical_size(fn):
    params = {"small": t.tensor([[3.0, -3.0], [3.0, -3.0]]), "large": t.full((12,), 1.0), "other": t.full((5,), 100.0)}
    assert isinstance(fn(params, ["small"]), (float, int)), "Return a plain Python number: `.item()` turns a tensor with one entry into one"
    _close(fn(params, ["small"]), 3.0, "All weights are 3 or -3, so the typical size is 3")
    _close(fn(params, ["small", "large"]), math.sqrt((4 * 9 + 12 * 1) / 16), "Every weight counts the same, whichever tensor it's in")
    print("All tests in `test_typical_size` passed!")


def test_relative_change(fn):
    before = {"a": t.tensor([4.0, 4.0]), "b": t.tensor([2.0] * 6), "other": t.tensor([1.0])}
    after = {"a": t.tensor([4.0, 5.0]), "b": t.tensor([2.0] * 5 + [4.0]), "other": t.tensor([9.0])}
    assert isinstance(fn(before, after, ["a"]), (float, int)), "Return a plain Python number, not a tensor"
    _close(fn(before, after, ["a"]), math.sqrt(1 / 32), "Size of the change divided by the size of the weights before")
    _close(fn(before, after, ["a", "b"]), math.sqrt(5 / 56), "Use all the weights in `names` together")
    _close(fn(before, {k: -v for k, v in before.items()}, ["b"]), 2.0, "Weights that change their sign have moved by twice their size")
    print("All tests in `test_relative_change` passed!")


def test_swap(fn):
    recipient = {"a": t.tensor([1.0]), "b": t.tensor([2.0]), "c": t.tensor([3.0])}
    donor = {"a": t.tensor([10.0]), "b": t.tensor([20.0]), "c": t.tensor([30.0])}
    mixed = fn(recipient, donor, ["b"])
    assert [float(recipient[k]) for k in "abc"] == [1, 2, 3], "Don't change the recipient, build a new dictionary"
    assert set(mixed) == {"a", "b", "c"}, "Return a complete checkpoint"
    assert [float(mixed[k]) for k in "abc"] == [1, 20, 3], "Only the weights in `names` come from the donor"
    assert [float(fn(recipient, donor, ["a", "c"])[k]) for k in "abc"] == [10, 2, 30], "Use every name in `names`"
    assert [float(fn(recipient, donor, [])[k]) for k in "abc"] == [1, 2, 3], "With no names, you get the recipient"
    assert [float(donor[k]) for k in "abc"] == [10, 20, 30], "Don't change the donor"
    print("All tests in `test_swap` passed!")


def test_whose_city(fn):
    own = t.tensor([0, 1, 2, 3, 4])
    other = t.tensor([5, 1, 6, 3, 7])  # people 1 and 3 have the same city in both tables
    picks = t.tensor([[0, 1, 6, 0, 4], [5, 0, 6, 3, 0]])  # people 0, 2, 4 say own, other, own; other, other, neither
    shares = [float(x) for x in fn(picks, own, other)]
    assert len(shares) == 3, "Return three shares: own, other, neither"
    for value, expected, name in zip(shares, (2 / 6, 3 / 6, 1 / 6), ("own", "other", "neither")):
        _close(value, expected, f"Share of answers from `{name}`, only over the people whose cities differ")
    shares = [float(x) for x in fn(own[None], own, other)]
    _close(shares[0], 1.0, "A model that always says its own city")
    _close(shares[1], 0.0, "A model that always says its own city never says the other one, once the people with equal cities are out")
    print("All tests in `test_whose_city` passed!")


def test_swap_each_piece(fn):
    recipient = {"a": t.tensor([1.0]), "b": t.tensor([2.0]), "c": t.tensor([4.0])}
    donor = {"a": t.tensor([10.0]), "b": t.tensor([20.0]), "c": t.tensor([40.0])}
    pieces = {"first": ["a"], "both": ["b", "c"]}
    result = fn(recipient, donor, pieces, lambda params: tuple(float(params[k]) for k in "abc"))
    assert set(result) == {"first", "both"}, "One entry per piece"
    assert result["first"] == (10, 2, 4), "Put the donor's piece into the recipient, and return what `measure` returns"
    assert result["both"] == (1, 20, 40), "Start again from the untouched recipient for every piece"
    assert [float(recipient[k]) for k in "abc"] == [1, 2, 4], "Don't change the recipient"
    print("All tests in `test_swap_each_piece` passed!")


def test_carry_blocks(fn):
    for n_blocks in (6, 12):
        names = ["gpt_neox.embed_in.weight", "embed_out.weight"]
        names += [f"gpt_neox.layers.{b}.{part}" for b in range(n_blocks) for part in ("mlp.dense_h_to_4h.weight", "attention.dense.bias")]
        recipient, donor = {n: t.zeros(1) for n in names}, {n: t.ones(1) for n in names}
        for end in ("front", "back"):
            for n in (0, 1, 2, n_blocks - 1, n_blocks):
                mixed = fn(recipient, donor, n, end, n_blocks)
                assert set(mixed) == set(names), "Return a complete checkpoint"
                got = [b for b in range(n_blocks) if all(float(mixed[k]) == 1 for k in names if f".layers.{b}." in k)]
                want = [b for b in range(n_blocks) if (b < n if end == "front" else b >= n_blocks - n)]
                assert got == want, f"n={n}, end={end!r}, {n_blocks} blocks: blocks {want} should come from the donor, you carried {got}"
                partly = [b for b in range(n_blocks) if b not in want and any(float(mixed[k]) == 1 for k in names if f".layers.{b}." in k)]
                assert not partly, f"n={n}, end={end!r}: some weights of blocks {partly} came from the donor too"
                assert float(mixed[names[0]]) == float(mixed[names[1]]) == 0, "Weights outside the blocks stay the recipient's"
        assert all(float(v) == 0 for v in recipient.values()), "Don't change the recipient"
    print("All tests in `test_carry_blocks` passed!")
