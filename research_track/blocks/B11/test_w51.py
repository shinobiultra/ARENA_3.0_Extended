"""Compare W51 with ordinary addition, wrong answers and its saved result."""

import re
from textwrap import dedent

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")
from torch.testing import assert_close

from . import common as core
from . import w51

README = (core.HERE / "README.md").read_text(encoding="utf-8")
GUIDE = README[README.index("## W51") : README.index("## W52")]


def broken():
    namespace = {"torch": torch}
    exec(dedent(w51.BROKEN), namespace)  # noqa: S102
    return namespace["nines_at_the_end"]


def generator(seed=0):
    return torch.Generator().manual_seed(seed)


# The exercises


def sorts_the_sizes(weights, share):
    count = round(share * weights.numel())
    order = weights.abs().flatten().argsort(descending=True)[:count]
    kept = torch.zeros(weights.numel(), dtype=weights.dtype)
    kept[order] = weights.flatten()[order]
    return kept.view_as(weights)


def uses_a_quantile(weights, share):
    limit = weights.abs().quantile(1 - share, interpolation="higher")
    return weights * (weights.abs() >= limit) if share < 1 else weights.clone()


@pytest.mark.parametrize("answer", [w51.keep_largest, sorts_the_sizes, uses_a_quantile])
def test_check_accepts_correct_sparsity_steps(answer):
    w51.check_step(answer)


def in_place(weights, share):
    weights.copy_(w51.keep_largest(weights, share))
    return weights


def per_row(weights, share):
    return torch.stack([w51.keep_largest(row, share) for row in weights])


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (in_place, "changed `weights`"),
        (per_row, "not each row"),
        (lambda w, s: w51.keep_largest(w, s) != 0, "not the mask"),
        (lambda w, s: w - w51.keep_largest(w, s), "zeroed the largest"),
        (lambda w, s: torch.where(w >= w.flatten().topk(4).values[-1], w, 0), "not values"),
        (lambda w, s: w51.keep_largest(w, 1 - s), "leaves 4 of these 10"),
        (lambda w, s: w51.keep_largest(w, s).sign(), "old values"),
    ],
)
def test_check_names_a_wrong_sparsity_step(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w51.check_step(mistake)


def one_sum_at_a_time(count, nines, generator):
    """Build each chain place by place, so that nothing has to be thrown away."""
    draw = lambda low, high: int(torch.randint(low, high, (1,), generator=generator))
    numbers = []
    while len(numbers) < count:
        start = draw(nines, 5)
        a, b = [draw(0, 10) for _ in range(5)], [draw(0, 10) for _ in range(5)]
        a[start] = draw(1, 10)
        b[start] = draw(10 - a[start], 10)
        for step in range(1, nines + 1):
            b[start - step] = 9 - a[start - step]
        if w51.longest_chain(torch.tensor([a]), torch.tensor([b])).item() == nines:
            numbers.append((a, b))
    return tuple(torch.tensor(part) for part in zip(*numbers, strict=True))


@pytest.mark.parametrize("answer", [w51.carry_chains, one_sum_at_a_time])
def test_check_accepts_correct_chains(answer):
    w51.check_sums(answer)


def test_ties_and_small_requests():
    assert (w51.keep_largest(torch.full((3, 4), -2.0), 0.25) == -2).sum() == 3
    for seed in range(50):
        a, b = w51.carry_chains(1, 4, generator(seed))
        assert a.shape == b.shape == (1, 5)


def at_least(count, nines, generator):
    a, b = w51.random_sums(200 * count, generator)
    a, b = torch.cat([a, w51.carry_chains(50, 4, generator)[0]]), torch.cat([b, a[:50]])
    found = w51.longest_chain(a, b) >= nines
    a, b = a[found], b[found]
    return (a[:count], b[:count]) if len(a) >= count else w51.carry_chains(count, 4, generator)


def always_the_same_place(count, nines, generator):
    """The other pairs are random, so a second carry can hide that the chain never moves."""
    a, b = (torch.randint(10, (20 * count, 5), generator=generator) for _ in range(2))
    b[:, 4 - nines : 4] = 9 - a[:, 4 - nines : 4]
    found = (w51.longest_chain(a, b) == nines) & (a[:, 4] + b[:, 4] > 9)
    return a[found][:count], b[found][:count]


def forgets_the_generator(count, nines, generator):
    return w51.carry_chains(count, nines, torch.default_generator)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "Something has to carry"),
        (at_least, "more than 0 nines"),
        (always_the_same_place, "start at any place"),
        (forgets_the_generator, "Pass `generator`"),
        (lambda c, n, g: w51.random_sums(c, g), "Something has to carry"),
        (lambda c, n, g: tuple(x[:, :3] for x in w51.carry_chains(c, n, g)), r"\[count, 5\]"),
        (lambda c, n, g: tuple(x + 1 for x in w51.carry_chains(c, n, g)), "one digit"),
        (lambda c, n, g: tuple(x[:1].expand(c, 5) for x in w51.carry_chains(c, n, g)), "any place"),
    ],
)
def test_check_names_wrong_chains(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w51.check_sums(mistake)


# Sums and networks


def number(digits):
    return (digits * 10 ** torch.arange(digits.shape[1] - 1, -1, -1)).sum(1)


def test_addition_and_the_rule_that_gives_up():
    a, b = w51.random_sums(50_000, generator())
    answer, chain = w51.add(a, b), w51.longest_chain(a, b)
    assert_close(number(answer), number(a) + number(b))
    for nines in range(4):
        right = (w51.add(a, b, nines) == answer).all(1)
        assert_close(right, chain <= nines)
    often = torch.tensor(w51.how_often())
    counted = torch.tensor([(chain == nines).double().mean().item() for nines in range(5)])
    assert_close(counted, often, atol=6e-3, rtol=0)


def test_the_example_in_the_guide_has_a_chain_of_three():
    first, second = (int(row) for row in re.findall(r"(?m)^(?:  |\+ )(\d{5})$", GUIDE)[:2])
    a, b = (torch.tensor([[int(digit) for digit in str(n)]]) for n in (first, second))
    assert w51.longest_chain(a, b).item() == 3
    assert f"  {first + second}\n" in GUIDE


def test_the_fast_step_is_the_same_step():
    networks = {name: w.clone() for name, w in w51.start(2).items()}
    expected = w51.shrink(networks, 0.1)
    w51.shrink_together(networks, 0.1)
    for name, weights in expected.items():
        assert torch.equal(networks[name], weights)


def test_a_network_learns_with_its_zeros_held():
    size, w51.BATCH = w51.BATCH, 16
    try:
        pruned = w51.shrink(w51.start(1), 0.1)
        trained = w51.train(pruned, steps=3, hold_zeros=True)
    finally:
        w51.BATCH = size
    assert not torch.equal(trained["token"], pruned["token"])
    for name in w51.MATRICES:
        assert (trained[name][pruned[name] == 0] == 0).all()


def test_the_saved_cut_is_the_one_in_the_training_code():
    networks = w51.saved_networks()
    for share, kind in ((0.1, "pruned 10%"), (0.05, "pruned 5%")):
        cut = {name: weights.clone() for name, weights in networks["dense"].items()}
        w51.shrink_together(cut, share)
        for name in w51.MATRICES:
            assert torch.equal(cut[name] != 0, networks[kind][name] != 0)


def test_the_stuck_network_mixes_up_two_digits():
    networks = w51.saved_networks()
    alike = {}
    for kind, made in networks.items():
        for number, digits in enumerate(made["token"][:, :10]):
            pairs = [
                (i, j) for j in range(10) for i in range(j) if torch.equal(digits[i], digits[j])
            ]
            if pairs:
                alike[kind, number] = pairs
    assert alike.pop(("pruned 10%", w51.STUCK)) == [(0, 9)]
    assert [kind for kind, _ in alike] == [
        "pruned 5%"
    ] * 2 and "only two of them mix up digits" in GUIDE
    # The best guess if a 9 looks like a 0: for each pair of digits, the most common sum
    looks = {}
    for a in range(10):
        for b in range(10):
            looks.setdefault((a % 9, b % 9), []).append(a + b)
    best = sum(max(sums.count(some) for some in sums) for sums in looks.values()) / 100
    assert f"can get more than {100 * best**5:.0f}% of random sums" in GUIDE


# The saved result and the guide


@pytest.fixture(scope="module")
def result():
    return core.saved("W51")


def test_the_guide_quotes_the_second_training(result):
    again, first = core.saved("W51_again"), result["scores"]
    small, before = again["sparse 5%"], first["sparse 5%"]
    assert min(small["random"]) == small["random"][4] and span(small["random"][4]) == "63"
    assert span(before["random"][4]) == "98.2" and "got 63% of random sums instead of 98%" in GUIDE
    for some in (small, before):  # the gap between random sums and long chains
        assert all(a > 0.98 and b < 0.7 for a, b in zip(some["random"][:4], some["3 nines"][:4]))
    assert max(again["pruned 5%"]["random"]) < 0.001
    assert span(again["pruned 10%"]["random"][w51.STUCK]) == "79" and "reached only 79%" in GUIDE


def test_the_guide_quotes_the_rescue(result):
    row = result["the stuck network"]
    assert (
        "gets {:.0f}% of the sums that have a 0 or a 9 in them, and {:.0f}% of the others".format(
            *(100 * share for share in row.values())
        )
        in GUIDE
    )
    found = core.saved("W51_rescue")
    assert (
        span(found["with a 0"][0]) == "98.2 to 98.4" and "it got 98.2 to 98.4% each time" in GUIDE
    )
    assert span(found["as it was"][0]) == "22 to 23" and "stuck at 22 to 23%" in GUIDE
    assert (
        round(100 * sorted(found["with a 9"][0])[2]) == 82 and "instead of the 0, it's 82%" in GUIDE
    )
    assert "network 5" in w51.digit_table() and w51.STUCK == 4


def test_the_saved_scores_belong_to_the_saved_networks(result):
    a, b = w51.carry_chains(800, 3, generator(5))
    fresh = w51.right(w51.saved_networks()["sparse 5%"], a, b)
    assert_close(fresh, result["scores"]["sparse 5%"]["3 nines"], atol=0.07, rtol=0)


def test_the_extra_training_leaves_a_fifth_of_the_sums_out():
    a, b = w51.random_sums(20_000, generator())
    out = w51.held_out(a, b)
    assert torch.equal(out, w51.held_out(b, a))  # the order doesn't matter
    assert 0.19 < out.double().mean() < 0.21
    for nines in range(5):
        assert 0.15 < w51.held_out(*w51.carry_chains(4000, nines, generator(nines))).double().mean()


def test_four_rules_that_cannot_add():
    a, b = w51.carry_chains(2000, 4, generator())
    three, some = w51.carry_chains(2000, 3, generator()), w51.random_sums(20_000, generator())
    scores = w51.rules({"4 nines": (a, b), "3 nines": three, "random": some})
    assert scores["assumes two nines"]["3 nines"] == 1
    assert scores["assumes two nines"]["random"] == pytest.approx(0.01, abs=0.004)
    assert scores["gives up after one nine"]["4 nines"] == 0
    assert scores["10000 and the last digit"]["4 nines"] == 1
    assert scores["always 100000"]["4 nines"] == pytest.approx(0.2, abs=0.03)
    assert set(number(w51.add(a, b)).tolist()) == set(range(100_000, 100_009))


def span(scores):
    return w51.percent(scores)


def test_the_guide_quotes_the_saved_result(result):
    scores, seen = result["scores"], result["in a million random sums"]
    small, tenth, full, cut = (
        scores[kind] for kind in ("sparse 5%", "sparse 10%", "dense", "pruned 10%")
    )
    assert "98.2 to 99.4%" in GUIDE and span(small["random"]) == "98.2 to 99.4"
    assert "32 to 53%" in GUIDE and span(small["3 nines"]) == "32 to 53"
    assert "73 to 100% with three nines, against 74 to 100%" in GUIDE
    assert span(tenth["3 nines"]) == "73 to 100" and span(full["3 nines"]) == "74 to 100"
    rules = result["rules"]
    gives_up = rules["gives up after one nine"]["random"]
    assert gives_up == pytest.approx(1 - sum(seen[2:]) / 1e6, abs=5e-4)
    assert f"gets {100 * gives_up:.1f}% of random sums" in GUIDE
    assert rules["assumes two nines"]["3 nines"] == 1 and "only 1% of the random ones" in GUIDE
    assert round(100 * rules["assumes two nines"]["random"]) == 1
    assert all(rule["random"] < 0.02 or rule["3 nines"] == 0 for rule in rules.values())
    assert rules["10000 and the last digit"]["4 nines"] == 1
    assert result["cut, not trained again"]["10%"] == [0] * 5
    *four, stuck = sorted(cut["random"], reverse=True)
    assert min(four) > 0.95 and round(100 * stuck) == 22
    assert "39 to 52%" in GUIDE and span(sorted(cut["3 nines"])[1:]) == "39 to 52"
    assert max(scores["pruned 5%"]["random"]) < 0.001
    worst = min(range(5), key=lambda seed: full["3 nines"][seed])
    assert round(100 * full["random"][worst], 1) == 99.9
    assert [round(count) for count in seen[3:]] == [855, 45] and "855 have three nines" in GUIDE
    assert round(seen[3] * result["sums in training"] / 1e6, -2) == 2600
    assert result["weights"]["sparse 5%"] == 5046
    count = lambda kind: sum((w51.saved_networks()[kind][n] != 0).sum((1, 2)) for n in w51.MATRICES)
    assert int((count("pruned 10%") - count("sparse 10%")).max()) == 20
    assert "up to 20 weights more" in GUIDE
    more = scores["sparse 5%, more chains"]
    a, b = w51.carry_chains(4_000, 3, generator())  # what the learner runs
    new = w51.held_out(a, b)
    found = w51.right(w51.saved_networks()["sparse 5%, more chains"], a[new], b[new])
    assert int(new.sum()) == 758 and "Three of the five get all 758 sums right" in GUIDE
    assert sorted(round(758 * share) for share in found) == [716, 756, 758, 758, 758]
    assert "98.0 to 100%" in GUIDE and span(more["random"]) == "98.0 to 100"


def test_the_broken_test_does_what_the_guide_says():
    a, b = broken()(4000, 3, generator(1))
    scores = w51.right(w51.saved_networks()["sparse 5%"], a, b)
    assert_close([min(scores), max(scores)], [0.41, 0.74], atol=0.04, rtol=0)
    assert "now get 41 to 74%" in GUIDE
    assert w51.rules({"3 nines": (a, b)})["gives up after one nine"]["3 nines"] == 1


def test_the_figure_draws(result):
    w51.draw(result)
