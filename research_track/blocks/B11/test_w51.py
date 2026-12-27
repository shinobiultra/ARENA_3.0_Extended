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


@pytest.mark.parametrize(
    "answer",
    [
        w51.carry_chains,
        one_sum_at_a_time,
        lambda *given: list(w51.carry_chains(*given)),
        lambda *given: torch.stack(w51.carry_chains(*given)),
    ],
)
def test_check_accepts_correct_chains(answer):
    w51.check_sums(answer)


@pytest.mark.parametrize("form", [list, torch.stack])
def test_the_experiment_takes_every_form_of_your_answers(form):
    sums = w51.tests(lambda *given: form(w51.carry_chains(*given)))
    for (a, b), (ours_a, ours_b) in zip(sums.values(), w51.tests().values(), strict=True):
        assert torch.equal(a, ours_a) and torch.equal(b, ours_b)


def stops_early(count, nines, generator):
    """Fine for the 400 sums of a small check, but the experiment asks for 4,800."""
    return w51.carry_chains(min(count, w51.CHAINS), nines, generator)


def test_the_experiment_never_runs_on_too_few_sums(monkeypatch):
    sums = w51.tests()
    assert [len(a) for a, _ in sums.values()] == [4_000] + 4 * [w51.CHAINS]
    with pytest.raises(AssertionError, match=r"asked for 4,800 sums, and you return 800\."):
        w51.tests(stops_early)
    monkeypatch.setattr(w51, "held_out", lambda a, b: torch.arange(len(a)) < 146)
    with pytest.raises(AssertionError, match="Only 146 of these sums"):
        w51.tests()


def test_small_requests():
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


def five_plus_five(count, nines, generator):
    """The other pairs may only add up to less than nine, so every carry comes from 5 + 5."""
    low = torch.tensor([[x, y] for x in range(9) for y in range(9 - x)])
    pairs = low[torch.randint(len(low), (4 * count, 5), generator=generator)]
    a, b = pairs.unbind(2)
    start = torch.randint(nines, 5, (len(a),), generator=generator)
    rows = torch.arange(len(a))
    a[rows, start] = b[rows, start] = 5
    for step in range(1, nines + 1):
        a[rows, start - step] = torch.randint(10, (len(a),), generator=generator)
        b[rows, start - step] = 9 - a[rows, start - step]
    found = w51.longest_chain(a, b) == nines
    return a[found][:count], b[found][:count]


def forgets_the_generator(count, nines, generator):
    return w51.carry_chains(count, nines, torch.default_generator)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (broken(), "nothing carries. With `nines=0`"),
        (at_least, "more than 0 nines"),
        (always_the_same_place, "start at any place"),
        (forgets_the_generator, "Pass `generator`"),
        (five_plus_five, "any two digits that carry"),
        (stops_early, r"asked for 4,800 sums, you return only 800\."),
        (lambda c, n, g: w51.random_sums(c, g), "nothing carries"),
        (lambda c, n, g: w51.carry_chains(c, 0, g), "Just to the right of the nines"),
        (lambda c, n, g: tuple(x[:, :3] for x in w51.carry_chains(c, n, g)), r"\[count, 5\]"),
        (lambda c, n, g: tuple(x + 1 for x in w51.carry_chains(c, n, g)), "one digit"),
        (lambda c, n, g: tuple(x[:1].expand(c, 5) for x in w51.carry_chains(c, n, g)), "any place"),
    ],
)
def test_check_names_wrong_chains(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w51.check_sums(mistake)


def one_twin_at_a_time(a, b, nines):
    """Try each place, and keep the change that breaks the long chain."""
    twins = []
    for row in torch.stack([a, b], dim=1):
        for place in range(nines, 5):
            new = row.clone()
            new[:, place] = 9 - new[:, place]
            carries = row[:, place].sum() > 9 and (row[:, place - nines : place].sum(0) == 9).all()
            if carries and w51.longest_chain(new[:1], new[1:]).item() < nines:
                twins.append(new)
    twins = torch.stack(twins)
    return twins[:, 0], twins[:, 1]


@pytest.mark.parametrize(
    "answer",
    [
        w51.stop_carry,
        one_twin_at_a_time,
        lambda *given: list(w51.stop_carry(*given)),
        lambda *given: torch.stack(w51.stop_carry(*given)),
    ],
)
def test_check_accepts_correct_twins(answer):
    w51.check_twins(answer)


def in_place(a, b, nines):
    new = w51.stop_carry(a, b, nines)
    a.copy_(new[0])
    b.copy_(new[1])
    return a, b


def last_place_only(a, b, nines):
    a, b = a.clone(), b.clone()
    a[:, -1], b[:, -1] = 9 - a[:, -1], 9 - b[:, -1]
    return a, b


def every_carry(a, b, nines):
    return tuple(torch.where(a + b > 9, 9 - digits, digits) for digits in (a, b))


def one_less(a, b, nines):
    """Take just as much away as it needs."""
    changed = w51.stop_carry(a, b, nines)[0] != a
    return torch.where(changed, 0, a), torch.where(changed, 8, b)


@pytest.mark.parametrize(
    ("mistake", "message"),
    [
        (in_place, "Clone them first"),
        (lambda a, b, n: (a, b), "still passes through"),
        (last_place_only, "still passes through"),
        (every_carry, "Change one pair"),
        (lambda a, b, n: tuple(9 - x for x in (a, b)), "Change one pair"),
        (one_less, "nine minus the digit"),
        (lambda a, b, n: w51.stop_carry(a, b, n)[0], "both numbers"),
    ],
)
def test_check_names_wrong_twins(mistake, message):
    with pytest.raises(AssertionError, match=message):
        w51.check_twins(mistake)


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


def test_a_rule_that_does_not_look_below_the_nines_never_gets_a_pair():
    for nines in (2, 3, 4):
        chains = w51.carry_chains(500, nines, generator(nines))
        twins = w51.stop_carry(*chains, nines)
        for guess in (0, 1):
            comes, stops = (w51.rule(*sums, guess) for sums in (chains, twins))
            assert not (comes & stops).any()
        assert w51.rule(*twins, 0).all() and w51.rule(*chains, 1).double().mean() > 0.99


def test_the_step_keeps_the_largest_sizes_and_ties():
    networks = w51.start(2)
    before = {name: weights.clone() for name, weights in networks.items()}
    w51.shrink(networks, 0.1)
    for name in w51.MATRICES:
        for old, new in zip(before[name], networks[name], strict=True):
            kept = new != 0
            assert int(kept.sum()) == round(0.1 * old.numel()) and torch.equal(new[kept], old[kept])
            assert old[kept].abs().min() > old[~kept].abs().max()
    networks["token"][:] = 2.0
    w51.shrink(networks, 0.1)
    assert (networks["token"] == 2).all()


def test_a_network_learns_with_its_zeros_held():
    size, w51.BATCH = w51.BATCH, 16
    try:
        pruned = w51.start(1)
        w51.shrink(pruned, 0.1)
        trained = w51.train(pruned, steps=3, hold_zeros=True)
    finally:
        w51.BATCH = size
    assert not torch.equal(trained["token"], pruned["token"])
    for name in w51.MATRICES:
        assert (trained[name][pruned[name] == 0] == 0).all()


def test_the_saved_cut_is_the_one_in_the_training_code():
    networks = w51.saved_networks()
    for kind, share in (("pruned 10%", 0.1), ("pruned 5%", 0.05)):
        cut = {name: weights.clone() for name, weights in networks["dense"].items()}
        w51.shrink(cut, share)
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
    assert {kind for kind, _ in alike} == {"pruned 5%"}
    # The best guess if a 9 looks like a 0: for each pair of digits, the most common sum
    looks = {}
    for a in range(10):
        for b in range(10):
            looks.setdefault((a % 9, b % 9), []).append(a + b)
    best = sum(max(sums.count(some) for some in sums) for sums in looks.values()) / 100
    assert f"right at most {100 * best:.0f}% of the time" in GUIDE
    assert f"all five places in at most {100 * best**5:.0f}% of random sums" in GUIDE


# The saved results and the guide


@pytest.fixture(scope="module")
def result():
    return core.saved("W51")


def span(shares, digits=0):
    """The lowest and highest of several shares, as the guide writes them."""
    return " to ".join(f"{100 * share:.{digits}f}" for share in (min(shares), max(shares)))


def test_the_saved_scores_belong_to_the_saved_networks(result):
    a, b = w51.tests()["3 nines"]
    fresh = w51.right(w51.saved_networks()["sparse 5%"], a, b)
    assert_close(fresh, result["scores"]["sparse 5%"]["3 nines"], atol=2e-3, rtol=0)


def test_your_chains_never_occur_in_the_extra_training_sums():
    a, b = w51.random_sums(20_000, generator())
    out = w51.held_out(a, b)
    assert torch.equal(out, w51.held_out(b, a))  # the order doesn't matter
    assert 0.19 < out.double().mean() < 0.21
    for name, sums in w51.tests().items():
        assert len(sums[0]) == (4_000 if name == "random sums" else 800)
        assert name == "random sums" or w51.held_out(*sums).all()


def test_the_guide_quotes_the_first_result(result):
    small, full, more = (result["scores"][kind] for kind in ("sparse 5%", "dense", w51.MORE))
    assert f"get {span(small['random sums'], 1)}%" in GUIDE
    weights = w51.saved_networks()["sparse 5%"]
    never = sum(made[0].numel() for name, made in weights.items() if name not in w51.MATRICES)
    assert f"never cut the {never} biases and scales" in GUIDE
    assert f"three nines, they get {span(small['3 nines'])}%" in GUIDE
    assert min(full["3 nines"][:4]) == 1 and round(100 * full["3 nines"][4]) == 74
    assert round(100 * full["random sums"][4], 1) == 99.9
    assert "gets 99.9% of random sums and 74% with three nines" in GUIDE
    extra = [f"{100 * share:.0f}" for share in more["3 nines"]]
    assert f"they get {', '.join(extra[:4])} and {extra[4]}%." in GUIDE
    seen = result["in a million random sums"]
    assert round(seen[3]) == 855 and "only about 855 have three nines" in GUIDE
    assert round(seen[3] * result["sums in training"] / 1e6, -2) == 2600
    assert result["rule"]["random sums"] == pytest.approx(0.99, abs=0.002)
    assert 1 - sum(seen[2:]) / 1e6 == pytest.approx(0.987, abs=5e-4)
    assert result["rule"]["2 nines"] == result["rule"]["3 nines"] == 0
    assert result["weights"]["sparse 5%"] == [5046] * 5


def test_the_mistakes_on_random_sums_hold_a_lead():
    pair = w51.tests()["random sums"]
    long = w51.longest_chain(*pair) >= 2
    wrong = ~w51.correct(w51.saved_networks()["sparse 5%"], *pair)
    found = int(long.sum()), len(long), int(wrong[:, long].sum()), int(wrong.sum())
    assert "(39 of 4,000 sums, 40 of 234 mistakes)" in GUIDE and found == (39, 4_000, 40, 234)
    assert "Only 1 in 100 of them has a chain of two or more nines, but 1 in 6 of" in GUIDE
    assert round(found[1] / found[0], -1) == 100 and round(found[3] / found[2]) == 6


def test_the_guide_quotes_the_twins():
    found = core.saved("W51_twins")
    more, both, small = (found["networks"][kind] for kind in (w51.MORE, w51.BOTH, "sparse 5%"))
    assert found["example"]["24532 + 55461 = 79993"][4] == 80993 and "says 80993" in GUIDE
    assert f"get {span(more['chains'])}% of the chains. How many" in GUIDE
    assert [f"{100 * share:.0f}" for share in more["twins"][3:]] == ["42", "6"]
    assert "gets 94% of the chains and 6% of their twins, and network 4 gets 42%" in GUIDE
    assert min(*more["both right"][:2], *more["chains"][:4]) > 0.99
    guess = found["rules"]["a rule that expects a carry"]
    assert [guess[name] for name in ("chains", "twins", "both right")] == [[1], [0], [0]]
    assert round(100 * guess["random sums"][0]) == 98
    assert "gets 98% of random sums and all 800 chains with three nines" in GUIDE
    right = {name: int(w51.rule(*pair, guess=1).sum()) for name, pair in w51.tests().items()}
    assert right["3 nines"] == w51.CHAINS == 800 > right["2 nines"]
    assert f"only {span(small['both right'])}% of the pairs, and a coin" in GUIDE
    pairs = sorted(both["both right"], reverse=True)
    assert len(pairs) == 10 and round(100 * pairs[6]) == 99
    assert "Seven of the ten get 99 to 100% of the pairs, and one gets 88%" in GUIDE
    assert [f"{100 * share:.0f}" for share in pairs[7:]] == ["88", "30", "28"]
    weak = [net for net in range(10) if both["both right"][net] < 0.5]
    assert all(abs(both["chains"][net] - both["twins"][net]) < 0.05 for net in range(10))
    assert [f"{100 * both['random sums'][net]:.0f}" for net in weak] == ["90", "95"]


def test_we_counted_the_twins_that_were_in_training():
    chains = w51.tests()["3 nines"]
    twins = w51.stop_carry(*chains, 3)
    assert w51.held_out(*chains).all() and not w51.held_out(*twins).all()
    for with_twins in (False, True):  # no extra sum comes from the fifth that we kept out
        generator = torch.Generator().manual_seed(0)
        for step in range(3):
            a, b = w51.extra_sums(step, 0, 51, with_twins, generator)
            assert len(a) == 51 and not w51.held_out(a, b).any()
            passes = w51.longest_chain(a, b) == 2 + step % 3
            assert passes.all() if not with_twins else 0 < int(passes.sum()) < 51
    met = core.saved("W51_twins")["met in training"]
    assert f"had met {min(met['twins'])} to {max(met['twins'])} of our 800 twins" in GUIDE
    changes = zip(met["pairs"], met["pairs without them"], strict=True)
    assert max(abs(old - new) for old, new in changes) < 0.002
    assert "no score changes by more than 0.2 points" in GUIDE


def test_the_guide_quotes_the_second_training():
    again = core.saved("W51_again")
    twins = [f"{100 * share:.0f}" for share in again[w51.MORE]["twins"]]
    assert f"then it was {', '.join(twins[:4])} and {twins[4]}% of the twins" in GUIDE
    both = [*core.saved("W51_twins")["networks"][w51.MORE]["twins"], *again[w51.MORE]["twins"]]
    assert sum(share < 0.9 for share in both) == 6 and "six of the ten fail" in GUIDE
    assert sum(share < 0.9 for share in both[:5]) == 2 and "The other three pass, if" in GUIDE
    assert round(100 * again["pruned 10%"]["random sums"][w51.STUCK]) == 79
    assert again["numbers left for 0 and 9"] == [0, 1]
    assert "nothing for its 0 again, but one number for its 9, and it got 79%" in GUIDE
    assert min(again[w51.MORE]["chains"]) > 0.97
    small = again["sparse 5%"]
    assert f"second training, it was {span(small['both right'])}%" in GUIDE
    assert round(100 * small["random sums"][4]) == 63 and "got 63% of random sums" in GUIDE
    assert min(small["random sums"][:4]) > 0.98 and max(small["chains"]) < 0.7


def test_the_guide_quotes_the_stuck_network(result):
    a, b = (100 * share for share in result["the stuck network"].values())
    assert f"gets {a:.0f}% of the sums that have a 0 or a 9 in them, and {b:.0f}%" in GUIDE
    *four, stuck = sorted(result["scores"]["pruned 10%"]["random sums"], reverse=True)
    assert min(four) > 0.95 and round(100 * stuck) == 22 and w51.STUCK == 4
    assert max(result["scores"]["pruned 5%"]["random sums"]) < 0.002
    found = core.saved("W51_rescue")
    some, chains = found["the 0 keeps 1"]
    assert span(some, 1) == "98.2 to 98.4" and f"With three nines it's {span(chains)}%" in GUIDE
    others = found["the other four"][1]
    generator = torch.Generator().manual_seed(0)  # the sums on which we scored the five copies
    sums = w51.random_sums(4000, generator), w51.carry_chains(800, 3, generator)
    fresh = [w51.right(w51.saved_networks()["pruned 10%"], *test) for test in sums]
    for scores, saved in zip(fresh, found["the other four"], strict=True):
        assert scores[: w51.STUCK] == pytest.approx(saved, abs=2e-3)
        assert scores[w51.STUCK] < 0.25
    assert f"and the other four get {span(others)}% of the same sums" in GUIDE
    assert f"got stuck at {span(found['as it was'][0])}%" in GUIDE
    one, three = (sorted(found[f"the 9 keeps {count}"][0])[2] for count in (1, 3))
    assert f"it's {100 * one:.0f}%, and if it keeps three, it's {100 * three:.0f}%" in GUIDE
    assert f"they get {span(found['cut slowly to 5%'][0])}% of random sums" in GUIDE


def test_the_broken_test_does_what_the_guide_says():
    a, b = w51.tests(broken())["3 nines"]
    scores = w51.right(w51.saved_networks()["sparse 5%"], a, b)
    assert f'With "3 nines" the small ones now get {span(scores)}%' in GUIDE
    assert w51.rule(a, b).all()


def test_the_output_and_the_figure(result):
    assert "a rule that gives up after one nine" in w51.summary(result)
    assert "both right" in w51.twin_summary(core.saved("W51_twins"))
    assert "network 5" in w51.digit_table()
    w51.draw(result)
