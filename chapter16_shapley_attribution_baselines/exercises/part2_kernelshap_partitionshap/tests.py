"""Tests for 16.2: brute-force arrival orders, hand-worked games and an independent regression. CPU, a few seconds."""

import itertools
import math
from collections import Counter
from collections.abc import Callable, Mapping

import numpy as np
import torch as t

# Four players, empty score 2. By hand: a single, two pairs and a triple, each paid when all its members are present.
HAND_DIVIDENDS = {
    frozenset({0}): 1.0,
    frozenset({3}): -2.0,
    frozenset({0, 1}): 4.0,
    frozenset({1, 3}): -1.0,
    frozenset({1, 2, 3}): 6.0,
}
# Shapley shares every dividend equally: 1 + 2, 2 - 0.5 + 2, 2, -2 - 0.5 + 2.
HAND_SHAPLEY = [3.0, 3.5, 2.0, -0.5]


def _subsets(items) -> list[frozenset[int]]:
    items = sorted(items)
    return [frozenset(group) for size in range(len(items) + 1) for group in itertools.combinations(items, size)]


def _game(num_players: int, dividends: Mapping[frozenset[int], float], empty: float = 0.0) -> dict[frozenset[int], float]:
    return {c: empty + sum(value for term, value in dividends.items() if term <= c) for c in _subsets(range(num_players))}


def _random_game(num_players: int, seed: int) -> dict[frozenset[int], float]:
    draws = np.random.default_rng(seed).normal(size=2**num_players)
    return dict(zip(_subsets(range(num_players)), draws.tolist(), strict=True))


def _credits_in_orders(values: Mapping[frozenset[int], float], num_players: int, groups=None) -> list[float]:
    """Average what each player adds on arrival, over all orders in which every group arrives as one block."""
    groups = groups or [(player,) for player in range(num_players)]
    total, count = [0.0] * num_players, 0
    for group_order in itertools.permutations(groups):
        for blocks in itertools.product(*(itertools.permutations(group) for group in group_order)):
            queue = list(itertools.chain.from_iterable(blocks))
            count += 1
            for place, player in enumerate(queue):
                total[player] += values[frozenset(queue[: place + 1])] - values[frozenset(queue[:place])]
    return [credit / count for credit in total]


def _kernel(size: int, num_players: int) -> float:
    return (num_players - 1) / (math.comb(num_players, size) * size * (num_players - size))


def _reference_fit(num_players: int, coalitions, targets, row_weights, total: float) -> np.ndarray:
    """The constrained weighted fit without a multiplier: write the last credit as total minus the others."""
    masks = np.array([[float(player in c) for player in range(num_players)] for c in coalitions])
    root = np.sqrt(np.asarray(row_weights, dtype=float))
    left = (masks[:, :-1] - masks[:, -1:]) * root[:, None]
    right = (np.asarray(targets, dtype=float) - total * masks[:, -1]) * root
    others = np.linalg.lstsq(left, right, rcond=None)[0]
    return np.append(others, total - others.sum())


def _smallest_fit(num_players: int, coalitions, targets, row_weights, total: float) -> np.ndarray:
    """The same fit, and the smallest credits if several fit equally well: an equal split plus a change that adds up to 0."""
    masks = np.array([[float(player in c) for player in range(num_players)] for c in coalitions])
    root = np.sqrt(np.asarray(row_weights, dtype=float))
    equal, center = np.full(num_players, total / num_players), np.eye(num_players) - 1 / num_players
    left, right = (masks @ center) * root[:, None], (np.asarray(targets, dtype=float) - masks @ equal) * root
    return equal + center @ np.linalg.lstsq(left, right, rcond=1e-10)[0]


def _check(actual, expected, what: str, atol: float = 1e-4) -> None:
    actual, expected = t.as_tensor(actual, dtype=t.float64), t.as_tensor(expected, dtype=t.float64)
    assert actual.shape == expected.shape, f"{what}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}."
    assert t.allclose(actual, expected, atol=atol, rtol=0), f"{what}: expected {expected.tolist()}, got {actual.tolist()}."


def _raises(function: Callable, *args, **kwargs) -> bool:
    try:
        function(*args, **kwargs)
    except (ValueError, AssertionError):
        return True
    return False


# 1. One prompt, two explainers


def test_CountedScore(CountedScore: Callable):
    seen = []

    def score(coalition):
        seen.append(coalition)
        return 0.0 if len(coalition) == 1 else 10.0 * len(coalition) + sum(coalition)

    counted = CountedScore(score)
    assert counted.calls == 0, f"Nothing has been measured yet, so `calls` should be 0, not {counted.calls}."
    assert counted(frozenset({0, 2})) == 22.0, "The first time, ask `score_fn` and return its answer."
    assert counted(frozenset({1, 2})) == 23.0, "Two coalitions of the same size can have different scores."
    assert counted(frozenset({0, 2})) == 22.0 and counted(frozenset({2, 0})) == 22.0, "Return the remembered score."
    assert len(seen) == 2, f"Two different coalitions need two calls to `score_fn`, but it was called {len(seen)} times."
    assert counted(frozenset({1})) == 0.0 and counted(frozenset({1})) == 0.0
    assert len(seen) == 3, "A score of 0.0 has to be remembered as well. (Check whether the key is there, not whether the score is truthy.)"
    assert counted.calls == 3, f"`calls` should count the calls that reached `score_fn`: 3, not {counted.calls}."
    other = CountedScore(lambda coalition: -1.0)
    assert other(frozenset({0, 2})) == -1.0 and other.calls == 1, "Two CountedScore objects must not share their memory."
    print("All tests in `test_CountedScore` passed!")


def test_owen_values(owen_values: Callable):
    values = _game(4, HAND_DIVIDENDS, empty=2.0)
    _check(owen_values(values.__getitem__, 4, [(0, 1, 2, 3)]), HAND_SHAPLEY, "One group of everybody is ordinary Shapley")
    _check(owen_values(values.__getitem__, 4, [(0,), (1,), (2,), (3,)]), HAND_SHAPLEY, "One group per player is ordinary Shapley")
    # The triple 1-2-3 pays 6 when its last member arrives. Block (0, 1) is last in half of the orders, and then 1 gets it.
    _check(owen_values(values.__getitem__, 4, [(0, 1), (2, 3)]), [3.0, 4.5, 1.5, -1.0], "Groups (0, 1) and (2, 3), by hand")
    for num_players, seed, groups in (
        (4, 0, [(0, 3), (1, 2)]),
        (5, 1, [(0, 1, 2), (3, 4)]),
        (5, 2, [(4,), (0, 2), (1, 3)]),
        (6, 3, [(0, 5), (1, 2, 4), (3,)]),
    ):
        game = _random_game(num_players, seed)
        result = owen_values(game.__getitem__, num_players, groups)
        _check(result, _credits_in_orders(game, num_players, groups), f"Random game, groups {groups}, against all block orders")
    # Split 3 | 3, no order visits a coalition that has part of both groups: 28 of the 64 are enough.
    game, asked = _random_game(6, 4), set()

    def score(coalition):
        asked.add(frozenset(coalition))
        return game[frozenset(coalition)]

    owen_values(score, 6, [(0, 1, 2), (3, 4, 5)])
    assert len(asked) == 28, (
        f"With groups (0, 1, 2) and (3, 4, 5) the players only ever meet 28 different coalitions, and `score` was asked for "
        f"{len(asked)}. Ask only for the ones a player can really meet: that's what makes grouping cheap."
    )
    # Eight players have 40,320 orders, but only 128 contexts each: 2,048 questions if you ask for both sides every time.
    questions = 0

    def patient_score(coalition):
        nonlocal questions
        questions += 1
        assert questions <= 10_000, (
            "For eight players in one group, `score` was asked more than 10,000 times. Don't go through the arrival orders one by "
            "one: go through the coalitions a player can meet, and weight each by how often it meets them."
        )
        return float(len(coalition))

    _check(owen_values(patient_score, 8, [tuple(range(8))]), [1.0] * 8, "Eight players who each add 1")
    for wrong in ([(0, 1), (1, 2, 3)], [(0, 1), (3,)], [(0, 1), (2, 3, 4)]):
        assert _raises(owen_values, values.__getitem__, 4, wrong), (
            f"{wrong} doesn't put each of the players 0 to 3 in exactly one group: raise a ValueError."
        )
    print("All tests in `test_owen_values` passed!")


# 2. Move the boundary


def _split_rows(values, num_players: int) -> list[list[float]]:
    rows = [_credits_in_orders(values, num_players)]
    for boundary in range(1, num_players):
        groups = [tuple(range(boundary)), tuple(range(boundary, num_players))]
        rows.append(_credits_in_orders(values, num_players, groups))
    return rows


def test_boundary_scan(boundary_scan: Callable):
    values = _game(4, HAND_DIVIDENDS, empty=2.0)
    scan = boundary_scan(values.__getitem__, 4)
    # By hand: the triple 1-2-3 is whole in rows 0 and 1, cut 1 | 2-3 in row 2 and 1-2 | 3 in row 3.
    by_hand = [HAND_SHAPLEY, HAND_SHAPLEY, [3.0, 4.5, 1.5, -1.0], [3.0, 3.0, 1.5, 0.5]]
    _check(scan, by_hand, "Rows: no boundary, 0 | 123, 01 | 23, 012 | 3. Columns: the credits of players 0 to 3")
    game = _random_game(5, seed=5)
    _check(boundary_scan(game.__getitem__, 5), _split_rows(game, 5), "Boundary scan of a random five-player game")
    print("All tests in `test_boundary_scan` passed!")


def test_owen_from_dividends(owen_from_dividends: Callable):
    five_way = {frozenset({0, 1, 2, 3, 4}): 12.0}
    # Two groups touch it, and each gets 6: shared by 2 players and by 3.
    _check(owen_from_dividends(5, five_way, [(0, 1), (2, 3, 4)]), [3.0, 3.0, 2.0, 2.0, 2.0], "A five-way dividend of 12, cut 2 | 3")
    # A group that doesn't touch the interaction gets nothing and doesn't count.
    triple = {frozenset({0, 1, 2}): 12.0}
    _check(owen_from_dividends(5, triple, [(0, 3), (1, 2), (4,)]), [6.0, 3.0, 3.0, 0.0, 0.0], "A triple of 12, groups (0, 3), (1, 2), (4,)")
    for num_players, seed, groups in ((4, 6, [(0, 1, 2, 3)]), (5, 7, [(0, 4), (1, 2, 3)]), (6, 8, [(0, 5), (1, 2), (3, 4)])):
        rng = np.random.default_rng(seed)
        dividends = {c: float(rng.normal()) for c in _subsets(range(num_players)) if c}
        expected = _credits_in_orders(_game(num_players, dividends), num_players, groups)
        _check(owen_from_dividends(num_players, dividends, groups), expected, f"Random dividends, groups {groups}")
    print("All tests in `test_owen_from_dividends` passed!")


def test_neutralize(neutralize: Callable):
    table = _random_game(4, seed=9)
    before = dict(table)
    result = neutralize(table, word=1, while_hidden=3)
    assert table == before, "Return a new table and leave the one you were given as it is: the lesson still needs it."
    assert set(result) == set(before), f"Expected a score for each of the {len(before)} coalitions, got {len(result)}."
    for coalition, score in before.items():
        what, new = f"word=1, while_hidden=3, coalition {sorted(coalition)}", result[coalition]
        if 1 in coalition and 3 not in coalition:
            expected = before[coalition - {1}]
            assert abs(new - expected) < 1e-9, f"{what}: word 1 is there and word 3 isn't, so take the score without word 1."
        else:
            assert abs(new - score) < 1e-9, f"{what}: this score shouldn't change."
    changed = sum(abs(result[c] - before[c]) > 1e-9 for c in before)
    assert changed == 4, f"For four words, a quarter of the 16 scores should change, and {changed} did."
    other = neutralize(before, word=2, while_hidden=0)
    assert abs(other[frozenset({2, 3})] - before[frozenset({3})]) < 1e-9, "word=2, while_hidden=0: use both arguments."
    print("All tests in `test_neutralize` passed!")


# 3. Shapley by regression


def test_fit_credits(fit_credits: Callable):
    coalitions = [frozenset({0}), frozenset({1}), frozenset({0, 1})]
    # By hand: a + b + c = 6, and only a = 1, b = 2 make the first two rows exact, so the third can't be (it says 3.5).
    exact = fit_credits(3, coalitions[:2], [1.0, 2.0], [1.0, 1.0], 6.0)
    _check(exact, [1.0, 2.0, 3.0], "Two rows and the total determine three credits")
    # One row twice as heavy is the same as listing it twice.
    twice = fit_credits(3, [*coalitions, coalitions[2]], [1.0, 2.0, 3.5, 3.5], [1.0, 1.0, 1.0, 1.0], 6.0)
    heavy = fit_credits(3, coalitions, [1.0, 2.0, 3.5], [1.0, 1.0, 2.0], 6.0)
    _check(heavy, [1.2, 2.2, 2.6], "Three rows that disagree, the last with weight 2 (by hand)")
    _check(twice, [1.2, 2.2, 2.6], "The same row listed twice with weight 1")
    # Too few rows: the credits aren't determined, and the smallest ones split the rest equally.
    _check(fit_credits(3, coalitions[:1], [1.0], [1.0], 6.0), [1.0, 2.5, 2.5], "One row for three credits: the smallest solution")
    rng = np.random.default_rng(10)
    rows = _subsets(range(5))[1:-1]
    targets, weights = rng.normal(size=len(rows)).tolist(), rng.uniform(0.1, 3.0, size=len(rows)).tolist()
    result = fit_credits(5, rows, targets, weights, 1.7)
    assert abs(float(result.sum()) - 1.7) < 1e-4, f"The credits have to add up to `total` = 1.7, not {float(result.sum()):.4f}."
    _check(result, _reference_fit(5, rows, targets, weights, 1.7), "Five players, random targets and weights")
    print("All tests in `test_fit_credits` passed!")


def test_shapley_kernel(shapley_kernel: Callable):
    # By hand for four players: 3 / (4 * 1 * 3), 3 / (6 * 2 * 2), 3 / (4 * 3 * 1).
    _check([shapley_kernel(size, 4) for size in (1, 2, 3)], [0.25, 0.125, 0.25], "Kernel weights of sizes 1, 2, 3 among four players")
    for num_players in (3, 8):
        expected = [_kernel(size, num_players) for size in range(1, num_players)]
        _check([shapley_kernel(size, num_players) for size in range(1, num_players)], expected, f"Kernel weights, {num_players} players", atol=1e-9)
    print("All tests in `test_shapley_kernel` passed!")


def test_kernelshap(kernelshap: Callable):
    values = _game(4, HAND_DIVIDENDS, empty=2.0)
    everyone = _subsets(range(4))[1:-1]
    kernel = [_kernel(len(c), 4) for c in everyone]
    _check(kernelshap(values.__getitem__, 4, everyone, kernel), HAND_SHAPLEY, "All coalitions with the Shapley kernel: exact Shapley")
    rng = np.random.default_rng(11)
    game, rows = _random_game(5, seed=12), _subsets(range(5))[1:-1]
    chosen = [rows[i] for i in rng.permutation(len(rows))[:14]] + [rows[3], rows[3]]
    weights = rng.uniform(0.2, 2.0, size=len(chosen)).tolist()
    empty, full = game[frozenset()], game[frozenset(range(5))]
    expected = _reference_fit(5, chosen, [game[c] - empty for c in chosen], weights, full - empty)
    asked = set()

    def score(coalition):
        asked.add(frozenset(coalition))
        return game[frozenset(coalition)]

    _check(kernelshap(score, 5, chosen, weights), expected, "Some coalitions, one of them three times, with random weights")
    allowed = set(chosen) | {frozenset(), frozenset(range(5))}
    assert asked <= allowed, (
        f"`score` was asked for {len(asked - allowed)} coalitions that aren't in the sample. A model call you didn't budget for "
        "is what this method is supposed to avoid."
    )
    print("All tests in `test_kernelshap` passed!")


def test_weight_sweep(weight_sweep: Callable):
    game, num_players = _random_game(5, seed=13), 5
    renamed = {frozenset(num_players - 1 - player for player in c): value for c, value in game.items()}
    exponents = [-1.0, 0.0, 0.5, 1.0, 2.0]
    for label, values in (("a random game", game), ("the same game with the players in reverse", renamed)):
        rows = _subsets(range(num_players))[1:-1]
        empty, full = values[frozenset()], values[frozenset(range(num_players))]
        exact = np.array(_credits_in_orders(values, num_players))
        expected = []
        for exponent in exponents:
            weights = [_kernel(len(c), num_players) ** exponent for c in rows]
            fit = _reference_fit(num_players, rows, [values[c] - empty for c in rows], weights, full - empty)
            expected.append(np.abs(fit - exact).max())
        actual = weight_sweep(values.__getitem__, num_players, exponents)
        _check(actual, expected, f"Largest error for the exponents {exponents}, {label}")
    # Five players have only two different kernel weights (sizes 1 and 4, 2 and 3). Eight players have four.
    dividends = {frozenset({0}): 1.0, frozenset({1, 2, 3}): 6.0, frozenset({0, 3, 4, 5}): -8.0, frozenset({2, 4, 5, 6, 7}): 10.0}
    game, rows = _game(8, dividends, empty=1.0), _subsets(range(8))[1:-1]
    exact = np.array([sum(value / len(term) for term, value in dividends.items() if player in term) for player in range(8)])
    expected = []
    for exponent in (0.0, 1.0, 2.0):
        weights = [_kernel(len(c), 8) ** exponent for c in rows]
        fit = _reference_fit(8, rows, [game[c] - 1.0 for c in rows], weights, game[frozenset(range(8))] - 1.0)
        expected.append(np.abs(fit - exact).max())
    actual = weight_sweep(game.__getitem__, 8, [0.0, 1.0, 2.0])
    _check(actual, expected, "Eight players with interactions of three, four and five, exponents 0, 1 and 2")
    print("All tests in `test_weight_sweep` passed!")


# 4. Spend fewer calls


def _reference_draws(num_players: int, budget: int, by_kernel: bool, with_partner: bool, rng) -> list[frozenset[int]]:
    interior = _subsets(range(num_players))[1:-1]
    chances = np.array([_kernel(len(c), num_players) if by_kernel else 1.0 for c in interior])
    picks = iter(rng.choice(len(interior), size=4000, p=chances / chances.sum()).tolist())
    drawn, everyone = [], frozenset(range(num_players))
    while len(set(drawn)) < budget:
        coalition = interior[next(picks)]
        drawn += [coalition, everyone - coalition] if with_partner else [coalition]
    return drawn


def test_draw_coalitions(draw_coalitions: Callable):
    everyone = frozenset(range(5))
    for by_kernel, with_partner in itertools.product((False, True), repeat=2):
        how = f"by_kernel={by_kernel}, with_partner={with_partner}"
        samples = [list(draw_coalitions(5, 12, by_kernel=by_kernel, with_partner=with_partner, seed=seed)) for seed in range(400)]
        for sample in samples:
            assert all(isinstance(c, frozenset) and 0 < len(c) < 5 for c in sample), (
                f"{how}: draw frozensets, and never the empty or the full coalition."
            )
            assert len(set(sample)) == 12, f"{how}: a budget of 12 means 12 *different* coalitions, got {len(set(sample))}."
        counts = Counter(c for sample in samples for c in sample)
        if with_partner:
            for sample in samples:
                here = Counter(sample)
                assert all(here[c] == here[everyone - c] for c in here), (
                    f"{how}: every drawn coalition brings its partner, everyone outside it, as often as it is drawn itself."
                )
        else:
            balanced = sum(all(here[c] == here[everyone - c] for c in here) for here in map(Counter, samples))
            assert balanced < 40, (
                f"{how}: in {balanced} of 400 samples every coalition comes with its partner. Without `with_partner`, draw each "
                "coalition on its own."
            )
        assert len({frozenset(sample) for sample in samples}) > 100, f"{how}: different seeds should give different samples."
        assert samples[0] == list(draw_coalitions(5, 12, by_kernel=by_kernel, with_partner=with_partner, seed=0)), (
            f"{how}: the same seed should give the same sample."
        )
        assert max(len(sample) for sample in samples) > 12, (
            f"{how}: draw *with* replacement. A coalition that comes up again stays in the list a second time (it costs no call)."
        )
        # Compare how often singletons and size-2 coalitions come up with an independent sampler.
        rng = np.random.default_rng(0)
        reference = Counter(c for _ in range(400) for c in _reference_draws(5, 12, by_kernel, with_partner, rng))
        for size in (1, 2, 3, 4):
            share, expected = (
                sum(n for c, n in counter.items() if len(c) == size) / sum(counter.values()) for counter in (counts, reference)
            )
            assert abs(share - expected) < 0.04, (
                f"{how}: {share:.0%} of the draws have {size} players, expected about {expected:.0%}. "
                + ("Draw with chances proportional to the Shapley kernel." if by_kernel else "Every coalition should be equally likely.")
            )
        among = [counts[c] for c in _subsets(everyone) if len(c) == 2]
        assert max(among) < 1.6 * min(among), f"{how}: coalitions of the same size should come up about equally often."
    for budget, with_partner in ((31, False), (13, True)):
        assert _raises(draw_coalitions, 5, budget, by_kernel=True, with_partner=with_partner, seed=0), (
            f"Five players have 30 coalitions between the empty and the full one, and partners come two at a time: "
            f"budget={budget} with with_partner={with_partner} should raise a ValueError."
        )
    print("All tests in `test_draw_coalitions` passed!")


STUDY_GAMES = ["as it is", "singles and pairs only"]
STUDY_RECIPES = {  # by_kernel, with_partner, kernel weights in the fit
    "uniform draws": (False, False, True),
    "kernel draws": (True, False, False),
    "uniform + partner": (False, True, True),
    "kernel + partner": (True, True, False),
    "kernel used twice": (True, True, True),
}


def test_sampling_study(sampling_study: Callable, draw_coalitions: Callable):
    dividends = {frozenset({0, 1}): 3.0, frozenset({2, 4}): -2.0, frozenset({0}): 1.0, frozenset({0, 1, 2}): 9.0, frozenset({1, 2, 3, 4}): -9.0}
    pairs = {c: v for c, v in dividends.items() if len(c) < 3}
    budgets, seeds = [16, 28], [3, 11, 3, 40, 7]
    result = sampling_study(_game(5, dividends, empty=2.0).__getitem__, 5, budgets, seeds)
    assert list(result) == STUDY_GAMES, f"Expected the games {STUDY_GAMES}, got {list(result)}."
    for name, terms in zip(STUDY_GAMES, (dividends, pairs), strict=True):
        table = _game(5, terms, empty=2.0)
        exact = np.array(_credits_in_orders(table, 5))
        empty, full = table[frozenset()], table[frozenset(range(5))]
        assert set(result[name]) == set(STUDY_RECIPES), f"{name}: expected the recipes {list(STUDY_RECIPES)}, got {list(result[name])}."
        for recipe, (by_kernel, with_partner, kernel_rows) in STUDY_RECIPES.items():
            errors = t.as_tensor(result[name][recipe], dtype=t.float64)
            what = f"{name!r}, {recipe!r}"
            assert tuple(errors.shape) == (2, 5), f"{what}: expected one error per budget and seed, shape (2, 5), got {tuple(errors.shape)}."
            assert (errors >= 0).all(), f"{what}: an error is the largest *absolute* difference, so it can't be negative."
            # Your own sampler gives the rows, and an independent fit says what the error of each sample should be.
            for b, budget in enumerate(budgets):
                for s, seed in enumerate(seeds):
                    rows = draw_coalitions(5, budget, by_kernel=by_kernel, with_partner=with_partner, seed=seed)
                    weights = [_kernel(len(c), 5) if kernel_rows else 1.0 for c in rows]
                    fit = _smallest_fit(5, rows, [table[c] - empty for c in rows], weights, full - empty)
                    expected = np.abs(fit - exact).max()
                    assert abs(float(errors[b, s]) - expected) < 1e-4, (
                        f"{what}, budget {budget}, seed {seed}: your error is {float(errors[b, s]):.4f}, expected {expected:.4f}. "
                        f"This recipe draws with by_kernel={by_kernel}, with_partner={with_partner} and this very seed, gives each row "
                        f"{'the kernel as its weight' if kernel_rows else 'the same weight'}, and is compared with this game's own "
                        "Shapley values."
                    )
    print("All tests in `test_sampling_study` passed!")
