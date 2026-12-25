"""Tests for 16.1: hand-worked games and independent brute-force checks, all on a CPU in a fraction of a second.

Most tests use one three-player game whose every number below was worked out by hand:

    v({}) = 2   v({0}) = 5   v({1}) = 1   v({2}) = 2   v({0,1}) = 10   v({0,2}) = 4   v({1,2}) = 7   v({0,1,2}) = 12
"""

import itertools
import math
from collections.abc import Callable

import torch as t

HAND_GAME = {
    frozenset(): 2.0,
    frozenset({0}): 5.0,
    frozenset({1}): 1.0,
    frozenset({2}): 2.0,
    frozenset({0, 1}): 10.0,
    frozenset({0, 2}): 4.0,
    frozenset({1, 2}): 7.0,
    frozenset({0, 1, 2}): 12.0,
}
# d({1}) = 1 - 2 = -1, d({0,1}) = 10 - 2 - 3 + 1 = 6, d({0,1,2}) = 12 - (2 + 3 - 1 + 0 + 6 - 1 + 6) = -3, ...
HAND_DIVIDENDS = {
    frozenset({0}): 3.0,
    frozenset({1}): -1.0,
    frozenset({2}): 0.0,
    frozenset({0, 1}): 6.0,
    frozenset({0, 2}): -1.0,
    frozenset({1, 2}): 6.0,
    frozenset({0, 1, 2}): -3.0,
}
HAND_SHAPLEY = [4.5, 4.0, 1.5]


def _subsets(items) -> list[frozenset[int]]:
    items = sorted(items)
    return [frozenset(group) for size in range(len(items) + 1) for group in itertools.combinations(items, size)]


def _random_game(num_players: int, seed: int) -> dict[frozenset[int], float]:
    draws = t.randn(2**num_players, generator=t.Generator().manual_seed(seed), dtype=t.float64)
    return dict(zip(_subsets(range(num_players)), draws.tolist(), strict=True))


def _brute_force_shapley(values, num_players: int) -> t.Tensor:
    """An independent reference: walk through every arrival order and average what each arrival adds."""
    total = [0.0] * num_players
    for ordering in itertools.permutations(range(num_players)):
        for position, player in enumerate(ordering):
            total[player] += values[frozenset(ordering[: position + 1])] - values[frozenset(ordering[:position])]
    return t.tensor(total, dtype=t.float64) / math.factorial(num_players)


def _check(actual, expected, what: str) -> None:
    actual = t.as_tensor(actual, dtype=t.float64)
    expected = t.as_tensor(expected, dtype=t.float64)
    assert actual.shape == expected.shape, f"{what}: expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}."
    assert t.allclose(actual, expected, atol=1e-6, rtol=0), f"{what}: expected {expected.tolist()}, got {actual.tolist()}."


def _check_tensor(actual, expected, what: str) -> None:
    assert isinstance(actual, t.Tensor), (
        f"{what}: return a tensor with one entry per player, not a {type(actual).__name__} (`t.tensor(credits)` makes one). "
        "The next cells call .sum() and .item() on it."
    )
    _check(actual, expected, what)


def _check_table(actual, expected, what: str) -> None:
    assert isinstance(actual, dict), f"{what}: expected a dictionary, got {type(actual).__name__}."
    assert all(isinstance(key, frozenset) for key in actual), f"{what}: the keys should be frozensets."
    missing = [sorted(key) for key in expected if key not in actual]
    extra = [sorted(key) for key in actual if key not in expected]
    assert not missing and not extra, f"{what}: missing entries {missing}, unexpected entries {extra}."
    for key, value in expected.items():
        assert abs(float(actual[key]) - value) < 1e-9, f"{what}: entry {sorted(key)} should be {value}, got {actual[key]}."


# 1. Eight contexts


def test_all_coalitions(all_coalitions: Callable):
    for num_players in (1, 3, 5):
        coalitions = list(all_coalitions(num_players))
        assert all(isinstance(c, frozenset) for c in coalitions), "Every coalition should be a frozenset (a dictionary key)."
        assert len(coalitions) == 2**num_players, (
            f"{num_players} players have 2**{num_players} = {2**num_players} coalitions, counting the empty and the full "
            f"one; got {len(coalitions)}."
        )
        assert set(coalitions) == set(_subsets(range(num_players))), "Some coalition is missing, repeated or has a wrong player."
        sizes = [len(c) for c in coalitions]
        assert sizes == sorted(sizes), "Order the coalitions by size, starting with the empty one."
    print("All tests in `test_all_coalitions` passed!")


def test_coalition_values_from_function(coalition_values_from_function: Callable):
    # Two players can share a size but not a score, so a rule that only counts players fails.
    values = coalition_values_from_function(3, lambda coalition: 7.0 + sum(10.0**player for player in coalition))
    expected = {c: 7.0 + sum(10.0**player for player in c) for c in _subsets(range(3))}
    _check_table(values, expected, "Score table of 7 + 1 (player 0) + 10 (player 1) + 100 (player 2)")
    # Players 0 and 3 score only together, so adding up what single players score fails.
    values = coalition_values_from_function(4, lambda coalition: 5.0 * ({0, 3} <= set(coalition)))
    expected = {c: 5.0 if {0, 3} <= c else 0.0 for c in _subsets(range(4))}
    _check_table(values, expected, "Four players, 5 points if players 0 and 3 are both on")
    print("All tests in `test_coalition_values_from_function` passed!")


def test_standalone_effects(standalone_effects: Callable):
    # By hand: 5 - 2, 1 - 2, 2 - 2.
    _check_tensor(standalone_effects(HAND_GAME, num_players=3), [3.0, -1.0, 0.0], "Standalone effects in the hand-worked game")
    game = _random_game(4, seed=0)
    expected = [game[frozenset({i})] - game[frozenset()] for i in range(4)]
    _check_tensor(standalone_effects(game, num_players=4), expected, "Standalone effects in a random four-player game")
    print("All tests in `test_standalone_effects` passed!")


def test_leave_one_out_effects(leave_one_out_effects: Callable):
    # By hand: 12 - 7, 12 - 4, 12 - 10.
    _check_tensor(leave_one_out_effects(HAND_GAME, num_players=3), [5.0, 8.0, 2.0], "Leave-one-out effects in the hand-worked game")
    game = _random_game(4, seed=1)
    full = frozenset(range(4))
    expected = [game[full] - game[full - {i}] for i in range(4)]
    _check_tensor(leave_one_out_effects(game, num_players=4), expected, "Leave-one-out effects in a random four-player game")
    print("All tests in `test_leave_one_out_effects` passed!")


def test_marginal_effects(marginal_effects: Callable):
    by_hand = {
        0: {(): 3.0, (1,): 9.0, (2,): 2.0, (1, 2): 5.0},
        1: {(): -1.0, (0,): 5.0, (2,): 5.0, (0, 2): 8.0},
        2: {(): 0.0, (0,): -1.0, (1,): 6.0, (0, 1): 2.0},
    }
    for player, effects in by_hand.items():
        expected = {frozenset(context): effect for context, effect in effects.items()}
        _check_table(marginal_effects(HAND_GAME, num_players=3, player=player), expected, f"Effects of player {player}")
    game = _random_game(4, seed=4)
    expected = {c: game[c | {2}] - game[c] for c in _subsets({0, 1, 3})}
    _check_table(marginal_effects(game, num_players=4, player=2), expected, "Effects of player 2 in a random four-player game")
    print("All tests in `test_marginal_effects` passed!")


# 2. One fair number


def test_credits_in_order(credits_in_order: Callable):
    _check_tensor(credits_in_order(HAND_GAME, (0, 1, 2)), [3.0, 5.0, 2.0], "Arrival order (0, 1, 2)")
    _check_tensor(
        credits_in_order(HAND_GAME, (2, 0, 1)),
        [2.0, 8.0, 0.0],
        "Arrival order (2, 0, 1): entry i belongs to player i, whatever its place in the queue",
    )
    _check_tensor(credits_in_order(HAND_GAME, (1, 2, 0)), [5.0, -1.0, 6.0], "Arrival order (1, 2, 0)")
    print("All tests in `test_credits_in_order` passed!")


def test_permutation_shapley_values(permutation_shapley_values: Callable):
    _check_tensor(
        permutation_shapley_values(HAND_GAME, num_players=3, orderings=[(0, 1, 2), (2, 0, 1)]),
        [2.5, 6.5, 1.0],
        "Average of the two orders (0, 1, 2) and (2, 0, 1)",
    )
    _check_tensor(
        permutation_shapley_values(HAND_GAME, num_players=3, orderings=[(0, 1, 2), (0, 1, 2), (2, 0, 1), (1, 2, 0)]),
        [13 / 4, 17 / 4, 10 / 4],
        "An order that is listed twice counts twice",
    )
    _check_tensor(permutation_shapley_values(HAND_GAME, num_players=3), HAND_SHAPLEY, "All 3! orders (the default)")
    game = _random_game(5, seed=2)
    _check_tensor(
        permutation_shapley_values(game, num_players=5),
        _brute_force_shapley(game, 5),
        "All 5! orders of a random five-player game",
    )
    print("All tests in `test_permutation_shapley_values` passed!")


def test_arrival_weight(arrival_weight: Callable):
    # Count, over all orders, how often exactly this group is in the room when player 0 arrives.
    for num_players in (2, 4, 5):
        orders = list(itertools.permutations(range(num_players)))
        for size in range(num_players):
            context = set(range(1, size + 1))
            hits = sum(set(order[: order.index(0)]) == context for order in orders)
            weight = float(arrival_weight(size, num_players))
            assert abs(weight - hits / len(orders)) < 1e-12, (
                f"With {num_players} players, one particular context of size {size} comes up in {hits} of {len(orders)} "
                f"orders ({hits / len(orders):.4f}), but arrival_weight({size}, {num_players}) = {weight:.4f}."
            )
    print("All tests in `test_arrival_weight` passed!")


def test_exact_shapley_values(exact_shapley_values: Callable):
    _check_tensor(exact_shapley_values(HAND_GAME, num_players=3), HAND_SHAPLEY, "Shapley values of the hand-worked game")
    for num_players in (2, 4, 5):
        game = _random_game(num_players, seed=num_players)
        _check_tensor(
            exact_shapley_values(game, num_players=num_players),
            _brute_force_shapley(game, num_players),
            f"Shapley values of a random {num_players}-player game, against every arrival order",
        )
    incomplete = {coalition: value for coalition, value in HAND_GAME.items() if coalition != frozenset({0, 2})}
    try:
        exact_shapley_values(incomplete, num_players=3)
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError("A coalition is missing from this table: raise an error, don't treat its score as a number.")
    print("All tests in `test_exact_shapley_values` passed!")


def test_compare_answers(compare_answers: Callable):
    questions = ("on its own", "fair share", "ablated")
    # Player 0 earns 1 with player 1 and 1 with player 2: its effects are 0, 1, 1 and 2, and its fair share is 1.
    two_pairs = {c: 1.0 * ({0, 1} <= c) + 1.0 * ({0, 2} <= c) for c in _subsets(range(3))}
    # Each case: the game, the player, its effects by hand, the three answers, and in how many contexts each is exactly right.
    cases = (
        (HAND_GAME, 0, {(): 3.0, (1,): 9.0, (2,): 2.0, (1, 2): 5.0}, [3.0, 4.5, 5.0], [1, 0, 1]),
        (HAND_GAME, 1, {(): -1.0, (0,): 5.0, (2,): 5.0, (0, 2): 8.0}, [-1.0, 4.0, 8.0], [1, 0, 1]),
        (HAND_GAME, 2, {(): 0.0, (0,): -1.0, (1,): 6.0, (0, 1): 2.0}, [0.0, 1.5, 2.0], [1, 0, 1]),
        (two_pairs, 0, {(): 0.0, (1,): 1.0, (2,): 1.0, (1, 2): 2.0}, [0.0, 1.0, 2.0], [1, 2, 1]),
        (two_pairs, 1, {(): 0.0, (0,): 1.0, (2,): 0.0, (0, 2): 1.0}, [0.0, 0.5, 1.0], [2, 0, 2]),
    )
    for game, player, effects, answers, right in cases:
        result = compare_answers(dict(game), num_players=3, player=player)
        assert set(result) == {"model", "control"}, f"Return the keys 'model' and 'control', got {sorted(result)}."
        alone = [game[frozenset({i})] - game[frozenset()] for i in range(3)]
        control = {c: game[frozenset()] + sum(alone[i] for i in c) for c in game}
        expected = {
            "model": (game, {frozenset(context): effect for context, effect in effects.items()}, answers, right),
            "control": (control, {frozenset(context): alone[player] for context in effects}, [alone[player]] * 3, [4, 4, 4]),
        }
        for name, (want_scores, want_effects, want_answers, want_right) in expected.items():
            report, what = result[name], f"Player {player}, {name}"
            keys = {"scores", "effects", "answers", "exactly right"}
            assert set(report) == keys, f"{what}: the report needs the entries {sorted(keys)}, got {sorted(report)}."
            _check_table(report["scores"], want_scores, f"{what}, scores")
            _check_table(report["effects"], want_effects, f"{what}, effects")
            for key, wanted in (("answers", want_answers), ("exactly right", want_right)):
                assert set(report[key]) == set(questions), f"{what}: '{key}' should have the keys {questions}."
                _check([report[key][question] for question in questions], wanted, f"{what}, {key} {questions}")

    def counts(game, num_players):
        right = compare_answers(game, num_players=num_players, player=0)["model"]["exactly right"]
        return [right[question] for question in questions]

    # 0.1 + 0.2 isn't exactly 0.3 for a computer, but player 0 adds 0.2 in both contexts.
    rounding = {frozenset(): 0.0, frozenset({0}): 0.2, frozenset({1}): 0.1, frozenset({0, 1}): 0.1 + 0.2}
    _check(counts(rounding, 2), [2, 2, 2], "Effects that differ by a rounding error of 1e-17, exactly right")
    small = {coalition: 1e-4 * value for coalition, value in HAND_GAME.items()}
    _check(counts(small, 3), [1, 0, 1], "Player 0, all scores times 1e-4 (effects differ by 1e-4 or more), exactly right")
    print("All tests in `test_compare_answers` passed!")


def test_axiom_violations(axiom_violations: Callable):
    other = {c: 4.0 * (2 in c) + float(len(c) == 3) for c in _subsets(range(3))}  # total change 5

    def everyone_together(values, n):
        return values[frozenset(range(n))] - values[frozenset()]

    def leave_one_out(values, num_players):
        full = frozenset(range(num_players))
        return t.tensor([values[full] - values[full - {i}] for i in range(num_players)], dtype=t.float64)

    def rescaled(values, num_players):
        credits = leave_one_out(values, num_players)
        return credits * everyone_together(values, num_players) / credits.sum()

    def equal_split(values, num_players):
        return t.full((num_players,), everyone_together(values, num_players) / num_players, dtype=t.float64)

    def arrive_in_index_order(values, num_players):
        steps = [values[frozenset(range(i + 1))] - values[frozenset(range(i))] for i in range(num_players)]
        return t.tensor(steps, dtype=t.float64)

    def last_player_squared(values, num_players):
        return t.tensor([0.0] * (num_players - 1) + [everyone_together(values, num_players) ** 2], dtype=t.float64)

    def middle_player(values, num_players):
        return t.eye(num_players, dtype=t.float64)[1] * everyone_together(values, num_players)

    def index_times_minus_total(values, num_players):
        return -t.arange(num_players, dtype=t.float64) * everyone_together(values, num_players)

    summed = {c: HAND_GAME[c] + other[c] for c in HAND_GAME}
    rescaled_gap = (rescaled(summed, 3) - rescaled(HAND_GAME, 3) - rescaled(other, 3)).abs().max().item()
    # Each line is [adds up, dummy, symmetry, additivity] in the hand-worked game, whose total change is 10.
    cases = {
        "Shapley": (_brute_force_shapley, [0.0, 0.0, 0.0, 0.0]),
        "leave-one-out (credits 5, 8, 2)": (leave_one_out, [5.0, 0.0, 0.0, 0.0]),
        "all-zero credits": (lambda values, num_players: t.zeros(num_players, dtype=t.float64), [10.0, 0.0, 0.0, 0.0]),
        "equal split": (equal_split, [0.0, 2.5, 0.0, 0.0]),
        "one fixed arrival order": (arrive_in_index_order, [0.0, 0.0, 1.0, 0.0]),
        "leave-one-out rescaled to the right total": (rescaled, [0.0, 0.0, 0.0, rescaled_gap]),
        "the middle player gets everything": (middle_player, [0.0, 0.0, 1.0, 0.0]),
        "last player gets the squared total": (last_player_squared, [90.0, 100.0, 1.0, (10 + 5) ** 2 - 10**2 - 5**2]),
    }
    for name, (rule, expected) in cases.items():
        report = axiom_violations(rule, HAND_GAME, other, num_players=3)
        assert set(report) == {"adds up", "dummy", "symmetry", "additivity"}, f"Unexpected keys: {sorted(report)}."
        for axiom, value in zip(("adds up", "dummy", "symmetry", "additivity"), expected, strict=True):
            assert abs(float(report[axiom]) - value) < 1e-9, (
                f"Rule '{name}': the violation of '{axiom}' should be {value:.4g}, got {float(report[axiom]):.4g}."
            )
    # Four players who score 1 only together. This rule pays player i minus i points: 0, -1, -2, -3, and -4 to the dummy.
    all_four = {c: float(len(c) == 4) for c in _subsets(range(4))}
    report = axiom_violations(index_times_minus_total, all_four, all_four, num_players=4)
    _check([report[axiom] for axiom in ("adds up", "dummy", "symmetry", "additivity")], [7, 4, 2, 0], "Player i gets -i points, four players")
    print("All tests in `test_axiom_violations` passed!")


# 3. Explain the pattern


def test_dividends_from_game(dividends_from_game: Callable):
    _check_table(dividends_from_game(HAND_GAME, num_players=3), HAND_DIVIDENDS, "Dividends of the hand-worked game")
    game = _random_game(4, seed=3)
    dividends = dividends_from_game(game, num_players=4)
    assert set(dividends) == set(_subsets(range(4))) - {frozenset()}, "Return one dividend for each of the 15 nonempty groups."
    for coalition, value in game.items():
        rebuilt = game[frozenset()] + sum(float(dividends[term]) for term in _subsets(coalition) if term)
        assert abs(rebuilt - value) < 1e-9, (
            f"The empty score plus every dividend inside {sorted(coalition)} should give its score {value:.4f}, got {rebuilt:.4f}."
        )
    print("All tests in `test_dividends_from_game` passed!")


def test_game_from_dividends(game_from_dividends: Callable):
    _check_table(game_from_dividends(3, HAND_DIVIDENDS, baseline=2.0), HAND_GAME, "Game rebuilt from the hand-worked dividends")
    sparse = game_from_dividends(3, {frozenset({0, 2}): 4.0}, baseline=-1.0)
    expected = {c: 3.0 if {0, 2} <= c else -1.0 for c in _subsets(range(3))}
    _check_table(sparse, expected, "Game with the single dividend {0, 2}: 4 and baseline -1")
    dividends = {frozenset({3}): 1.0, frozenset({0, 3}): 2.0, frozenset({0, 1, 2, 3}): 4.0}
    expected = {c: 1.0 * (3 in c) + 2.0 * ({0, 3} <= c) + 4.0 * (len(c) == 4) for c in _subsets(range(4))}
    _check_table(game_from_dividends(4, dividends), expected, "Four players, dividends {3}: 1, {0, 3}: 2 and all four: 4")
    print("All tests in `test_game_from_dividends` passed!")


def test_shapley_from_dividends(shapley_from_dividends: Callable):
    # By hand: player 0 gets 3 + 6/2 - 1/2 - 3/3.
    _check_tensor(shapley_from_dividends(3, HAND_DIVIDENDS), HAND_SHAPLEY, "Shares of the hand-worked dividends")
    _check_tensor(
        shapley_from_dividends(6, {frozenset({4}): 1.0, frozenset({0, 1, 3, 4}): -2.0}),
        [-0.5, -0.5, 0.0, -0.5, 0.5, 0.0],
        "Shares of the dividends {4}: 1 and {0, 1, 3, 4}: -2 among six players",
    )
    print("All tests in `test_shapley_from_dividends` passed!")


def test_knock_out(knock_out: Callable):
    pair, triple = frozenset({0, 1}), frozenset({0, 1, 2})
    cases = {
        "Without the {0, 1} interaction (dividend 6), the two coalitions that contain both lose 6": ([pair], {pair: 4.0, triple: 6.0}),
        "Without {0, 1} (dividend 6) and {0, 1, 2} (dividend -3)": ([pair, triple], {pair: 4.0, triple: 9.0}),
        "Knocking out nothing": ([], {}),
    }
    for what, (interactions, changes) in cases.items():
        game = dict(HAND_GAME)
        _check_table(knock_out(game, num_players=3, interactions=interactions), HAND_GAME | changes, what)
        assert game == HAND_GAME, "knock_out should return a new table and leave the one it was given unchanged."
    # Four players: a pair is also inside the full coalition, which is two sizes larger.
    game = _random_game(4, seed=5)
    dividend = game[pair] - game[frozenset({0})] - game[frozenset({1})] + game[frozenset()]
    expected = {coalition: value - dividend * (pair <= coalition) for coalition, value in game.items()}
    what = "Four players without {0, 1}: every coalition that contains both loses the pair's dividend, and nothing else changes"
    _check_table(knock_out(game, num_players=4, interactions=[pair]), expected, what)
    print("All tests in `test_knock_out` passed!")


# 4. Spend fewer orders


def test_last_arrival_shares(last_arrival_shares: Callable):
    orderings = [(0, 1, 2, 3), (3, 1, 0, 2), (1, 0, 3, 2), (2, 3, 1, 0)]
    # Who comes last among the group, in each of the four orders: {0, 1}: 1, 0, 0, 0. {1, 2, 3}: 3, 2, 2, 1.
    for group, expected in (
        (frozenset({0, 1}), {0: 0.75, 1: 0.25}),
        (frozenset({1, 2, 3}), {1: 0.25, 2: 0.5, 3: 0.25}),
        (frozenset({2, 3}), {2: 0.5, 3: 0.5}),
        (frozenset({0, 3}), {0: 0.5, 3: 0.5}),
    ):
        shares = last_arrival_shares(orderings, group)
        _check_table({frozenset({k}): v for k, v in shares.items()}, {frozenset({k}): v for k, v in expected.items()}, f"Group {sorted(group)}")
    shares = last_arrival_shares([(0, 1, 2)], frozenset({0, 1, 2}))
    _check([shares.get(i, float("nan")) for i in range(3)], [0.0, 0.0, 1.0], "A member that is never last has share 0")
    print("All tests in `test_last_arrival_shares` passed!")


def test_is_balanced(is_balanced: Callable):
    turns = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]
    triple, pair = frozenset({0, 1, 2}), frozenset({0, 1})
    assert is_balanced(turns, [triple]), "In these three orders each player is last exactly once, so the triple is balanced."
    assert not is_balanced(turns, [pair]), "Player 1 comes after player 0 in two of these three orders: the pair isn't balanced."
    assert not is_balanced(turns, [triple, pair]), "One unbalanced group is enough: every group has to be balanced."
    assert not is_balanced(turns, [pair, triple]), "One unbalanced group is enough: every group has to be balanced."
    # Six orders of four players. In the triple, everyone comes first twice, but the last ones are 1, 1, 0, 0, 1, 0.
    six = [(3, 0, 2, 1), (0, 2, 3, 1), (3, 1, 2, 0), (1, 2, 3, 0), (2, 3, 0, 1), (3, 2, 1, 0)]
    assert is_balanced(six, [frozenset({2, 3})]), "Players 2 and 3 each come last of the two in three of these six orders."
    assert not is_balanced(six, [triple]), "Player 2 never comes last of {0, 1, 2} in these six orders: the triple isn't balanced."
    assert is_balanced(list(itertools.permutations(range(4))), _subsets(range(4))[1:]), "All 24 orders are balanced for every group."
    print("All tests in `test_is_balanced` passed!")


def test_find_balanced_orderings(find_balanced_orderings: Callable):
    for groups, num_players, num_orderings in (
        ([frozenset({0, 1, 2})], 3, 3),
        ([frozenset({0, 1}), frozenset({1, 2}), frozenset({2, 3}), frozenset({0, 1, 2})], 4, 6),
    ):
        for seed in range(3):
            found = [tuple(order) for order in find_balanced_orderings(groups, num_players, num_orderings, seed=seed)]
            assert len(found) == num_orderings, f"Asked for {num_orderings} orders, got {len(found)}."
            assert all(sorted(order) == list(range(num_players)) for order in found), "Each order should list every player once."
            assert len(set(found)) == num_orderings, "The orders should all be different."
            for group in groups:
                last = [max(group, key=order.index) for order in found]
                counts = {player: last.count(player) for player in group}
                assert len(set(counts.values())) == 1, f"Group {sorted(group)}: times each member comes last = {counts}."
    try:
        find_balanced_orderings([frozenset({0, 1, 2, 3})], 4, 6, seed=0, max_tries=50)
    except ValueError:
        pass
    else:
        raise AssertionError("Six orders can't be balanced for a group of four: raise a ValueError after `max_tries` tries.")
    print("All tests in `test_find_balanced_orderings` passed!")
