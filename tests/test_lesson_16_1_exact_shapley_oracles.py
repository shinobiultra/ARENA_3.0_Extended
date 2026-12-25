"""16.1 Exact Shapley on ground-truth games: the reference solutions pass, plausible wrong answers don't."""

from __future__ import annotations

import importlib
import itertools
import math

import pytest
import torch as t

MODULE = "chapter16_shapley_attribution_baselines.exercises.part1_exact_shapley"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")

FUNCTIONS = [
    "all_coalitions",
    "coalition_values_from_function",
    "standalone_effects",
    "leave_one_out_effects",
    "marginal_effects",
    "credits_in_order",
    "permutation_shapley_values",
    "arrival_weight",
    "exact_shapley_values",
    "compare_answers",
    "axiom_violations",
    "dividends_from_game",
    "game_from_dividends",
    "shapley_from_dividends",
    "knock_out",
    "last_arrival_shares",
    "is_balanced",
    "find_balanced_orderings",
]


def test_every_lesson_test_has_a_function_here():
    names = {name.removeprefix("test_") for name in vars(lesson_tests) if name.startswith("test_")}
    assert names == set(FUNCTIONS)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_reference_solution_passes(name):
    getattr(lesson_tests, "test_" + name)(getattr(sol, name))


def full(n):
    return frozenset(range(n))


def vec(entries):
    return t.tensor(list(entries), dtype=t.float64)


def contexts(n, player):
    return [c for c in sol.all_coalitions(n) if player not in c]


def _uniform_average(values, num_players):
    return vec(
        sum(sol.marginal_effects(values, num_players, i).values()) / 2 ** (num_players - 1) for i in range(num_players)
    )


def _credits_by_position(values, ordering):
    return sol.credits_in_order(values, ordering)[list(ordering)]


def _running_totals(values, ordering):
    out = t.zeros(len(ordering), dtype=t.float64)
    for position, player in enumerate(ordering):
        out[player] = values[frozenset(ordering[: position + 1])] - values[frozenset()]
    return out


def _against_the_empty_room(values, ordering):
    return vec(values[frozenset({i})] - values[frozenset()] for i in range(len(ordering)))


def _skips_missing_tables(values, num_players):
    filled = {c: values.get(c, 0.0) for c in sol.all_coalitions(num_players)}
    return sol.exact_shapley_values(filled, num_players)


def _violations(change):
    def axiom_violations(rule, game, other_game, num_players):
        return sol.axiom_violations(rule, game, other_game, num_players) | change(rule, game, other_game, num_players)

    return axiom_violations


def _reports(change):
    """A wrong `compare_answers`: the correct one with `change(result, values, num_players, player)` applied to it."""

    def compare_answers(values, num_players, player):
        result = sol.compare_answers(values, num_players, player)
        change(result, values, num_players, player)
        return result

    return compare_answers


def _control_is_the_model(result, values, num_players, player):
    result["control"] = result["model"]


def _control_from_ablation(result, values, num_players, player):
    effects = sol.leave_one_out_effects(values, num_players)
    game = {c: values[frozenset()] + sum(effects[i].item() for i in c) for c in sol.all_coalitions(num_players)}
    result["control"] = sol.compare_answers(game, num_players, player)["model"]


def _control_of_pairs(result, values, num_players, player):
    dividends = {c: d for c, d in sol.dividends_from_game(values, num_players).items() if len(c) < 3}
    result["control"] = sol.compare_answers(sol.game_from_dividends(num_players, dividends), num_players, player)["model"]


def _plain_mean_as_fair_share(result, values, num_players, player):
    result["model"]["answers"]["fair share"] = _uniform_average(values, num_players)[player].item()


def _hard_coded_control(result, values, num_players, player):
    """No control game is built: the same numbers, written down directly."""
    alone = values[frozenset({player})] - values[frozenset()]
    questions = ("on its own", "fair share", "ablated")
    result["control"] = {
        "effects": dict.fromkeys(contexts(num_players, player), alone),
        "answers": dict.fromkeys(questions, alone),
        "exactly right": dict.fromkeys(questions, 2 ** (num_players - 1)),
    }


def _hard_coded_control_with_the_models_scores(result, values, num_players, player):
    _hard_coded_control(result, values, num_players, player)
    result["control"]["scores"] = dict(values)


def _control_without_the_empty_score(result, values, num_players, player):
    alone = sol.standalone_effects(values, num_players).tolist()
    game = {c: sum(alone[i] for i in c) for c in sol.all_coalitions(num_players)}
    result["control"] = sol.compare_answers(game, num_players, player)["model"]


def _recount(count):
    def change(result, values, num_players, player):
        for report in result.values():
            effects = list(report["effects"].values())
            report["exactly right"] = {question: count(answer, effects) for question, answer in report["answers"].items()}

    return _reports(change)


def _extra_player(game, n):
    return {c: game[c - {n}] for c in sol.all_coalitions(n + 1)}


def _and_game(n=3):
    return {c: float(c == full(n)) for c in sol.all_coalitions(n)}


def _pairs_only(values, num_players):
    dividends = sol.dividends_from_game(values, num_players)
    return {term: value if len(term) < 3 else 0.0 for term, value in dividends.items()}


def _above_the_singles(values, num_players):
    single = {i: values[frozenset({i})] - values[frozenset()] for i in range(num_players)}
    return {
        c: values[c] - values[frozenset()] - (sum(single[i] for i in c) if len(c) > 1 else 0.0)
        for c in sol.all_coalitions(num_players)
        if c
    }


def _zeroed_coalitions(values, num_players, interactions):
    return {c: 0.0 if c in interactions else v for c, v in values.items()}


def _zeroed_supersets(values, num_players, interactions):
    dividends = sol.dividends_from_game(values, num_players)
    kept = {term: v for term, v in dividends.items() if not any(set(i) <= term for i in interactions)}
    return sol.game_from_dividends(num_players, kept, baseline=values[frozenset()])


def _subtracted_from_the_next_size_only(values, num_players, interactions):
    dividends = sol.dividends_from_game(values, num_players)
    return {c: v - sum(dividends[i] for i in interactions if i <= c and len(c) <= len(i) + 1) for c, v in values.items()}


def _knock_out_in_place(values, num_players, interactions):
    result = sol.knock_out(values, num_players, interactions)
    values.update(result)
    return values


def _first_arrival(orderings, group):
    return {p: sum(min(group, key=o.index) == p for o in orderings) / len(orderings) for p in group}


def _last_of_everyone(orderings, group):
    return {p: sum(o[-1] == p for o in orderings) / len(orderings) for p in group}


def _balanced_first_arrivals(orderings, groups):
    shares = [_first_arrival(orderings, group).values() for group in groups]
    return all(max(share) - min(share) < 1e-9 for share in shares)


def _any_six(groups, num_players, num_orderings, seed=0, max_tries=100_000):
    return list(itertools.permutations(range(num_players)))[:num_orderings]


def _repeats_allowed(groups, num_players, num_orderings, seed=0, max_tries=100_000):
    turns = [tuple((i + shift) % num_players for i in range(num_players)) for shift in range(num_players)]
    return (turns * num_orderings)[:num_orderings]


def _first_group_only(groups, num_players, num_orderings, seed=0, max_tries=100_000):
    return sol.find_balanced_orderings(groups[:1], num_players, num_orderings, seed=seed, max_tries=max_tries)


def _returns_unbalanced_when_out_of_tries(groups, num_players, num_orderings, seed=0, max_tries=100_000):
    try:
        return sol.find_balanced_orderings(groups, num_players, num_orderings, seed=seed, max_tries=max_tries)
    except ValueError:
        return _any_six(groups, num_players, num_orderings)


WRONG = {
    "all_coalitions": {
        "no empty coalition": lambda n: sol.all_coalitions(n)[1:],
        "no full coalition": lambda n: sol.all_coalitions(n)[:-1],
        "tuples instead of frozensets": lambda n: tuple(tuple(c) for c in sol.all_coalitions(n)),
        "three players whatever n is": lambda n: sol.all_coalitions(3),
        "not ordered by size": lambda n: sol.all_coalitions(n)[::-1],
    },
    "coalition_values_from_function": {
        "passes the size": lambda n, f: {c: f(range(len(c))) for c in sol.all_coalitions(n)},
        "drops the empty coalition": lambda n, f: {c: f(c) for c in sol.all_coalitions(n) if c},
        "subtracts the empty score": lambda n, f: {c: f(c) - f(frozenset()) for c in sol.all_coalitions(n)},
        "one value for all": lambda n, f: {c: f(full(n)) for c in sol.all_coalitions(n)},
        "adds up the single players": lambda n, f: {
            c: f(frozenset()) + sum(f(frozenset({i})) - f(frozenset()) for i in c) for c in sol.all_coalitions(n)
        },
        "three players whatever n is": lambda n, f: {c: f(c) for c in sol.all_coalitions(3)},
    },
    "standalone_effects": {
        "forgets the empty score": lambda v, num_players: vec(v[frozenset({i})] for i in range(num_players)),
        "wrong sign": lambda v, num_players: -sol.standalone_effects(v, num_players),
        "leave-one-out": lambda v, num_players: sol.leave_one_out_effects(v, num_players),
        "three players only": lambda v, num_players: sol.standalone_effects(v, 3),
    },
    "leave_one_out_effects": {
        "wrong sign": lambda v, num_players: -sol.leave_one_out_effects(v, num_players),
        "full minus alone": lambda v, num_players: vec(v[full(num_players)] - v[frozenset({i})] for i in range(num_players)),
        "score left over": lambda v, num_players: vec(v[full(num_players) - {i}] for i in range(num_players)),
        "standalone": lambda v, num_players: sol.standalone_effects(v, num_players),
    },
    "marginal_effects": {
        "ignores the player": lambda v, num_players, player: sol.marginal_effects(v, num_players, 0),
        "wrong sign": lambda v, num_players, player: {c: -e for c, e in sol.marginal_effects(v, num_players, player).items()},
        "against the empty room": lambda v, num_players, player: {
            c: v[c | {player}] - v[frozenset()] for c in contexts(num_players, player)
        },
        "keeps contexts with the player": lambda v, num_players, player: {
            c: v[c | {player}] - v[c - {player}] for c in sol.all_coalitions(num_players)
        },
        "same effect everywhere": lambda v, num_players, player: {
            c: v[frozenset({player})] - v[frozenset()] for c in contexts(num_players, player)
        },
        "three players only": lambda v, num_players, player: sol.marginal_effects(v, 3, player),
    },
    "credits_in_order": {
        "indexed by place in the queue": _credits_by_position,
        "running totals": _running_totals,
        "everyone against the empty room": _against_the_empty_room,
        "always the index order": lambda v, ordering: sol.credits_in_order(v, tuple(range(len(ordering)))),
    },
    "permutation_shapley_values": {
        "ignores orderings": lambda v, num_players, orderings=None: sol.permutation_shapley_values(v, num_players),
        "divides by n!": lambda v, num_players, orderings=None: sum(
            sol.credits_in_order(v, o) for o in orderings or itertools.permutations(range(num_players))
        ) / math.factorial(num_players),
        "drops repeated orders": lambda v, num_players, orderings=None: sol.permutation_shapley_values(
            v, num_players, sorted(set(orderings)) if orderings else None
        ),
        "first order only": lambda v, num_players, orderings=None: sol.credits_in_order(
            v, orderings[0] if orderings else tuple(range(num_players))
        ),
        "sums instead of averaging": lambda v, num_players, orderings=None: sol.permutation_shapley_values(
            v, num_players, orderings
        ) * len(orderings or list(itertools.permutations(range(num_players)))),
    },
    "arrival_weight": {
        "uniform over contexts": lambda size, n: 1 / 2 ** (n - 1),
        "uniform over sizes": lambda size, n: 1 / n,
        "forgets who comes after": lambda size, n: math.factorial(size) / math.factorial(n),
        "counts the player among those after": lambda size, n: math.factorial(size) * math.factorial(n - size) / math.factorial(n),
    },
    "exact_shapley_values": {
        "plain average over contexts": _uniform_average,
        "leave-one-out": lambda v, num_players: sol.leave_one_out_effects(v, num_players),
        "rescaled leave-one-out": lambda v, num_players: sol.leave_one_out_effects(v, num_players)
        * (v[full(num_players)] - v[frozenset()])
        / sol.leave_one_out_effects(v, num_players).sum(),
        "equal split": lambda v, num_players: t.full(
            (num_players,), (v[full(num_players)] - v[frozenset()]) / num_players, dtype=t.float64
        ),
        "reads a missing score as 0": _skips_missing_tables,
    },
    "compare_answers": {
        "the control keeps the interactions": _reports(_control_is_the_model),
        "the control adds up ablation effects": _reports(_control_from_ablation),
        "the control keeps the pairs": _reports(_control_of_pairs),
        "plain mean as the fair share": _reports(_plain_mean_as_fair_share),
        "the control is hard-coded": _reports(_hard_coded_control),
        "the control is hard-coded, with the model's scores": _reports(_hard_coded_control_with_the_models_scores),
        "the control forgets the empty score": _reports(_control_without_the_empty_score),
        "counts equal signs": _recount(lambda answer, effects: sum(answer * effect > 0 for effect in effects)),
        "counts the misses": _recount(lambda answer, effects: sum(abs(answer - effect) > 1e-6 for effect in effects)),
        "compares floats with ==": _recount(lambda answer, effects: sum(answer == effect for effect in effects)),
        "rounds to one decimal": _recount(lambda answer, effects: sum(round(answer, 1) == round(effect, 1) for effect in effects)),
        "says yes or no instead of counting": _recount(lambda answer, effects: int(any(abs(answer - e) < 1e-6 for e in effects))),
        "ignores the player": lambda v, num_players, player: sol.compare_answers(v, num_players, 0),
    },
    "axiom_violations": {
        "a signed dummy credit": _violations(lambda rule, g, o, n: {"dummy": float(rule(_extra_player(g, n), n + 1)[n])}),
        "symmetry of all players": _violations(lambda rule, g, o, n: {"symmetry": float(rule(_and_game(n), n).max() - rule(_and_game(n), n).min())}),
        "three players only": lambda rule, g, o, num_players: sol.axiom_violations(rule, g, o, 3),
        "always zero": _violations(lambda rule, g, o, n: dict.fromkeys(("adds up", "dummy", "symmetry", "additivity"), 0.0)),
        "ignores the rule": lambda rule, g, o, num_players: sol.axiom_violations(sol.exact_shapley_values, g, o, num_players),
        "signed total": _violations(
            lambda rule, g, o, n: {"adds up": float(rule(g, n).sum()) - (g[full(n)] - g[frozenset()])}
        ),
        "total against v(full)": _violations(lambda rule, g, o, n: {"adds up": abs(float(rule(g, n).sum()) - g[full(n)])}),
        "looks at player 0 instead of the dummy": _violations(
            lambda rule, g, o, n: {"dummy": abs(float(rule(_extra_player(g, n), n + 1)[0]))}
        ),
        "compares only the first two twins": _violations(
            lambda rule, g, o, n: {"symmetry": abs(float(rule(_and_game(), 3)[0] - rule(_and_game(), 3)[1]))}
        ),
        "additivity of the first player only": _violations(
            lambda rule, g, o, n: {
                "additivity": abs(float((rule({c: g[c] + o[c] for c in g}, n) - rule(g, n) - rule(o, n))[0]))
            }
        ),
        "additivity of the total only": _violations(
            lambda rule, g, o, n: {
                "additivity": abs(float((rule({c: g[c] + o[c] for c in g}, n) - rule(g, n) - rule(o, n)).sum()))
            }
        ),
    },
    "dividends_from_game": {
        "stops at pairs": _pairs_only,
        "subtracts only the singles": _above_the_singles,
        "raw scores": lambda v, num_players: {c: s for c, s in v.items() if c},
        "includes the empty group": lambda v, num_players: sol.dividends_from_game(v, num_players) | {frozenset(): v[frozenset()]},
    },
    "game_from_dividends": {
        "forgets the baseline": lambda n, d, baseline=0.0: sol.game_from_dividends(n, d),
        "exact matches only": lambda n, d, baseline=0.0: {c: baseline + d.get(c, 0.0) for c in sol.all_coalitions(n)},
        "any overlap pays": lambda n, d, baseline=0.0: {
            c: baseline + sum(v for term, v in d.items() if term & c) for c in sol.all_coalitions(n)
        },
        "supersets pay": lambda n, d, baseline=0.0: {
            c: baseline + sum(v for term, v in d.items() if term >= c) for c in sol.all_coalitions(n)
        },
        "three players only": lambda n, d, baseline=0.0: sol.game_from_dividends(3, d, baseline),
    },
    "shapley_from_dividends": {
        "pays every member in full": lambda n, d: vec(sum(v for term, v in d.items() if i in term) for i in range(n)),
        "divides by n": lambda n, d: vec(sum(v for term, v in d.items() if i in term) / n for i in range(n)),
        "as long as the largest index": lambda n, d: sol.shapley_from_dividends(1 + max(max(group) for group in d), d),
        "singles only": lambda n, d: vec(d.get(frozenset({i}), 0.0) for i in range(n)),
        "halves every interaction": lambda n, d: vec(
            sum(v / min(len(term), 2) for term, v in d.items() if i in term) for i in range(n)
        ),
    },
    "knock_out": {
        "zeroes the coalition's score": _zeroed_coalitions,
        "removes every larger interaction too": _zeroed_supersets,
        "only the first interaction": lambda v, num_players, interactions: sol.knock_out(v, num_players, interactions[:1]),
        "forgets the empty score": lambda v, num_players, interactions: {
            c: s - v[frozenset()] for c, s in sol.knock_out(v, num_players, interactions).items()
        },
        "changes nothing": lambda v, num_players, interactions: dict(v),
        "overwrites its input": _knock_out_in_place,
        "subtracts only one size up": _subtracted_from_the_next_size_only,
    },
    "last_arrival_shares": {
        "first arrival": _first_arrival,
        "last of everyone": _last_of_everyone,
        "equal shares": lambda orderings, group: {p: 1 / len(group) for p in group},
        "first order only": lambda orderings, group: sol.last_arrival_shares(orderings[:1], group),
        "leaves out members that are never last": lambda orderings, group: {
            p: s for p, s in sol.last_arrival_shares(orderings, group).items() if s > 0
        },
    },
    "is_balanced": {
        "first group only": lambda orderings, groups: sol.is_balanced(orderings, groups[:1]),
        "last group only": lambda orderings, groups: sol.is_balanced(orderings, groups[-1:]),
        "everyone is last at least once": lambda orderings, groups: all(
            min(sol.last_arrival_shares(orderings, g).values()) > 0 for g in groups
        ),
        "pairs only": lambda orderings, groups: sol.is_balanced(orderings, [g for g in groups if len(g) == 2]),
        "only checks that the size divides": lambda orderings, groups: all(len(orderings) % len(g) == 0 for g in groups),
        "balances who comes first": _balanced_first_arrivals,
        "always": lambda orderings, groups: True,
        "never": lambda orderings, groups: False,
    },
    "find_balanced_orderings": {
        "any six": _any_six,
        "repeats an order": _repeats_allowed,
        "balances only the first group": _first_group_only,
        "all of them": lambda groups, n, k, seed=0, max_tries=100_000: list(itertools.permutations(range(n))),
        "gives up silently": _returns_unbalanced_when_out_of_tries,
    },
}


def _direct_dividends(values, num_players):
    """Inclusion-exclusion instead of the recursion."""
    return {
        c: sum((-1) ** (len(c) - len(s)) * values[s] for s in sol.all_coalitions(num_players) if s <= c)
        for c in sol.all_coalitions(num_players)
        if c
    }


def _knock_out_by_subtraction(values, num_players, interactions):
    dividends = sol.dividends_from_game(values, num_players)
    return {c: v - sum(dividends[frozenset(i)] for i in interactions if set(i) <= c) for c, v in values.items()}


def _coalitions_from_bits(num_players):
    masks = [frozenset(i for i in range(num_players) if bits >> i & 1) for bits in range(2**num_players)]
    return sorted(masks, key=len)


def _compare_with_isclose(values, num_players, player):
    """Rebuilds the control from the single dividends, and compares with t.isclose."""
    alone = {frozenset({i}): values[frozenset({i})] - values[frozenset()] for i in range(num_players)}
    games = {"model": dict(values), "control": sol.game_from_dividends(num_players, alone, values[frozenset()])}
    result = {}
    for name, game in games.items():
        effects = sol.marginal_effects(game, num_players, player)
        numbers = [sol.standalone_effects(game, num_players), sol.permutation_shapley_values(game, num_players), sol.leave_one_out_effects(game, num_players)]
        answers = dict(zip(("on its own", "fair share", "ablated"), [number[player] for number in numbers]))
        right = {key: t.isclose(vec(effects.values()), answer, atol=1e-6, rtol=0).sum() for key, answer in answers.items()}
        result[name] = {"scores": game, "effects": effects, "answers": answers, "exactly right": right}
    return result


# A list where the lesson needs a tensor is rejected here, before the next cell fails on `.sum()`.
for _name in ("standalone_effects", "leave_one_out_effects", "credits_in_order", "permutation_shapley_values", "exact_shapley_values", "shapley_from_dividends"):
    WRONG[_name]["returns a list"] = lambda *args, _solution=getattr(sol, _name), **kwargs: _solution(*args, **kwargs).tolist()


CORRECT_ALTERNATIVES = {
    "all_coalitions": _coalitions_from_bits,
    "compare_answers": _compare_with_isclose,
    "is_balanced": lambda orderings, groups: all(
        sum(max(g, key=o.index) == p for o in orderings) * len(g) == len(orderings) for g in groups for p in g
    ),
    "exact_shapley_values": lambda v, num_players: sol.permutation_shapley_values(v, num_players),
    "permutation_shapley_values": lambda v, num_players, orderings=None: t.stack(
        [sol.credits_in_order(v, o) for o in orderings or itertools.permutations(range(num_players))]
    ).mean(0),
    "arrival_weight": lambda size, n: 1 / (n * math.comb(n - 1, size)),
    "dividends_from_game": _direct_dividends,
    "shapley_from_dividends": lambda n, d: sol.exact_shapley_values(sol.game_from_dividends(n, d), n),
    "knock_out": _knock_out_by_subtraction,
    "leave_one_out_effects": lambda v, num_players: t.tensor(
        [v[full(num_players)] - v[full(num_players) - {i}] for i in range(num_players)]
    ),
}


@pytest.mark.parametrize("name", CORRECT_ALTERNATIVES)
def test_correct_alternative_passes(name):
    getattr(lesson_tests, "test_" + name)(CORRECT_ALTERNATIVES[name])


@pytest.mark.parametrize("name,label", [(name, label) for name, variants in WRONG.items() for label in variants])
def test_wrong_answer_is_rejected(name, label):
    with pytest.raises(AssertionError):
        getattr(lesson_tests, "test_" + name)(WRONG[name][label])
    assert lesson_tests.HAND_GAME[full(3)] == 12.0, "a wrong answer changed the tests' own game"


# What the page tells the learner


@pytest.fixture(scope="module")
def toy():
    return sol.coalition_values_from_function(4, utils.toy_model_score)


def test_the_memory_gives_three_different_answers(toy):
    effects = sol.marginal_effects(toy, 4, 1)
    assert sorted(round(e, 9) for e in effects.values()) == [-0.8, -0.8, -0.2, -0.2, 1.0, 1.0, 1.9, 1.9]
    assert all((effect > 0) == (0 in context) for context, effect in effects.items()), "the input alone decides the sign"
    comparison = sol.compare_answers(toy, 4, 1)
    assert comparison["model"]["exactly right"] == {"on its own": 2, "fair share": 0, "ablated": 2}
    assert comparison["control"]["exactly right"] == {"on its own": 8, "fair share": 8, "ablated": 8}
    assert comparison["control"]["scores"][full(4)] == pytest.approx(1.4)
    assert sol.standalone_effects(toy, 4)[1].item() == pytest.approx(-0.2)
    assert sol.exact_shapley_values(toy, 4)[1].item() == pytest.approx(0.6)
    assert sol.leave_one_out_effects(toy, 4)[1].item() == pytest.approx(1.9)


def test_six_orderings_are_exact_exactly_when_they_are_balanced(toy):
    """2,532 of the 134,596 sets of six orders are exact on the toy model, and those are the balanced ones."""
    orders = list(itertools.permutations(range(4)))
    credits = t.stack([sol.credits_in_order(toy, order) for order in orders])
    exact = sol.exact_shapley_values(toy, 4)
    sets = t.combinations(t.arange(24), 6)
    is_exact = (credits[sets].mean(1) - exact).abs().amax(-1) < 1e-9
    balanced = t.ones(len(sets), dtype=t.bool)
    for group, dividend in sol.dividends_from_game(toy, 4).items():
        if len(group) > 1 and abs(dividend) > 1e-9:
            last = t.tensor([[float(max(group, key=order.index) == p) for p in sorted(group)] for order in orders])
            balanced &= ((last[sets].mean(1) - 1 / len(group)).abs() < 1e-6).all(-1)
    assert len(sets) == 134_596 and int(is_exact.sum()) == 2_532
    assert t.equal(is_exact, balanced)


def test_importing_the_solutions_prints_nothing():
    """The quiz key and the predictions' answers stay out of a learner's notebook that imports solutions.py."""
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c", f"import {MODULE}.solutions"], capture_output=True, text=True, check=True)
    assert result.stdout == ""
