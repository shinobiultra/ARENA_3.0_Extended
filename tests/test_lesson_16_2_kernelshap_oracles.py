"""16.2 KernelSHAP and PartitionSHAP: the reference solutions pass, plausible wrong answers don't."""

from __future__ import annotations

import importlib
import itertools
import math
import random
from collections import Counter

import pytest
import torch as t

MODULE = "chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap"
sol = importlib.import_module(MODULE + ".solutions")
lesson_tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")

FUNCTIONS = [
    "CountedScore",
    "owen_values",
    "boundary_scan",
    "owen_from_dividends",
    "neutralize",
    "fit_credits",
    "shapley_kernel",
    "kernelshap",
    "weight_sweep",
    "draw_coalitions",
    "sampling_study",
]


def test_every_lesson_test_has_a_function_here():
    names = {name.removeprefix("test_") for name in vars(lesson_tests) if name.startswith("test_")}
    assert names == set(FUNCTIONS)


def run_lesson_test(name, function):
    """The lesson's own test. The sampling study's test also gets the sampler that the study draws with."""
    sampler = [sol.draw_coalitions] if name == "sampling_study" else []
    getattr(lesson_tests, "test_" + name)(function, *sampler)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_reference_solution_passes(name):
    run_lesson_test(name, getattr(sol, name))


def full(n):
    return frozenset(range(n))


def interior(n):
    return [c for c in sol.all_coalitions(n) if 0 < len(c) < n]


def _counter(change):
    """A wrong CountedScore: the correct one with some methods replaced."""
    return type("CountedScore", (sol.CountedScore,), change)


def _forgets_zero(self, coalition):
    if not self.known.get(coalition):
        self.known[coalition] = self.score_fn(coalition)
        self.calls += 1
    return self.known[coalition]


def _counts_every_question(self, coalition):
    self.calls += 1
    if coalition not in self.known:
        self.known[coalition] = self.score_fn(coalition)
    return self.known[coalition]


def _remembers_sizes(self, coalition):
    if len(coalition) not in self.known:
        self.known[len(coalition)] = self.score_fn(coalition)
        self.calls += 1
    return self.known[len(coalition)]


def _never_remembers(self, coalition):
    self.calls = len(self.known)
    self.known[coalition] = self.score_fn(coalition)
    return self.known[coalition]


_SHARED: dict = {}


def _shares_memory(self, coalition):
    if coalition not in _SHARED:
        _SHARED[coalition] = self.score_fn(coalition)
        self.calls += 1
    return _SHARED[coalition]


def _owen(weights):
    """Owen values with other weights: weights(earlier groups, groups, earlier partners, partners in the group)."""

    def owen_values(score, num_players, groups):
        sol.owen_values(lambda coalition: 0.0, num_players, groups)  # keeps the ValueError
        credits = t.zeros(num_players, dtype=t.float64)
        for g, group in enumerate(groups):
            others = [*groups[:g], *groups[g + 1 :]]
            for before in sol.all_coalitions(len(others)):
                outside = frozenset(p for i in before for p in others[i])
                for player in group:
                    mates = [m for m in group if m != player]
                    for chosen in sol.all_coalitions(len(mates)):
                        present = outside | {mates[i] for i in chosen}
                        weight = weights(len(before), len(groups), len(chosen), len(group))
                        credits[player] += weight * (score(present | {player}) - score(present))
        return credits

    return owen_values


def _group_shares_split_equally(score, num_players, groups):
    sol.owen_values(lambda coalition: 0.0, num_players, groups)
    table = {c: score(frozenset(p for i in c for p in groups[i])) for c in sol.all_coalitions(len(groups))}
    shares = sol.owen_values(table.__getitem__, len(groups), [tuple(range(len(groups)))])
    credits = t.zeros(num_players, dtype=t.float64)
    for group, share in zip(groups, shares):
        credits[list(group)] = share / len(group)
    return credits


def _no_validation(score, num_players, groups):
    try:
        return sol.owen_values(score, num_players, groups)
    except ValueError:
        return t.zeros(num_players, dtype=t.float64)


def _measures_everything(score, num_players, groups):
    table = {c: score(c) for c in sol.all_coalitions(num_players)}
    return sol.owen_values(table.__getitem__, num_players, groups)


def _isolated_blocks(score, num_players, groups):
    """Each group is scored on its own, as if the others never came."""
    sol.owen_values(lambda coalition: 0.0, num_players, groups)
    credits = t.zeros(num_players, dtype=t.float64)
    for group in groups:
        inside = {c: score(frozenset(group[i] for i in c)) for c in sol.all_coalitions(len(group))}
        credits[list(group)] = sol.owen_values(inside.__getitem__, len(group), [tuple(range(len(group)))])
    return credits


def _orders_one_by_one(score, num_players, groups):
    """The slow way: list every allowed order."""
    if sorted(p for g in groups for p in g) != list(range(num_players)):
        raise ValueError
    credits, count = t.zeros(num_players, dtype=t.float64), 0
    for group_order in itertools.permutations(groups):
        for blocks in itertools.product(*(itertools.permutations(g) for g in group_order)):
            present, count = frozenset(), count + 1
            for player in itertools.chain.from_iterable(blocks):
                credits[player] += score(present | {player}) - score(present)
                present = present | {player}
    return credits / count


def _rule(share):
    """owen_from_dividends with another share(number of touched groups, members in the player's group, all members)."""

    def owen_from_dividends(num_players, dividends, groups):
        credits = t.zeros(num_players, dtype=t.float64)
        for members, dividend in dividends.items():
            touched = [members & set(group) for group in groups if members & set(group)]
            for here in touched:
                for player in here:
                    credits[player] += dividend * share(len(touched), len(here), len(members), len(groups))
        return credits

    return owen_from_dividends


def _neutralize(change, new_score):
    """A copy of the table in which the states picked by `change` get another score."""

    def neutralize(table, word, while_hidden):
        return {
            c: new_score(table, c, word, while_hidden) if change(c, word, while_hidden) else score for c, score in table.items()
        }

    return neutralize


def _alone(c, word, while_hidden):
    return word in c and while_hidden not in c


def _without_word(table, c, word, while_hidden):
    return table[c - {word}]


def _neutralize_in_place(table, word, while_hidden):
    for c in list(table):
        if _alone(c, word, while_hidden):
            table[c] = table[c - {word}]
    return table


def _unconstrained(num_players, coalitions, targets, row_weights, total):
    X = t.tensor([[float(p in c) for p in range(num_players)] for c in coalitions], dtype=t.float64)
    root = t.tensor(row_weights, dtype=t.float64).sqrt()
    return t.linalg.lstsq(root[:, None] * X, root * t.tensor(targets, dtype=t.float64), driver="gelsd").solution


def _shifted_to_the_total(num_players, coalitions, targets, row_weights, total):
    credits = _unconstrained(num_players, coalitions, targets, row_weights, total)
    return credits + (total - credits.sum()) / num_players


def _scaled_to_the_total(num_players, coalitions, targets, row_weights, total):
    credits = _unconstrained(num_players, coalitions, targets, row_weights, total)
    return credits * total / credits.sum()


def _drops_repeated_rows(num_players, coalitions, targets, row_weights, total):
    rows = {c: (y, w) for c, y, w in zip(coalitions, targets, row_weights)}
    return sol.fit_credits(num_players, list(rows), [y for y, _ in rows.values()], [w for _, w in rows.values()], total)


def _squared_weights(num_players, coalitions, targets, row_weights, total):
    return sol.fit_credits(num_players, coalitions, targets, [w * w for w in row_weights], total)


def _kernelshap(**wrong):
    """kernelshap with one ingredient replaced."""

    def kernelshap(score, num_players, coalitions, row_weights):
        empty = wrong.get("empty", score(frozenset()))
        total = score(full(num_players)) - wrong.get("total_minus", score(frozenset()))
        weights = wrong["weights"](coalitions, num_players) if "weights" in wrong else row_weights
        return sol.fit_credits(num_players, coalitions, [score(c) - empty for c in coalitions], weights, total)

    return kernelshap


def _peeks_at_the_table(score, num_players, coalitions, row_weights):
    if len(coalitions) == 2**num_players - 2:
        return sol.kernelshap(score, num_players, coalitions, row_weights)
    table = {c: score(c) for c in sol.all_coalitions(num_players)}
    return sol.kernelshap(table.__getitem__, num_players, coalitions, row_weights)


def _uses_everything(score, num_players, coalitions, row_weights):
    rows = interior(num_players)
    return sol.kernelshap(score, num_players, rows, [sol.shapley_kernel(len(c), num_players) for c in rows])


def _sweep(measure=lambda gap: gap.abs().max(), power=lambda w, a: w**a):
    def weight_sweep(score, num_players, exponents):
        exact = sol.owen_values(score, num_players, [tuple(range(num_players))])
        rows = interior(num_players)
        errors = []
        for a in exponents:
            weights = [power(sol.shapley_kernel(len(c), num_players), a) for c in rows]
            errors.append(measure(sol.kernelshap(score, num_players, rows, weights) - exact))
        return t.stack(errors)

    return weight_sweep


def _always_with_partner(num_players, budget, by_kernel, with_partner, seed):
    sol.draw_coalitions(num_players, budget, by_kernel, with_partner, seed)  # keeps the ValueError
    return sol.draw_coalitions(num_players, budget + budget % 2, by_kernel, True, seed)


def _one_middle_weight(score, num_players, exponents):
    """Sizes 1 and n - 1 get the right weight, and all sizes in between the weight of size 2."""

    def weight(size):
        return sol.shapley_kernel(1 if size in (1, num_players - 1) else 2, num_players)

    exact = sol.owen_values(score, num_players, [tuple(range(num_players))])
    rows = interior(num_players)
    fits = [sol.kernelshap(score, num_players, rows, [weight(len(c)) ** a for c in rows]) for a in exponents]
    return t.stack([(fit - exact).abs().max() for fit in fits])


def _without_replacement(num_players, budget, by_kernel, with_partner, seed):
    drawn = list(dict.fromkeys(sol.draw_coalitions(num_players, budget, by_kernel, with_partner, seed)))
    return drawn


def _budget_counts_draws(num_players, budget, by_kernel, with_partner, seed):
    rng = random.Random(seed)
    rows = interior(num_players)
    if budget > len(rows) or (with_partner and budget % 2):
        raise ValueError
    chances = [sol.shapley_kernel(len(c), num_players) if by_kernel else 1.0 for c in rows]
    drawn = []
    while len(drawn) < budget:
        c = rng.choices(rows, chances)[0]
        drawn += [c, full(num_players) - c] if with_partner else [c]
    return drawn


def _uniform_sizes(num_players, budget, by_kernel, with_partner, seed):
    """Draws the size first, every size equally likely, when asked for uniform draws."""
    if by_kernel:
        return sol.draw_coalitions(num_players, budget, by_kernel, with_partner, seed)
    if budget > 2**num_players - 2 or (with_partner and budget % 2):
        raise ValueError
    rng, drawn = random.Random(seed), []
    while len(set(drawn)) < budget:
        c = frozenset(rng.sample(range(num_players), rng.randint(1, num_players - 1)))
        drawn += [c, full(num_players) - c] if with_partner else [c]
    return drawn


def _raises_nothing(num_players, budget, by_kernel, with_partner, seed):
    try:
        return sol.draw_coalitions(num_players, budget, by_kernel, with_partner, seed)
    except ValueError:
        return []


def _study(
    change=None, weights=None, exact_of=None, pairs_from=None, seeds_used=None, partner=None, kernel=None, by_position=False
):
    """The correct sampling study with one ingredient replaced."""
    recipes = {
        "uniform draws": (False, False, True),
        "kernel draws": (True, False, False),
        "uniform + partner": (False, True, True),
        "kernel + partner": (True, True, False),
        "kernel used twice": (True, True, True),
    }

    def sampling_study(score, num_players, budgets, seeds):
        table = {c: score(c) for c in sol.all_coalitions(num_players)}
        dividends = sol.dividends_from_game(table, num_players)
        small = {c: v for c, v in dividends.items() if len(c) <= 2}
        pairs = sol.game_from_dividends(num_players, small, baseline=table[frozenset()])
        games = {"as it is": table, "singles and pairs only": pairs_from(table) if pairs_from else pairs}
        study = {}
        for game, values in games.items():
            source = table if exact_of == "the original" else values
            exact = sol.owen_values(source.__getitem__, num_players, [tuple(range(num_players))])
            study[game] = {}
            for recipe, (by_kernel, with_partner, kernel_rows) in recipes.items():
                by_kernel = kernel(recipe, by_kernel) if kernel else by_kernel
                kernel_rows = weights(recipe, kernel_rows) if weights else kernel_rows
                errors = t.zeros(len(budgets), len(seeds), dtype=t.float64)
                for (b, budget), (s, seed) in itertools.product(enumerate(budgets), enumerate(seeds)):
                    seed = s if by_position else seeds_used(seed) if seeds_used else seed
                    with_it = partner(with_partner) if partner else with_partner
                    sample = sol.draw_coalitions(num_players, budget, by_kernel, with_it, seed)
                    row_weights = [sol.shapley_kernel(len(c), num_players) if kernel_rows else 1.0 for c in sample]
                    gap = sol.kernelshap(values.__getitem__, num_players, sample, row_weights) - exact
                    errors[b, s] = change(gap) if change else gap.abs().max()
                study[game][recipe] = errors
        return study

    return sampling_study


def _no_large_scores(table):
    return {c: v if len(c) <= 2 else table[frozenset()] for c, v in table.items()}


WRONG = {
    "CountedScore": {
        "forgets a score of zero": _counter({"__call__": _forgets_zero}),
        "counts every question": _counter({"__call__": _counts_every_question}),
        "remembers sizes, not coalitions": _counter({"__call__": _remembers_sizes}),
        "never remembers": _counter({"__call__": _never_remembers}),
        "one memory for all": _counter({"__call__": _shares_memory}),
    },
    "owen_values": {
        "ignores the groups": lambda score, n, groups: sol.owen_values(score, n, [tuple(range(n))]),
        "group credit split equally": _group_shares_split_equally,
        "group weights only": _owen(lambda g, G, m, M: sol.arrival_weight(g, G) / 2 ** (M - 1)),
        "member weights only": _owen(lambda g, G, m, M: sol.arrival_weight(m, M) / 2 ** (G - 1)),
        "all contexts equally likely": _owen(lambda g, G, m, M: 1 / 2 ** (G + M - 2)),
        "one queue of everybody": _owen(lambda g, G, m, M: sol.arrival_weight(g + m, G + M - 1)),
        "wrong sign": lambda score, n, groups: -sol.owen_values(score, n, groups),
        "groups scored alone": _isolated_blocks,
        "accepts any groups": _no_validation,
        "measures every coalition": _measures_everything,
        "lists every order": _orders_one_by_one,
    },
    "boundary_scan": {
        "one row for all": lambda score, n: sol.boundary_scan(score, n)[:1].expand(n, n),
        "boundary one step late": lambda score, n: sol.boundary_scan(score, n).roll(1, 0),
        "no row without a boundary": lambda score, n: sol.boundary_scan(score, n)[1:],
        "players in the rows": lambda score, n: sol.boundary_scan(score, n).T,
        "returns the change": lambda score, n: sol.boundary_scan(score, n) - sol.boundary_scan(score, n)[0],
        "one group per row alone": lambda score, n: t.stack(
            [sol.owen_values(score, n, [tuple(range(n))])]
            + [sol.owen_values(score, n, [(b,), tuple(p for p in range(n) if p != b)]) for b in range(1, n)]
        ),
    },
    "owen_from_dividends": {
        "shapley, whatever the groups": _rule(lambda k, m, size, G: 1 / size),
        "counts groups that aren't touched": _rule(lambda k, m, size, G: 1 / (G * m)),
        "splits by the size of the group": lambda n, dividends, groups: sum(
            t.tensor(
                [
                    v * (p in c) / (sum(bool(c & set(g)) for g in groups) * next(len(g) for g in groups if p in g))
                    for p in range(n)
                ],
                dtype=t.float64,
            )
            for c, v in dividends.items()
        ),
        "every group in full": _rule(lambda k, m, size, G: 1 / m),
        "forgets the second sharing": _rule(lambda k, m, size, G: 1 / k),
        "the lonely one gets it all": _rule(lambda k, m, size, G: float(m == 1) if k > 1 else 1 / m),
    },
    "neutralize": {
        "changes nothing": lambda table, word, while_hidden: dict(table),
        "switches the word off everywhere": _neutralize(lambda c, w, h: w in c, _without_word),
        "switches it off while the other is visible": _neutralize(lambda c, w, h: w in c and h in c, _without_word),
        "mixes up the two words": _neutralize(lambda c, w, h: h in c and w not in c, lambda table, c, w, h: table[c - {h}]),
        "takes the empty score": _neutralize(_alone, lambda table, c, w, h: table[frozenset()]),
        "sets the score to zero": _neutralize(_alone, lambda table, c, w, h: 0.0),
        "takes the score with both words": _neutralize(_alone, lambda table, c, w, h: table[c | {h}]),
        "drops the states": lambda table, word, while_hidden: {c: v for c, v in table.items() if not _alone(c, word, while_hidden)},
        "changes the original table": _neutralize_in_place,
        "ignores its arguments": lambda table, word, while_hidden: sol.neutralize(table, 1, 3),
    },
    "fit_credits": {
        "forgets the total": _unconstrained,
        "shifts to the total afterwards": _shifted_to_the_total,
        "rescales to the total afterwards": _scaled_to_the_total,
        "ignores the row weights": lambda n, c, y, w, total: sol.fit_credits(n, c, y, [1.0] * len(w), total),
        "drops repeated rows": _drops_repeated_rows,
        "applies the weights twice": _squared_weights,
    },
    "shapley_kernel": {
        "constant": lambda size, n: 1.0,
        "forgets the binomial": lambda size, n: (n - 1) / (size * (n - size)),
        "forgets n - size": lambda size, n: (n - 1) / (math.comb(n, size) * size),
        "forgets the numerator": lambda size, n: 1 / (math.comb(n, size) * size * (n - size)),
        "arrival weight": lambda size, n: sol.arrival_weight(size, n),
    },
    "kernelshap": {
        "targets without the empty score taken off": _kernelshap(empty=0.0),
        "total is the full score": _kernelshap(total_minus=0.0),
        "always kernel weights": _kernelshap(weights=lambda c, n: [sol.shapley_kernel(len(x), n) for x in c]),
        "always equal weights": _kernelshap(weights=lambda c, n: [1.0] * len(c)),
        "measures every coalition": _peeks_at_the_table,
        "ignores the sample": _uses_everything,
    },
    "weight_sweep": {
        "ignores the exponent": _sweep(power=lambda w, a: w),
        "multiplies instead of a power": _sweep(power=lambda w, a: w * (a + 2)),
        "average error": _sweep(measure=lambda gap: gap.abs().mean()),
        "signed error": _sweep(measure=lambda gap: gap.max()),
        "first player only": _sweep(measure=lambda gap: gap[0].abs()),
        "one weight for all middle sizes": _one_middle_weight,
    },
    "draw_coalitions": {
        "always uniform": lambda n, budget, by_kernel, with_partner, seed: sol.draw_coalitions(n, budget, False, with_partner, seed),
        "always by the kernel": lambda n, budget, by_kernel, with_partner, seed: sol.draw_coalitions(
            n, budget, True, with_partner, seed
        ),
        "always brings the partner": _always_with_partner,
        "forgets the partners": lambda n, budget, by_kernel, with_partner, seed: sol.draw_coalitions(
            n, budget + with_partner * (budget % 2) * 100, by_kernel, False, seed
        ),
        "ignores the seed": lambda n, budget, by_kernel, with_partner, seed: sol.draw_coalitions(n, budget, by_kernel, with_partner, 0),
        "drops repeats": _without_replacement,
        "the budget counts draws": _budget_counts_draws,
        "every size equally likely": _uniform_sizes,
        "accepts impossible budgets": _raises_nothing,
    },
    "sampling_study": {
        "kernel weights for every recipe": _study(weights=lambda recipe, kernel_rows: True),
        "equal weights for every recipe": _study(weights=lambda recipe, kernel_rows: False),
        "signed errors": _study(change=lambda gap: gap.max()),
        "average error": _study(change=lambda gap: gap.abs().mean()),
        "first player only": _study(change=lambda gap: gap[0].abs()),
        "the same seed every time": _study(seeds_used=lambda seed: 0),
        "both games against the original": _study(exact_of="the original"),
        "the control removes scores": _study(pairs_from=_no_large_scores),
        "the control is the game itself": _study(pairs_from=dict),
        "no recipe has partners": _study(partner=lambda with_partner: False),
        "counts the seeds instead of using them": _study(by_position=True),
        "equal weights for both uniform recipes": _study(weights=lambda recipe, kernel_rows: recipe == "kernel used twice"),
        "uniform draws with kernel weights as kernel + partner": _study(
            kernel=lambda recipe, by_kernel: by_kernel and recipe != "kernel + partner",
            weights=lambda recipe, kernel_rows: kernel_rows or recipe == "kernel + partner",
        ),
    },
}


@pytest.mark.parametrize("name,label", [(name, label) for name, variants in WRONG.items() for label in variants])
def test_wrong_answer_is_rejected(name, label):
    with pytest.raises(AssertionError):
        run_lesson_test(name, WRONG[name][label])


# ---- correct answers that look different from ours ------------------------------------------------


def _contexts_with_combinations(score, num_players, groups):
    """The same contexts as ours, listed with itertools and weighted by binomial coefficients."""
    if sorted(p for g in groups for p in g) != list(range(num_players)):
        raise ValueError
    credits = t.zeros(num_players, dtype=t.float64)
    for player in range(num_players):
        home = next(g for g in groups if player in g)
        others, mates = [g for g in groups if g != home], [p for p in home if p != player]
        for i in range(len(others) + 1):
            for blocks in itertools.combinations(others, i):
                for j in range(len(mates) + 1):
                    for chosen in itertools.combinations(mates, j):
                        present = frozenset(chosen).union(*blocks)
                        share = len(groups) * math.comb(len(others), i) * len(home) * math.comb(len(mates), j)
                        credits[player] += (score(present | {player}) - score(present)) / share
    return credits


def _rule_player_by_player(num_players, dividends, groups):
    home = {p: frozenset(g) for g in groups for p in g}
    return t.tensor(
        [
            sum(v / (len({home[q] for q in c}) * len(c & home[p])) for c, v in dividends.items() if p in c)
            for p in range(num_players)
        ],
        dtype=t.float64,
    )


def _substituted_fit(num_players, coalitions, targets, row_weights, total):
    """No multiplier: start from an equal split of the total and fit only the directions that keep the sum."""
    X = t.tensor([[float(p in c) for p in range(num_players)] for c in coalitions], dtype=t.float64)
    root = t.tensor(row_weights, dtype=t.float64).sqrt()
    start = t.full((num_players,), total / num_players, dtype=t.float64)
    centre = t.eye(num_players, dtype=t.float64) - 1 / num_players
    left, right = root[:, None] * (X @ centre), root * (t.tensor(targets, dtype=t.float64) - X @ start)
    return start + centre @ t.linalg.lstsq(left, right, driver="gelsd").solution


def _draws_with_multinomial(num_players, budget, by_kernel, with_partner, seed):
    rows = interior(num_players)
    if budget > len(rows) or (with_partner and budget % 2):
        raise ValueError
    generator = t.Generator().manual_seed(seed)
    chances = t.tensor([sol.shapley_kernel(len(c), num_players) if by_kernel else 1.0 for c in rows], dtype=t.float64)
    drawn = []
    while len(set(drawn)) < budget:
        c = rows[int(t.multinomial(chances, 1, generator=generator))]
        drawn += [c, full(num_players) - c] if with_partner else [c]
    return drawn


def _fit_in_float32(num_players, coalitions, targets, row_weights, total):
    X = t.tensor([[float(p in c) for p in range(num_players)] for c in coalitions], dtype=t.float32)
    y, w = t.tensor(targets, dtype=t.float32), t.tensor(row_weights, dtype=t.float32)
    system = t.ones(num_players + 1, num_players + 1)
    system[:num_players, :num_players], system[num_players, num_players] = X.T @ (w[:, None] * X), 0.0
    right_side = t.cat([X.T @ (w * y), t.tensor([total], dtype=t.float32)])
    return t.linalg.lstsq(system, right_side, driver="gelsd").solution[:num_players]


def _owen_in_float32(score, num_players, groups):
    return sol.owen_values(score, num_players, groups).float()


ALTERNATIVES = {
    "owen_values": _contexts_with_combinations,
    "owen_from_dividends": _rule_player_by_player,
    "fit_credits": _substituted_fit,
    "draw_coalitions": _draws_with_multinomial,
}


@pytest.mark.parametrize("name", ALTERNATIVES)
def test_correct_alternative_passes(name):
    run_lesson_test(name, ALTERNATIVES[name])


@pytest.mark.parametrize("name,function", [("fit_credits", _fit_in_float32), ("owen_values", _owen_in_float32)])
def test_correct_answer_in_float32_passes(name, function):
    run_lesson_test(name, function)


@pytest.mark.parametrize("shift", [0, 1000, 2000])
def test_the_study_accepts_another_correct_sampler(monkeypatch, shift):
    """The learner's own random numbers differ from ours, and the study's test works with their sampler."""

    def draw(num_players, budget, by_kernel, with_partner, seed):
        return _draws_with_multinomial(num_players, budget, by_kernel, with_partner, seed + shift)

    monkeypatch.setattr(sol, "draw_coalitions", draw)
    run_lesson_test("sampling_study", sol.sampling_study)


# ---- the cheapest shortcut past the signature figure -----------------------------------------------


def test_equal_shares_look_almost_right_and_still_fail():
    """Ignoring the boundary gets 30 of the 36 cells of the triple's panel, and every cell of the pair's."""
    triple = sol.game_from_dividends(6, {frozenset({1, 2, 3}): 1.0})
    scan = sol.boundary_scan(triple.__getitem__, 6)
    cheat = scan[:1].expand(6, 6)
    assert int(t.isclose(cheat, scan).sum()) == 30
    for name, shortcut in (
        ("owen_values", lambda score, n, groups: sol.owen_values(score, n, [tuple(range(n))])),
        ("boundary_scan", lambda score, n: sol.boundary_scan(score, n)[:1].expand(n, n)),
        ("owen_from_dividends", lambda n, dividends, groups: sol.owen_from_dividends(n, dividends, [tuple(range(n))])),
    ):
        with pytest.raises(AssertionError):
            getattr(lesson_tests, "test_" + name)(shortcut)


# ---- claims the page makes ------------------------------------------------------------------------


def _random_partition(num_players, seed):
    rng = random.Random(seed)
    seats = [rng.randrange(num_players) for _ in range(num_players)]
    return [tuple(p for p in range(num_players) if seats[p] == g) for g in sorted(set(seats))]


def test_no_grouping_moves_a_pair_and_an_uneven_cut_moves_a_triple():
    pair = sol.game_from_dividends(5, {frozenset({1, 3}): 1.0})
    for seed in range(30):
        credits = sol.owen_values(pair.__getitem__, 5, _random_partition(5, seed))
        assert t.allclose(credits, t.tensor([0, 0.5, 0, 0.5, 0], dtype=t.float64))
    scan = sol.boundary_scan(sol.game_from_dividends(6, {frozenset({1, 2, 3}): 1.0}).__getitem__, 6)[:, 1:4]
    third = [1 / 3] * 3
    expected = [third, third, [1 / 2, 1 / 4, 1 / 4], [1 / 4, 1 / 4, 1 / 2], third, third]
    assert t.allclose(scan, t.tensor(expected, dtype=t.float64))


@pytest.mark.parametrize("num_players", [5, 8])
def test_partners_solve_a_game_of_singles_and_pairs(num_players):
    generator = t.Generator().manual_seed(num_players)
    terms = [c for c in sol.all_coalitions(num_players) if 0 < len(c) < 3]
    dividends = dict(zip(terms, t.randn(len(terms), generator=generator, dtype=t.float64).tolist()))
    score = sol.game_from_dividends(num_players, dividends, baseline=1.5).__getitem__
    exact = sol.owen_values(score, num_players, [tuple(range(num_players))])
    singles = [frozenset({p}) for p in range(num_players - 1)]
    sample = [c for single in singles for c in (single, full(num_players) - single)]
    assert t.allclose(sol.kernelshap(score, num_players, sample, [1.0] * len(sample)), exact, atol=1e-9)
    too_few = sample[:-2]
    assert (sol.kernelshap(score, num_players, too_few, [1.0] * len(too_few)) - exact).abs().max() > 1e-3
    assert sol.weight_sweep(score, num_players, [-1.0, 0.0, 2.0]).max() < 1e-9


def test_a_repeated_coalition_costs_no_call():
    counted = sol.CountedScore(lambda c: float(len(c)))
    sample = sol.draw_coalitions(6, budget=20, by_kernel=True, with_partner=True, seed=1)
    sol.kernelshap(counted, 6, sample, [1.0] * len(sample))
    assert counted.calls == 22 < len(sample) + 2 and max(Counter(sample).values()) > 1


PRICES = [
    ([(0, 1, 2, 3), (4, 5, 6, 7)], 60),
    ([(0, 1), (2, 3), (4, 5), (6, 7)], 80),
    ([(0, 1), (2, 3, 4, 5, 6, 7)], 132),
    ([(0,), tuple(range(1, 8))], 256),
    ([(0, 1, 2, 3), (4,), (5,), (6,), (7,)], 256),  # the largest group alone doesn't set the price
]


@pytest.mark.parametrize("groups,calls", PRICES)
def test_the_price_depends_on_the_size_and_the_number_of_groups(groups, calls):
    counted = sol.CountedScore(lambda c: 0.0)
    sol.owen_values(counted, 8, groups)
    assert counted.calls == calls


def test_partners_are_exact_only_if_the_sample_pins_down_all_credits():
    generator = t.Generator().manual_seed(0)
    terms = [c for c in sol.all_coalitions(8) if 0 < len(c) < 3]
    dividends = dict(zip(terms, t.randn(len(terms), generator=generator, dtype=t.float64).tolist()))
    score = sol.game_from_dividends(8, dividends).__getitem__
    exact = sol.owen_values(score, 8, [tuple(range(8))])
    for seed, unlucky in ((0, False), (685, True)):
        sample = sol.draw_coalitions(8, 32, by_kernel=True, with_partner=True, seed=seed)
        masks = t.tensor([[float(p in c) for p in range(8)] for c in sample], dtype=t.float64)
        directions = masks @ (t.eye(8, dtype=t.float64) - 1 / 8)  # changes of the credits that keep their sum
        error = (sol.kernelshap(score, 8, sample, [1.0] * len(sample)) - exact).abs().max()
        assert (int(t.linalg.matrix_rank(directions)) < 7) == unlucky and (error > 1e-3) == unlucky


def test_seeing_every_coalition_is_not_yet_exact():
    """Drawn rows keep their random counts, so full coverage leaves an error that the fit without sampling doesn't have."""
    dividends = {frozenset({0}): 1.0, frozenset({1, 2, 3}): 6.0, frozenset({0, 2, 3, 4}): -8.0}
    score = sol.game_from_dividends(5, dividends).__getitem__
    exact, rows = sol.owen_values(score, 5, [tuple(range(5))]), interior(5)
    sample = sol.draw_coalitions(5, len(rows), by_kernel=True, with_partner=True, seed=0)
    assert set(sample) == set(rows)
    assert (sol.kernelshap(score, 5, sample, [1.0] * len(sample)) - exact).abs().max() > 1e-2
    assert (sol.kernelshap(score, 5, rows, [sol.shapley_kernel(len(c), 5) for c in rows]) - exact).abs().max() < 1e-9


def test_float32_default_and_thread_count_do_not_matter():
    dtype, threads = t.get_default_dtype(), t.get_num_threads()
    try:
        for number in (1, 4):
            t.set_num_threads(number)
            t.set_default_dtype(t.float32)
            lesson_tests.test_fit_credits(sol.fit_credits)
            lesson_tests.test_kernelshap(sol.kernelshap)
    finally:
        t.set_default_dtype(dtype)
        t.set_num_threads(threads)


def test_boundary_map_draws_one_panel_per_game():
    import matplotlib.pyplot as plt

    scan = sol.boundary_scan(sol.game_from_dividends(4, {frozenset({0, 1, 2}): 1.0}).__getitem__, 4)
    fig = utils.plot_boundary_maps({"one": scan, "two": scan}, "abcd", fractions=True)
    labels = {text.get_text() for text in fig.axes[0].texts}
    assert len(fig.axes) == 2 and labels == {"0", "1/3", "1/4", "1/2"}
    plt.close(fig)
