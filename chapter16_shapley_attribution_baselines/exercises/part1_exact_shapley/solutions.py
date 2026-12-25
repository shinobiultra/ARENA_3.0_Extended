# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import random
import sys
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import torch as t
from IPython import get_ipython

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter16_shapley_attribution_baselines"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter16_shapley_attribution_baselines.exercises.part1_exact_shapley import tests, utils

PLAYER_NAMES = utils.PLAYER_NAMES  # ("input", "memory", "router", "readout")
Coalition = frozenset[int]
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()

# %%

def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size, from the empty one to the full one."""
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    )


def coalition_values_from_function(num_players: int, value_fn: Callable[[Coalition], float]) -> dict[Coalition, float]:
    """The score table {coalition: value_fn(coalition)} over every coalition."""
    return {coalition: float(value_fn(coalition)) for coalition in all_coalitions(num_players)}


if MAIN:
    tests.test_all_coalitions(all_coalitions)
    tests.test_coalition_values_from_function(coalition_values_from_function)

# %%

if MAIN:
    toy_values = coalition_values_from_function(4, utils.toy_model_score)
    nobody, everybody = frozenset(), frozenset(range(4))
    total_change = toy_values[everybody] - toy_values[nobody]
    for coalition, score in toy_values.items():
        print(f"{score:6.2f}   {utils.names_of(coalition)}")
    print(f"\nFrom nobody to everybody the score changes by {total_change:.1f}")

# %%

def standalone_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """v({i}) - v(nobody) for every player i. Shape (num_players,)."""
    effects = [values[frozenset({player})] - values[frozenset()] for player in range(num_players)]
    return t.tensor(effects, dtype=t.float64)


def leave_one_out_effects(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """v(everybody) - v(everybody but i) for every player i. Shape (num_players,)."""
    full = frozenset(range(num_players))
    return t.tensor([values[full] - values[full - {player}] for player in range(num_players)], dtype=t.float64)


if MAIN:
    tests.test_standalone_effects(standalone_effects)
    tests.test_leave_one_out_effects(leave_one_out_effects)

# %%

if MAIN:
    alone = standalone_effects(toy_values, num_players=4)
    ablated = leave_one_out_effects(toy_values, num_players=4)
    print("            on its own   leave one out")
    for player, name in enumerate(PLAYER_NAMES):
        print(f"{name:<9}   {alone[player]:+10.1f}   {ablated[player]:+13.1f}")
    print(f"{'sum':<9}   {alone.sum():+10.1f}   {ablated.sum():+13.1f}")
    print(f"\nThe model's total change is {total_change:+.1f}")

# %%

def marginal_effects(values: Mapping[Coalition, float], num_players: int, player: int) -> dict[Coalition, float]:
    """{context: v(context + player) - v(context)} over all 2**(num_players - 1) contexts without `player`."""
    return {
        context: values[context | {player}] - values[context]
        for context in all_coalitions(num_players)
        if player not in context
    }


if MAIN:
    tests.test_marginal_effects(marginal_effects)

# %%

if MAIN:
    memory = 1
    memory_effects = marginal_effects(toy_values, num_players=4, player=memory)
    utils.plot_context_heatmap(memory_effects, player=memory)
    plt.show()

# %%

def credits_in_order(values: Mapping[Coalition, float], ordering: Sequence[int]) -> t.Tensor:
    """How much each player changes the score when it arrives. Entry i belongs to player i. Shape (num_players,)."""
    credits = t.zeros(len(ordering), dtype=t.float64)
    present = frozenset()
    for player in ordering:
        credits[player] = values[present | {player}] - values[present]
        present = present | {player}
    return credits


def permutation_shapley_values(
    values: Mapping[Coalition, float], num_players: int, orderings: Sequence[Sequence[int]] | None = None
) -> t.Tensor:
    """The average of `credits_in_order` over `orderings` (default: all n! orders). Shape (num_players,)."""
    if orderings is None:
        orderings = list(itertools.permutations(range(num_players)))
    return sum(credits_in_order(values, ordering) for ordering in orderings) / len(orderings)


if MAIN:
    tests.test_credits_in_order(credits_in_order)
    tests.test_permutation_shapley_values(permutation_shapley_values)

# %%

if MAIN:
    all_orderings = list(itertools.permutations(range(4)))
    counts = Counter(round(credits_in_order(toy_values, order)[memory].item(), 1) for order in all_orderings)
    print("The memory's credit when it arrives, over all 24 orders:")
    for credit, count in sorted(counts.items()):
        print(f"  {credit:+.1f} in {count} orders")
    fair = permutation_shapley_values(toy_values, num_players=4)
    print(f"Average: {fair[memory]:+.2f}\n")
    print("Shapley values:", {name: round(value, 2) for name, value in zip(PLAYER_NAMES, fair.tolist())})
    print(f"Their sum: {fair.sum():.1f}, and the model's total change: {total_change:.1f}")

# %%

def arrival_weight(context_size: int, num_players: int) -> float:
    """The fraction of orders in which one particular set of `context_size` players is exactly who came before."""
    before = math.factorial(context_size)
    after = math.factorial(num_players - context_size - 1)
    return before * after / math.factorial(num_players)


def exact_shapley_values(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
    """Shapley values as weighted sums of marginal effects over contexts. Shape (num_players,)."""
    credits = [
        sum(
            arrival_weight(len(context), num_players) * effect
            for context, effect in marginal_effects(values, num_players, player).items()
        )
        for player in range(num_players)
    ]
    return t.tensor(credits, dtype=t.float64)


if MAIN:
    tests.test_arrival_weight(arrival_weight)
    tests.test_exact_shapley_values(exact_shapley_values)

# %%

if MAIN:
    exact = exact_shapley_values(toy_values, num_players=4)
    print("What the memory finds   effect   weight")
    for context, effect in memory_effects.items():
        print(f"{utils.names_of(context):<22} {effect:+7.1f}   {arrival_weight(len(context), 4):6.3f}")
    plain_mean = sum(memory_effects.values()) / len(memory_effects)
    print(f"\nWeighted sum = {exact[memory]:.3f}, plain mean of the eight effects = {plain_mean:.3f}")
    print(f"Largest difference from the average over orders, over all players: {(exact - fair).abs().max():.0e}")

# %%

if MAIN:
    control_values = coalition_values_from_function(
        4, lambda active: toy_values[nobody] + sum(alone[player].item() for player in active)
    )
    
    
    def three_answers(values: Mapping[Coalition, float], player: int) -> dict[str, float]:
        """One component's standalone effect, Shapley value and leave-one-out effect."""
        return {
            "on its own": standalone_effects(values, num_players=4)[player].item(),
            "fair share": exact_shapley_values(values, num_players=4)[player].item(),
            "ablated": leave_one_out_effects(values, num_players=4)[player].item(),
        }
    
    
    control_effects = marginal_effects(control_values, num_players=4, player=memory)
    context_weights = {context: arrival_weight(len(context), 4) for context in memory_effects}
    utils.plot_three_answers(
        memory_effects,
        three_answers(toy_values, memory),
        control_effects,
        three_answers(control_values, memory),
        context_weights,
        player=memory,
    )
    plt.show()
    nearest = min(memory_effects.values(), key=lambda effect: abs(effect - exact[memory].item()))
    print(f"The memory's fair share is {exact[memory]:+.1f}; the nearest effect it really has is {nearest:+.1f}")

# %%

def axiom_violations(
    credit_rule: Callable[[Mapping[Coalition, float], int], t.Tensor],
    game: Mapping[Coalition, float],
    other_game: Mapping[Coalition, float],
    num_players: int,
) -> dict[str, float]:
    """How badly a credit rule breaks "adds up", "dummy", "symmetry" and "additivity" (0 means it passes)."""
    credits = credit_rule(game, num_players)
    change = game[frozenset(range(num_players))] - game[frozenset()]

    with_dummy = coalition_values_from_function(num_players + 1, lambda active: game[active - {num_players}])
    dummy_credit = credit_rule(with_dummy, num_players + 1)[num_players]

    all_three = coalition_values_from_function(3, lambda active: len(active) == 3)
    twins = credit_rule(all_three, 3)

    summed_game = {coalition: game[coalition] + other_game[coalition] for coalition in game}
    gap = credit_rule(summed_game, num_players) - credits - credit_rule(other_game, num_players)

    return {
        "adds up": abs(credits.sum().item() - change),
        "dummy": abs(dummy_credit.item()),
        "symmetry": (twins.max() - twins.min()).item(),
        "additivity": gap.abs().max().item(),
    }


if MAIN:
    tests.test_axiom_violations(axiom_violations)

# %%

if MAIN:
    def equal_split(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
        change = values[frozenset(range(num_players))] - values[frozenset()]
        return t.full((num_players,), change / num_players, dtype=t.float64)
    
    
    def rescaled_leave_one_out(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
        effects = leave_one_out_effects(values, num_players)
        change = values[frozenset(range(num_players))] - values[frozenset()]
        return effects * change / effects.sum()
    
    
    def one_fixed_order(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
        return credits_in_order(values, range(num_players))
    
    
    def plain_mean(values: Mapping[Coalition, float], num_players: int) -> t.Tensor:
        effects = [list(marginal_effects(values, num_players, player).values()) for player in range(num_players)]
        return t.tensor(effects, dtype=t.float64).mean(-1)
    
    
    rules = {
        "leave one out": leave_one_out_effects,
        "rescaled leave one out": rescaled_leave_one_out,
        "equal split": equal_split,
        "one fixed order": one_fixed_order,
        "plain mean": plain_mean,
        "Shapley": exact_shapley_values,
    }
    readout_only = coalition_values_from_function(4, lambda active: 3.0 * (3 in active))
    print(f"{'violation of':<24}{'adds up':>10}{'dummy':>10}{'symmetry':>10}{'additivity':>12}    the memory's credit")
    for name, rule in rules.items():
        report = axiom_violations(rule, toy_values, readout_only, num_players=4)
        cells = ["ok" if violation < 1e-9 else f"{violation:.2f}" for violation in report.values()]
        credit = rule(toy_values, 4)[memory]
        print(f"{name:<24}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>12}    {credit:+.2f}")

# %%

def dividends_from_game(values: Mapping[Coalition, float], num_players: int) -> dict[Coalition, float]:
    """What each nonempty coalition adds beyond the empty score and the dividends of its proper subsets."""
    dividends = {}
    for group in all_coalitions(num_players):
        if group:
            already_explained = sum(dividend for smaller, dividend in dividends.items() if smaller < group)
            dividends[group] = values[group] - values[frozenset()] - already_explained
    return dividends


if MAIN:
    tests.test_dividends_from_game(dividends_from_game)

# %%

if MAIN:
    toy_dividends = dividends_from_game(toy_values, num_players=4)
    nonzero = {group: dividend for group, dividend in toy_dividends.items() if abs(dividend) > 1e-9}
    print(f"{len(nonzero)} of the {len(toy_dividends)} dividends are nonzero:")
    for group, dividend in nonzero.items():
        print(f"  {dividend:+.1f}   {utils.names_of(group)}")

# %%

def game_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], baseline: float = 0.0
) -> dict[Coalition, float]:
    """The score table: the baseline plus every dividend whose group is contained in the coalition."""
    return coalition_values_from_function(
        num_players,
        lambda coalition: baseline + sum(dividend for group, dividend in dividends.items() if group <= coalition),
    )


def shapley_from_dividends(num_players: int, dividends: Mapping[Coalition, float]) -> t.Tensor:
    """Shapley values: each dividend is shared equally among the members of its group. Shape (num_players,)."""
    credits = t.zeros(num_players, dtype=t.float64)
    for group, dividend in dividends.items():
        for player in group:
            credits[player] += dividend / len(group)
    return credits


if MAIN:
    tests.test_game_from_dividends(game_from_dividends)
    tests.test_shapley_from_dividends(shapley_from_dividends)

# %%

if MAIN:
    rebuilt = game_from_dividends(4, toy_dividends, baseline=toy_values[nobody])
    rebuild_error = max(abs(rebuilt[coalition] - toy_values[coalition]) for coalition in toy_values)
    print(f"Largest error of the scores rebuilt from the dividends: {rebuild_error:.0e}")
    print(f"Largest error of the shared-out dividends against Shapley: {(shapley_from_dividends(4, toy_dividends) - exact).abs().max():.0e}\n")
    
    print(f"{'what the memory gets from':<28}{'on its own':>12}{'fair share':>12}{'ablated':>10}")
    totals = t.zeros(3, dtype=t.float64)
    for group, dividend in nonzero.items():
        if memory in group:
            payments = t.tensor([dividend if len(group) == 1 else 0.0, dividend / len(group), dividend], dtype=t.float64)
            totals += payments
            label = f"{dividend:+.1f}  {utils.names_of(group)}"
            print(f"{label:<28}{payments[0]:>+12.1f}{payments[1]:>+12.1f}{payments[2]:>+10.1f}")
    print(f"{'total':<28}{totals[0]:>+12.1f}{totals[1]:>+12.1f}{totals[2]:>+10.1f}")

# %%

def knock_out(
    values: Mapping[Coalition, float], num_players: int, interactions: Sequence[Coalition]
) -> dict[Coalition, float]:
    """The score table of the same game with the dividends of the groups in `interactions` set to zero."""
    dividends = dividends_from_game(values, num_players)
    kept = {group: dividend for group, dividend in dividends.items() if group not in interactions}
    return game_from_dividends(num_players, kept, baseline=values[frozenset()])


if MAIN:
    tests.test_knock_out(knock_out)

# %%

if MAIN:
    pair, triple = frozenset({0, 1}), frozenset({0, 1, 2})
    cases = {
        "The toy": [],
        "Control: without router-readout": [frozenset({2, 3})],
        "Without input-memory": [pair],
        "Without the triple": [triple],
        "Without both": [pair, triple],
    }
    panels = {}
    for name, interactions in cases.items():
        changed = knock_out(toy_values, 4, interactions)
        effects = marginal_effects(changed, num_players=4, player=memory)
        helps = sum(effect > 1e-9 for effect in effects.values())
        share = exact_shapley_values(changed, num_players=4)[memory].item()
        panels[f"{name}: helps in {helps} of 8, fair share {utils.signed(share)}"] = effects
    utils.plot_knock_outs(panels, player=memory)
    plt.show()

# %%

if MAIN:
    PLAY_PLAYER = 2  # 0 input, 1 memory, 2 router, 3 readout
    PLAY_CHANGES = {}  # for example {frozenset({1, 2}): 0.6}
    
    play_dividends = toy_dividends | PLAY_CHANGES
    play_values = game_from_dividends(4, play_dividends, baseline=toy_values[nobody])
    play_direct = {group: dividend for group, dividend in play_dividends.items() if len(group) == 1}
    play_control = game_from_dividends(4, play_direct, baseline=toy_values[nobody])
    utils.plot_three_answers(
        marginal_effects(play_values, num_players=4, player=PLAY_PLAYER),
        three_answers(play_values, PLAY_PLAYER),
        marginal_effects(play_control, num_players=4, player=PLAY_PLAYER),
        three_answers(play_control, PLAY_PLAYER),
        {context: arrival_weight(len(context), 4) for context in all_coalitions(4) if PLAY_PLAYER not in context},
        player=PLAY_PLAYER,
    )
    plt.show()

# %%

def last_arrival_shares(orderings: Sequence[tuple[int, ...]], group: Coalition) -> dict[int, float]:
    """For each member of `group`, the fraction of orders in which it arrives last among the group."""
    last = [max(group, key=ordering.index) for ordering in orderings]
    return {player: last.count(player) / len(orderings) for player in group}


def is_balanced(orderings: Sequence[tuple[int, ...]], groups: Sequence[Coalition]) -> bool:
    """Whether, in every group, all members arrive last equally often."""
    for group in groups:
        shares = last_arrival_shares(orderings, group).values()
        if max(shares) - min(shares) > 1e-9:
            return False
    return True


if MAIN:
    tests.test_last_arrival_shares(last_arrival_shares)
    tests.test_is_balanced(is_balanced)

# %%

def find_balanced_orderings(
    groups: Sequence[Coalition], num_players: int, num_orderings: int, seed: int = 0, max_tries: int = 100_000
) -> list[tuple[int, ...]]:
    """A random set of `num_orderings` different orders that is balanced for every group in `groups`."""
    rng = random.Random(seed)
    orders = list(itertools.permutations(range(num_players)))
    for _ in range(max_tries):
        sample = rng.sample(orders, num_orderings)
        if is_balanced(sample, groups):
            return sample
    raise ValueError(f"No balanced set of {num_orderings} orders in {max_tries} tries.")


if MAIN:
    tests.test_find_balanced_orderings(find_balanced_orderings)

# %%

if MAIN:
    interacting = [group for group in nonzero if len(group) > 1]
    balanced_six = find_balanced_orderings(interacting, num_players=4, num_orderings=6, seed=0)
    print("Your balanced six:", balanced_six)
    
    
    def sample_error(values: Mapping[Coalition, float], orderings: Sequence[tuple[int, ...]]) -> float:
        """The largest error of any component's credit when averaging over these orders only."""
        estimate = permutation_shapley_values(values, 4, orderings)
        return (estimate - exact_shapley_values(values, 4)).abs().max().item()
    
    
    def random_set_errors(values: Mapping[Coalition, float], num_orderings: int, num_sets: int = 2_000) -> t.Tensor:
        """`sample_error` of many random sets of different orders. Shape (num_sets,)."""
        credits = t.stack([credits_in_order(values, order) for order in all_orderings])  # (24, 4)
        generator = t.Generator().manual_seed(num_orderings)
        chosen = t.rand(num_sets, 24, generator=generator).argsort(-1)[:, :num_orderings]
        return (credits[chosen].mean(1) - credits.mean(0)).abs().amax(-1)
    
    
    sizes = [2, 4, 6, 8, 12, 16, 20, 24]
    random_errors = {size: random_set_errors(toy_values, size) for size in sizes}
    print(f"Random sets of six: median error {random_errors[6].median():.2f}")
    print(f"The balanced six:   error {sample_error(toy_values, balanced_six):.0e}")

# %%

if MAIN:
    fourway_values = game_from_dividends(4, toy_dividends | {everybody: 2.0}, baseline=toy_values[nobody])
    
    
    def is_even(ordering: tuple[int, ...]) -> bool:
        """Whether an even number of pairs is out of order, i.e. an even number of swaps leads here from (0, 1, 2, 3)."""
        return sum(a > b for a, b in itertools.combinations(ordering, 2)) % 2 == 0
    
    
    even_orderings = [order for order in all_orderings if is_even(order)]
    every_group = [group for group in all_coalitions(4) if group]
    print("Balanced for all 15 groups?   six:", is_balanced(balanced_six, every_group), "  even 12:", is_balanced(even_orderings, every_group))
    
    games = {"The toy": toy_values, "With a four-way interaction": fourway_values}
    stars = {
        title: {
            "your balanced six": (6, sample_error(values, balanced_six)),
            "the 12 even orders": (12, sample_error(values, even_orderings)),
        }
        for title, values in games.items()
    }
    fourway_errors = {size: random_set_errors(fourway_values, size) for size in sizes}
    utils.plot_sampling_errors(sizes, {"The toy": random_errors, "With a four-way interaction": fourway_errors}, stars)
    plt.show()
    print(f"Balanced six with the four-way interaction: error {stars['With a four-way interaction']['your balanced six'][1]:.2f}")
    
    generator = t.Generator().manual_seed(0)
    random_games = [
        dict(zip(all_coalitions(4), t.randn(16, generator=generator, dtype=t.float64).tolist())) for _ in range(200)
    ]
    print(f"Largest error of the 12 even orders over 200 random games: {max(sample_error(g, even_orderings) for g in random_games):.0e}")
    print(f"Median error of the balanced six over the same games: {t.tensor([sample_error(g, balanced_six) for g in random_games]).median():.2f}")

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",  # e.g. "C < B = A < D", from lowest to highest
        "Q4": "",
        "Q5": "",
    }
    my_reasons = {  # one sentence each: which result from this lesson are you relying on?
        "Q1": "",
        "Q2": "",
        "Q3": "",
        "Q4": "",
        "Q5": "",
    }

# %%

if MAIN:
    sys.path.append(str(root_dir / "infrastructure" / "extension" / "learner"))
    from quiz import Interval, Quiz, Ranking
    
    quiz = Quiz({
        "Q1": Interval("d", points=2),
        "Q2": Interval("c", points=2),
        "Q3": Ranking("C = D < B < A"),
        "Q4": Interval("e", points=3),
        "Q5": Interval("b", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    def surplus(values: Mapping[Coalition, float]) -> float:
        """The sum of the leave-one-out effects minus the model's total change."""
        return leave_one_out_effects(values, num_players=4).sum().item() - (values[everybody] - values[nobody])
    
    
    def with_backup(active: Coalition) -> float:
        """The toy's score when component 4 is an exact copy of the memory (1)."""
        return utils.toy_model_score({1 if player == 4 else player for player in active})
    
    
    baseline = toy_values[nobody]
    q1_value = surplus(game_from_dividends(4, toy_dividends | {everybody: 1.0}, baseline))
    flipped = game_from_dividends(4, toy_dividends | {triple: -1.5}, baseline)
    q2_value = sum(effect > 1e-9 for effect in marginal_effects(flipped, num_players=4, player=memory).values())
    partners = game_from_dividends(4, toy_dividends | {frozenset({1, 3}): 1.0}, baseline)
    q3_values = dict(zip("ABCD", exact_shapley_values(partners, num_players=4).tolist()))
    there_and_back = permutation_shapley_values(toy_values, 4, [(0, 1, 2, 3), (3, 2, 1, 0)])
    q4_value = (there_and_back - exact).abs().max().item()
    backup_values = coalition_values_from_function(5, with_backup)
    backup_shapley = exact_shapley_values(backup_values, num_players=5)
    q5_value = backup_shapley[memory].item()
    
    print(f"Q1: surplus {surplus(toy_values):.2f} before, {q1_value:.2f} with the four-way interaction")
    print(f"Q2: helps in {q2_value} of 8;", {name: round(value, 2) for name, value in three_answers(flipped, memory).items()})
    print("Q3:", {f"{letter} {name}": round(value, 3) for (letter, value), name in zip(q3_values.items(), PLAYER_NAMES)})
    print("Q4: errors per component", [round(error, 3) for error in (there_and_back - exact).tolist()])
    print("Q5: Shapley values with a backup", [round(value, 3) for value in backup_shapley.tolist()])
    print("    leave-one-out with a backup ", [round(value, 3) for value in leave_one_out_effects(backup_values, 5).tolist()])
    utils.plot_quiz_runs(
        {
            "Q1: leave-one-out surplus": {"the toy": surplus(toy_values), "*plus a four-way +1.0": q1_value},
            "Q2: contexts where the memory helps": {"the toy": 4, "*triple at -1.5": q2_value},
            "Q3: Shapley values, new pair": {f"*{name}": value for name, value in zip(PLAYER_NAMES, q3_values.values())},
            "Q4: largest error": {"balanced six": sample_error(toy_values, balanced_six), "*there and back": q4_value},
            "Q5: the memory's Shapley value": {"one memory": exact[memory].item(), "*each of two copies": q5_value},
        },
        ylabels=["sum of effects - total change", "contexts (of 8)", "credit", "error", "credit"],
    )
    plt.show()
    # The written key must match what these runs produced.
    EDGES = {
        "Q1": [4.5, 5.25, 6.5, 8.0],
        "Q2": [1, 2, 4, 6],
        "Q4": [0.1, 0.2, 0.3, 0.45],
        "Q5": [0.05, 0.2, 0.4, 0.8],
    }
    for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value, "Q5": q5_value}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
    ranking = Ranking.from_values(q3_values, eps=0.02)
    assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the runs say {ranking.key_text}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%
