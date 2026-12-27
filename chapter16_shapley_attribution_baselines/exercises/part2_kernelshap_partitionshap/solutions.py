# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import random
import sys
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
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
from chapter16_shapley_attribution_baselines.exercises.part2_kernelshap_partitionshap import tests, utils

Coalition = frozenset[int]
Score = Callable[[Coalition], float]  # anything you can ask "what's the score when only these players are there?"
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()

# %%

if MAIN:
    from transformers import AutoTokenizer, GPT2LMHeadModel
    
    GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    tokenizer = AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)
    gpt2 = GPT2LMHeadModel.from_pretrained("gpt2", revision=GPT2_REVISION).eval()
    
    
    def next_word_logprobs(words: Sequence[str], ending: str, visible: Iterable[int]) -> t.Tensor:
        """GPT-2's log-probability of every next token, when only the `visible` words are left in front of the ending."""
        text = "".join(f" {word}" for i, word in enumerate(words) if i in visible) + f" {ending}"
        tokens = t.tensor([[tokenizer.bos_token_id, *tokenizer.encode(text)]])
        return gpt2(tokens).logits[0, -1].log_softmax(-1)
    
    
    WORDS = ("The", "Statue", "of", "Liberty", "is", "in", "the", "city")
    NEW = tokenizer.encode(" New")[0]
    
    
    def prompt_score(visible: Coalition) -> float:
        """The log-probability of " New" after the visible words and the final "of"."""
        return next_word_logprobs(WORDS, "of", visible)[NEW].item()

# %%

if MAIN:
    print("log p(New)   GPT-2's first guess     what GPT-2 reads")
    for visible in ["01234567", "0234567", "0124567", "04567", "01", "3", "67", ""]:
        visible = frozenset(map(int, visible))
        logprobs = next_word_logprobs(WORDS, "of", visible)
        guess = f"{tokenizer.decode(logprobs.argmax().item())} ({logprobs.max().exp():.0%})"
        print(f"{logprobs[NEW]:10.2f}   {guess:<20}   {' '.join(word for i, word in enumerate(WORDS) if i in visible)} [of]")

# %%

class CountedScore:
    """A score function that remembers its answers, and counts the calls that really reached `score_fn`."""

    def __init__(self, score_fn: Score):
        self.score_fn = score_fn
        self.known: dict[Coalition, float] = {}
        self.calls = 0

    def __call__(self, coalition: Coalition) -> float:
        """The coalition's score, measured at most once."""
        if coalition not in self.known:
            self.known[coalition] = self.score_fn(coalition)
            self.calls += 1
        return self.known[coalition]


if MAIN:
    tests.test_CountedScore(CountedScore)

# %%

def all_coalitions(num_players: int) -> tuple[Coalition, ...]:
    """Every subset of range(num_players) as a frozenset, ordered by size, from the empty one to the full one."""
    return tuple(
        frozenset(group)
        for size in range(num_players + 1)
        for group in itertools.combinations(range(num_players), size)
    )


def arrival_weight(context_size: int, num_players: int) -> float:
    """The fraction of orders in which one particular set of `context_size` players is exactly who came before."""
    before = math.factorial(context_size)
    after = math.factorial(num_players - context_size - 1)
    return before * after / math.factorial(num_players)

# %%

def owen_values(score: Score, num_players: int, groups: Sequence[tuple[int, ...]]) -> t.Tensor:
    """What each player adds on arrival, averaged over the orders in which every group is one block. Shape (num_players,)."""
    if sorted(player for group in groups for player in group) != list(range(num_players)):
        raise ValueError(f"{groups} should contain each of the players 0 to {num_players - 1} exactly once")
    credits = t.zeros(num_players, dtype=t.float64)
    for g, group in enumerate(groups):
        other_groups = [*groups[:g], *groups[g + 1 :]]
        for earlier_groups in all_coalitions(len(other_groups)):
            outsiders = frozenset(player for index in earlier_groups for player in other_groups[index])
            group_weight = arrival_weight(len(earlier_groups), len(groups))
            for player in group:
                partners = [member for member in group if member != player]
                for earlier_partners in all_coalitions(len(partners)):
                    present = outsiders | {partners[index] for index in earlier_partners}
                    weight = group_weight * arrival_weight(len(earlier_partners), len(group))
                    credits[player] += weight * (score(present | {player}) - score(present))
    return credits


if MAIN:
    tests.test_owen_values(owen_values)

# %%

if MAIN:
    NO_GROUPS = [tuple(range(8))]
    PHRASES = [(0, 1, 2, 3), (4, 5, 6, 7)]
    without_groups, with_phrases = CountedScore(prompt_score), CountedScore(prompt_score)
    shapley = owen_values(without_groups, 8, NO_GROUPS)
    phrase_credits = owen_values(with_phrases, 8, PHRASES)
    
    fig, ax = plt.subplots(figsize=(9.4, 3.9))
    positions = t.arange(8)
    for shift, credits, color, label in ((-0.2, shapley, utils.MUTED, "no groups"), (0.2, phrase_credits, utils.NEW, "two phrases")):
        bars = ax.bar(positions + shift, credits, width=0.38, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8.5, padding=2)
    ax.axhline(0, color=utils.MUTED, linewidth=1)
    ax.set_xticks(positions, WORDS)
    ax.set_ylabel("credit (points of log-probability)")
    ax.set_title('Who made GPT-2 say "New"?')
    ax.legend(frameon=False)
    plt.show()
    
    everyone, nobody = frozenset(range(8)), frozenset()
    print(f"From the empty to the complete prompt the score changes by {prompt_score(everyone) - prompt_score(nobody):.3f}")
    print(f"no groups:   credits add up to {shapley.sum():.3f}, after {without_groups.calls} model calls")
    print(f"two phrases: credits add up to {phrase_credits.sum():.3f}, after {with_phrases.calls} model calls")

# %%

def boundary_scan(score: Score, num_players: int) -> t.Tensor:
    """Owen values for every position of one boundary. Shape (num_players, num_players): boundaries x players."""
    rows = [owen_values(score, num_players, [tuple(range(num_players))])]
    for boundary in range(1, num_players):
        groups = [tuple(range(boundary)), tuple(range(boundary, num_players))]
        rows.append(owen_values(score, num_players, groups))
    return t.stack(rows)


if MAIN:
    tests.test_boundary_scan(boundary_scan)

# %%

if MAIN:
    gpt2_score = without_groups  # it has already measured all 256 coalitions, so the scan costs no new model calls
    gpt2_scan = boundary_scan(gpt2_score, 8)
    print(f"{gpt2_score.calls} model calls so far. The credits add up to {gpt2_scan.sum(1).min():.3f} to {gpt2_scan.sum(1).max():.3f} in all {len(gpt2_scan)} rows.")

# %%

if MAIN:
    change = gpt2_scan - gpt2_scan[0]
    limit = change.abs().max()
    
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    ax.imshow(change, cmap=utils.SIGNED, vmin=-limit, vmax=limit, aspect="auto")
    for row in range(8):
        for column in range(8):
            value = change[row, column].item()
            color = "white" if abs(value) > 0.7 * limit else utils.INK
            ax.text(column, row, utils.signed(value), ha="center", va="center", fontsize=9.5, color=color)
    ax.set_xticks(range(8), WORDS)
    ax.set_yticks(range(8), utils.boundary_names(WORDS))
    ax.set_ylabel("where the boundary is")
    ax.spines[:].set_visible(False)
    ax.set_title("How a boundary changes each word's credit")
    plt.show()

# %%

def dividends_from_game(values: Mapping[Coalition, float], num_players: int) -> dict[Coalition, float]:
    """What each nonempty coalition adds beyond the empty score and the dividends of its proper subsets."""
    dividends = {}
    for group in all_coalitions(num_players):
        if group:
            already_explained = sum(dividend for smaller, dividend in dividends.items() if smaller < group)
            dividends[group] = values[group] - values[frozenset()] - already_explained
    return dividends


def game_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], baseline: float = 0.0
) -> dict[Coalition, float]:
    """The score table: the baseline plus every dividend whose group is contained in the coalition."""
    return {
        coalition: baseline + sum(dividend for group, dividend in dividends.items() if group <= coalition)
        for coalition in all_coalitions(num_players)
    }

# %%

if MAIN:
    letters = "abcdef"
    triple = game_from_dividends(6, {frozenset({1, 2, 3}): 1.0})
    pair = game_from_dividends(6, {frozenset({2, 3}): 1.0})
    utils.plot_boundary_maps(
        {
            "b, c and d are needed": boundary_scan(triple.__getitem__, 6),
            "only c and d are needed": boundary_scan(pair.__getitem__, 6),
        },
        letters,
        fractions=True,
    )
    plt.show()

# %%

if MAIN:
    PLAY_DIVIDENDS = {frozenset({0, 1, 3, 5}): 1.0}  # who has to be there, and what they score together
    
    play_game = game_from_dividends(6, PLAY_DIVIDENDS)
    utils.plot_boundary_maps({"your interaction": boundary_scan(play_game.__getitem__, 6)}, letters, fractions=True)
    plt.show()

# %%

def owen_from_dividends(
    num_players: int, dividends: Mapping[Coalition, float], groups: Sequence[tuple[int, ...]]
) -> t.Tensor:
    """Owen values straight from the dividends, without looking at any order. Shape (num_players,)."""
    credits = t.zeros(num_players, dtype=t.float64)
    for members, dividend in dividends.items():
        touched = [members & set(group) for group in groups if members & set(group)]
        for members_here in touched:
            for player in members_here:
                credits[player] += dividend / (len(touched) * len(members_here))
    return credits


if MAIN:
    tests.test_owen_from_dividends(owen_from_dividends)

# %%

if MAIN:
    gpt2_table = {coalition: gpt2_score(coalition) for coalition in all_coalitions(8)}
    gpt2_dividends = dividends_from_game(gpt2_table, 8)
    rule_error = (owen_from_dividends(8, gpt2_dividends, PHRASES) - phrase_credits).abs().max()
    print(f"Your rule against the average over orders, two phrases: off by at most {rule_error:.0e}")

# %%

if MAIN:
    KEEP_SIZES = {1, 3, 4, 5, 6, 7, 8}  # everything except the pairs
    
    kept = {group: dividend for group, dividend in gpt2_dividends.items() if len(group) in KEEP_SIZES}
    kept_scan = boundary_scan(game_from_dividends(8, kept).__getitem__, 8)
    utils.plot_boundary_maps(
        {"GPT-2, as it is": gpt2_scan - gpt2_scan[0], f"only the sizes {sorted(KEEP_SIZES)}": kept_scan - kept_scan[0]}, WORDS
    )
    plt.show()

# %%

if MAIN:
    print("what 'Statue' finds                 without   with   effect")
    for context in [(), (0,), (2,), (0, 2), (2, 3, 4, 5, 6, 7), (0, 2, 3, 4, 5, 6, 7)]:
        without, together = gpt2_table[frozenset(context)], gpt2_table[frozenset(context) | {1}]
        name = " ".join(WORDS[word] for word in context) or "(nothing)"
        print(f"{name:<34} {without:>8.2f} {together:>6.2f} {together - without:>+8.2f}")

# %%

if MAIN:
    def context_shares(player: int, num_players: int, groups: Sequence[tuple[int, ...]]) -> dict[Coalition, float]:
        """The share of the allowed orders in which `player` finds each context on arrival."""
        others = [context for context in all_coalitions(num_players) if player not in context]
        return {
            context: owen_values(lambda c, goal=context | {player}: float(c == goal), num_players, groups)[player].item()
            for context in others
        }
    
    
    for player, boundary in ((1, 2), (3, 4)):
        before = context_shares(player, 8, NO_GROUPS)
        after = context_shares(player, 8, [tuple(range(boundary)), tuple(range(boundary, 8))])
        effects = {context: gpt2_table[context | {player}] - gpt2_table[context] for context in before}
        parts = {context: (after[context] - before[context]) * effects[context] for context in before}
        print(f"'{WORDS[player]}' in the row '{utils.boundary_names(WORDS)[boundary]}': {sum(parts.values()):+.2f} in total. The largest parts:")
        for context in sorted(parts, key=lambda context: -abs(parts[context]))[:4]:
            name = " ".join(WORDS[word] for word in sorted(context)) or "(nothing)"
            print(f"  {name:<30} {before[context]:>5.1%} -> {after[context]:>5.1%}   effect {effects[context]:>+5.2f}   part {parts[context]:>+5.2f}")

# %%

def neutralize(table: Mapping[Coalition, float], word: int, while_hidden: int) -> dict[Coalition, float]:
    """The scores of a game in which `word` has no effect as long as `while_hidden` is missing."""
    return {
        state: table[state - {word}] if word in state and while_hidden not in state else score
        for state, score in table.items()
    }


if MAIN:
    tests.test_neutralize(neutralize)

# %%

if MAIN:
    beginnings = [frozenset({1}), frozenset({0, 1}), frozenset({1, 2}), frozenset({0, 1, 2})]
    changed_tables = {
        "nothing": gpt2_table,
        "'Statue' while 'Liberty' is hidden": neutralize(gpt2_table, 1, 3),
        "'Statue' while 'the' is hidden": neutralize(gpt2_table, 1, 6),
        "control: 'in' while 'the' is hidden": neutralize(gpt2_table, 5, 6),
        "'Statue' in the four beginnings": gpt2_table | {state: gpt2_table[state - {1}] for state in beginnings},
    }
    
    
    def strong_rows(table: Mapping[Coalition, float]) -> t.Tensor:
        """The largest change of any credit in the rows 'Statue | of', 'of | Liberty' and 'Liberty | is'."""
        scan = boundary_scan(table.__getitem__, 8)
        return (scan - scan[0]).abs().max(1).values[2:5]
    
    
    print(f"{'neutralized':<38}{'Statue | of':>14}{'of | Liberty':>14}{'Liberty | is':>14}")
    for name, table in changed_tables.items():
        print(f"{name:<38}" + "".join(f"{change:>14.2f}" for change in strong_rows(table)))
    all_controls = [neutralize(gpt2_table, word, hidden) for word in range(8) for hidden in range(8) if word not in (1, hidden)]
    weakest = t.stack([strong_rows(table) for table in all_controls]).min(0).values
    print(f"smallest of all {len(all_controls)} such controls".ljust(38) + "".join(f"{change:>14.2f}" for change in weakest))

# %%

if MAIN:
    neutral_scan = boundary_scan(neutralize(gpt2_table, 1, 3).__getitem__, 8)
    
    
    def called_score(visible: Coalition) -> float:
        """The log-probability of " New" after the visible words and the ending "called"."""
        return next_word_logprobs(WORDS, "called", visible)[NEW].item()
    
    
    called_game = CountedScore(called_score)
    called_scan = boundary_scan(called_game, 8)

# %%

if MAIN:
    lines = {
        '"The Statue of Liberty is in the city of"': (gpt2_scan, utils.GAINS, "o"),
        'control: "Statue" neutralized while "Liberty" is hidden': (neutral_scan, utils.NEW, "s"),
        'control: the prompt ends in "called"': (called_scan, utils.MUTED, "o"),
    }
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.axhspan(-1.75, 0, color=utils.LOSES, alpha=0.07, linewidth=0)
    ax.axhline(0, color=utils.INK, linewidth=1)
    for label, (scan, color, marker) in lines.items():
        width, order = (2.8, 3) if scan is gpt2_scan else (1.8, 2)
        ax.plot(range(1, 8), scan[1:, 1], color=color, marker=marker, markersize=8, markeredgecolor="white", linewidth=width, zorder=order, label=label)
    for boundary in (2, 3):
        credit = gpt2_scan[boundary, 1].item()
        ax.annotate(f"{credit:+.2f}", (boundary, credit), xytext=(0, -16), textcoords="offset points", ha="center", fontweight="bold")
    ax.axhline(shapley[1], color=utils.GAINS, linewidth=1.2, linestyle="--")
    ax.text(0.62, shapley[1] + 0.03, f"no boundary: {shapley[1]:+.2f}", va="bottom", fontsize=9)
    ax.text(7.35, 0.05, 'counts for "New"', ha="right", va="bottom", fontsize=9, color=utils.MUTED)
    ax.text(7.35, -0.07, 'counts against "New"', ha="right", va="top", fontsize=9, color=utils.MUTED)
    ax.set_xticks(range(1, 8), utils.boundary_names(WORDS)[1:])
    ax.set_xlim(0.55, 7.45)
    ax.set_ylim(-1.75, 1.45)
    ax.set_xlabel("where the boundary is")
    ax.set_ylabel('credit of "Statue" (points of log-probability)')
    ax.set_title('Is "Statue" for or against "New"?')
    ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    plt.show()

# %%

def fit_credits(
    num_players: int, coalitions: Sequence[Coalition], targets: Sequence[float], row_weights: Sequence[float], total: float
) -> t.Tensor:
    """The credits that fit targets[r] as the sum over coalitions[r] best, among those that add up to `total`."""
    X = t.tensor([[float(player in c) for player in range(num_players)] for c in coalitions], dtype=t.float64)
    y = t.tensor(targets, dtype=t.float64)
    weighted_X = t.tensor(row_weights, dtype=t.float64)[:, None] * X
    system = t.zeros(num_players + 1, num_players + 1, dtype=t.float64)
    system[:num_players, :num_players] = weighted_X.T @ X
    system[:num_players, num_players] = 1.0
    system[num_players, :num_players] = 1.0
    right_side = t.cat([weighted_X.T @ y, t.tensor([total], dtype=t.float64)])
    return t.linalg.lstsq(system, right_side, driver="gelsd").solution[:num_players]


if MAIN:
    tests.test_fit_credits(fit_credits)

# %%

if MAIN:
    interior = [coalition for coalition in all_coalitions(8) if 0 < len(coalition) < 8]
    empty_score, total_change = gpt2_table[nobody], gpt2_table[everyone] - gpt2_table[nobody]
    targets = [gpt2_table[coalition] - empty_score for coalition in interior]
    equal_fit = fit_credits(8, interior, targets, [1.0] * len(interior), total_change)
    
    print("            equal weights    Shapley")
    for word, fitted, exact in zip(WORDS, equal_fit, shapley):
        print(f"{word:<10} {fitted:>+14.2f} {exact:>+10.2f}")
    print(f"{'sum':<10} {equal_fit.sum():>+14.2f} {shapley.sum():>+10.2f}")

# %%

def shapley_kernel(size: int, num_players: int) -> float:
    """The Shapley kernel's weight for a coalition of `size` players, 0 < size < num_players."""
    return (num_players - 1) / (math.comb(num_players, size) * size * (num_players - size))


def kernelshap(
    score: Score, num_players: int, coalitions: Sequence[Coalition], row_weights: Sequence[float]
) -> t.Tensor:
    """Credits fitted to the scores of `coalitions`, adding up to the total change in the score. Shape (num_players,)."""
    empty_score = score(frozenset())
    total = score(frozenset(range(num_players))) - empty_score
    targets = [score(coalition) - empty_score for coalition in coalitions]
    return fit_credits(num_players, coalitions, targets, row_weights, total)


if MAIN:
    tests.test_shapley_kernel(shapley_kernel)
    tests.test_kernelshap(kernelshap)

# %%

if MAIN:
    kernel_weights = [shapley_kernel(len(coalition), 8) for coalition in interior]
    kernel_fit = kernelshap(gpt2_score, 8, interior, kernel_weights)
    print(f"Largest difference from the Shapley values with equal weights:   {(equal_fit - shapley).abs().max():.2f}")
    print(f"Largest difference from the Shapley values with kernel weights:  {(kernel_fit - shapley).abs().max():.0e}")

# %%

def weight_sweep(score: Score, num_players: int, exponents: Sequence[float]) -> t.Tensor:
    """The largest credit error of the fit to all coalitions with row weights kernel ** exponent. Shape (exponents,)."""
    exact = owen_values(score, num_players, [tuple(range(num_players))])
    coalitions = [coalition for coalition in all_coalitions(num_players) if 0 < len(coalition) < num_players]
    errors = []
    for exponent in exponents:
        weights = [shapley_kernel(len(coalition), num_players) ** exponent for coalition in coalitions]
        errors.append((kernelshap(score, num_players, coalitions, weights) - exact).abs().max())
    return t.stack(errors)


if MAIN:
    tests.test_weight_sweep(weight_sweep)

# %%

if MAIN:
    exponents = [round(-1 + 0.1 * step, 1) for step in range(41)]
    only_pairs = {group: dividend for group, dividend in gpt2_dividends.items() if len(group) <= 2}
    pairs_table = game_from_dividends(8, only_pairs, baseline=empty_score)
    gpt2_errors = weight_sweep(gpt2_score, 8, exponents)
    pairs_errors = weight_sweep(pairs_table.__getitem__, 8, exponents)

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    ax.plot(exponents, gpt2_errors, color=utils.GAINS, marker="o", markersize=4, label="GPT-2")
    ax.plot(exponents, pairs_errors, color=utils.NEW, marker="o", markersize=4, label="GPT-2, singles and pairs only")
    ax.axvline(1, color=utils.MUTED, linestyle=":", linewidth=1.2)
    ax.set_xlabel(r"exponent $\alpha$ of the Shapley kernel (0: equal weights, 1: KernelSHAP)")
    ax.set_ylabel("largest credit error")
    ax.set_title("Which row weights turn the fit into Shapley values?")
    ax.legend(frameon=False)
    plt.show()

# %%

def draw_coalitions(num_players: int, budget: int, by_kernel: bool, with_partner: bool, seed: int) -> list[Coalition]:
    """Random coalitions, with repeats, until `budget` different ones were drawn. Never the empty or the full one."""
    everybody = frozenset(range(num_players))
    population = [coalition for coalition in all_coalitions(num_players) if 0 < len(coalition) < num_players]
    if budget > len(population) or (with_partner and budget % 2):
        raise ValueError(f"cannot draw {budget} different coalitions of {num_players} players (with_partner={with_partner})")
    chances = [shapley_kernel(len(coalition), num_players) if by_kernel else 1.0 for coalition in population]
    rng = random.Random(seed)
    drawn, different = [], set()
    while len(different) < budget:
        coalition = rng.choices(population, chances)[0]
        new = [coalition, everybody - coalition] if with_partner else [coalition]
        drawn.extend(new)
        different.update(new)
    return drawn


if MAIN:
    tests.test_draw_coalitions(draw_coalitions)

# %%

if MAIN:
    estimates = []
    for seed in range(5):
        counted = CountedScore(gpt2_score)  # counts what this sample alone would cost
        sample = draw_coalitions(8, budget=64, by_kernel=True, with_partner=True, seed=seed)
        estimates.append(kernelshap(counted, 8, sample, [1.0] * len(sample)))
        print(f"seed {seed}: {len(sample)} rows, {len(set(sample))} different coalitions, {counted.calls} model calls")
    
    estimates = t.stack(estimates)
    print("\n             seed 0  seed 1  seed 2  seed 3  seed 4   Shapley")
    for word, estimated, exact in zip(WORDS, estimates.T, shapley):
        print(f"{word:<11}" + "".join(f"{credit:>+8.2f}" for credit in estimated) + f"{exact:>+10.2f}")
    print(f"{'sum':<11}" + "".join(f"{total:>+8.2f}" for total in estimates.sum(1)) + f"{shapley.sum():>+10.2f}")
    print(f"{'max. error':<11}" + "".join(f"{error:>8.2f}" for error in (estimates - shapley).abs().max(1).values))

# %%

def sampling_study(
    score: Score, num_players: int, budgets: Sequence[int], seeds: Sequence[int]
) -> dict[str, dict[str, t.Tensor]]:
    """The largest credit error of every sample: study[game][recipe] has shape (len(budgets), len(seeds))."""
    recipes = {  # drawn by the kernel, drawn with partners, kernel as the row weight
        "uniform draws": (False, False, True),
        "kernel draws": (True, False, False),
        "uniform + partner": (False, True, True),
        "kernel + partner": (True, True, False),
        "kernel used twice": (True, True, True),
    }
    table = {coalition: score(coalition) for coalition in all_coalitions(num_players)}
    dividends = dividends_from_game(table, num_players)
    small = {group: dividend for group, dividend in dividends.items() if len(group) <= 2}
    games = {
        "as it is": table,
        "singles and pairs only": game_from_dividends(num_players, small, baseline=table[frozenset()]),
    }
    study = {}
    for game, values in games.items():
        exact = owen_values(values.__getitem__, num_players, [tuple(range(num_players))])
        study[game] = {}
        for recipe, (by_kernel, with_partner, kernel_rows) in recipes.items():
            errors = t.zeros(len(budgets), len(seeds), dtype=t.float64)
            for b, budget in enumerate(budgets):
                for s, seed in enumerate(seeds):
                    sample = draw_coalitions(num_players, budget, by_kernel, with_partner, seed)
                    weights = [shapley_kernel(len(c), num_players) if kernel_rows else 1.0 for c in sample]
                    estimate = kernelshap(values.__getitem__, num_players, sample, weights)
                    errors[b, s] = (estimate - exact).abs().max()
            study[game][recipe] = errors
    return study


if MAIN:
    tests.test_sampling_study(sampling_study, draw_coalitions)

# %%

if MAIN:
    budgets, seeds = [16, 32, 64, 128], range(100)
    study = sampling_study(gpt2_score, 8, budgets, seeds)
    utils.plot_sampling_study(
        study, budgets, {"as it is": "GPT-2", "singles and pairs only": "GPT-2, singles and pairs only"}, num_interior=254
    )
    plt.show()
    called_study = sampling_study(called_game, 8, [64], seeds)["as it is"]
    print("Mean largest error at a budget of 64     GPT-2   singles and pairs only   GPT-2, ending 'called'")
    for recipe in study["as it is"]:
        on_gpt2, on_pairs = (study[game][recipe][2].mean() for game in study)
        print(f"    {recipe:<34}{on_gpt2:>8.2f}{on_pairs:>25.2f}{called_study[recipe].mean():>25.2f}")
    print(f"The scores go up to {max(gpt2_table.values()):.1f} on GPT-2, and to {max(pairs_table.values()):.1f} with singles and pairs only")

# %%

if MAIN:
    print("  draws   different coalitions   kernel draws   kernel used twice")
    for draws in (300, 3_000, 30_000, 300_000):
        once, twice = [], []
        for seed in range(5):
            counts = Counter(random.Random(seed).choices(interior, kernel_weights, k=draws))  # n equal rows = one row of weight n
            doubled = [count * shapley_kernel(len(coalition), 8) for coalition, count in counts.items()]
            once.append((kernelshap(gpt2_score, 8, list(counts), list(counts.values())) - shapley).abs().max().item())
            twice.append((kernelshap(gpt2_score, 8, list(counts), doubled) - shapley).abs().max().item())
        print(f"{draws:>7,} {len(counts):>22} {sum(once) / 5:>14.3f} {sum(twice) / 5:>19.3f}")
    print(f"No drawing, each coalition once: {(kernel_fit - shapley).abs().max():>12.3f} {weight_sweep(gpt2_score, 8, [2.0])[0]:>19.3f}")

# %%

if MAIN:
    unlucky = draw_coalitions(8, budget=32, by_kernel=True, with_partner=True, seed=685)
    unlucky_credits = kernelshap(pairs_table.__getitem__, 8, unlucky, [1.0] * len(unlucky))
    pairs_shapley = owen_values(pairs_table.__getitem__, 8, NO_GROUPS)
    print(f"{len(set(unlucky))} different coalitions, singles and pairs only: largest error {(unlucky_credits - pairs_shapley).abs().max():.2f}")

# %%

if MAIN:
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    errors = study["as it is"]["kernel + partner"]
    spent = [budget + 2 for budget in budgets]  # the empty and the full prompt are measured too
    half = 1.96 * errors.std(1) / len(seeds) ** 0.5
    ax.errorbar(spent, errors.mean(1), yerr=half, color=utils.GAINS, marker="s", capsize=2, linewidth=2, label="KernelSHAP, sampled (kernel + partner)")
    exhaustive = (kernel_fit - shapley).abs().max()
    ax.scatter([256], [exhaustive], facecolor="white", edgecolor=utils.GAINS, marker="*", s=240, zorder=3, label="no sampling: every coalition once")
    groupings = {
        "two phrases": PHRASES,
        "four phrases": [(0, 1), (2, 3), (4,), (5, 6, 7)],
    }
    for (name, groups), marker in zip(groupings.items(), "ov"):
        counted = CountedScore(gpt2_score)
        distance = (owen_values(counted, 8, groups) - shapley).abs().max().item()
        ax.plot([counted.calls, 256], [distance, distance], color=utils.NEW, linewidth=1.2, linestyle=":")
        ax.scatter([counted.calls], [distance], color=utils.NEW, marker=marker, s=60, zorder=3, label=f"Owen values: {name}")
        print(f"{name}: complete after {counted.calls} calls, largest difference from the Shapley values {distance:.2f}")
    print("KernelSHAP, mean largest difference:", {calls: round(error, 2) for calls, error in zip(spent, errors.mean(1).tolist())})
    ax.axhline(0, color=utils.MUTED, linewidth=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks([18, 34, 66, 130, 256], [18, 34, 66, 130, 256])
    ax.minorticks_off()
    ax.set_xlabel("model calls")
    ax.set_ylabel("largest difference from the Shapley values")
    ax.set_title("What do more model calls buy?")
    ax.legend(frameon=False, fontsize=8.5)
    plt.show()

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",  # "a" to "e"
        "Q2": "",
        "Q3": "",  # e.g. "C < B = A", from lowest to highest
        "Q4": "",
        "Q5": "",  # "smaller", "similar" or "larger"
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
    from quiz import Interval, Quiz, Ranking, Word
    
    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Interval("c", points=3),
        "Q3": Ranking("A < C < B"),
        "Q4": Interval("d", points=3),
        "Q5": Word("smaller", points=2, choices=("smaller", "similar", "larger")),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    def interval_of(value: float, edges: list[float]) -> str:
        """Which interval (a to e) a measured value falls in, given the four edges between the intervals."""
        return "abcde"[bisect_right(edges, value)]
    
    
    def log_prob_of(words: Sequence[str], target: str) -> CountedScore:
        """The log-probability of `target` after the visible words and the ending "of", as a counted score."""
        token = tokenizer.encode(target)[0]
        return CountedScore(lambda visible: next_word_logprobs(words, "of", visible)[token].item())
    
    
    five_way = game_from_dividends(5, {frozenset(range(5)): 1.0})
    five_credits = owen_values(five_way.__getitem__, 5, [(0,), (1,), (2, 3, 4)])
    q1_value = five_credits[4].item()
    
    VISIT = ("We", "visited", "the", "Statue", "of", "Liberty", "in", "the", "city")
    visit_scan = boundary_scan(log_prob_of(VISIT, " New"), 9)
    q2_value = int((visit_scan[:, 3] < 0).sum())
    
    q3_values = {}
    for letter, groups in {"A": [(0, 1), (2, 3), (4, 5), (6, 7)], "B": [(0,), tuple(range(1, 8))], "C": [(0, 1), tuple(range(2, 8))]}.items():
        counted = CountedScore(gpt2_score)
        owen_values(counted, 8, groups)
        q3_values[letter] = counted.calls
    counted = CountedScore(gpt2_score)
    owen_values(counted, 8, [(0, 1, 2, 3), (4,), (5,), (6,), (7,)])
    
    
    rng = random.Random(0)
    pair_games = [pairs_table]  # GPT-2's singles and pairs, and five random games of the same kind
    for _ in range(5):
        pair_games.append(game_from_dividends(8, {group: rng.gauss(0, 1) for group in only_pairs}))
    pair_games = [(game, owen_values(game.__getitem__, 8, NO_GROUPS)) for game in pair_games]
    
    
    def error_with_couples(firsts: Sequence[Coalition]) -> float:
        """KernelSHAP's largest credit error on any of the six games, from these coalitions and their partners."""
        sample = [coalition for first in firsts for coalition in (first, everyone - first)]
        weights = [1.0] * len(sample)
        return max((kernelshap(game.__getitem__, 8, sample, weights) - exact).abs().max().item() for game, exact in pair_games)
    
    
    seven_couples = error_with_couples([frozenset({word}) for word in range(7)])
    halves = [coalition for coalition in interior if 0 in coalition]  # one of each couple
    six_couples = min(error_with_couples(rng.sample(halves, 6)) for _ in range(500))
    q4_value = 2 * min(couples for couples, error in {6: six_couples, 7: seven_couples}.items() if error < 1e-9)
    
    TOWER = ("The", "Eiffel", "Tower", "is", "in", "the", "city")
    tower_scan = boundary_scan(log_prob_of(TOWER, " Paris"), 7)
    tower_change = (tower_scan - tower_scan[0]).abs()
    base_max = (gpt2_scan - gpt2_scan[0]).abs().max().item()
    q5_value = tower_change.max().item()
    q5_word = "smaller" if q5_value < 0.8 * base_max else "larger" if q5_value > 1.2 * base_max else "similar"
    
    print("Q1: credits", [round(credit, 3) for credit in five_credits.tolist()])
    print(f"Q2: credit of 'Statue' is negative in {q2_value} of 9 rows")
    for name, credit in zip(utils.boundary_names(VISIT), visit_scan[:, 3].tolist()):
        print(f"      {name:<16} {credit:+.2f}")
    print("Q3: model calls", q3_values, "and with one group of four and four single words", counted.calls)
    print(f"Q4: largest error on six games with 7 couples (14 coalitions) {seven_couples:.0e}; best of 500 choices of 6 couples {six_couples:.2f}")
    row = int(tower_change.max(1).values.argmax())
    print(f"Q5: largest change {q5_value:.2f}, in the row '{utils.boundary_names(TOWER)[row]}'; Statue of Liberty {base_max:.2f}")
    print("      largest change in each row", [round(value, 2) for value in tower_change.max(1).values.tolist()])
    print(f"      Statue of Liberty with the ending 'called': {(called_scan - called_scan[0]).abs().max():.2f}")
    print("      change in the row 'is | in':", dict(zip(TOWER, (tower_scan[4] - tower_scan[0]).numpy().round(2).tolist())))
    for visible in ((), (0, 1), (0, 1, 2), (0, 1, 2, 3), range(7)):
        logprobs = next_word_logprobs(TOWER, "of", visible)
        guess = tokenizer.decode(logprobs.argmax().item())
        print(f"      '{' '.join(TOWER[word] for word in visible)} of': log p(Paris) = {logprobs[tokenizer.encode(' Paris')[0]]:.2f}, first guess '{guess}'")
    utils.plot_quiz_runs(
        {
            "Q1: credits, groups of 1, 1 and 3": {f"*player {player}": credit for player, credit in enumerate(five_credits.tolist())},
            "Q2: rows where Statue is negative": {"The Statue ...": int((gpt2_scan[:, 1] < 0).sum()), "*We visited ...": q2_value},
            "Q3: model calls": {"4 + 4": 60, "*A: 2 + 2 + 2 + 2": q3_values["A"], "*C: 2 + 6": q3_values["C"], "*B: 1 + 7": q3_values["B"]},
            "Q4: worst error on six pair games": {"*6 couples (best of 500)": six_couples, "*7 couples": seven_couples},
            "Q5: largest change in credit": {"Statue of Liberty": base_max, "*Eiffel Tower": q5_value},
        },
        ylabels=["credit", "rows", "calls", "largest credit error", "points of log-probability"],
    )
    plt.show()
    
    # The written key must match what these runs produced.
    EDGES = {"Q1": [0.08, 0.14, 0.22, 0.3], "Q2": [1, 2, 4, 7], "Q4": [5, 9, 13, 21]}
    for name, value in {"Q1": q1_value, "Q2": q2_value, "Q4": q4_value}.items():
        letter = interval_of(value, EDGES[name])
        assert quiz.questions[name].key == letter, f"{name}: the key says {quiz.questions[name].key}, the run says {letter} ({value:.4g})"
    ranking = Ranking.from_values(q3_values, eps=0.5)
    assert quiz.questions["Q3"].grade(ranking.key_text)[0] == quiz.questions["Q3"].out_of, f"Q3: the runs say {ranking.key_text}"
    assert quiz.questions["Q5"].key == q5_word, f"Q5: the key says {quiz.questions['Q5'].key}, the run says {q5_word}"
    print("The key matches the runs:", {name: question.key_text for name, question in quiz.questions.items()})

# %%

if MAIN:
    import logging
    
    import numpy as np
    
    logging.getLogger("shap").setLevel(logging.WARNING)
    import shap
    
    
    def all_three(masks: np.ndarray) -> np.ndarray:
        """1 for the rows in which all three players are there."""
        return masks[:, 0] * masks[:, 1] * masks[:, 2]
    
    
    hidden, shown = np.zeros((1, 3)), np.ones((1, 3))
    tree = np.array([[0.0, 1.0, 0.5, 2.0], [2.0, 3.0, 1.0, 3.0]])  # join 0 and 1 (this makes group 3), then 2 and group 3
    kernel_credits = shap.KernelExplainer(all_three, hidden).shap_values(shown, silent=True)[0]
    masker = shap.maskers.Partition(hidden, clustering=tree)
    partition_credits = shap.explainers.Partition(all_three, masker)(shown, silent=True).values[0]
    print("shap.KernelExplainer:   ", kernel_credits.round(3).tolist())
    print("shap.PartitionExplainer:", partition_credits.round(3).tolist())

# %%
