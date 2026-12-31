# %%


MAIN = __name__ == "__main__"

# %%

import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path

import torch as t
from IPython import get_ipython
from jaxtyping import Bool, Float, Int
from torch import Tensor
from transformer_lens import HookedTransformer

if MAIN:
    if get_ipython() is not None:
        get_ipython().run_line_magic("matplotlib", "inline")

chapter = "chapter16_shapley_attribution_baselines"
root_dir = Path(__file__).resolve().parents[3]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))
from chapter16_shapley_attribution_baselines.exercises.part5_shapley_interactions import tests, utils

device = t.device("cuda" if t.cuda.is_available() else "cpu")
if MAIN:
    t.set_grad_enabled(False)
    utils.set_plot_style()

# %%

if MAIN:
    model = utils.load_model(device)
    tokens = utils.repeated_tokens(model, n_sequences=8, half=25, seed=1231)
    mean_z = utils.mean_head_outputs(model)
    
    print("tokens:", tuple(tokens.shape), " one start token, then 25 random tokens, twice")
    print("mean_z:", tuple(mean_z.shape), " the average output of every head on random tokens without repetition")
    print("the end of the first sequence:", model.to_string(tokens[0, -6:]).__repr__())

# %%

def score_heads(
    model: HookedTransformer,
    on: Bool[Tensor, "states heads"],
    tokens: Int[Tensor, "sequences positions"],
    mean_z: Float[Tensor, "layers heads_per_layer d_head"],
    read: Callable = utils.correct_token_score,
) -> Float[Tensor, "states"]:
    """The mean score of each state: heads that are on work as usual, the others write their mean output."""
    n_states, n_sequences = len(on), len(tokens)
    batch_tokens = tokens.repeat(n_states, 1)
    batch_on = on.view(n_states, *mean_z.shape[:2]).repeat_interleave(n_sequences, dim=0)

    def switch(z, hook):
        keep = batch_on[:, hook.layer()][:, None, :, None]
        return t.where(keep, z, mean_z[hook.layer()])

    final = model.run_with_hooks(
        batch_tokens,
        stop_at_layer=2,
        fwd_hooks=[(f"blocks.{layer}.attn.hook_z", switch) for layer in range(2)],
    )
    return read(model, final, batch_tokens).view(n_states, n_sequences).mean(1)


if MAIN:
    tests.test_score_heads(score_heads)

# %%

if MAIN:
    def score(on: Bool[Tensor, "states heads"], tokens=tokens, read=utils.correct_token_score) -> Float[Tensor, "states"]:
        """The scores of any number of states, in batches."""
        chunks = [score_heads(model, chunk.to(device), tokens, mean_z, read) for chunk in on.split(32)]
        return t.cat(chunks).double().cpu()
    
    
    def state(*names: str) -> Bool[Tensor, "heads"]:
        """The state in which exactly the named heads are on."""
        on = t.zeros(utils.N_HEADS, dtype=t.bool)
        on[[utils.head_index(name) for name in names]] = True
        return on
    
    
    groups = [(), ("0.7",), ("1.4",), ("1.10",), ("0.7", "1.4"), ("0.7", "1.10"), ("1.4", "1.10"), ("0.7", "1.4", "1.10")]
    first_scores = score(t.stack([state(*group) for group in groups]))
    complete = score(t.ones(1, utils.N_HEADS, dtype=t.bool)).item()
    utils.plot_states(["\n".join(group) or "none" for group in groups], first_scores, complete)

# %%

def second_difference(score: Callable, context: Bool[Tensor, "heads"], a: int, b: int) -> float:
    """How much more a and b add together than separately, while the other heads of `context` are on. Uses four runs."""
    corners = context.repeat(4, 1)
    corners[:, a] = t.tensor([False, True, False, True])
    corners[:, b] = t.tensor([False, False, True, True])
    neither, only_a, only_b, both = score(corners).tolist()
    return both - only_a - only_b + neither


if MAIN:
    tests.test_second_difference(second_difference)

# %%

if MAIN:
    nobody, everybody = t.zeros(utils.N_HEADS, dtype=t.bool), t.ones(utils.N_HEADS, dtype=t.bool)
    print(f"{'pair':<14}{'nobody else on':>16}{'everybody else on':>20}")
    for a, b in [("0.7", "1.10"), ("0.7", "1.4"), ("1.4", "1.10")]:
        values = [second_difference(score, context, utils.head_index(a), utils.head_index(b)) for context in (nobody, everybody)]
        print(f"{a + ' - ' + b:<14}{values[0]:>16.2f}{values[1]:>20.2f}")
    
    without_one = [score((everybody ^ state(name))[None]).item() for name in ("1.4", "1.10")]
    without_both = score((everybody ^ state("1.4", "1.10"))[None]).item()
    print(f"\nScore of the complete model {complete:.2f}, without 1.4 {without_one[0]:.2f}, without 1.10 {without_one[1]:.2f}, without both {without_both:.2f}")

# %%

if MAIN:
    one_off = everybody ^ t.eye(utils.N_HEADS, dtype=t.bool)
    knock_outs = score(one_off) - complete
    utils.plot_knock_outs(knock_outs, named=[utils.head_index(name) for name in ("0.7", "1.4", "1.10")])

# %%

if MAIN:
    CIRCUIT = ("0.4", "0.7", "0.11", "1.4", "1.10")
    known = ("0.7", "1.4", "1.10")
    others = [f"0.{head}" for head in range(12) if head not in (4, 7, 11)]
    control_states = t.stack([state(*known, *pair) for pair in itertools.combinations(others, 2)])
    new_tokens = utils.repeated_tokens(model, n_sequences=8, half=25, seed=1232)
    
    print(f"{'heads that are on':<44}{'our strings':>12}{'new strings':>13}")
    rows = {
        "0.7, 1.4, 1.10": state(*known)[None],
        "0.7, 1.4, 1.10 and 0.4, 0.11": state(*CIRCUIT)[None],
        "0.7, 1.4, 1.10 and two others (mean of 45)": control_states,
        "all 24": everybody[None],
    }
    for label, states in rows.items():
        print(f"{label:<44}{score(states).mean():>12.2f}{score(states, new_tokens).mean():>13.2f}")
    best_control = [score(control_states, x).max().item() for x in (tokens, new_tokens)]
    print(f"{'  the best of these 45':<44}{best_control[0]:>12.2f}{best_control[1]:>13.2f}")
    
    circuit = [utils.head_index(name) for name in CIRCUIT]
    print("\nAverage attention to the token 0, 1, 2 and 3 places back:")
    for name, row in zip(CIRCUIT, utils.attention_by_distance(model, tokens, circuit)):
        print(f"  {name:<5}" + "".join(f"{value:>7.2f}" for value in row))

# %%

if MAIN:
    circuit_states = utils.all_states(5)
    circuit_on = t.zeros(32, utils.N_HEADS, dtype=t.bool)
    circuit_on[:, circuit] = circuit_states
    circuit_scores = score(circuit_on)
    print(f"no head on: {circuit_scores[0]:.2f}    0.4 and 0.7 on: {circuit_scores[0b00011]:.2f}    all five on: {circuit_scores[-1]:.2f}")

# %%

def pair_scores(scores: Float[Tensor, "states"]) -> Float[Tensor, "players players"]:
    """The Shapley interaction index of every pair, from a table of all 2**n scores."""
    n = int(math.log2(len(scores)))
    rows = t.arange(len(scores))
    sizes = utils.all_states(n).sum(1)
    result = t.zeros(n, n, dtype=t.float64)
    for a, b in itertools.combinations(range(n), 2):
        contexts = rows[((rows >> a) & 1 == 0) & ((rows >> b) & 1 == 0)]
        delta = scores[contexts + (1 << a) + (1 << b)] - scores[contexts + (1 << a)] - scores[contexts + (1 << b)] + scores[contexts]
        weights = t.tensor([1 / ((n - 1) * math.comb(n - 2, size)) for size in sizes[contexts].tolist()], dtype=t.float64)
        result[a, b] = result[b, a] = weights @ delta.double()
    return result


if MAIN:
    tests.test_pair_scores(pair_scores)

# %%

if MAIN:
    def print_matrix(matrix: Float[Tensor, "players players"], names=CIRCUIT) -> None:
        """A matrix of pair scores with the names of the players."""
        print(" " * 6 + "".join(f"{name:>8}" for name in names))
        for name, row in zip(names, matrix):
            print(f"{name:<6}" + "".join(f"{value:>8.2f}" if other != name else f"{'·':>8}" for other, value in zip(names, row)))
    
    
    circuit_pairs = pair_scores(circuit_scores)
    print_matrix(circuit_pairs)
    print("\nShapley values of the five heads:")
    print(" " * 6 + "".join(f"{value:>8.2f}" for value in utils.shapley_values(circuit_scores)))

# %%

if MAIN:
    def group_name(row: int, names=CIRCUIT) -> str:
        """The heads that are on in row number `row`."""
        return " + ".join(name for p, name in enumerate(names) if row >> p & 1) or "nobody"
    
    
    dividends = utils.dividends_from_scores(circuit_scores)
    sizes = circuit_states.sum(1)
    print("the largest dividends:")
    for row in dividends.abs().argsort(descending=True)[:8].tolist():
        print(f"  {dividends[row]:>+6.2f}   {group_name(row)}")
    print("\nsum of all dividends of groups with")
    for size in range(1, 6):
        print(f"  {size} head{'s' if size > 1 else ' '}: {dividends[sizes == size].sum():>+6.2f}")

# %%

def pair_scores_from_dividends(dividends: Float[Tensor, "states"]) -> Float[Tensor, "players players"]:
    """The Shapley interaction index of every pair, from the dividends of all groups."""
    n = int(math.log2(len(dividends)))
    result = t.zeros(n, n, dtype=t.float64)
    for members, dividend in zip(utils.all_states(n), dividends.tolist()):
        group = members.nonzero().flatten().tolist()
        for a, b in itertools.permutations(group, 2):
            result[a, b] += dividend / (len(group) - 1)
    return result


if MAIN:
    tests.test_pair_scores_from_dividends(pair_scores_from_dividends)

# %%

if MAIN:
    print("Largest difference between the two ways to compute the scores:", f"{(pair_scores_from_dividends(dividends) - circuit_pairs).abs().max():.0e}")
    
    parts = {
        "the pair itself": pair_scores_from_dividends(t.where(sizes == 2, dividends, 0)),
        "groups of three": pair_scores_from_dividends(t.where(sizes == 3, dividends, 0)),
        "larger groups": pair_scores_from_dividends(t.where(sizes > 3, dividends, 0)),
    }
    ranked = sorted(itertools.combinations(range(5), 2), key=lambda pair: -circuit_pairs[pair].item())
    utils.plot_pair_sources(
        [f"{CIRCUIT[a]} - {CIRCUIT[b]}" for a, b in ranked],
        {label: [part[pair].item() for pair in ranked] for label, part in parts.items()},
    )

# %%

def shapley_taylor(dividends: Float[Tensor, "states"]) -> Float[Tensor, "credits"]:
    """Shapley-Taylor credits: n singles, then all pairs. Together they sum to the total change of the score."""
    n = int(math.log2(len(dividends)))
    singles = [dividends[1 << player].item() for player in range(n)]
    pairs = dict.fromkeys(itertools.combinations(range(n), 2), 0.0)
    for members, dividend in zip(utils.all_states(n), dividends.tolist()):
        group = members.nonzero().flatten().tolist()
        for pair in itertools.combinations(group, 2):
            pairs[pair] += dividend / math.comb(len(group), 2)
    return t.tensor([*singles, *pairs.values()], dtype=t.float64)


if MAIN:
    tests.test_shapley_taylor(shapley_taylor)

# %%

def design_matrix(states: Bool[Tensor, "states players"]) -> Float[Tensor, "states credits"]:
    """1 where a credit counts for a state, else 0: first the single players, then all pairs."""
    first, second = t.triu_indices(states.shape[1], states.shape[1], 1)
    return t.cat([states, states[:, first] & states[:, second]], dim=1).double()


def faith_shap(scores: Float[Tensor, "states"]) -> Float[Tensor, "credits"]:
    """Faith-Shap credits: the singles and pairs that predict the scores best (Shapley kernel weights, exact total)."""
    states = utils.all_states(int(math.log2(len(scores))))
    changes = scores - scores[0]
    return utils.fit_credits(design_matrix(states), changes, utils.shapley_kernel(states), changes[-1])


if MAIN:
    tests.test_faith_shap(faith_shap)

# %%

if MAIN:
    X = design_matrix(circuit_states)
    empty_pairs = t.zeros(10, dtype=t.float64)
    first, second = t.triu_indices(5, 5, 1)
    explanations = {
        "Shapley values only": t.cat([utils.shapley_values(circuit_scores), empty_pairs]),
        "Shapley values + SII": t.cat([utils.shapley_values(circuit_scores), circuit_pairs[first, second]]),
        "Shapley-Taylor": shapley_taylor(dividends),
        "Faith-Shap": faith_shap(circuit_scores),
    }
    predictions = {label: circuit_scores[0] + X @ credits for label, credits in explanations.items()}
    between = slice(1, 31)
    real = circuit_scores[between]
    print(f"{'explanation':<24}{'typical error':>14}{'all five on':>14}")
    for label, predicted in predictions.items():
        print(f"{label:<24}{(predicted[between] - real).square().mean().sqrt():>14.2f}{predicted[-1]:>14.2f}")
    print(f"{'one constant':<24}{(real.mean() - real).square().mean().sqrt():>14.2f}{'':>14}")
    print(f"{'(real score)':<24}{'':>14}{circuit_scores[-1]:>14.2f}")
    
    utils.plot_predictions(circuit_scores, {label: predictions[label] for label in ("Shapley values only", "Shapley-Taylor", "Faith-Shap")})

# %%

if MAIN:
    my_heads = ("0.4", "0.7", "0.11", "1.4", "1.10", "0.8")
    
    my_states = utils.all_states(len(my_heads))
    my_on = t.zeros(len(my_states), utils.N_HEADS, dtype=t.bool)
    my_on[:, [utils.head_index(name) for name in my_heads]] = my_states
    print_matrix(pair_scores(score(my_on)), names=my_heads)

# %%

def query_weights(states: Bool[Tensor, "states players"]) -> Float[Tensor, "states pairs"]:
    """How much the score of each state counts for the interaction index of every pair."""
    n = states.shape[1]
    first, second = t.triu_indices(n, n, 1)
    table = t.zeros(n + 1, 3, dtype=t.float64)  # number of players on, how many of the pair are among them
    for size in range(n + 1):
        for inside in range(3):
            if 0 <= size - inside <= n - 2:
                table[size, inside] = (-1) ** inside / ((n - 1) * math.comb(n - 2, size - inside))
    return table[states.sum(1)[:, None], states[:, first].long() + states[:, second].long()]


if MAIN:
    tests.test_query_weights(query_weights)

# %%

if MAIN:
    from_queries = circuit_scores @ query_weights(circuit_states)
    print(f"largest difference: {(from_queries - circuit_pairs[first, second]).abs().max():.0e}")

# %%

def shapiq(score: Callable, n: int, n_runs: int, seed: int) -> Float[Tensor, "pairs"]:
    """SHAP-IQ estimates of all pair scores: exact on the edge states, importance sampling for the rest."""
    edges = utils.edge_states(n)
    sampled, probability = utils.sample_states(n, n_runs - len(edges), seed)
    edge_scores = score(edges)
    empty = edge_scores[0]
    from_edges = (edge_scores - empty) @ query_weights(edges)
    from_sample = ((score(sampled) - empty) / probability) @ query_weights(sampled) / len(sampled)
    return from_edges + from_sample


if MAIN:
    tests.test_shapiq(shapiq)

# %%

if MAIN:
    n = utils.N_HEADS
    first, second = t.triu_indices(n, n, 1)
    names = utils.pair_names()
    
    estimate = shapiq(score, n, n_runs=3010, seed=0)
    print("the ten largest pair scores according to SHAP-IQ:")
    for pair in estimate.abs().argsort(descending=True)[:10].tolist():
        print(f"  {names[pair]:<12}{estimate[pair]:>+7.2f}")

# %%

if MAIN:
    base, adds = utils.layer_table(model, tokens, mean_z)
    some_states = t.rand(64, n, generator=t.Generator().manual_seed(5)) < 0.7
    
    
    def table_score(on: Bool[Tensor, "states heads"]) -> Float[Tensor, "states"]:
        """The same as `score`, but looked up in the table."""
        return utils.look_up(on, base, adds)
    
    
    print(f"largest difference between the table and the model on 64 random states: {(table_score(some_states) - score(some_states)).abs().max():.0e}")
    
    exact = utils.exact_pair_scores(base, adds)[first, second]
    impossible = first >= 12  # both heads are in layer 1
    print(f"\npairs that can't interact: {impossible.sum()}")
    print(f"  largest exact score:      {exact[impossible].abs().max():.2f}")
    print(f"  largest SHAP-IQ estimate: {estimate[impossible].abs().max():.2f}")
    print("\nthe ten largest exact pair scores:   exact   SHAP-IQ")
    for pair in exact.abs().argsort(descending=True)[:10].tolist():
        print(f"  {names[pair]:<32}{exact[pair]:>+8.2f}{estimate[pair]:>+10.2f}")

# %%

def all_pairs_in_context(score: Callable, start: Bool[Tensor, "players"]) -> Float[Tensor, "pairs"]:
    """The second difference of every pair, while the other players are as in `start`."""
    n = len(start)
    first, second = t.triu_indices(n, n, 1)
    flip_one = t.eye(n, dtype=t.bool)
    flip_two = flip_one[first] | flip_one[second]
    scores = score(t.cat([start[None], start ^ flip_one, start ^ flip_two]))
    here, one, two = scores[0], scores[1 : n + 1], scores[n + 1 :]
    sign = 1 - 2 * (start[first] ^ start[second]).double()  # minus if exactly one of the two is on
    return sign * (here - one[first] - one[second] + two)


def four_corners(score: Callable, n: int, n_contexts: int, seed: int) -> Float[Tensor, "pairs"]:
    """The average of `all_pairs_in_context` over random starting states."""
    generator = t.Generator().manual_seed(seed)
    total = 0
    for _ in range(n_contexts):
        moment = t.rand(1, generator=generator)
        total = total + all_pairs_in_context(score, t.rand(n, generator=generator) < moment)
    return total / n_contexts


if MAIN:
    tests.test_all_pairs_in_context(all_pairs_in_context)
    tests.test_four_corners(four_corners)

# %%

if MAIN:
    knock_out_pairs = all_pairs_in_context(table_score, everybody)
    estimates = {
        "SHAP-IQ, 3,010 runs": estimate,
        "knock-outs, 301 runs": knock_out_pairs,
        "four corners, 3,010 runs": four_corners(table_score, n, n_contexts=10, seed=0),
    }
    utils.plot_lie_detector(exact, estimates, impossible)
    
    print(f"{'':<26}{'average error':>14}{'largest impossible':>20}   top five found")
    true_top = set(exact.abs().argsort(descending=True)[:5].tolist())
    for label, values in estimates.items():
        found = len(true_top & set(values.abs().argsort(descending=True)[:5].tolist()))
        print(f"{label:<26}{(values - exact).abs().mean():>14.3f}{values[impossible].abs().max():>20.2f}   {found} of 5")

# %%

def compare_at_equal_cost(
    score: Callable,
    n: int,
    exact: Float[Tensor, "pairs"],
    n_contexts_list: list[int],
    seeds: list[int],
    shapiq: Callable,
    four_corners: Callable,
) -> dict[str, list[float] | float]:
    """The average absolute error of both methods with the same number of runs, and of answering 0 for every pair."""
    cost = 1 + n + math.comb(n, 2)

    def error(estimates: list[Tensor]) -> float:
        return (t.stack(estimates) - exact).abs().mean().item()

    return {
        "SHAP-IQ": [error([shapiq(score, n, contexts * cost, seed) for seed in seeds]) for contexts in n_contexts_list],
        "four corners": [error([four_corners(score, n, contexts, seed) for seed in seeds]) for contexts in n_contexts_list],
        "zero": exact.abs().mean().item(),
    }


if MAIN:
    tests.test_compare_at_equal_cost(compare_at_equal_cost)

# %%

if MAIN:
    n_contexts_list, seeds = [1, 3, 10, 30, 100], list(range(5))
    errors = compare_at_equal_cost(table_score, n, exact, n_contexts_list, seeds, shapiq, four_corners)
    runs = [301 * contexts for contexts in n_contexts_list]
    
    print(f"{'runs':>8}{'SHAP-IQ':>12}{'four corners':>15}")
    for row in zip(runs, errors["SHAP-IQ"], errors["four corners"]):
        print(f"{row[0]:>8,}{row[1]:>12.3f}{row[2]:>15.3f}")
    print(f"always 0: {errors['zero']:.3f}      knock-outs (301 runs): {(knock_out_pairs - exact).abs().mean():.3f}")
    
    utils.plot_errors(
        {"SHAP-IQ": runs, "four corners": runs, "knock-outs": [301]},
        {"SHAP-IQ": errors["SHAP-IQ"], "four corners": errors["four corners"], "knock-outs": [(knock_out_pairs - exact).abs().mean().item()]},
        errors["zero"],
    )

# %%

if MAIN:
    print(f"{'':<14}{'our strings':>13}{'new strings':>13}{'first half shuffled':>21}")
    maps = [exact]
    for other_tokens in (new_tokens, utils.shuffle_first_half(tokens, seed=5)):
        maps.append(utils.exact_pair_scores(*utils.layer_table(model, other_tokens, mean_z))[first, second])
    for pair in exact.abs().argsort(descending=True)[:8].tolist():
        print(f"{names[pair]:<14}{maps[0][pair]:>+13.2f}{maps[1][pair]:>+13.2f}{maps[2][pair]:>+21.2f}")
    print(f"{'largest of 276':<14}{maps[0].abs().max():>13.2f}{maps[1].abs().max():>13.2f}{maps[2].abs().max():>21.2f}")

# %%

if MAIN:
    # Fill in every answer before you open any Reveal below.
    my_answers = {
        "Q1": "",
        "Q2": "",
        "Q3": "",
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
    from quiz import Interval, Quiz, Ranking, Word
    
    quiz = Quiz({
        "Q1": Interval("b", points=3),
        "Q2": Word("positive", points=2, choices=("positive", "negative", "zero")),
        "Q3": Interval("e", points=3),
        "Q4": Ranking("C = D < A < B"),
        "Q5": Interval("d", points=3),
    })
    quiz.score(my_answers)

# %%

if MAIN:
    # The key runs. This cell fails if a written answer or a number no longer matches.
    backup = t.tensor([0, 0, 0, 3, 0, 3, 0, 3.0])
    q1 = pair_scores(backup)[1, 2].item()
    
    probability_scores = score(circuit_on, read=utils.correct_token_probability)
    q2 = pair_scores(probability_scores)[3, 4].item()
    
    q3 = pair_scores(circuit_scores[circuit_states[:, 1]])[0, 3].item()
    
    
    def louder(on):
        return table_score(on) + 20 * on[:, utils.head_index("1.0")]
    
    
    q4 = {}
    for (sampled_name, corner_name), game in {("A", "C"): table_score, ("B", "D"): louder}.items():
        result = compare_at_equal_cost(game, n, exact, [10], seeds, shapiq, four_corners)
        q4 |= {sampled_name: result["SHAP-IQ"][0], corner_name: result["four corners"][0]}
    
    generator = t.Generator().manual_seed(0)
    contexts = t.rand(6000, n, generator=generator) < t.rand(6000, 1, generator=generator)
    head_a, head_b = utils.head_index("0.4"), utils.head_index("0.7")
    corner_scores = []
    for a_on, b_on in itertools.product((False, True), repeat=2):
        contexts[:, head_a], contexts[:, head_b] = a_on, b_on
        corner_scores.append(table_score(contexts))
    differences = corner_scores[3] - corner_scores[2] - corner_scores[1] + corner_scores[0]
    q5 = (differences.abs() < 0.1).double().mean().item()
    
    print(f"Q1  pair score of the backup: {q1:.2f}")
    print(f"Q2  pair score on the probability scale: {q2:+.4f}   (probability with all five heads: {probability_scores[-1]:.4f})")
    print(f"Q3  pair score with 0.7 always on: {q3:.2f}")
    print("Q4  errors:", {name: round(q4[name], 3) for name in "ABCD"})
    print(f"Q5  share of contexts without interaction: {q5:.1%}")
    
    for question, value, edges in [("Q1", q1, [-2.5, -1, -0.25, 0.25]), ("Q3", q3, [0, 0.3, 0.7, 1.2]), ("Q5", q5, [0.05, 0.18, 0.29, 0.42])]:
        letter = "abcde"[sum(value >= edge for edge in edges)]
        assert quiz.questions[question].key == letter, (question, value, letter)
    assert q2 > 0.001, q2
    assert Ranking.from_values(q4, eps=0.01).key_text == "C = D < A < B", q4
    utils.plot_quiz(q1, circuit_scores, probability_scores, circuit_pairs, q3, q4, differences)

# %%
