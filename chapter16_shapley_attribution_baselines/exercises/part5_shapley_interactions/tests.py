"""Tests for 16.5. They use small games with known answers and brute-force definitions, not the solutions."""

import itertools
import math
from collections.abc import Callable, Mapping

import torch as t
from torch import Tensor
from transformer_lens import HookedTransformer, HookedTransformerConfig

from . import utils

TERMS = {(0,): 1.5, (3,): -0.5, (1, 3): -2.0, (0, 2, 3): 6.0, (0, 1, 2, 4): 3.0, (0, 1, 2, 3, 4): -5.0}


def _game(terms: Mapping[tuple[int, ...], float], n: int = 5, empty: float = 0.7) -> Callable[[Tensor], Tensor]:
    """A score function: `empty` plus every term whose players are all on."""

    def score(on: Tensor) -> Tensor:
        assert on.dtype == t.bool and on.ndim == 2 and on.shape[1] == n, (
            f"`score` needs a boolean tensor of shape (states, {n}), not {tuple(on.shape)} with dtype {on.dtype}"
        )
        total = t.full((len(on),), empty, dtype=t.float64)
        for group, value in terms.items():
            total += value * on[:, list(group)].all(1)
        return total

    return score


class _Counted:
    def __init__(self, score):
        self.score, self.runs = score, 0

    def __call__(self, on: Tensor) -> Tensor:
        self.runs += len(on)
        return self.score(on)


def _brute_force_pairs(terms: Mapping[tuple[int, ...], float], n: int) -> Tensor:
    """Average the pair's second difference over all orders in which the pair arrives as one block."""
    score, result = _game(terms, n), t.zeros(n, n, dtype=t.float64)
    for a, b in itertools.combinations(range(n), 2):
        others = [p for p in range(n) if p not in (a, b)]
        values = []
        for order in itertools.permutations([*others, "pair"]):
            on = t.zeros(4, n, dtype=t.bool)
            on[:, list(order[: order.index("pair")])] = True
            on[1, a] = on[2, b] = on[3, a] = on[3, b] = True
            none, only_a, only_b, both = score(on).tolist()
            values.append(both - only_a - only_b + none)
        result[a, b] = result[b, a] = sum(values) / len(values)
    return result


def _close(actual: Tensor, expected: Tensor, message: str, atol: float = 1e-8) -> None:
    assert isinstance(actual, Tensor), f"expected a tensor, got {type(actual).__name__}"
    assert actual.shape == expected.shape, f"expected shape {tuple(expected.shape)}, got {tuple(actual.shape)}"
    worst = (actual.double() - expected.double()).abs().max().item()
    assert worst < atol, f"{message} (largest difference {worst:.3g})"


def _tiny_model() -> HookedTransformer:
    cfg = HookedTransformerConfig(
        d_model=24, d_head=4, n_heads=12, n_layers=2, n_ctx=32, d_vocab=40, attn_only=True, seed=1,
        normalization_type=None, positional_embedding_type="shortformer", device="cpu", init_weights=True,
    )  # fmt: skip
    model = HookedTransformer(cfg).requires_grad_(False)
    generator = t.Generator().manual_seed(4)
    for parameter in model.parameters():
        parameter.copy_(0.35 * t.randn(parameter.shape, generator=generator))
    return model


def test_score_heads(score_heads: Callable) -> None:
    """Compare with one full forward pass per state and sequence, switching heads off one at a time."""
    model = _tiny_model()
    generator = t.Generator().manual_seed(7)
    first = t.randint(1, 40, (3, 5), generator=generator)
    tokens = t.cat([t.zeros(3, 1, dtype=t.long), first, first], 1)
    mean_z = t.randn(2, 12, 4, generator=generator)
    on = t.stack([t.zeros(24, dtype=t.bool), t.ones(24, dtype=t.bool), t.rand(24, generator=generator) < 0.5, t.arange(24) < 12])
    before = on.clone()
    actual = score_heads(model, on, tokens, mean_z)
    assert t.equal(on, before), "score_heads should not change `on`"

    expected = []
    for state in on:
        per_sequence = []
        for sequence in tokens:

            def replace(z, hook):
                z = z.clone()
                for head in range(12):
                    if not state[12 * hook.layer() + head]:
                        z[:, :, head] = mean_z[hook.layer(), head]
                return z

            hooks = [(f"blocks.{layer}.attn.hook_z", replace) for layer in range(2)]
            logits = model.run_with_hooks(sequence[None], fwd_hooks=hooks)[0]
            above = [logits[p, sequence[p + 1]] - logits[p].mean() for p in range(6, 10)]
            per_sequence.append(t.stack(above).mean())
        expected.append(t.stack(per_sequence).mean())
    assert actual.shape == (4,), f"expected one score per state, shape (4,), got {tuple(actual.shape)}"
    expected = t.stack(expected)
    assert abs(actual[1] - expected[1]) < 1e-4, "with every head on, the score should be the ordinary model's score"
    assert abs(actual[0] - expected[0]) < 1e-4, "with every head off, each head should write its mean output (not zero)"
    _close(actual, expected, "a state with some heads off is wrong: is every state matched with every sequence?", 1e-4)
    print("All tests in `test_score_heads` passed!")


def test_second_difference(second_difference: Callable) -> None:
    score = _game(TERMS)
    context = t.tensor([True, False, True, False, True])
    before = context.clone()
    cases = [
        ((1, 3), t.zeros(5, dtype=t.bool), -2.0, "the pair (1, 3) with nobody else on"),
        ((3, 1), t.zeros(5, dtype=t.bool), -2.0, "the order of the two players should not matter"),
        ((1, 3), context, -7.0, "the pair (1, 3) with 0, 2 and 4 on"),
        ((0, 3), context, 6.0, "a context that already contains one of the two players"),
        ((0, 4), t.zeros(5, dtype=t.bool), 0.0, "a pair that adds nothing without the others"),
    ]
    for (a, b), on, expected, what in cases:
        counted = _Counted(score)
        value = float(second_difference(counted, on, a, b))
        assert abs(value - expected) < 1e-9, f"{what}: expected {expected:+.1f}, got {value:+.3f}"
        assert counted.runs == 4, f"a second difference needs four runs, you used {counted.runs}"
    assert t.equal(context, before), "second_difference should not change `context`"
    print("All tests in `test_second_difference` passed!")


def test_pair_scores(pair_scores: Callable) -> None:
    for terms, n in ((TERMS, 5), ({(0, 1): 1.0}, 2), ({(0, 1, 2): 6.0, (1, 2): -1.0}, 3)):
        table = _game(terms, n)(utils.all_states(n))
        _close(pair_scores(table), _brute_force_pairs(terms, n), f"wrong pair scores in a game with {n} players")
    print("All tests in `test_pair_scores` passed!")


def test_pair_scores_from_dividends(pair_scores_from_dividends: Callable) -> None:
    for terms, n in ((TERMS, 5), ({(0, 1, 2): 6.0, (1, 2): -1.0}, 3)):
        dividends = utils.dividends_from_scores(_game(terms, n)(utils.all_states(n)))
        _close(pair_scores_from_dividends(dividends), _brute_force_pairs(terms, n), f"wrong pair scores for {n} players")
    print("All tests in `test_pair_scores_from_dividends` passed!")


def _split(credits: Tensor, n: int) -> tuple[Tensor, Tensor]:
    assert credits.shape == (n + math.comb(n, 2),), (
        f"expected {n} single credits followed by {math.comb(n, 2)} pair credits, got shape {tuple(credits.shape)}"
    )
    return credits[:n], credits[n:]


def test_shapley_taylor(shapley_taylor: Callable) -> None:
    pairs = list(itertools.combinations(range(5), 2))
    states = utils.all_states(5)
    singles, pair_credits = _split(shapley_taylor(utils.dividends_from_scores(_game({(1, 3): -2.0})(states))), 5)
    _close(singles, t.zeros(5), "a pair's own dividend should stay with the pair, not go to the singles")
    assert abs(float(pair_credits[pairs.index((1, 3))]) + 2) < 1e-9, "a pair should keep its own dividend"
    _, pair_credits = _split(shapley_taylor(utils.dividends_from_scores(_game({(0, 2, 3): 6.0})(states))), 5)
    expected = t.tensor([2.0 if set(p) <= {0, 2, 3} else 0.0 for p in pairs])
    _close(pair_credits, expected, "a group of three should give each of its three pairs a third")
    table = _game(TERMS)(states)
    singles, pair_credits = _split(shapley_taylor(utils.dividends_from_scores(table)), 5)
    _close(singles, t.tensor([1.5, 0.0, 0.0, -0.5, 0.0]), "a single should get exactly its own dividend")
    expected = [
        sum(v / math.comb(len(g), 2) for g, v in TERMS.items() if len(g) > 1 and set(p) <= set(g)) for p in pairs
    ]
    _close(pair_credits, t.tensor(expected), "wrong pair credits when groups of different sizes are mixed")
    assert abs(float(singles.sum() + pair_credits.sum() - (table[-1] - table[0]))) < 1e-9, "the credits should sum to the total"
    print("All tests in `test_shapley_taylor` passed!")


def _faith_closed_form(terms: Mapping[tuple[int, ...], float], n: int) -> Tensor:
    """The closed form of Tsai, Yeh & Ravikumar (2023) for explanations with singles and pairs."""
    result = []
    for group in [*itertools.combinations(range(n), 1), *itertools.combinations(range(n), 2)]:
        s = len(group)
        value = terms.get(group, 0.0)
        for larger, dividend in terms.items():
            if len(larger) > 2 and set(group) <= set(larger):
                size = len(larger)
                share = s / (2 + s) * math.comb(2, s) * math.comb(size - 1, 2) / math.comb(size + 1, 2 + s)
                value += (-1) ** (2 - s) * share * dividend
        result.append(value)
    return t.tensor(result, dtype=t.float64)


def test_faith_shap(faith_shap: Callable) -> None:
    for terms, n in (({(1, 3): -2.0, (0,): 1.0}, 5), ({(0, 2, 3): 6.0}, 5), (TERMS, 5), ({(0, 1, 2): 3.0}, 4)):
        table = _game(terms, n)(utils.all_states(n))
        credits = faith_shap(table)
        _split(credits, n)
        _close(credits, _faith_closed_form(terms, n), f"wrong Faith-Shap credits in a game with {n} players", 1e-6)
    print("All tests in `test_faith_shap` passed!")


def test_query_weights(query_weights: Callable) -> None:
    for terms, n in ((TERMS, 5), ({(0, 1, 2): 6.0, (1, 2): -1.0}, 4)):
        states = utils.all_states(n)
        weights = query_weights(states)
        pairs = math.comb(n, 2)
        assert weights.shape == (2**n, pairs), f"expected shape {(2**n, pairs)}, got {tuple(weights.shape)}"
        order = t.randperm(2**n, generator=t.Generator().manual_seed(0))[:7]
        _close(query_weights(states[order]), weights[order], "a state's weights should not depend on the other rows")
        first, second = t.triu_indices(n, n, 1)
        expected = _brute_force_pairs(terms, n)[first, second]
        _close(_game(terms, n)(states).double() @ weights.double(), expected, "scores @ weights should give the pair scores")
    print("All tests in `test_query_weights` passed!")


def test_shapiq(shapiq: Callable) -> None:
    n = 6
    first, second = t.triu_indices(n, n, 1)
    exact = _brute_force_pairs(TERMS, n)[first, second]
    counted = _Counted(_game(TERMS, n))
    estimate = shapiq(counted, n, n_runs=200, seed=0)
    assert estimate.shape == exact.shape, f"expected one score per pair, shape {tuple(exact.shape)}, got {tuple(estimate.shape)}"
    assert counted.runs == 200, f"you were allowed 200 runs, edge states included, and used {counted.runs}"
    shifted = shapiq(_game(TERMS, n, empty=1000.0), n, n_runs=200, seed=0)
    _close(shifted, estimate, "adding a constant to every score should not change the estimate: subtract the empty score", 1e-6)

    # The same estimate with made-up, very unequal probabilities: now the right answer is known exactly.
    original, drawn = utils.sample_states, []

    def made_up_sampler(n: int, n_samples: int, seed: int) -> tuple[Tensor, Tensor]:
        states, _ = original(n, n_samples, seed)
        drawn.append((states, t.linspace(0.01, 0.5, n_samples, dtype=t.float64)))
        return drawn[-1]

    utils.sample_states = made_up_sampler
    try:
        actual = shapiq(_game(TERMS, n), n, n_runs=60, seed=0)
    finally:
        utils.sample_states = original
    assert len(drawn) == 1, "call `utils.sample_states` once to draw the states that are not edge states"

    def terms(states: Tensor) -> Tensor:
        inside = states[:, first].long() + states[:, second].long()
        rest = states.sum(1)[:, None] - inside
        weights = [
            [(-1) ** k / ((n - 1) * math.comb(n - 2, c)) for k, c in zip(*rows)] for rows in zip(inside.tolist(), rest.tolist())
        ]
        changes = _game(TERMS, n)(states) - _game(TERMS, n)(t.zeros(1, n, dtype=t.bool))
        return t.tensor(weights, dtype=t.float64) * changes[:, None]

    states, probability = drawn[0]
    expected = terms(utils.edge_states(n)).sum(0) + (terms(states) / probability[:, None]).mean(0)
    _close(actual, expected, "divide every sampled term by its own probability, and average over the sampled states only", 1e-6)

    estimates = t.stack([shapiq(_game(TERMS, n), n, n_runs=2000, seed=seed).double() for seed in range(20)])
    error = (estimates.mean(0) - exact).abs()
    allowed = 5 * estimates.std(0) / 20**0.5 + 1e-9
    assert (error < allowed).all(), f"the average over many samples misses the exact scores by up to {error.max():.2f}"
    print("All tests in `test_shapiq` passed!")


def test_all_pairs_in_context(all_pairs_in_context: Callable) -> None:
    n = 5
    pairs = list(itertools.combinations(range(n), 2))
    score = _game(TERMS)
    for members in ((), (0, 1, 2, 3, 4), (0, 2), (1, 3, 4)):
        start = t.tensor([p in members for p in range(n)])
        before, counted = start.clone(), _Counted(score)
        actual = all_pairs_in_context(counted, start)
        assert t.equal(start, before), "all_pairs_in_context should not change `start`"
        assert actual.shape == (len(pairs),), f"expected one number per pair, shape {(len(pairs),)}, got {tuple(actual.shape)}"
        assert counted.runs == 1 + n + len(pairs), f"expected {1 + n + len(pairs)} runs, you used {counted.runs}"
        expected = []
        for a, b in pairs:
            corners = start.repeat(4, 1)
            corners[:, a], corners[:, b] = t.tensor([False, True, False, True]), t.tensor([False, False, True, True])
            neither, only_a, only_b, both = score(corners).tolist()
            expected.append(both - only_a - only_b + neither)
        _close(actual, t.tensor(expected), f"wrong second differences when {list(members)} are on at the start")
    print("All tests in `test_all_pairs_in_context` passed!")


def test_four_corners(four_corners: Callable) -> None:
    n = 6
    first, second = t.triu_indices(n, n, 1)
    pairs = len(first)
    counted = _Counted(_game({(0,): 5.0, (3,): -9.0}, n))
    estimate = four_corners(counted, n, n_contexts=1, seed=3)
    assert estimate.shape == (pairs,), f"expected one score per pair, shape {(pairs,)}, got {tuple(estimate.shape)}"
    _close(estimate, t.zeros(pairs), "without interactions every single context should give exactly 0")
    assert counted.runs == 1 + n + pairs, f"one context should cost {1 + n + pairs} runs, you used {counted.runs}"
    pair_game = _game({(1, 4): -2.0, (2,): 7.0}, n)
    expected = t.tensor([-2.0 if (int(a), int(b)) == (1, 4) else 0.0 for a, b in zip(first, second)])
    for seed in range(4):
        _close(four_corners(pair_game, n, n_contexts=1, seed=seed), expected, "check the signs: which corner is the context itself?")
    terms = {(0, 1, 2, 3, 4): 60.0, (1, 5): 2.0}
    estimate = four_corners(_game(terms, n), n, n_contexts=4000, seed=1)
    exact = _brute_force_pairs(terms, n)[first, second]
    worst = (estimate.double() - exact).abs().max()
    assert worst < 2.0, f"the average over 4,000 contexts misses by {worst:.1f}: are all context SIZES equally likely?"
    print("All tests in `test_four_corners` passed!")


def test_compare_at_equal_cost(compare_at_equal_cost: Callable) -> None:
    n = 5
    first, second = t.triu_indices(n, n, 1)
    exact = _brute_force_pairs(TERMS, n)[first, second]
    calls = []

    def fake_shapiq(score, players, n_runs, seed):
        calls.append(("shapiq", n_runs, seed))
        return exact + (1.0 if seed == 0 else -3.0)

    def fake_corners(score, players, n_contexts, seed):
        calls.append(("corners", n_contexts, seed))
        return exact - 0.5 / n_contexts

    errors = compare_at_equal_cost(_game(TERMS), n, exact, [1, 2], [0, 1], fake_shapiq, fake_corners)
    assert set(errors) == {"SHAP-IQ", "four corners", "zero"}, f"unexpected keys: {sorted(errors)}"
    assert t.allclose(t.tensor(errors["SHAP-IQ"]).double(), t.tensor([2.0, 2.0]).double()), (
        "average the ABSOLUTE errors over pairs and seeds; don't let errors of opposite sign cancel"
    )
    assert t.allclose(t.tensor(errors["four corners"]).double(), t.tensor([0.5, 0.25]).double()), "wrong error for four corners"
    assert abs(float(errors["zero"]) - float(exact.abs().mean())) < 1e-9, '"zero" is the error of answering 0 for every pair'
    cost = 1 + n + math.comb(n, 2)
    budgets = {runs for name, runs, _ in calls if name == "shapiq"}
    assert budgets == {cost, 2 * cost}, f"both methods should get the same number of runs: {cost} per context"
    assert {seed for *_, seed in calls} == {0, 1}, "use every seed"
    print("All tests in `test_compare_at_equal_cost` passed!")
