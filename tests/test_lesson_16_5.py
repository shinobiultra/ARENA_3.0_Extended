"""16.5: the exercise tests accept the solutions and correct rewrites, and reject plausible mistakes.

Also checks the answer sheet (`layer_table`, `exact_pair_scores`) against brute force. No download, no GPU.
"""

import itertools
import math

import pytest

t = pytest.importorskip("torch")
pytest.importorskip("transformer_lens")

from chapter16_shapley_attribution_baselines.exercises.part5_shapley_interactions import (  # noqa: E402
    solutions,
    tests,
    utils,
)

CHECKS = {
    "score_heads": tests.test_score_heads,
    "second_difference": tests.test_second_difference,
    "pair_scores": tests.test_pair_scores,
    "pair_scores_from_dividends": tests.test_pair_scores_from_dividends,
    "shapley_taylor": tests.test_shapley_taylor,
    "faith_shap": tests.test_faith_shap,
    "query_weights": tests.test_query_weights,
    "shapiq": tests.test_shapiq,
    "all_pairs_in_context": tests.test_all_pairs_in_context,
    "four_corners": tests.test_four_corners,
    "compare_at_equal_cost": tests.test_compare_at_equal_cost,
}


@pytest.fixture(autouse=True)
def _no_grad():
    with t.no_grad():
        yield


@pytest.mark.parametrize("name", CHECKS)
def test_solution_passes(name):
    CHECKS[name](getattr(solutions, name))


# ---------------------------------------------------------------- correct, but written differently


def _score_heads_one_state_at_a_time(model, on, tokens, mean_z, read=utils.correct_token_score):
    result = []
    for state in on:

        def switch(z, hook):
            z = z.clone()
            off = ~state.reshape(2, -1)[hook.layer()]
            z[:, :, off] = mean_z[hook.layer()][off]
            return z

        final = model.run_with_hooks(
            tokens, stop_at_layer=2, fwd_hooks=[(f"blocks.{i}.attn.hook_z", switch) for i in (0, 1)]
        )
        result.append(read(model, final, tokens).mean())
    return t.stack(result)


def _second_difference_with_xor(score, context, a, b):
    start = context.clone()
    start[a] = start[b] = False
    flip_a, flip_b = t.zeros_like(start), t.zeros_like(start)
    flip_a[a], flip_b[b] = True, True
    s = score(t.stack([start | flip_a | flip_b, start | flip_a, start | flip_b, start]))
    return s[0] - s[1] - s[2] + s[3]


def _pair_scores_by_orders(scores):
    n = int(math.log2(len(scores)))
    out = t.zeros(n, n)
    for a, b in itertools.combinations(range(n), 2):
        others = [p for p in range(n) if p not in (a, b)]
        values = []
        for order in itertools.permutations([*others, -1]):
            row = sum(1 << p for p in order[: order.index(-1)])
            values.append(scores[row + (1 << a) + (1 << b)] - scores[row + (1 << a)] - scores[row + (1 << b)] + scores[row])
        out[a, b] = out[b, a] = sum(values) / len(values)
    return out


def _four_corners_uniform_size(score, n, n_contexts, seed):
    """Drawing the SIZE uniformly and then a random set of that size gives the same distribution."""
    generator = t.Generator().manual_seed(seed + 100)
    result = []
    for _ in range(n_contexts):
        size = int(t.randint(0, n + 1, (1,), generator=generator))
        start = t.zeros(n, dtype=t.bool)
        start[t.randperm(n, generator=generator)[:size]] = True
        result.append(solutions.all_pairs_in_context(score, start))
    return t.stack(result).mean(0)


def _faith_shap_big_weights(scores):
    """Enforce the endpoints with a huge weight instead of a constraint."""
    states = utils.all_states(int(math.log2(len(scores))))
    first, second = t.triu_indices(states.shape[1], states.shape[1], 1)
    columns = t.cat([states.double(), (states[:, first] & states[:, second]).double()], 1)
    weights = utils.shapley_kernel(states)
    weights[-1] = 1e7
    root = weights.sqrt()
    return t.linalg.lstsq(root[:, None] * columns, root * (scores - scores[0]), driver="gelsd").solution


@pytest.mark.parametrize(
    ("name", "attempt"),
    [
        ("score_heads", _score_heads_one_state_at_a_time),
        ("second_difference", _second_difference_with_xor),
        ("pair_scores", _pair_scores_by_orders),
        ("four_corners", _four_corners_uniform_size),
        ("faith_shap", _faith_shap_big_weights),
    ],
)
def test_other_correct_solutions_pass(name, attempt):
    CHECKS[name](attempt)


# ---------------------------------------------------------------- plausible mistakes


def _score_heads_wrong_pairing(model, on, tokens, mean_z, read=utils.correct_token_score):
    n_states, n_sequences = len(on), len(tokens)
    batch_tokens = tokens.repeat(n_states, 1)
    batch_on = on.view(n_states, 2, -1).repeat(n_sequences, 1, 1)  # should be repeat_interleave

    def switch(z, hook):
        return t.where(batch_on[:, hook.layer()][:, None, :, None], z, mean_z[hook.layer()])

    final = model.run_with_hooks(
        batch_tokens, stop_at_layer=2, fwd_hooks=[(f"blocks.{i}.attn.hook_z", switch) for i in (0, 1)]
    )
    return read(model, final, batch_tokens).view(n_states, n_sequences).mean(1)


def _uniform_contexts(scores):
    """Every context counts the same (that's the Banzhaf index, not Shapley's)."""
    n = int(math.log2(len(scores)))
    rows, out = t.arange(len(scores)), t.zeros(n, n, dtype=t.float64)
    for a, b in itertools.combinations(range(n), 2):
        c = rows[((rows >> a) & 1 == 0) & ((rows >> b) & 1 == 0)]
        out[a, b] = out[b, a] = (
            scores[c + (1 << a) + (1 << b)] - scores[c + (1 << a)] - scores[c + (1 << b)] + scores[c]
        ).mean()
    return out


def _divide_by(share):
    def attempt(dividends):
        n = int(math.log2(len(dividends)))
        out = t.zeros(n, n, dtype=t.float64)
        for members, dividend in zip(utils.all_states(n), dividends.tolist()):
            for a, b in itertools.permutations(members.nonzero().flatten().tolist(), 2):
                out[a, b] += dividend * share(int(members.sum()))
        return out

    return attempt


def _taylor(split_singles=False, pair_share=lambda k: 1 / math.comb(k, 2)):
    def attempt(dividends):
        n = int(math.log2(len(dividends)))
        singles = [dividends[1 << p].item() for p in range(n)]
        pairs = dict.fromkeys(itertools.combinations(range(n), 2), 0.0)
        for members, dividend in zip(utils.all_states(n), dividends.tolist()):
            group = members.nonzero().flatten().tolist()
            if split_singles and len(group) > 1:
                for p in group:
                    singles[p] += dividend / len(group)
            for pair in itertools.combinations(group, 2):
                pairs[pair] += dividend * pair_share(len(group))
        return t.tensor([*singles, *pairs.values()], dtype=t.float64)

    return attempt


def _faith_equal_weights(scores):
    states = utils.all_states(int(math.log2(len(scores))))
    changes = scores - scores[0]
    return utils.fit_credits(solutions.design_matrix(states), changes, t.ones(len(states), dtype=t.float64), changes[-1])


def _faith_forgets_the_empty_score(scores):
    states = utils.all_states(int(math.log2(len(scores))))
    return utils.fit_credits(solutions.design_matrix(states), scores, utils.shapley_kernel(states), scores[-1])


def _shapiq(subtract=True, weigh=True, extra=0, equal=False, divide_by_all=False):
    def attempt(score, n, n_runs, seed):
        edges = utils.edge_states(n)
        sampled, p = utils.sample_states(n, n_runs - len(edges) + extra, seed)
        edge_scores = score(edges)
        empty = edge_scores[0] if subtract else 0.0
        p = p if weigh else t.full_like(p, 1 / 2**n)
        if equal:
            p = t.full_like(p, 1 / (2**n - len(edges)))
        rest = ((score(sampled) - empty) / p) @ solutions.query_weights(sampled) / (n_runs if divide_by_all else len(sampled))
        return (edge_scores - empty) @ solutions.query_weights(edges) + rest

    return attempt


def _corners_no_sign(score, start):
    n = len(start)
    first, second = t.triu_indices(n, n, 1)
    one = t.eye(n, dtype=t.bool)
    s = score(t.cat([start[None], start ^ one, start ^ (one[first] | one[second])]))
    return s[0] - s[1 : n + 1][first] - s[1 : n + 1][second] + s[n + 1 :]


def _four_corners_coin_flips(score, n, n_contexts, seed):
    generator = t.Generator().manual_seed(seed)
    starts = t.rand(n_contexts, n, generator=generator) < 0.5
    return t.stack([solutions.all_pairs_in_context(score, start) for start in starts]).mean(0)


def _compare_signed(score, n, exact, contexts, seeds, shapiq, four_corners):
    cost = 1 + n + math.comb(n, 2)

    def error(estimates):
        return (t.stack(estimates) - exact).mean().abs().item()

    return {
        "SHAP-IQ": [error([shapiq(score, n, c * cost, s) for s in seeds]) for c in contexts],
        "four corners": [error([four_corners(score, n, c, s) for s in seeds]) for c in contexts],
        "zero": exact.abs().mean().item(),
    }


WRONG = {
    "states paired with the wrong sequences": ("score_heads", _score_heads_wrong_pairing),
    "zero instead of the mean output": (
        "score_heads",
        lambda model, on, tokens, mean_z, read=None: solutions.score_heads(model, on, tokens, 0 * mean_z),
    ),
    "on and off swapped": (
        "score_heads",
        lambda model, on, tokens, mean_z, read=None: solutions.score_heads(model, ~on, tokens, mean_z),
    ),
    "layers swapped": (
        "score_heads",
        lambda model, on, tokens, mean_z, read=None: solutions.score_heads(model, on.roll(12, 1), tokens, mean_z),
    ),
    "always the pair (0, 1)": (
        "second_difference",
        lambda score, context, a, b: solutions.second_difference(score, context, 0, 1),
    ),
    "ignores the context": (
        "second_difference",
        lambda score, context, a, b: solutions.second_difference(score, t.zeros_like(context), a, b),
    ),
    "together minus neither": (
        "second_difference",
        lambda score, context, a, b: float(score(t.stack([context | (t.arange(5) == a) | (t.arange(5) == b), context])).diff()),
    ),
    "every context counts the same": ("pair_scores", _uniform_contexts),
    "only one triangle": ("pair_scores", lambda scores: solutions.pair_scores(scores).triu()),
    "share 1 / k": ("pair_scores_from_dividends", _divide_by(lambda k: 1 / k)),
    "share 1 / number of pairs": ("pair_scores_from_dividends", _divide_by(lambda k: 1 / math.comb(k, 2))),
    "the full dividend": ("pair_scores_from_dividends", _divide_by(lambda k: 1.0)),
    "Taylor with the SII share": ("shapley_taylor", _taylor(pair_share=lambda k: 1 / (k - 1))),
    "Taylor with Shapley singles": ("shapley_taylor", _taylor(split_singles=True)),
    "Faith-Shap with equal weights": ("faith_shap", _faith_equal_weights),
    "Faith-Shap without subtracting the empty score": ("faith_shap", _faith_forgets_the_empty_score),
    "query weights without a sign": ("query_weights", lambda states: solutions.query_weights(states).abs()),
    "query weights of another size": ("query_weights", lambda states: solutions.query_weights(states) * 1.1),
    "SHAP-IQ without subtracting the empty score": ("shapiq", _shapiq(subtract=False)),
    "SHAP-IQ without the probabilities": ("shapiq", _shapiq(weigh=False)),
    "SHAP-IQ over budget": ("shapiq", _shapiq(extra=14)),
    "SHAP-IQ with equal probabilities": ("shapiq", _shapiq(equal=True)),
    "SHAP-IQ divided by all runs": ("shapiq", _shapiq(divide_by_all=True)),
    "corners without a sign": ("all_pairs_in_context", _corners_no_sign),
    "contexts from coin flips": ("four_corners", _four_corners_coin_flips),
    "one context whatever was asked": (
        "four_corners",
        lambda score, n, n_contexts, seed: solutions.four_corners(score, n, 1, seed),
    ),
    "errors that cancel": ("compare_at_equal_cost", _compare_signed),
}


@pytest.mark.parametrize("mistake", WRONG)
def test_mistakes_are_caught(mistake):
    name, attempt = WRONG[mistake]
    with pytest.raises((AssertionError, RuntimeError, IndexError, ValueError)):
        CHECKS[name](attempt)


# ---------------------------------------------------------------- the answer sheet and the library


def test_layer_table_matches_the_model():
    model = tests._tiny_model()
    generator = t.Generator().manual_seed(2)
    half = t.randint(1, 40, (3, 6), generator=generator)
    tokens = t.cat([t.zeros(3, 1, dtype=t.long), half, half], 1)
    mean_z = t.randn(2, 12, 4, generator=generator)
    base, adds = utils.layer_table(model, tokens, mean_z)
    on = t.rand(40, 24, generator=generator) < 0.5
    t.testing.assert_close(
        utils.look_up(on, base, adds), solutions.score_heads(model, on, tokens, mean_z).double(), atol=1e-3, rtol=1e-3
    )


def test_exact_pair_scores_match_the_definition():
    generator = t.Generator().manual_seed(1)
    base = t.randn(2**4, generator=generator, dtype=t.float64)
    adds = t.randn(2**4, 3, generator=generator, dtype=t.float64)
    complete = utils.look_up(utils.all_states(7), base, adds)
    t.testing.assert_close(utils.exact_pair_scores(base, adds), solutions.pair_scores(complete))


@pytest.mark.parametrize("index", ["SII", "STII", "FSII"])
def test_against_the_shapiq_library(index):
    shapiq = pytest.importorskip("shapiq")
    import numpy as np

    scores = t.randn(2**5, generator=t.Generator().manual_seed(3), dtype=t.float64)
    powers = 1 << np.arange(5)
    game = lambda x: scores.numpy()[np.asarray(x, dtype=int) @ powers]  # noqa: E731
    reference = shapiq.ExactComputer(game, n_players=5)(index, order=2)
    pairs = list(itertools.combinations(range(5), 2))
    if index == "SII":
        ours = {pair: solutions.pair_scores(scores)[pair].item() for pair in pairs}
    else:
        credits = solutions.shapley_taylor(utils.dividends_from_scores(scores)) if index == "STII" else solutions.faith_shap(scores)
        ours = dict(zip([*((p,) for p in range(5)), *pairs], credits.tolist()))
    for group, value in ours.items():
        assert value == pytest.approx(float(reference[group]), abs=1e-6), (index, group)
