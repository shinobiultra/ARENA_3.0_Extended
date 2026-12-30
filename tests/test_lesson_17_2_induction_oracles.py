"""17.2 Induction Heads from Hand-Built Circuits to Pythia: the lesson's tests against the solutions, other right
ways that must pass, and wrong variants that must fail.

Everything runs on a CPU in seconds, without downloads. A wrong variant is the solution's own source with one piece
replaced.
"""

from __future__ import annotations

import importlib
import inspect

import numpy as np
import pytest
import torch as t

PART = "chapter17_training_dynamics.exercises.part2_induction_head_emergence"
EXERCISES = (
    "prefix_keys",
    "induction_pattern",
    "copy_logits",
    "prefix_score",
    "icl_gain",
    "sweep",
    "remove_head",
    "correct_without_each_head",
    "remove_head_everywhere",
    "change_last_word",
    "looks_at",
    "leader_change",
)
WRONG = [
    ("prefix_keys", "strength * ", ""),
    ("induction_pattern", "prefix_keys(tokens, vocab, strength).T", "prefix_keys(tokens, vocab).T"),
    (
        "induction_pattern",
        "queries @ prefix_keys(tokens, vocab, strength).T",
        "prefix_keys(tokens, vocab, strength) @ queries.T",
    ),
    ("induction_pattern", "causal_softmax(beta * ", "causal_softmax("),
    ("copy_logits", "np.eye(vocab)[tokens]", "np.eye(len(tokens))[tokens]"),
    ("copy_logits", "scale * ", ""),
    (
        "prefix_score",
        "attention[rows, rows - period + 1].mean()",
        "np.median(attention[rows, rows - period + 1])",
    ),
    ("prefix_score", "2 * period - 1)", "2 * period)"),
    ("prefix_score", "rows - period + 1", "rows - period"),
    ("prefix_score", "2 * period - 1)", "len(attention) - 1)"),
    (
        "prefix_score",
        "attention[rows, rows - period + 1].mean()",
        "np.trace(attention, offset=1 - period) / (period - 1)",
    ),
    ("icl_gain", "losses[: period - 1].mean()", "np.median(losses[: period - 1])"),
    ("icl_gain", "2 * period - 1", "2 * period"),
    ("icl_gain", "2 * period - 1]", "len(losses)]"),
    ("sweep", "strength=0)", "strength=strength)"),
    ("sweep", "(tokens + 1) % period", "(tokens - 1) % period"),
    ("sweep", "2 * period - 1", "2 * period"),
    ("sweep", "induction_pattern(tokens, period, strength)\n", "induction_pattern(tokens, period)\n"),
    ("remove_head", ".mean(0)", ".mean()"),
    ("remove_head", "z[:, -1, head].mean(0)", "0"),
    ("remove_head_everywhere", "z[:, :, head].mean(0)", "z[:, :, head].mean((0, 1))"),
    ("remove_head_everywhere", "z[:, :, head] = z[:, :, head].mean(0)", "z[:, -1, head] = z[:, -1, head].mean(0)"),
    ("remove_head_everywhere", "z[:, :, head].mean(0)", "0"),
    ("remove_head_everywhere", "z[:, :, head] = z[:, :, head].mean(0)", "z[:, :, 1] = z[:, :, 1].mean(0)"),
    ("correct_without_each_head", "partial(remove, head=head)", "partial(remove_head, head=head)"),
    ("correct_without_each_head", "[hook])", "[hook]) / len(tokens)"),
    (
        "correct_without_each_head",
        "partial(remove, head=head)",
        "lambda z, hook, head=head: t.cat([z[:, :-1], remove(z[:, -1:], hook, head=head)], 1)",
    ),
    ("change_last_word", "prompts.clone()", "prompts"),
    ("change_last_word", "places + 1]", "places]"),
    (
        "change_last_word",
        "return changed, prompts[rows, places + 1]",
        "places += 1\n    return changed, prompts[rows, places]",
    ),
    ("looks_at", ":, -1, places]", ":, places, -1]"),
    ("looks_at", ".mean(0)", ".sum(0)"),
    ("looks_at", "rows, :, -1, places]", "rows, :, -1, places - 1]"),
    ("leader_change", " and late_b[last] - late_b[first] >= lead", ""),
    ("leader_change", "early_b[first] - early_b[last] >= lead and ", ""),
    ("leader_change", "late_b[last] - late_b[first] >= lead", "late_b[last] > late_b[first]"),
    ("leader_change", "early_b[last] >= lead", "early_b[last] > lead"),
    ("leader_change", "late_b[last] - late_b[first] >= lead", "late_b[last] - late_b[first] > lead"),
    ("leader_change", "np.argmax(late_a)", "np.argmax(late_b)"),
    ("leader_change", "early_b[first] - early_b[last]", "early_b[first] - np.delete(early_b, first).max()"),
]


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


def lesson_test(tests_mod, name):
    return getattr(tests_mod, f"test_{name}")


@pytest.mark.parametrize("name", EXERCISES)
def test_solution_passes(name, sol, tests_mod):
    lesson_test(tests_mod, name)(getattr(sol, name))


@pytest.mark.parametrize(("name", "old", "new"), WRONG, ids=[f"{i}-{w[0]}" for i, w in enumerate(WRONG)])
def test_wrong_variant_fails(name, old, new, sol, tests_mod):
    source = inspect.getsource(getattr(sol, name))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    with pytest.raises((AssertionError, IndexError)):
        lesson_test(tests_mod, name)(namespace[name])


def test_attention_kept_from_an_earlier_call_fails(sol, tests_mod):
    first_result = {}

    def looks_at(model, prompts, places):
        if id(model) not in first_result:
            _, first_result[id(model)] = model.run_with_cache(prompts)
        rows = t.arange(len(prompts))
        cache = first_result[id(model)]
        per_layer = [cache["pattern", layer][rows, :, -1, places].mean(0) for layer in range(model.cfg.n_layers)]
        return t.stack(per_layer).detach().numpy()

    with pytest.raises(AssertionError, match="Run the model on these prompts"):
        tests_mod.test_looks_at(looks_at)


def test_other_right_ways_pass(sol, tests_mod):
    def prefix_keys(tokens, vocab, strength=1.0):
        keys = np.zeros((len(tokens), vocab))
        for i in range(1, len(tokens)):
            keys[i, tokens[i - 1]] = strength
        return keys

    def remove_head(z, hook, head):  # in place
        z[:, -1, head] = z[:, -1, head].mean(dim=0, keepdim=True)
        return z

    def change_last_word(prompts, places):
        new = t.cat([prompts[:, :-1], prompts.gather(1, places[:, None])], dim=1)
        return new, prompts.gather(1, places[:, None] + 1)[:, 0]

    def looks_at(model, prompts, places):  # with hooks, and a tensor instead of an array
        result = t.zeros(model.cfg.n_layers, model.cfg.n_heads)

        def keep(pattern, hook):
            result[hook.layer()] = t.stack([pattern[i, :, -1, p] for i, p in enumerate(places)]).mean(0)

        with t.no_grad():
            model.run_with_hooks(prompts, fwd_hooks=[(lambda name: name.endswith("hook_pattern"), keep)])
        return result

    def leader_change(early_a, late_a, early_b, late_b, lead=0.1):  # numpy integers and early returns
        first, last = early_a.argmax(), late_a.argmax()
        if first == last:
            return "same", first, last
        if min(early_b[first] - early_b[last], late_b[last] - late_b[first]) < lead:
            return "unclear", first, last
        return "changed", first, last

    for fn in (prefix_keys, remove_head, change_last_word, looks_at, leader_change):
        lesson_test(tests_mod, fn.__name__)(fn)


def test_the_saved_table_gives_the_verdicts_on_the_page(sol):
    """Four changed, five same, one unclear, from the first checkpoint past the bar."""
    saved = importlib.import_module(PART + ".utils").load_head_costs()
    cost = saved["cost"] / saved["margin"][..., None]
    starts = (saved["pairs_right"][..., 1] >= 0.75).argmax(1)
    verdicts = [
        sol.leader_change(cost[run, start, 0], cost[run, -1, 0], cost[run, start, 1], cost[run, -1, 1])[0]
        for run, start in enumerate(starts)
    ]
    assert [run for run, verdict in enumerate(verdicts) if verdict == "changed"] == [0, 2, 4, 9]
    assert [run for run, verdict in enumerate(verdicts) if verdict == "unclear"] == [8]
