"""7.6 Automated Interpretability Agents: CPU oracles for the lesson's methods, deliberately wrong variants that its
tests must reject, and regressions for the tools. No model loads."""

from __future__ import annotations

import ast
import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part6_interpretability_agents"
MASTER = ROOT / "infrastructure/chapters" / CHAPTER / "master_7_6.py"


def load(name):
    path = ROOT / CHAPTER / "exercises" / PART / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{PART}_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


lesson_tests, utils = load("tests"), load("utils")
METHODS = [name.removeprefix("test_") for name in vars(lesson_tests) if name.startswith("test_")]


def lesson_namespace():
    """The master's top-level functions and upper-case constants, without running any `if MAIN` cell."""
    ns = {"json": json, "np": np, "t": t, "utils": utils, "MAIN": False}
    for node in ast.parse(MASTER.read_text()).body:
        constant = isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper()
        if isinstance(node, ast.FunctionDef) or (constant and node.targets[0].id != "MAIN"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), MASTER.name, "exec"), ns)
    return ns


lesson = lesson_namespace()


@pytest.mark.parametrize("name", METHODS)
def test_solution_passes_the_lesson_test(name):
    getattr(lesson_tests, "test_" + name)(lesson[name])


# ---------------------------------------------------------------------------------------------------------------
# Deliberately wrong variants: each must fail the lesson's own test
# ---------------------------------------------------------------------------------------------------------------


def weights_that_underflow(predictions, observed, sigma):
    """Wrong: 0/0 when every hypothesis misses by a lot."""
    probes = list(observed)
    errors = ((predictions[:, probes] - np.array([observed[p] for p in probes])) ** 2).sum(1)
    with np.errstate(invalid="ignore"):
        weights = np.exp(-errors / (2 * sigma**2))
        return weights / weights.sum()


def weights_from_the_mean_error(predictions, observed, sigma):
    """Wrong: averages the errors, so ten observations count no more than one."""
    probes = list(observed)
    errors = np.zeros(len(predictions)) if not probes else ((predictions[:, probes] - np.array([observed[p] for p in probes])) ** 2).mean(1)
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))
    return weights / weights.sum()


def disagreement_across_probes(predictions, weights):
    """Wrong axis: one number per hypothesis."""
    return predictions.var(axis=1)


def unweighted_disagreement(predictions, weights):
    """Wrong: hypotheses that were ruled out still get a say."""
    return predictions.var(axis=0)


def most_active_probe(predictions, weights, observed):
    """Wrong: the probe expected to fire most (a confirming experiment)."""
    scores = weights @ predictions
    scores[list(observed)] = -1
    return int(scores.argmax())


def repeating_probe(predictions, weights, observed):
    """Wrong: may repeat an observed probe."""
    scores = lesson["probe_disagreement"](predictions, weights)
    return int(scores.argmax()) if scores.max() > 1e-9 else None


def probe_picked_by_rounding(predictions, weights, observed):
    """Wrong: among tied probes, rounding noise decides."""
    scores = lesson["probe_disagreement"](predictions, weights)
    scores[list(observed)] = -1
    return int(scores.argmax()) if scores.max() > 1e-9 else None


def always_some_probe(predictions, weights, observed):
    """Wrong: spends budget on probes that can't separate anything."""
    scores = lesson["probe_disagreement"](predictions, weights)
    scores[list(observed)] = -1
    return int(scores.argmax())


def controller_blaming_the_question(predictions, respond, observed, budget, policy=None, sigma=0.1):
    """Wrong (an earlier version of this lesson): a policy that declines is reported as "indistinguishable"."""
    out = lesson["run_controller"](predictions, respond, observed, budget, policy or lesson["choose_probe"], sigma)
    return {**out, "reason": out["reason"].replace("declined", "indistinguishable")}


def controller_changing_its_input(predictions, respond, observed, budget, policy=None, sigma=0.1):
    """Wrong: writes into the caller's `observed`."""
    out = lesson["run_controller"](predictions, respond, observed, budget, policy or lesson["choose_probe"], sigma)
    observed.update(out["observed"])
    return out


def controller_with(change_weights=lambda step, first, now: now, threshold=0.99, budget_first=False):
    """`run_controller` with one deliberate mistake."""

    def controller(predictions, respond, observed, budget, policy=None, sigma=0.1):
        policy = policy or lesson["choose_probe"]
        observed, order, history = dict(observed), [], []
        while True:
            history.append(lesson["hypothesis_weights"](predictions, observed, sigma))
            weights = history[-1]
            if budget_first and len(order) >= budget:
                return dict(order=order, observed=observed, weights=history, reason="budget exhausted")
            if weights.max() > threshold:
                return dict(order=order, observed=observed, weights=history, reason="identified")
            if len(order) >= budget:
                return dict(order=order, observed=observed, weights=history, reason="budget exhausted")
            probe = policy(predictions, change_weights(len(order), history[0], weights), observed)
            if probe is None:
                separable = lesson["choose_probe"](predictions, weights, observed) is not None
                return dict(order=order, observed=observed, weights=history, reason="declined" if separable else "indistinguishable")
            observed[probe] = respond(probe)
            order.append(probe)

    return controller


def controller_with_frozen_weights(*args, **kwargs):
    """Wrong: every experiment is chosen with the weights from the start, although the returned weights are updated."""
    return controller_with(change_weights=lambda step, first, now: first)(*args, **kwargs)


def controller_satisfied_with_a_favourite(*args, **kwargs):
    """Wrong: calls a hypothesis identified at a weight of 0.5."""
    return controller_with(threshold=0.5)(*args, **kwargs)


def controller_satisfied_at_80_percent(*args, **kwargs):
    return controller_with(threshold=0.8)(*args, **kwargs)


def controller_checking_the_budget_first(*args, **kwargs):
    """Wrong: the last experiment can never identify anything."""
    return controller_with(budget_first=True)(*args, **kwargs)


def controller_ignoring_the_policy(predictions, respond, observed, budget, policy=None, sigma=0.1):
    return lesson["run_controller"](predictions, respond, observed, budget, lesson["choose_probe"], sigma)


def parse_first_line(reply):
    """Wrong: the first JSON line, so a change of mind is ignored."""
    return lesson["parse_action"](next((line for line in reply.splitlines() if line.strip().startswith("{")), ""))


def parse_anywhere(reply):
    """Wrong: rescues a call from the middle of a sentence."""
    start, end = reply.rfind("{"), reply.rfind("}")
    return lesson["parse_action"](reply[start : end + 1])


def parse_with_set_lookup(reply):
    """Wrong (an earlier version of this lesson): a list as the tool raises TypeError, which nothing catches."""
    lines = [line.strip() for line in reply.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("no JSON")
    action = json.loads(lines[-1])
    if action.get("tool") not in {"activation"}:
        raise ValueError("unknown tool")
    return action


def messages_hiding_rejections(brief, history):
    """Wrong: the agent can't see its own failed calls."""
    return lesson["build_agent_messages"](brief, [row for row in history if "error" not in row])


def messages_without_history(brief, history):
    return lesson["build_agent_messages"](brief, [])


def agents_retrying_for_free(propose, briefs, tools, budget):
    """Wrong: failed calls vanish from the trace."""
    return [[row for row in h if "error" not in row] for h in lesson["run_llm_agents"](propose, briefs, tools, budget)]


def agents_sharing_one_history(propose, briefs, tools, budget):
    """Wrong: `[[]] * n` is one list, n times."""
    histories = [[]] * len(briefs)
    for _ in range(budget):
        replies = propose([lesson["build_agent_messages"](b, h) for b, h in zip(briefs, histories)])
        for reply, tool, history in zip(replies, tools, histories):
            try:
                history.append(dict(reply=reply, **tool(lesson["parse_action"](reply))))
            except ValueError as exc:
                history.append(dict(reply=reply, error=str(exc)))
    return histories


def agents_dropping_tool_metadata(propose, briefs, tools, budget):
    """Wrong: keeps the action and the activation, and loses everything else the tool returned (such as the cell)."""
    keep = ("reply", "action", "activation", "error")
    return [[{k: row[k] for k in keep if k in row} for row in h] for h in lesson["run_llm_agents"](propose, briefs, tools, budget)]


def agents_with_a_one_row_memory(propose, briefs, tools, budget):
    """Wrong: the prompt shows only the latest reply, though the full history is returned."""
    histories = [[] for _ in briefs]
    for _ in range(budget):
        replies = propose([lesson["build_agent_messages"](brief, history[-1:]) for brief, history in zip(briefs, histories)])
        for reply, history, tool in zip(replies, histories, tools):
            try:
                history.append(dict(reply=reply, **tool(lesson["parse_action"](reply))))
            except ValueError as exc:
                history.append(dict(reply=reply, error=str(exc)))
    return histories


def agents_hiding_bugs(propose, briefs, tools, budget):
    """Wrong: every exception becomes a rejected call, also a bug in our own tool."""

    def quiet(tool):
        def run(action):
            try:
                return tool(action)
            except Exception as exc:
                raise ValueError(str(exc)) from None

        return run

    return lesson["run_llm_agents"](propose, briefs, [quiet(tool) for tool in tools], budget)


def views_from_the_first_columns(grid):
    """Wrong: takes excerpt k to be in column k, although two excerpts can share a word."""
    k = np.arange(len(grid.excerpt_cells))
    return grid.acts[k, k], grid.acts[grid.n_excerpt_contexts, k], grid.acts[k, grid.n_excerpt_words]


def views_with_the_edits_swapped(grid):
    own, word, context = lesson["one_edit_views"](grid)
    return own, context, word


def views_from_the_last_unrelated_word(grid):
    rows, columns = np.divmod(np.array(grid.excerpt_cells), grid.acts.shape[1])
    return grid.acts[rows, columns], grid.acts[grid.n_excerpt_contexts, columns], grid.acts[rows, -1]


def error_of_the_best_hypothesis(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: commits to one hypothesis instead of averaging over what it still believes."""
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    best = lesson["hypothesis_weights"](predictions, observed, sigma).argmax()
    return float(((test_predictions[best] - test_fired) ** 2).mean())


def error_with_a_fixed_sigma(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: ignores the `sigma` it was given."""
    return lesson["held_out_error"](predictions, fired, calls, test_predictions, test_fired, 0.1)


def error_counting_repeats(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: a repeated call is counted as a second observation."""
    cells = [0, *calls]
    miss = ((predictions[:, cells] - np.array([1.0] + [fired[cell] for cell in cells[1:]])) ** 2).sum(1)
    weights = np.exp(-(miss - miss.min()) / (2 * sigma**2))
    return float(((weights / weights.sum() @ test_predictions - test_fired) ** 2).mean())


def error_without_the_first_excerpt(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: forgets that everyone knows cell 0."""
    observed = {cell: fired[cell] for cell in calls}
    return float(((lesson["hypothesis_weights"](predictions, observed, sigma) @ test_predictions - test_fired) ** 2).mean())


def error_of_the_absolute_kind(predictions, fired, calls, test_predictions, test_fired, sigma):
    observed = {0: 1.0, **{cell: fired[cell] for cell in calls}}
    return float(np.abs(lesson["hypothesis_weights"](predictions, observed, sigma) @ test_predictions - test_fired).mean())


def repair_with(blocks=True, start=(0,), lists_letters=True, lists_open=True, keeps_message=True, remembers_refusals=False, shared=None):
    """`repair_tool` with one deliberate mistake."""

    def repair_tool(tool, n_contexts, n_words):
        letters = ", ".join("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[:n_contexts])
        answered = set(start) if shared is None else shared

        def repaired(action):
            try:
                row = tool(action)
            except ValueError as exc:
                message = str(exc) if keeps_message else "invalid call"
                raise ValueError(message + (f"; the contexts are {letters}" if lists_letters else "")) from None
            cell = row["cell"]
            if blocks and cell in answered:
                first = cell - cell % n_words
                still_open = ", ".join(str(c - first + 1) for c in range(first, first + n_words) if c not in answered)
                if remembers_refusals:
                    answered.update(range(first, first + n_words))
                raise ValueError("you already know this answer" + (f"; still open in this context: {still_open}" if lists_open else ""))
            answered.add(cell)
            return row

        return repaired

    return repair_tool


def repair_that_repeats(*args):
    return repair_with(blocks=False)(*args)


def repair_forgetting_the_first_excerpt(*args):
    return repair_with(start=())(*args)


def repair_without_letters(*args):
    return repair_with(lists_letters=False)(*args)


def repair_without_open_words(*args):
    return repair_with(lists_open=False)(*args)


def repair_hiding_the_reason(*args):
    return repair_with(keeps_message=False)(*args)


def repair_blocking_too_much(*args):
    return repair_with(remembers_refusals=True)(*args)


SHARED_MEMORY = {0}


def repair_sharing_one_memory(*args):
    """Wrong: what one latent has answered is refused for the next latent."""
    return repair_with(shared=SHARED_MEMORY)(*args)


def messages_hiding_zeros(evidence):
    """Wrong: only the sentences that fired, which is passive evidence again."""
    return lesson["explanation_messages"]([(s, a) for s, a in evidence if a > 0])


def messages_without_activations(evidence):
    return [{"role": "user", "content": "Explain what the feature responds to, in one phrase. " * 4 + "\n".join(s for s, _ in evidence)}]


def messages_with_raw_rows(brief, history):
    """Wrong: Python dictionaries instead of `format_record`, with the agent's old replies in them."""
    chat = lesson["build_agent_messages"](brief, [])
    rows = "\n".join(f"{i + 1}. {row}" for i, row in enumerate(history)) or "No experiments yet."
    return [chat[0], {"role": "user", "content": f"{brief}\n\nExperiments so far:\n{rows}\n\n{lesson['NEXT_REQUEST']}"}]


def messages_without_the_role(brief, history):
    return [{"role": "system", "content": ""}, lesson["build_agent_messages"](brief, history)[1]]


def messages_silent_about_zero(evidence):
    """Wrong: the reader is never told what a 0 means."""
    return [{"role": "user", "content": "Explain what the feature responds to, in one phrase. The activation runs from 0 to 10. " * 2 + "\n".join(f"{s} -> {a:.1f}" for s, a in evidence)}]


def repair_remembering_one_cell(tool, n_contexts, n_words):
    """Wrong: only the experiment that was answered last is refused."""
    letters, last = ", ".join(utils.CONTEXT_NAMES[:n_contexts]), [0]

    def repaired(action):
        try:
            row = tool(action)
        except ValueError as exc:
            raise ValueError(f"{exc}; contexts: {letters}") from None
        if row["cell"] in (0, last[0]):
            still_open = [str(k + 1) for k in range(n_words) if row["cell"] // n_words * n_words + k != row["cell"]]
            raise ValueError(f"already run; open words: {', '.join(still_open)}; contexts: {letters}")
        last[0] = row["cell"]
        return row

    return repaired


def repair_that_lists_all_words_too(tool, n_contexts, n_words):
    """Correct, and more talkative: a refusal names the open words and then all words."""
    letters, answered = ", ".join(utils.CONTEXT_NAMES[:n_contexts]), {0}

    def repaired(action):
        try:
            row = tool(action)
        except ValueError as exc:
            raise ValueError(f"{exc}. Contexts: {letters}") from None
        context, word = divmod(row["cell"], n_words)
        if row["cell"] in answered:
            still_open = ", ".join(str(k + 1) for k in range(n_words) if context * n_words + k not in answered)
            raise ValueError(f"you already ran word {word + 1} here. Still open: {still_open}. All words: {', '.join(str(k + 1) for k in range(n_words))}")
        answered.add(row["cell"])
        return row

    return repaired


def messages_with_two_lists(evidence):
    """Wrong: the sentences first and all the numbers after them."""
    sentences, activations = zip(*evidence)
    return [{"role": "user", "content": "Explain what the feature responds to, in one phrase. " * 4 + "\n".join([*sentences, *[f"{a:.1f}" for a in activations]])}]


def messages_with_whole_numbers(evidence):
    return [{"role": "user", "content": "Explain what the feature responds to, in one phrase. " * 4 + "\n".join(f"{s} -> {a:.0f}" for s, a in evidence)}]


def views_from_the_diagonal(grid):
    """Wrong: excerpt k is not always in column k, and a grid can have fewer columns than excerpts."""
    return np.diag(grid.acts[: grid.n_excerpt_contexts]), *lesson["one_edit_views"](grid)[1:]


def parse_text_only(reply):
    """Wrong: drops the context and the word of an edit."""
    action = lesson["parse_action"](reply)
    return {key: action[key] for key in ("tool", "text") if key in action}


def weights_from_absolute_errors(predictions, observed, sigma):
    errors = sum((np.abs(predictions[:, p] - y) for p, y in observed.items()), np.zeros(len(predictions)))
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))
    return weights / weights.sum()


def disagreement_for_yes_or_no_only(predictions, weights):
    mean = weights @ predictions
    return mean * (1 - mean)


def error_reading_cell_0(predictions, fired, calls, test_predictions, test_fired, sigma):
    return float((((lesson["hypothesis_weights"](predictions, {c: fired[c] for c in [0, *calls]}, sigma) @ test_predictions) - test_fired) ** 2).mean())


def blind_but_told(probe, test):
    """The leak that the exercise removes: the test grid says which of its words and contexts come from excerpts."""
    return lesson["edit_predictions"](len(test.contexts), len(test.words), test.n_excerpt_contexts, test.n_excerpt_words)


def blind_with_the_unrelated_ones(probe, test):
    """Wrong: " table" is in the probe grid, but it isn't an excerpt word."""
    whole = SimpleNamespace(contexts=probe.contexts, words=probe.words, n_excerpt_contexts=len(probe.contexts), n_excerpt_words=len(probe.words))
    return lesson["blind_predictions"](whole, test)


def blind_word_by_word(probe, test):
    """Wrong: the cells are numbered column by column."""
    shape = (9, len(test.contexts), len(test.words))
    return lesson["blind_predictions"](probe, test).reshape(shape).swapaxes(1, 2).reshape(9, -1)


def comparison_with(control=None, cells=None, runs=None, order=None, reads=None, pooled=False):
    """`run_comparison`, written another way, with room for one mistake."""

    def error(grid, calls, table):
        chosen = list(range(grid.test.acts.size)) if cells == "all" else grid.test_cells
        fired = {None: lesson["fires"](grid.probe.acts), "activations": grid.probe.acts.ravel() / 10, "test": lesson["fires"](grid.test.acts)}[reads]
        observed = {0: 1.0} | {cell: fired[cell] for cell in calls}
        belief = lesson["hypothesis_weights"](lesson["grid_table"](grid.probe), observed, 0.7) @ table(grid.probe, grid.test)
        return (belief - lesson["fires"](grid.test.acts))[chosen] ** 2

    def run_comparison(grids, sources):
        average = lambda squares: float(np.concatenate(squares).mean() if pooled else np.mean([s.mean() for s in squares]))  # noqa: E731
        results = {}
        for name, all_runs in sources.items():
            used = all_runs[:1] if runs == "first" else all_runs
            tables = [lesson["predict_test"], lesson["blind_predictions"]][:: -1 if order == "swapped" else 1]
            results[name] = [average([error(g, calls, table) for run in used for g, calls in zip(grids, run)]) for table in tables]
        truths = [lesson["fires"](g.test.acts)[g.test_cells] for g in grids]
        guesses = {None: [np.concatenate(truths).mean()] * len(grids), "half": [0.5] * len(grids), "per latent": [truth.mean() for truth in truths], "never": [0.0] * len(grids)}
        results[lesson["CONTROL"]] = [average([(truth - guess) ** 2 for truth, guess in zip(truths, guesses[control])])] * 2
        return results

    return run_comparison


COMPARISONS = {
    "control that guesses 0.5": dict(control="half"),
    "control that knows each latent": dict(control="per latent"),
    "control that never fires": dict(control="never"),
    "cells that are also in the probe grid": dict(cells="all"),
    "only the first draw": dict(runs="first"),
    "told and blind swapped": dict(order="swapped"),
    "activations as responses": dict(reads="activations"),
    "answers from the test grid": dict(reads="test"),
    "every sentence counts the same": dict(pooled=True),
}


def test_another_way_to_write_the_comparison_passes():
    lesson_tests.test_run_comparison(comparison_with())


@pytest.mark.parametrize("mistake", COMPARISONS)
def test_a_comparison_with_one_mistake_fails(mistake):
    with pytest.raises(AssertionError):
        lesson_tests.test_run_comparison(comparison_with(**COMPARISONS[mistake]))


def test_the_labels_of_an_agents_calls():
    edit = lambda context, word: dict(reply="", action={"tool": "activation", "context": context, "word": word}, activation=0.0)  # noqa: E731
    history = [edit("C", "2"), edit("C", "3"), dict(reply="", error="no JSON"), edit(" c", "2"), edit("A", "1"), edit("B", "2")]
    known = ({"tool": "activation", "context": "A", "word": "1"},)
    assert lesson["label_calls"](history, known) == ["new", "new", "rejected", "repeated", "repeated", "new"]
    assert lesson["label_calls"](history)[4] == "new", "without `known`, A1 is new"


def check_choose_probe(choose_probe):
    SMALL = lesson_tests.SMALL
    equal = np.array([0.25] * 4)
    assert choose_probe(SMALL, equal, {}) == 1, "take the first of two equally good probes"
    assert choose_probe(SMALL, equal, {1: 1.0}) == 2, "never repeat an observed probe"
    assert choose_probe(SMALL, equal, {1: 1.0, 2: 0.0}) is None, "probes 0 and 3 can't separate anything"
    assert choose_probe(SMALL, np.array([1.0, 0, 0, 0]), {}) is None, "one hypothesis can't disagree with itself"
    assert choose_probe(SMALL, equal, {p: 0.0 for p in range(4)}) is None, "nothing left to run"
    skewed = np.array([[0.0, 5.0], [10.0, 4.0]])
    assert choose_probe(skewed, np.array([0.5, 0.5]), {}) == 0, "largest disagreement, not largest predicted activation"
    # Hypotheses 0-2 fire on probe 0 and hypotheses 3-5 on probe 1, so the two probes are tied whatever the weights are.
    halves = np.repeat(np.eye(2), 3, axis=0)
    for weights in np.random.default_rng(0).dirichlet(np.ones(6), 200):
        assert choose_probe(halves, weights, {}) == 0, "these two probes are tied and differ only by rounding: take the first one within 1e-9 of the largest"


def test_the_choice_of_the_next_probe():
    """`choose_probe` is given: check it, a second way of writing it, and that the check can fail."""
    check_choose_probe(lesson["choose_probe"])
    check_choose_probe(probe_by_a_loop)
    for wrong in (most_active_probe, repeating_probe, always_some_probe, probe_picked_by_rounding):
        with pytest.raises((AssertionError, ValueError, IndexError)):
            check_choose_probe(wrong)


def test_the_nine_rules_as_a_table():
    """`edit_predictions` is given: check it by hand and against a second way of writing it."""
    table = lesson["edit_predictions"]
    got = np.asarray(table(3, 4, 2, 3), dtype=float)
    assert got.shape == (9, 12), "nine explanations, one column per cell"
    # By hand, for 3 contexts (2 from excerpts) and 4 words (3 from excerpts); one string per context
    expected = {
        0: "1000 0000 0000",  # this word, this context
        1: "1000 1000 0000",  # this word, excerpt contexts
        2: "1000 1000 1000",  # this word, any context
        3: "1110 0000 0000",  # excerpt words, this context
        4: "1110 1110 0000",
        5: "1110 1110 1110",
        6: "1111 0000 0000",
        7: "1111 1111 0000",
        8: "1111 1111 1111",
    }
    for row, text in expected.items():
        want = [int(x) for x in text.replace(" ", "")]
        np.testing.assert_array_equal(got[row], want, err_msg=f"explanation {row}: contexts are rows and words are columns, numbered row by row")
    # 4 contexts (2 from excerpts) and 5 words (3 from excerpts), so two of each are unrelated
    got = np.asarray(table(4, 5, 2, 3), dtype=float)
    for row, text in {0: "10000 00000 00000 00000", 4: "11100 11100 00000 00000", 5: "11100 11100 11100 11100", 7: "11111 11111 00000 00000"}.items():
        want = [int(x) for x in text.replace(" ", "")]
        np.testing.assert_array_equal(got[row], want, err_msg=f"explanation {row}: a grid can have several unrelated words and contexts")
    np.testing.assert_array_equal(table(8, 9, 7, 6), edits_as_outer_products(8, 9, 7, 6))


def test_the_bootstrap_is_paired():
    rng = np.random.default_rng(1)
    difficulty = rng.normal(0, 5, 200)  # latents differ a lot, the two sources by about 0.3 on every one of them
    a = difficulty + 0.3 + rng.normal(0, 0.1, 200)
    mean, low, high = utils.paired_bootstrap(a, difficulty)
    assert low < mean < high
    np.testing.assert_allclose(high - low, 2 * 1.96 * (a - difficulty).std() / 200**0.5, rtol=0.08)


WRONG = [
    ("blind_predictions", blind_but_told),
    ("blind_predictions", blind_with_the_unrelated_ones),
    ("blind_predictions", blind_word_by_word),
    ("one_edit_views", views_from_the_diagonal),
    ("parse_action", parse_text_only),
    ("hypothesis_weights", weights_from_absolute_errors),
    ("probe_disagreement", disagreement_for_yes_or_no_only),
    ("held_out_error", error_reading_cell_0),
    ("hypothesis_weights", weights_that_underflow),
    ("hypothesis_weights", weights_from_the_mean_error),
    ("probe_disagreement", disagreement_across_probes),
    ("probe_disagreement", unweighted_disagreement),
    ("run_controller", controller_blaming_the_question),
    ("run_controller", controller_changing_its_input),
    ("run_controller", controller_ignoring_the_policy),
    ("run_controller", controller_with_frozen_weights),
    ("run_controller", controller_satisfied_with_a_favourite),
    ("run_controller", controller_checking_the_budget_first),
    ("run_controller", controller_satisfied_at_80_percent),
    ("run_llm_agents", agents_with_a_one_row_memory),
    ("parse_action", parse_first_line),
    ("parse_action", parse_anywhere),
    ("parse_action", parse_with_set_lookup),
    ("build_agent_messages", messages_hiding_rejections),
    ("build_agent_messages", messages_without_history),
    ("build_agent_messages", messages_with_raw_rows),
    ("build_agent_messages", messages_without_the_role),
    ("explanation_messages", messages_with_two_lists),
    ("explanation_messages", messages_silent_about_zero),
    ("repair_tool", repair_remembering_one_cell),
    ("explanation_messages", messages_with_whole_numbers),
    ("run_llm_agents", agents_retrying_for_free),
    ("run_llm_agents", agents_sharing_one_history),
    ("run_llm_agents", agents_dropping_tool_metadata),
    ("run_llm_agents", agents_hiding_bugs),
    ("one_edit_views", views_from_the_first_columns),
    ("one_edit_views", views_with_the_edits_swapped),
    ("one_edit_views", views_from_the_last_unrelated_word),
    ("held_out_error", error_of_the_best_hypothesis),
    ("held_out_error", error_with_a_fixed_sigma),
    ("held_out_error", error_counting_repeats),
    ("held_out_error", error_without_the_first_excerpt),
    ("held_out_error", error_of_the_absolute_kind),
    ("repair_tool", repair_that_repeats),
    ("repair_tool", repair_forgetting_the_first_excerpt),
    ("repair_tool", repair_without_letters),
    ("repair_tool", repair_without_open_words),
    ("repair_tool", repair_hiding_the_reason),
    ("repair_tool", repair_blocking_too_much),
    ("repair_tool", repair_sharing_one_memory),
    ("explanation_messages", messages_hiding_zeros),
    ("explanation_messages", messages_without_activations),
]


@pytest.mark.parametrize("name,wrong", WRONG, ids=[f"{n}-{w.__name__}" for n, w in WRONG])
def test_wrong_variant_fails_the_lesson_test(name, wrong):
    with pytest.raises((AssertionError, TypeError, IndexError)):
        getattr(lesson_tests, "test_" + name)(wrong)


def views_one_excerpt_at_a_time(grid):
    n = len(grid.acts[0])
    places = [(cell // n, cell % n) for cell in grid.excerpt_cells]
    own, word, context = zip(*[(grid.acts[r][c], grid.acts[grid.n_excerpt_contexts][c], grid.acts[r][grid.n_excerpt_words]) for r, c in places])
    return np.array(own), np.array(word), np.array(context)


def weights_by_softmax(predictions, observed, sigma):
    errors = t.zeros(len(predictions), dtype=t.float64)
    for probe, activation in observed.items():
        errors += t.tensor(predictions[:, probe] - activation) ** 2
    return (-errors / (2 * sigma**2)).softmax(0).numpy()


def probe_by_a_loop(predictions, weights, observed):
    best, best_score = None, 1e-9
    for probe, score in enumerate(lesson["probe_disagreement"](predictions, weights)):
        if probe not in observed and score > best_score + (1e-9 if best is not None else 0):
            best, best_score = probe, score
    return best


def edits_as_outer_products(n_contexts, n_words, n_excerpt_contexts, n_excerpt_words):
    first = lambda k, n: (np.arange(n) < k).astype(float)  # noqa: E731
    words = [first(k, n_words) for k in (1, n_excerpt_words, n_words)]
    contexts = [first(k, n_contexts) for k in (1, n_excerpt_contexts, n_contexts)]
    return np.stack([np.outer(c, w).ravel() for w in words for c in contexts])


def parse_from_the_end(reply):
    for line in reversed(reply.split("\n")):
        if line.strip()[:1] == "{":
            action = json.loads(line)
            if action.get("tool") != "activation" or any(type(value) is not str for value in action.values()):
                raise ValueError("bad arguments")
            return action
    raise ValueError("no call")


def messages_by_appending(brief, history):
    lines = [brief, "", "Experiments so far:"]
    for i, row in enumerate(history, 1):
        lines.append(f"({i}) " + lesson["format_record"](row))
    if not history:
        lines.append("No experiments yet.")
    return [dict(role="system", content=lesson["AGENT_SYSTEM"]), dict(role="user", content="\n".join([*lines, "", lesson["NEXT_REQUEST"]]))]


def agents_by_index(propose, briefs, tools, budget):
    histories = [list() for _ in range(len(briefs))]
    for _ in range(budget):
        replies = list(propose([lesson["build_agent_messages"](briefs[u], histories[u]) for u in range(len(briefs))]))
        for u, reply in enumerate(replies):
            row = {"reply": reply}
            try:
                row |= tools[u](lesson["parse_action"](reply))
            except ValueError as problem:
                row["error"] = str(problem)
            histories[u] = histories[u] + [row]
    return histories


def error_one_sentence_at_a_time(predictions, fired, calls, test_predictions, test_fired, sigma):
    observed = {cell: fired[cell] for cell in calls} | {0: 1.0}
    weights = lesson["hypothesis_weights"](predictions, observed, sigma)
    return sum((sum(w * p for w, p in zip(weights, column)) - y) ** 2 for column, y in zip(test_predictions.T, test_fired)) / len(test_fired)


def blind_by_broadcasting(probe, test):
    def rows(items, known, k):
        return np.array([[x == known[0] for x in items], [x in set(known[:k]) for x in items], [True] * len(items)], dtype=float)

    words, contexts = rows(test.words, probe.words, probe.n_excerpt_words), rows(test.contexts, probe.contexts, probe.n_excerpt_contexts)
    return np.einsum("aw,bc->abcw", words, contexts).reshape(9, -1)


def explanation_without_examples(evidence):
    table = "\n".join(f"{activation:.1f} | {sentence}" for sentence, activation in evidence)
    return [dict(role="user", content="A feature of a language model fired this strongly (0 = not at all, 10 = most) on the last word of each text. Name what it responds to, in one phrase.\n" + table)]


ANOTHER_WAY = {
    "one_edit_views": views_one_excerpt_at_a_time,
    "hypothesis_weights": weights_by_softmax,
    "parse_action": parse_from_the_end,
    "build_agent_messages": messages_by_appending,
    "run_llm_agents": agents_by_index,
    "held_out_error": error_one_sentence_at_a_time,
    "blind_predictions": blind_by_broadcasting,
    "explanation_messages": explanation_without_examples,
    "repair_tool": repair_that_lists_all_words_too,
}


@pytest.mark.parametrize("name", ANOTHER_WAY)
def test_a_correct_solution_written_another_way_passes(name):
    getattr(lesson_tests, "test_" + name)(ANOTHER_WAY[name])


def test_the_repair_with_no_mistake_passes():
    """The mistakes above are what the lesson's test rejects, not the way `repair_with` is written."""
    lesson_tests.test_repair_tool(repair_with())


def test_controller_with_no_mistake_passes():
    lesson_tests.test_run_controller(controller_with())


# ---------------------------------------------------------------------------------------------------------------
# Correct solutions that round differently must run the same experiments and get the same quiz answers
# ---------------------------------------------------------------------------------------------------------------

VARIANCES = {
    "mean of squared deviations": lambda p, w: w @ (p - w @ p) ** 2,
    "E[x^2] - E[x]^2": lambda p, w: w @ p**2 - (w @ p) ** 2,
    "summed from the last hypothesis": lambda p, w: (w[::-1, None] * (p[::-1] - (w[::-1, None] * p[::-1]).sum(0)) ** 2).sum(0),
    "np.average": lambda p, w: np.average((p - np.average(p, axis=0, weights=w)) ** 2, axis=0, weights=w),
    "pairs of hypotheses": lambda p, w: 0.5 * np.einsum("i,j,ijp->p", w, w, (p[:, None] - p[None]) ** 2),
}


def planted():
    ns = lesson
    sets = [(c, s) for c in ns["COLOR_SETS"].values() for s in ns["SHAPE_SETS"].values()]
    return np.array([[float(c in colors and s in shapes) for c, s in ns["PROBES"]] for colors, shapes in sets])


@pytest.mark.parametrize("variance", VARIANCES)
def test_equivalent_solutions_run_the_same_experiments(variance, monkeypatch):
    table, red_circle = planted(), lesson["RED_CIRCLE"]
    expected = [lesson["run_controller"](table, lambda p, h=h: table[h, p], {red_circle: 1.0}, 6)["order"] for h in range(9)]
    monkeypatch.setitem(lesson, "probe_disagreement", VARIANCES[variance])
    lesson_tests.test_probe_disagreement(lesson["probe_disagreement"])
    check_choose_probe(lesson["choose_probe"])
    assert [lesson["run_controller"](table, lambda p, h=h: table[h, p], {red_circle: 1.0}, 6)["order"] for h in range(9)] == expected


def numbers_of_experiments(table, unit, observed, better=1e-9):
    """How many experiments a controller needs to identify `unit`, over every way of breaking its ties."""
    weights = lesson["hypothesis_weights"](table, observed, 0.1)
    if weights.max() > 0.99:
        return {0}
    scores = lesson["probe_disagreement"](table, weights)
    scores[list(observed)] = -1
    best = np.flatnonzero(scores >= scores.max() - better)
    return {1 + n for p in best for n in numbers_of_experiments(table, unit, {**observed, int(p): table[unit, p]})}


def test_quiz_keys_do_not_depend_on_ties():
    table, probes = planted(), lesson["PROBES"]
    red_star = probes.index(("red", "star"))
    assert numbers_of_experiments(table, 5, {red_star: 1.0}) == {2}, "Q1: `warm thing` takes 2 experiments however ties are broken"

    def works(batch):
        return len({tuple(row) for row in table[:, batch]}) == 9

    others = [p for p in range(25) if p != lesson["RED_CIRCLE"]]
    assert not any(works(batch) for size in (1, 2, 3) for batch in itertools.combinations(others, size)), "Q2: three objects are never enough"
    good = [batch for batch in itertools.combinations(others, 4) if works(batch)]
    assert len(good) == 9 and not any(probes.index(("orange", "octagon")) in batch for batch in good)
    first_map = lesson["probe_disagreement"](table, lesson["hypothesis_weights"](table, {lesson["RED_CIRCLE"]: 1.0}, 0.1))
    assert int(first_map.argmax()) == probes.index(("orange", "octagon")), "the best single experiment is in none of the good batches"



# ---------------------------------------------------------------------------------------------------------------
# Regressions for the tools in utils.py
# ---------------------------------------------------------------------------------------------------------------



def test_a_choice_is_the_whole_reply_not_a_substring():
    options = ["red circle", "red thing", "any thing"]
    assert utils.read_choice("  **Red circle**. ", options) == "red circle"
    for reply in ("not red circle", "red circle or red thing", "It is a red circle", ""):
        assert utils.read_choice(reply, options) is None, reply


def test_planted_tool_refuses_bad_arguments_with_value_errors():
    tool = utils.planted_tool([("red", "circle"), ("blue", "star")], np.array([1.0, 0.0]))
    assert tool({"tool": "activation", "color": "Blue ", "shape": "star"})["activation"] == 0
    for action in (
        {"tool": "activation", "color": ["red"], "shape": "circle"},
        {"tool": "activation", "color": "red"},
        {"tool": "activation", "color": "red", "shape": "circle", "path": "x"},
        {"tool": "activation", "color": "red", "shape": "round shape"},
    ):
        with pytest.raises(ValueError):
            tool(action)


def test_grid_tool_reads_the_right_cell_and_refuses_the_rest():
    acts = np.arange(6.0).reshape(2, 3)
    tool = utils.grid_tool(None, acts)
    assert tool({"tool": "activation", "context": "b", "word": " 2"}) == {"action": {"tool": "activation", "context": "b", "word": " 2"}, "activation": 4.0, "cell": 4}
    for context, word in (("C", "1"), ("A", "4"), ("A", "0"), ("AB", "1"), ("", "1"), ("A", "1.0")):
        with pytest.raises(ValueError):
            tool({"tool": "activation", "context": context, "word": word})


def test_another_menu_order_changes_the_letters_and_not_the_cells():
    acts = np.arange(8.0).reshape(4, 2)
    grid = utils.Grid(["first", "second", "third", "unrelated"], ["w", "v"], [], [], acts, 3, 1, [0])
    order = utils.unrelated_context_first(grid)
    assert order == [0, 3, 1, 2]
    brief, tool = utils.menu(grid, order)
    assert brief.index("'first'") < brief.index("'unrelated'") < brief.index("'second'") < brief.index("'third'")
    call = lambda context, word: tool({"tool": "activation", "context": context, "word": word})  # noqa: E731
    for row, letter in zip(order, "ABCD"):
        for column in range(2):
            out = call(letter, str(column + 1))
            assert out["cell"] == row * 2 + column and out["activation"] == acts[row, column]
    plain, _ = utils.menu(grid)
    assert plain == utils.grid_brief(grid), "without an order, the menu is the one the first agent read"
    brief, tool = utils.menu(grid, reverse_letters=True)
    assert [line[0] for line in brief.splitlines() if line[1:4] == ": '"][:4] == list("DCBA") and "D: 'first'" in brief and "A: 'unrelated'" in brief
    assert "already seen: context D, word 1" in brief
    for row, letter in enumerate("DCBA"):
        out = tool({"tool": "activation", "context": f" {letter.lower()}", "word": "2"})
        assert out["cell"] == row * 2 + 1 and out["action"]["context"] == f" {letter.lower()}", "the letter that the agent wrote stays in the trace"
    for wrong in ("AB", "", "E", "HE WROTE"):
        with pytest.raises(ValueError, match="there is no context"):
            tool({"tool": "activation", "context": wrong, "word": "1"})
    for bad in ([1, 0, 2, 3], [0, 1, 2], [0, 1, 1, 2]):
        with pytest.raises(ValueError):
            utils.menu(grid, bad)


def test_the_second_repair_moves_the_agent_on():
    grid = utils.Grid(["a", "b", "c"], ["w", "v", "u"], [], [], np.arange(9.0).reshape(3, 3), 2, 2, [0, 4])
    tool = utils.limit_per_context(lesson["repair_tool"])(utils.grid_tool(grid, grid.acts), 3, 3)
    call = lambda context, word: tool({"tool": "activation", "context": context, "word": word})["cell"]  # noqa: E731

    def refusal(context, word):
        with pytest.raises(ValueError) as error:
            call(context, word)
        return str(error.value)

    assert call("C", "1") == 6 and call("C", "2") == 7
    assert refusal("C", "3").endswith("not tried yet: A, B"), "two experiments in C are enough: name the contexts without any"
    assert "already" in refusal("A", "1"), "the first repair still works"
    assert call("b", "1") == 3
    assert refusal("c", "3").endswith("not tried yet: A")
    assert "there is no context" in refusal("HE WROTE", "1"), "a call that names no context is refused by the tool, not by a KeyError"
    assert call("A", "2") == 1 and call("A", "3") == 2
    assert refusal("A", "2").endswith("still allowed: B"), "every context has been tried: name those with fewer than two experiments"


def small_grid(token_ids, acts):
    n = acts.shape[1]
    return utils.Grid(["c"] * len(acts), ["w"] * n, [], token_ids, acts, 1, 1, [0])


def test_no_test_sentence_is_also_a_probe_sentence():
    probe = small_grid([(1, 2), (1, 3), (4, 2), (4, 3)], np.zeros((2, 2)))
    test = small_grid([(1, 2), (1, 5), (4, 3), (6, 5)], np.zeros((2, 2)))
    assert utils.EditGrids(7, probe, test).test_cells == [1, 3], "cells 0 and 2 are in both grids"


class OneLatentModel:
    """Residual stream = the token id, so the latent's activation on token i is i."""

    def to_tokens(self, text, truncate=True):
        return t.tensor([[0] + [ord(c) - 96 for c in text]])

    def to_string(self, token):
        return chr(int(token) + 96)

    def run_with_cache(self, toks, names_filter, stop_at_layer):
        return None, {names_filter: toks[..., None].float()}


class OneLatentSAE:
    class cfg:
        class metadata:
            hook_name = "blocks.0.hook_resid_pre"

    b_dec, W_enc, b_enc = t.zeros(1), t.ones(1, 1), t.zeros(1)


def test_text_activations_stay_between_0_and_10():
    world = utils.TextWorld(OneLatentModel(), OneLatentSAE(), 0, scale=4.0)
    assert world.tool({"tool": "activation", "text": "ab"})["activation"] == 5.0
    out = world.tool({"tool": "activation", "text": "az"})  # 26 / 4 of the largest activation in the sample
    assert out["activation"] == 10.0 and out["token"] == "z"


def test_a_latent_that_never_fires_is_refused_instead_of_dividing_by_zero():
    with pytest.raises(ValueError, match="never fires"):
        utils.TextWorld(OneLatentModel(), OneLatentSAE(), 7, scale=0.0)


class CharacterTokenizer:
    """One token per character, enough for the simulator's prompt."""

    name_or_path, pad_token_id, padding_side = "characters", 0, "left"

    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) % 250 + 1 for c in text])

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"[{m['role']}]{m['content']}" for m in messages)

    def convert_tokens_to_ids(self, token):
        return ord(token) % 250 + 1


def test_the_faster_simulator_gives_the_numbers_of_the_7_2_simulator(monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("transformer_lens")
    monkeypatch.syspath_prepend(str(ROOT / CHAPTER / "exercises"))
    import part2_feature_verbalizers.solutions as verbalizers

    t.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=256, hidden_size=32, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, head_dim=16, initializer_range=0.3
    )
    llm = transformers.Qwen3ForCausalLM(config).eval()
    requests = [(text, list(tokens)) for text in ("a", "words after bar", "any US state") for tokens in ("abc", "He wrote the word", "x\ny")]
    slow = verbalizers.simulate_activations(CharacterTokenizer(), llm, requests, batch_size=2)
    fast = utils.simulate_activations(CharacterTokenizer(), llm, requests, batch_size=4)
    assert t.cat(slow).std() > 0.01
    for a, b, (_, tokens) in zip(slow, fast, requests):
        assert len(b) == len(tokens)
        t.testing.assert_close(a, b, atol=1e-4, rtol=0)


def test_the_quiz_has_no_cheap_answer_pattern():
    """The middle letter for everything, or the interval that contains the obvious number, must not earn much more than a third."""
    keys = dict(Q1=("c", 1), Q2=("a", 2), Q3=("b", 2), Q4=("e", 3), Q5=("d", 3))
    source = (ROOT / "infrastructure/chapters/chapter7_activation_to_language/master_7_6.py").read_text()
    for question, (letter, points) in keys.items():
        assert f'"{question}": Interval("{letter}", points={points})' in source
    edges = {name: [float(x) for x in values.split(",")] for name, values in re.findall(r'"(Q\d)": \[([^\]]+)\]', re.search(r"QUIZ_EDGES = (\{.*\})", source).group(1))}
    letter_of = lambda question, value: "abcde"[sum(value >= edge for edge in edges[question])]  # noqa: E731
    total = sum(points for _, points in keys.values())
    patterns = {letter: dict.fromkeys(keys, letter) for letter in "abcde"}
    patterns["the middle, and 50% for a percentage"] = dict(Q1="c", Q2="c", Q3=letter_of("Q3", 0.5), Q4="c", Q5=letter_of("Q5", 0.5))
    patterns["whatever the lesson said last"] = dict(Q1="d", Q2="a", Q3=letter_of("Q3", 0.28), Q4=letter_of("Q4", 0.246), Q5=letter_of("Q5", 0.40))
    for name, answers in patterns.items():
        assert sum(points for question, (letter, points) in keys.items() if answers[question] == letter) <= 0.35 * total, name
