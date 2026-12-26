"""7.6 Automated Interpretability Agents: CPU oracles for the lesson's methods, deliberately wrong variants that its
tests must reject, and regressions for the tools. No model loads."""

from __future__ import annotations

import ast
import importlib.util
import json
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


def labels_comparing_neighbours(history, known=()):
    """Wrong: only notices a repeat of the call just before."""
    labels, last = [], None
    for row in history:
        action = row.get("action")
        labels.append("rejected" if "error" in row else "repeated" if action == last else "new")
        last = action
    return labels


def labels_ignoring_known(history, known=()):
    return lesson["label_calls"](history)


def edits_with_rows_and_columns_swapped(n_contexts, n_words, n_excerpt_contexts, n_excerpt_words):
    table = lesson["edit_predictions"](n_words, n_contexts, n_excerpt_words, n_excerpt_contexts)
    return table.reshape(9, n_words, n_contexts).transpose(0, 2, 1).reshape(9, -1)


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


def unpaired_bootstrap(a, b, n_boot=10_000, seed=0):
    """Wrong: resamples the two sources separately."""
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(a), (2, n_boot, len(a)))
    low, high = np.quantile(a[picks[0]].mean(1) - b[picks[1]].mean(1), [0.025, 0.975])
    return float((a - b).mean()), float(low), float(high)


def spread_over_latents(a, b, n_boot=10_000, seed=0):
    """Wrong: quantiles of the differences themselves, not of their mean."""
    low, high = np.quantile(a - b, [0.025, 0.975])
    return float((a - b).mean()), float(low), float(high)


def ninety_percent_interval(a, b, n_boot=10_000, seed=0):
    """Wrong: the 5% and 95% quantiles."""
    difference = a - b
    picks = np.random.default_rng(seed).integers(0, len(a), (n_boot, len(a)))
    low, high = np.quantile(difference[picks].mean(1), [0.05, 0.95])
    return float(difference.mean()), float(low), float(high)


def normal_interval(a, b, n_boot=10_000, seed=0):
    """Wrong here: a symmetric interval, not the quantiles of the resamples."""
    difference = a - b
    half = 1.96 * difference.std(ddof=1) / len(a) ** 0.5
    return float(difference.mean()), float(difference.mean() - half), float(difference.mean() + half)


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


def views_from_the_diagonal(grid):
    """Wrong: excerpt k is not always in column k, and a grid can have fewer columns than excerpts."""
    return np.diag(grid.acts[: grid.n_excerpt_contexts]), *lesson["one_edit_views"](grid)[1:]


def edits_with_one_unrelated_word(n_contexts, n_words, n_excerpt_contexts, n_excerpt_words):
    return lesson["edit_predictions"](n_contexts, n_words, n_excerpt_contexts, n_words - 1)


def edits_with_one_unrelated_context(n_contexts, n_words, n_excerpt_contexts, n_excerpt_words):
    return lesson["edit_predictions"](n_contexts, n_words, n_contexts - 1, n_excerpt_words)


def parse_text_only(reply):
    """Wrong: drops the context and the word of an edit."""
    action = lesson["parse_action"](reply)
    return {key: action[key] for key in ("tool", "text") if key in action}


def labels_comparing_text_only(history, known=()):
    """Wrong: all edits look the same, since none of them has a "text"."""
    text_only = lambda action: {"text": action.get("text", "")}  # noqa: E731
    return lesson["label_calls"]([row if "error" in row else {**row, "action": text_only(row["action"])} for row in history], tuple(map(text_only, known)))


def weights_from_absolute_errors(predictions, observed, sigma):
    errors = sum((np.abs(predictions[:, p] - y) for p, y in observed.items()), np.zeros(len(predictions)))
    weights = np.exp(-(errors - errors.min()) / (2 * sigma**2))
    return weights / weights.sum()


def disagreement_for_yes_or_no_only(predictions, weights):
    mean = weights @ predictions
    return mean * (1 - mean)


def error_reading_cell_0(predictions, fired, calls, test_predictions, test_fired, sigma):
    return float((((lesson["hypothesis_weights"](predictions, {c: fired[c] for c in [0, *calls]}, sigma) @ test_predictions) - test_fired) ** 2).mean())


WRONG = [
    ("one_edit_views", views_from_the_diagonal),
    ("edit_predictions", edits_with_one_unrelated_word),
    ("edit_predictions", edits_with_one_unrelated_context),
    ("parse_action", parse_text_only),
    ("label_calls", labels_comparing_text_only),
    ("hypothesis_weights", weights_from_absolute_errors),
    ("probe_disagreement", disagreement_for_yes_or_no_only),
    ("held_out_error", error_reading_cell_0),
    ("hypothesis_weights", weights_that_underflow),
    ("hypothesis_weights", weights_from_the_mean_error),
    ("probe_disagreement", disagreement_across_probes),
    ("probe_disagreement", unweighted_disagreement),
    ("choose_probe", most_active_probe),
    ("choose_probe", repeating_probe),
    ("choose_probe", always_some_probe),
    ("choose_probe", probe_picked_by_rounding),
    ("run_controller", controller_blaming_the_question),
    ("run_controller", controller_changing_its_input),
    ("run_controller", controller_ignoring_the_policy),
    ("run_controller", controller_with_frozen_weights),
    ("run_controller", controller_satisfied_with_a_favourite),
    ("run_controller", controller_checking_the_budget_first),
    ("parse_action", parse_first_line),
    ("parse_action", parse_anywhere),
    ("parse_action", parse_with_set_lookup),
    ("build_agent_messages", messages_hiding_rejections),
    ("build_agent_messages", messages_without_history),
    ("run_llm_agents", agents_retrying_for_free),
    ("run_llm_agents", agents_sharing_one_history),
    ("run_llm_agents", agents_dropping_tool_metadata),
    ("run_llm_agents", agents_hiding_bugs),
    ("label_calls", labels_comparing_neighbours),
    ("label_calls", labels_ignoring_known),
    ("edit_predictions", edits_with_rows_and_columns_swapped),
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
    ("paired_bootstrap", unpaired_bootstrap),
    ("paired_bootstrap", ninety_percent_interval),
    ("paired_bootstrap", normal_interval),
    ("paired_bootstrap", spread_over_latents),
    ("explanation_messages", messages_hiding_zeros),
    ("explanation_messages", messages_without_activations),
]


@pytest.mark.parametrize("name,wrong", WRONG, ids=[f"{n}-{w.__name__}" for n, w in WRONG])
def test_wrong_variant_fails_the_lesson_test(name, wrong):
    with pytest.raises((AssertionError, TypeError, IndexError)):
        getattr(lesson_tests, "test_" + name)(wrong)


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
    lesson_tests.test_choose_probe(lesson["choose_probe"])
    assert [lesson["run_controller"](table, lambda p, h=h: table[h, p], {red_circle: 1.0}, 6)["order"] for h in range(9)] == expected

    red_star = lesson["PROBES"].index(("red", "star"))  # Q1
    assert len(lesson["run_controller"](table, lambda p: table[8, p], {red_star: 1.0}, 6)["order"]) == 2
    first_map = lesson["probe_disagreement"](table, lesson["hypothesis_weights"](table, {red_circle: 1.0}, 0.1))  # Q2
    first_map[red_circle] = -1
    batch = np.argsort(-first_map.round(9), kind="stable")[:4]
    assert [" ".join(lesson["PROBES"][p]) for p in batch] == ["orange octagon", "red octagon", "red square", "red triangle"]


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


def small_grid(token_ids, acts):
    n = acts.shape[1]
    return utils.Grid(["c"] * len(acts), ["w"] * n, [], token_ids, acts, 1, 1, [0])


def test_no_test_sentence_is_also_a_probe_sentence():
    probe = small_grid([(1, 2), (1, 3), (4, 2), (4, 3)], np.zeros((2, 2)))
    test = small_grid([(1, 2), (1, 5), (4, 3), (6, 5)], np.zeros((2, 2)))
    assert utils.EditGrids(7, probe, test).test_cells == [1, 3], "cells 0 and 2 are in both grids"


def test_shuffled_answers_keep_the_first_cell_and_the_number_of_hits():
    grid = small_grid([], np.r_[9.0, np.zeros(6), np.arange(1.0, 6.0)].reshape(3, 4))
    shuffles = [utils.shuffled_acts(grid, seed) for seed in range(5)]
    for acts in shuffles:
        assert acts[0, 0] == 9 and sorted(acts.ravel()) == sorted(grid.acts.ravel())
    assert any(not np.array_equal(acts, grid.acts) for acts in shuffles)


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
