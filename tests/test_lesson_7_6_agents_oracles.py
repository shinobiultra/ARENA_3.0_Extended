"""7.6 Automated Interpretability Agents: CPU oracles for the lesson's methods, deliberately wrong variants that its
tests must reject, and regressions for the tools. No model loads."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
from pathlib import Path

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


lesson_tests = load("tests")
METHODS = [name.removeprefix("test_") for name in vars(lesson_tests) if name.startswith("test_")]


def lesson_namespace():
    """The master's top-level functions and upper-case constants, without running any `if MAIN` cell."""
    ns = {"json": json, "np": np, "t": t, "MAIN": False}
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


def curve_from_the_best_hypothesis_so_far(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: commits to one hypothesis instead of averaging over what it still believes."""
    observed, errors = {0: 1.0}, []
    for cell in [None, *calls]:
        if cell is not None:
            observed[cell] = fired[cell]
        best = lesson["hypothesis_weights"](predictions, observed, sigma).argmax()
        errors.append(((test_predictions[best] - test_fired) ** 2).mean())
    return np.array(errors)


def curve_without_the_start(predictions, fired, calls, test_predictions, test_fired, sigma):
    return lesson["evidence_curve"](predictions, fired, calls, test_predictions, test_fired, sigma)[1:]


def curve_counting_repeats(predictions, fired, calls, test_predictions, test_fired, sigma):
    """Wrong: a repeated call is counted as a second observation."""
    errors = []
    for k in range(len(calls) + 1):
        cells = [0] + [c for c in calls[:k] if c is not None]
        miss = ((predictions[:, cells] - np.array([1.0] + [fired[c] for c in cells[1:]])) ** 2).sum(1)
        weights = np.exp(-(miss - miss.min()) / (2 * sigma**2))
        errors.append(((weights / weights.sum() @ test_predictions - test_fired) ** 2).mean())
    return np.array(errors)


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


def information_after_the_call(predictions, fired, calls, sigma):
    """Wrong: measured after the response is known."""
    observed, out = {0: 1.0}, []
    for cell in calls:
        if cell is None or cell in observed:
            out.append(0.0)
            continue
        observed[cell] = fired[cell]
        out.append(float(lesson["probe_disagreement"](predictions, lesson["hypothesis_weights"](predictions, observed, sigma))[cell]))
    return out


def information_paying_for_repeats(predictions, fired, calls, sigma):
    """Wrong: a repeated call still scores whatever disagreement is left."""
    observed, out = {0: 1.0}, []
    for cell in calls:
        if cell is None:
            out.append(0.0)
            continue
        out.append(float(lesson["probe_disagreement"](predictions, lesson["hypothesis_weights"](predictions, observed, sigma))[cell]))
        observed[cell] = fired[cell]
    return out


def messages_hiding_zeros(evidence):
    """Wrong: only the sentences that fired, which is passive evidence again."""
    return lesson["explanation_messages"]([(s, a) for s, a in evidence if a > 0])


def messages_without_activations(evidence):
    return [{"role": "user", "content": "Explain what the feature responds to, in one phrase. " * 4 + "\n".join(s for s, _ in evidence)}]


WRONG = [
    ("hypothesis_weights", weights_that_underflow),
    ("hypothesis_weights", weights_from_the_mean_error),
    ("probe_disagreement", disagreement_across_probes),
    ("probe_disagreement", unweighted_disagreement),
    ("choose_probe", most_active_probe),
    ("choose_probe", repeating_probe),
    ("choose_probe", always_some_probe),
    ("run_controller", controller_blaming_the_question),
    ("run_controller", controller_changing_its_input),
    ("run_controller", controller_ignoring_the_policy),
    ("parse_action", parse_first_line),
    ("parse_action", parse_anywhere),
    ("parse_action", parse_with_set_lookup),
    ("build_agent_messages", messages_hiding_rejections),
    ("build_agent_messages", messages_without_history),
    ("run_llm_agents", agents_retrying_for_free),
    ("run_llm_agents", agents_sharing_one_history),
    ("label_calls", labels_comparing_neighbours),
    ("label_calls", labels_ignoring_known),
    ("edit_predictions", edits_with_rows_and_columns_swapped),
    ("evidence_curve", curve_from_the_best_hypothesis_so_far),
    ("evidence_curve", curve_without_the_start),
    ("evidence_curve", curve_counting_repeats),
    ("paired_bootstrap", unpaired_bootstrap),
    ("paired_bootstrap", spread_over_latents),
    ("call_information", information_after_the_call),
    ("call_information", information_paying_for_repeats),
    ("explanation_messages", messages_hiding_zeros),
    ("explanation_messages", messages_without_activations),
]


@pytest.mark.parametrize("name,wrong", WRONG, ids=[f"{n}-{w.__name__}" for n, w in WRONG])
def test_wrong_variant_fails_the_lesson_test(name, wrong):
    with pytest.raises((AssertionError, TypeError, IndexError)):
        getattr(lesson_tests, "test_" + name)(wrong)


# ---------------------------------------------------------------------------------------------------------------
# Regressions for the tools in utils.py
# ---------------------------------------------------------------------------------------------------------------

utils = load("utils")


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
