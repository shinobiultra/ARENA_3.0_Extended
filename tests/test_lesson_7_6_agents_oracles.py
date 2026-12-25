"""7.6 Automated Interpretability Agents: CPU oracles for the lesson's methods, deliberately wrong variants that its
tests must reject, and regressions for the tools. No model loads."""

from __future__ import annotations

import ast
import importlib.util
import json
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
    spec.loader.exec_module(module)
    return module


lesson_tests = load("tests")
METHODS = [name.removeprefix("test_") for name in vars(lesson_tests) if name.startswith("test_")]


def lesson_namespace():
    """The master's top-level functions and string constants, without running any `if MAIN` cell."""
    keep = [
        node
        for node in ast.parse(MASTER.read_text()).body
        if isinstance(node, ast.FunctionDef)
        or (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id.isupper() and node.targets[0].id != "MAIN")
    ]
    ns = {"json": json, "np": np, "t": t, "MAIN": False}
    exec(compile(ast.Module(body=keep, type_ignores=[]), MASTER.name, "exec"), ns)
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
]


@pytest.mark.parametrize("name,wrong", WRONG, ids=[f"{n}-{w.__name__}" for n, w in WRONG])
def test_wrong_variant_fails_the_lesson_test(name, wrong):
    with pytest.raises((AssertionError, TypeError, IndexError)):
        getattr(lesson_tests, "test_" + name)(wrong)
