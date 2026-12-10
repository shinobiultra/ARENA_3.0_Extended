"""7.6 Automated Interpretability Agents: CPU oracles for Part 5's methods and deliberately wrong variants, no model loads."""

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
MASTER = "master_7_6.py"
METHODS = (
    "last_json_line",
    "build_agent_messages",
    "run_llm_agent",
    "heldout_simulation_score",
    "confirming_probe",
)
# Top-level definitions the methods use
SUPPORT = ("AGENT_SYSTEM", "NEXT_REQUEST", "format_record", "render_scene", "image_features", "hypothesis_predictions")


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top_level(name):
    path = ROOT / "infrastructure/chapters" / CHAPTER / MASTER
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
            return node
    raise KeyError(name)


def namespace():
    ns = {"json": json, "np": np, "t": t}
    source = ast.unparse(ast.Module(body=[top_level(n) for n in SUPPORT], type_ignores=[]))
    exec(compile(source, MASTER, "exec"), ns)
    return ns


def method(name):
    ns = namespace()
    deps = {"build_agent_messages": (), "run_llm_agent": ("build_agent_messages",)}
    for dep in deps.get(name, ()):
        exec(compile(ast.unparse(ast.Module(body=[top_level(dep)], type_ignores=[])), MASTER, "exec"), ns)
    exec(compile(ast.unparse(ast.Module(body=[top_level(name)], type_ignores=[])), MASTER, "exec"), ns)
    return ns[name]


@pytest.mark.parametrize("name", METHODS)
def test_independent_method_fixture(name):
    getattr(section_tests(), "test_" + name)(method(name))


# ---------------------------------------------------------------------------------------------------------------
# Deliberately wrong variants: each must fail the lesson's own test
# ---------------------------------------------------------------------------------------------------------------


def first_json_line(reply):
    """Wrong: the first JSON line, so a changed mind is ignored."""
    lines = [line.strip() for line in reply.strip().splitlines() if line.strip().startswith("{")]
    if not lines:
        raise ValueError("No JSON action in the reply")
    return lines[0]


def json_anywhere(reply):
    """Wrong: rescues an action from the middle of a sentence."""
    start = reply.find("{")
    if start < 0:
        raise ValueError("No JSON action in the reply")
    return reply[start:].strip().splitlines()[0]


def messages_without_history(brief, history):
    """Wrong: the agent never sees its own trace."""
    ns = namespace()
    return [{"role": "system", "content": ns["AGENT_SYSTEM"]}, {"role": "user", "content": f"{brief}\n\nNo experiments yet."}]


def messages_dropping_rejections(brief, history):
    """Wrong: rejected proposals are hidden from the agent, which therefore repeats them."""
    ns = namespace()
    rows = [row for row in history if "error" not in row]
    log = "\n".join(f"{i + 1}. {ns['format_record'](row)}" for i, row in enumerate(rows)) or "No experiments yet."
    return [{"role": "system", "content": ns["AGENT_SYSTEM"]}, {"role": "user", "content": f"{brief}\n\nExperiments so far:\n{log}"}]


def agent_ignoring_budget_for_rejections(propose, parse, execute, brief, budget):
    """Wrong: a rejected proposal is retried for free, so the budget counts only valid experiments."""
    build = method("build_agent_messages")
    history, valid, guard = [], 0, 0
    while valid < budget and guard < 50:
        guard += 1
        reply = propose(build(brief, history))
        try:
            observation = execute(parse(reply))
        except ValueError as exc:
            history.append(dict(reply=reply, error=str(exc)))
            continue
        valid += 1
        history.append(dict(reply=reply, **observation))
    return dict(history=history, calls=len(history), rejected=sum("error" in r for r in history))


def agent_dropping_rejections(propose, parse, execute, brief, budget):
    """Wrong: failed proposals vanish from the trace."""
    build = method("build_agent_messages")
    history = []
    for _ in range(budget):
        reply = propose(build(brief, history))
        try:
            observation = execute(parse(reply))
        except ValueError:
            continue
        history.append(dict(reply=reply, **observation))
    return dict(history=history, calls=len(history), rejected=0)


def agent_executing_the_reply(propose, parse, execute, brief, budget):
    """Wrong: skips the parser and hands the raw reply to the tool."""
    build = method("build_agent_messages")
    history = []
    for _ in range(budget):
        reply = propose(build(brief, history))
        try:
            observation = execute(json.loads(reply.splitlines()[-1]))
        except (ValueError, IndexError) as exc:
            history.append(dict(reply=reply, error=str(exc)))
            continue
        history.append(dict(reply=reply, **observation))
    return dict(history=history, calls=len(history), rejected=sum("error" in r for r in history))


def score_per_window(explanation, windows, simulate, correlation):
    """Wrong: averages one correlation per window instead of correlating all held-out tokens together."""
    predicted = simulate(explanation, [toks for toks, _ in windows])
    scores = [correlation(p, acts) for p, (_, acts) in zip(predicted, windows)]
    return sum(scores) / len(scores)


def confirming_leading_hypothesis_only(candidates, scenes, history):
    """Wrong: only the leading survivor has to expect a positive, so informative probes sneak in."""
    ns = namespace()
    for scene in scenes:
        if any(scene == row["scene"] for row in history):
            continue
        features = ns["image_features"](ns["render_scene"](scene))[None, :]
        if ns["hypothesis_predictions"](candidates[0], features)[0] > 0:
            return dict(scene)
    return None


WRONG = [
    ("last_json_line", first_json_line),
    ("last_json_line", json_anywhere),
    ("build_agent_messages", messages_without_history),
    ("build_agent_messages", messages_dropping_rejections),
    ("run_llm_agent", agent_ignoring_budget_for_rejections),
    ("run_llm_agent", agent_dropping_rejections),
    ("run_llm_agent", agent_executing_the_reply),
    ("heldout_simulation_score", score_per_window),
    ("confirming_probe", confirming_leading_hypothesis_only),
]


@pytest.mark.parametrize("name,wrong", WRONG, ids=[f"{n}-{w.__name__}" for n, w in WRONG])
def test_wrong_variant_fails_the_lesson_test(name, wrong):
    with pytest.raises((AssertionError, ValueError, IndexError, KeyError)):
        getattr(section_tests(), "test_" + name)(wrong)
