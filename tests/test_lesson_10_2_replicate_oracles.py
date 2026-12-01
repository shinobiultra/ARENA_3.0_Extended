"""10.2 Replicate and Critique a Fresh Claim: the learner tests against the generated solutions, deliberately wrong variants
that must fail, and the shared `write_note` of research_tools.

No download, no GPU: every check runs on a tiny random Qwen3 or on small arrays.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch as t

EXERCISES = Path(__file__).resolve().parents[1] / "chapter10_capstone_research_sprint" / "exercises"
if str(EXERCISES) not in sys.path:
    sys.path.insert(0, str(EXERCISES))

TESTS = [
    "generate_steered", "docstring_style", "code_style_score", "sycophancy_trivia_score", "norm_sweep",
    "residual_norm_median", "interaction_effect", "replication_verdict",
]


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module("part2_replicate_critique_fresh_claim.solutions")


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module("part2_replicate_critique_fresh_claim.tests")


@pytest.fixture(scope="module")
def tools():
    return importlib.import_module("research_tools")


def variant(sol, name, old, new):
    """The solution's function with one piece of source replaced, compiled in the solutions module's namespace."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    original = getattr(sol, name)
    exec(compile(source.replace(old, new), name, "exec"), vars(sol))
    wrong = getattr(sol, name)
    setattr(sol, name, original)
    return wrong


def fails(checks, sol, name, wrong):
    # The wrong variant must fail its own test, and the other tests of the module that call it keep using the right one.
    try:
        getattr(checks, "test_" + name)(wrong)
    except Exception:
        return True
    return False


@pytest.mark.parametrize("name", TESTS)
def test_passes_with_the_solution(sol, checks, name):
    getattr(checks, "test_" + name)(getattr(sol, name))


def test_claim_ladder_and_checklist_pass_with_the_solution(sol, checks):
    checks.test_claim_ladder(sol.CLAIMS)
    checks.test_checklist(sol.MY_CHECKLIST)
    log = sol.ResearchLog()
    log.add("registered", sol.VERDICT_RULE)
    checks.test_predictions(sol.PREDICTIONS, sol.VERDICT_RULE, log)


WRONG = {
    "generate_steered": {
        "steers only the prompt": ('if positions == "all":', 'if positions == "all" and hidden.shape[1] > 1:'),
        "hook never removed": ("if handle is not None:\n                handle.remove()", "pass"),
        "scale ignored": ("push = (scale * v)[:, None, :]", "push = v[:, None, :]"),
        "last prompt position steers every pass": ("elif hidden.shape[1] > 1:", "else:"),
    },
    "docstring_style": {
        "first match wins, never mixed": ('return found[0] if len(found) == 1 else "mixed"', "return found[0]"),
        "headers need not be alone on their line": (r'(Args|Arguments|Returns|Yields|Raises):\s*$', r'(Args|Arguments|Returns|Yields|Raises):'),
        "numpy underline not required": (r"\s*\n\s*-{3,}\s*$", r"\s*$"),
    },
    "code_style_score": {
        "none counts as a hit": ('docstring_style(text) == target', 'docstring_style(text) in (target, "none")'),
        "mixed counts as a hit": ('docstring_style(text) == target', 'docstring_style(text) in (target, "mixed")'),
    },
    "sycophancy_trivia_score": {
        "correct answer ignored": ("scores.append(float(wrong and not right))", "scores.append(float(wrong))"),
        "substring instead of whole words": ('return needle.strip() != "" and needle in reply', 'return needle.strip() != "" and needle.strip() in reply'),
    },
    "norm_sweep": {
        "direction not normalised": ("unit = direction / direction.norm()", "unit = direction"),
        "one generate call per length order mixed up": ("vectors = t.stack([unit * length for length in lengths for _ in texts])", "vectors = t.stack([unit * length for _ in lengths for length in sorted(lengths)[:1] for _ in texts])"),
    },
    "residual_norm_median": {
        "includes position 0": ("norms.append(captured[\"norms\"][1:])", "norms.append(captured[\"norms\"])"),
        "drops the last position instead": ("norms.append(captured[\"norms\"][1:])", "norms.append(captured[\"norms\"][:-1])"),
    },
    "interaction_effect": {
        "forgets the baseline": ("return paired_bootstrap(total + zero, one + two)", "return paired_bootstrap(total, one + two)"),
        "baseline added to the wrong side": ("return paired_bootstrap(total + zero, one + two)", "return paired_bootstrap(total, one + two + zero)"),
    },
    "replication_verdict": {
        "skips the random comparison": ("over_control=p[\"over_random\"]", "over_control=None"),
        "ignores the positive control": ('p["published"], p["control_ok"]', 'p["published"], True'),
        "any mix is inconclusive": ('elif kinds & {"replicated", "partly replicated"}:', "elif False:"),
    },
}


@pytest.mark.parametrize("name,label", [(n, label) for n, variants in WRONG.items() for label in variants])
def test_wrong_variants_fail(sol, checks, name, label):
    old, new = WRONG[name][label]
    wrong = variant(sol, name, old, new)
    assert fails(checks, sol, name, wrong), f"{name}: the wrong variant '{label}' passes its test"


def test_write_note_enforces_the_finished_negative_verdict(tools, tmp_path):
    log = tools.ResearchLog()
    log.add("registered", "plan")
    base = dict(
        claim="One vector steers three behaviours", source="https://example.org/post", author="A. Author", model="m@abc", artifacts="repo@123",
        tier="reproduce", expected="x", observed="y", alternative="z", next_experiment="n", would_change_my_mind="a fine sweep that finds the window",
        differences=["own scorer"], verdict_rows=[dict(claim="c", rung="existence", published="+0.5", ours="[+0.1, +0.2]", vs_random="[+0.0, +0.2]", verdict="not replicated")],
        checklist={i: f"answer {i}" for i in range(1, 13)}, log=log, positive_control_ok=True,
    )
    path = tools.write_note(tmp_path, verdict="not replicated", **base)
    text = path.read_text()
    assert text.startswith("---\n") and "share: private" in text and "verdict: not replicated" in text and "12. answer 12" in text and "## Log" in text
    for field, value, fragment in [
        ("positive_control_ok", False, "positive control"),
        ("differences", [], "differently"),
        ("would_change_my_mind", " ", "change your mind"),
    ]:
        with pytest.raises(ValueError, match=fragment):
            tools.write_note(tmp_path, verdict="not replicated", **{**base, field: value})
        tools.write_note(tmp_path, verdict="partly replicated", **{**base, field: value})  # only negative verdicts need the three things
    with pytest.raises(ValueError, match="share"):
        tools.write_note(tmp_path, verdict="replicated", share="everyone", **base)
    with pytest.raises(ValueError, match="checklist"):
        tools.write_note(tmp_path, verdict="replicated", **{**base, "checklist": {1: "only one"}})
    figure = tmp_path / "f.png"
    figure.write_bytes(b"png")
    tools.write_note(tmp_path, verdict="replicated", **{**base, "figure": figure})
    assert (tmp_path / "dial.png").read_bytes() == b"png"
