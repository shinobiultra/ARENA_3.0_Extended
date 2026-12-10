"""10.3 One Neuron, One Push: the learner tests pass the generated solutions and fail deliberately wrong variants.

No download, no GPU: every check runs on a tiny random Qwen3 or on small lists.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import sys
import textwrap
from pathlib import Path

import pytest

EXERCISES = Path(__file__).resolve().parents[1] / "chapter10_capstone_research_sprint" / "exercises"
if str(EXERCISES) not in sys.path:
    sys.path.insert(0, str(EXERCISES))


@pytest.fixture(scope="module")
def sol(monkeypatch_module):
    return importlib.import_module("part3_one_neuron_one_push.solutions")


@pytest.fixture(scope="module")
def monkeypatch_module():
    # The solutions (and the 10.2 solutions they import) find the repository root from the working directory.
    mp = pytest.MonkeyPatch()
    mp.chdir(EXERCISES / "part3_one_neuron_one_push")
    yield mp
    mp.undo()


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module("part3_one_neuron_one_push.tests")


def variant(sol, name, old, new):
    """The solution's function with one piece of source replaced, compiled in the solutions module's namespace."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    original = getattr(sol, name)
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    assert getattr(sol, name) is original
    return namespace[name]


def fails(fn) -> bool:
    try:
        fn()
    except Exception:
        return True
    return False


def test_solutions_pass(sol, checks):
    checks.test_claim_ladder(sol.CLAIMS)
    checks.test_dose_to_alpha(sol.dose_to_alpha)
    checks.test_push_neuron(sol.push_neuron)
    checks.test_push_direction(sol.push_direction, sol.push_neuron)
    checks.test_theme_score(sol.theme_score, sol.shared_new_words)
    checks.test_distinct_4gram_ratio(sol.distinct_4gram_ratio)
    checks.test_checklist(sol.MY_CHECKLIST)


def test_dose_to_alpha_wrong_variants_fail(sol, checks):
    squared = variant(sol, "dose_to_alpha", "w_col.float().norm().item()", "w_col.float().norm().item() ** 2")
    assert fails(lambda: checks.test_dose_to_alpha(squared)), "dividing by |w|^2 must fail"
    no_norm = variant(sol, "dose_to_alpha", "dose * resid_norm / w_col.float().norm().item()", "dose * resid_norm")
    assert fails(lambda: checks.test_dose_to_alpha(no_norm)), "ignoring the column's norm must fail"


@pytest.mark.parametrize(
    "old, new, why",
    [
        ("h[:, :, neuron] += push[:, None] if push.numel() > 1 else push", "h[:, -1, neuron] += push if push.numel() == 1 else push", "last position only"),
        (
            "h[:, :, neuron] += push[:, None] if push.numel() > 1 else push",
            "h[:, :, neuron] += (push[:, None] if push.numel() > 1 else push) * (h.shape[1] > 1)",
            "prompt pass only",
        ),
        ("dose_to_alpha(1.0, resid_norm, down.weight[:, neuron])", "resid_norm / down.weight[:, neuron].float().norm().item() ** 2", "|w|^2 unit"),
        ("h[:, :, neuron] += push[:, None] if push.numel() > 1 else push", "h[:, :, neuron] *= 1 + (push[:, None] if push.numel() > 1 else push)", "multiplies"),
        ("h[:, :, neuron] += push[:, None] if push.numel() > 1 else push", "h[:, :, neuron + 1] += push[:, None] if push.numel() > 1 else push", "off by one"),
        ("        handle.remove()", "        pass", "hook never removed"),
    ],
)
def test_push_neuron_wrong_variants_fail(sol, checks, old, new, why):
    wrong = variant(sol, "push_neuron", old, new)
    assert fails(lambda: checks.test_push_neuron(wrong)), f"push_neuron ({why}) must fail its test"


@pytest.mark.parametrize(
    "old, new, why",
    [
        ("d = d / d.norm(dim=-1, keepdim=True)", "d = d", "not normalised"),
        ("model.model.layers[layer].mlp.register_forward_hook", "model.model.layers[layer + 1].mlp.register_forward_hook", "wrong layer"),
        ("return output + push[:, None, :].to(output.device, output.dtype)", "return output + push[:, None, :].to(output.device, output.dtype) * (output.shape[1] > 1)", "prompt only"),
        ("        handle.remove()", "        pass", "hook never removed"),
    ],
)
def test_push_direction_wrong_variants_fail(sol, checks, old, new, why):
    wrong = variant(sol, "push_direction", old, new)
    assert fails(lambda: checks.test_push_direction(wrong, sol.push_neuron)), f"push_direction ({why}) must fail its test"


def test_theme_score_wrong_variants_fail(sol, checks):
    no_baseline = variant(sol, "theme_score", "mentions(x, w) and not mentions(b, w)", "mentions(x, w)")
    assert fails(lambda: checks.test_theme_score(no_baseline, sol.shared_new_words)), "ignoring the baseline must fail"
    substring = variant(sol, "theme_score", "mentions(x, w) and not mentions(b, w)", "w in x.lower() and w not in b.lower()")
    assert fails(lambda: checks.test_theme_score(substring, sol.shared_new_words)), "plain substring matching must fail ('salient' contains 'alien')"
    no_length_check = variant(sol, "theme_score", 'raise ValueError("One baseline reply per reply")', "pass")
    assert fails(lambda: checks.test_theme_score(no_length_check, sol.shared_new_words)), "zipping lists of different lengths must fail"
    union = variant(sol, "shared_new_words", "set.intersection(", "set().union(")
    assert fails(lambda: checks.test_theme_score(sol.theme_score, union)), "words in any reply (not every reply) must fail"
    own_baseline_only = variant(sol, "shared_new_words", "seen = set().union(*(words(b) for b in baseline_texts))", "seen = words(baseline_texts[0])")
    assert fails(lambda: checks.test_theme_score(sol.theme_score, own_baseline_only)), "excluding only one baseline's words must fail"


def test_distinct_4gram_wrong_variants_fail(sol, checks):
    unigrams = variant(sol, "distinct_4gram_ratio", "tuple(ids[i : i + 4]) for i in range(len(ids) - 3)", "ids[i] for i in range(len(ids))")
    assert fails(lambda: checks.test_distinct_4gram_ratio(unigrams)), "distinct tokens instead of 4-grams must fail"
    per_token = variant(sol, "distinct_4gram_ratio", "len(set(grams)) / len(grams)", "len(set(grams)) / len(ids)")
    assert fails(lambda: checks.test_distinct_4gram_ratio(per_token)), "dividing by the number of tokens must fail"


def test_claim_ladder_and_checklist_wrong_variants_fail(sol, checks):
    claims = copy.deepcopy(sol.CLAIMS)
    claims["headline"]["hostile_27b"]["who"] = "Lyra's neuron-explorer repository"
    assert fails(lambda: checks.test_claim_ladder(claims)), "attributing the 27B numbers to Lyra must fail"
    claims = copy.deepcopy(sol.CLAIMS)
    claims["headline"]["evil_4b"]["primary"] = True
    assert fails(lambda: checks.test_claim_ladder(claims)), "calling a news report the primary source must fail"
    claims = copy.deepcopy(sol.CLAIMS)
    claims["repository"]["prevalence_l22"]["rung"] = "existence"
    assert fails(lambda: checks.test_claim_ladder(claims)), "the 19.6% is a prevalence claim"
    checklist = dict(sol.MY_CHECKLIST)
    checklist[1] = "The repository is the primary source here."
    assert fails(lambda: checks.test_checklist(checklist)), "a short item 1 must fail: who claimed what is this lesson's longest answer"
