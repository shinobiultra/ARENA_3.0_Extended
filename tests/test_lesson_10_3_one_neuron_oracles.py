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


def test_push_shortcuts_fail(sol, checks):
    """Slips that the first version of the learner tests let through."""
    hard_coded = variant(sol, "push_neuron", "    down = model.model.layers[layer]", "    layer, neuron, resid_norm = 1, 5, 7.0\n    down = model.model.layers[layer]")
    assert fails(lambda: checks.test_push_neuron(hard_coded)), "ignoring layer, neuron and resid_norm must fail"
    in_place = variant(sol, "push_neuron", "args[0].clone()", "args[0]")
    assert fails(lambda: checks.test_push_neuron(in_place)), "changing the incoming activations must fail"
    no_finally = variant(sol, "push_direction", "    try:\n        yield\n    finally:\n        handle.remove()", "    yield\n    handle.remove()")
    assert fails(lambda: checks.test_push_direction(no_finally, sol.push_neuron)), "push_direction without a finally must fail"
    bf16_norm = variant(sol, "dose_to_alpha", "w_col.float().norm()", "w_col.norm()")
    assert fails(lambda: checks.test_dose_to_alpha(bf16_norm)), "a norm taken in bf16 must fail"


def test_theme_score_shortcuts_fail(sol, checks):
    def any_baseline(texts, baselines, words):  # drops a theme word as soon as any prompt's baseline has it
        if len(texts) != len(baselines):
            raise ValueError
        free = [w for w in words if not any(sol.mentions(b, w) for b in baselines)]
        return sum(any(sol.mentions(x, w) for w in free) for x in texts) / len(texts)

    def clean_baseline_only(texts, baselines, words):  # a hit only if the baseline has no theme word at all
        if len(texts) != len(baselines):
            raise ValueError
        return sum(any(sol.mentions(x, w) for w in words) and not any(sol.mentions(b, w) for w in words) for x, b in zip(texts, baselines)) / len(texts)

    def counts_words(texts, baselines, words):  # counts theme words, not prompts
        if len(texts) != len(baselines):
            raise ValueError
        return float(sum(sol.mentions(x, w) and not sol.mentions(b, w) for x, b in zip(texts, baselines) for w in words)) / len(texts)

    def own_dictionary(texts, baselines, words):
        return sol.theme_score(texts, baselines, sol.THEME_WORDS)

    for wrong in [any_baseline, clean_baseline_only, counts_words, own_dictionary]:
        assert fails(lambda: checks.test_theme_score(wrong, sol.shared_new_words)), f"{wrong.__name__} must fail"
    for old, new, why in [
        ("len(w) >= min_len", "len(w) >= 4", "ignores min_len"),
        ('r"[a-z]+"', 'r"\\w+"', "digits and underscores count as letters"),
        ("for x in texts)", "for x in texts[:2])", "only the first two replies"),
    ]:
        wrong = variant(sol, "shared_new_words", old, new)
        assert fails(lambda: checks.test_theme_score(sol.theme_score, wrong)), f"shared_new_words ({why}) must fail"


def test_other_correct_versions_pass(sol, checks):
    import re
    from collections import Counter
    from contextlib import contextmanager

    import numpy as np
    import torch as t

    def theme_score(texts, baseline_texts, theme_words):
        if len(texts) != len(baseline_texts):
            raise ValueError("lengths")
        found = lambda text: {w for w in theme_words if sol.mentions(text, w)}
        return float(np.mean([len(found(x) - found(b)) > 0 for x, b in zip(texts, baseline_texts)], dtype=np.float32))

    def shared_new_words(texts, baseline_texts, min_len=4):
        words = lambda text: set(re.sub("[^a-z]", " ", text.lower()).split())
        counts = Counter(w for x in texts for w in words(x))
        old = {w for b in baseline_texts for w in words(b)}
        return {w for w, n in counts.items() if n == len(texts) and w not in old and len(w) >= min_len}

    checks.test_theme_score(theme_score, shared_new_words)

    def ratio(ids):
        grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
        return len(set(grams)) / len(grams) if grams else 1.0

    checks.test_distinct_4gram_ratio(ratio)

    @contextmanager
    def push_neuron(model, layer, neuron, dose, resid_norm):  # a one-hot push, added without touching the input
        down = model.model.layers[layer].mlp.down_proj
        doses = t.as_tensor(dose, dtype=t.float32).reshape(-1, 1, 1)
        one_hot = t.zeros(down.in_features)
        one_hot[neuron] = resid_norm / t.linalg.vector_norm(down.weight[:, neuron].float())
        handle = down.register_forward_pre_hook(lambda module, args: (args[0] + (doses * one_hot).to(args[0]),))
        try:
            yield
        finally:
            handle.remove()

    checks.test_push_neuron(push_neuron)
    claims = copy.deepcopy(sol.CLAIMS)
    claims["repository"]["alien_n2742"]["falsified_if"] = "theme score < 1 on the three prompts at +0.8"
    claims["repository"]["breaks_sooner"]["falsified_if"] = "the diversity gap at +0.8 is smaller than 0.05"
    checks.test_claim_ladder(claims)


def test_distinct_4gram_wrong_variants_fail(sol, checks):
    unordered = variant(sol, "distinct_4gram_ratio", "tuple(ids[i : i + 4])", "frozenset(ids[i : i + 4])")
    assert fails(lambda: checks.test_distinct_4gram_ratio(unordered)), "4-grams compared as sets must fail"
    three = variant(sol, "distinct_4gram_ratio", "tuple(ids[i : i + 4])", "tuple(ids[i : i + 3])")
    assert fails(lambda: checks.test_distinct_4gram_ratio(three)), "runs of three tokens must fail"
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
    claims["headline"]["evil_4b"]["who"] = "X user chiefofautism, as reported by VentureBeat"
    assert fails(lambda: checks.test_claim_ladder(claims)), "the 'evil' 4B post is Lyra's"
    claims = copy.deepcopy(sol.CLAIMS)
    claims["repository"]["prevalence_l22"]["rung"] = "existence"
    assert fails(lambda: checks.test_claim_ladder(claims)), "the 19.6% is a prevalence claim"
    checklist = dict(sol.MY_CHECKLIST)
    checklist[1] = "The repository is the primary source here."
    assert fails(lambda: checks.test_checklist(checklist)), "a short item 1 must fail: who claimed what is this lesson's longest answer"
