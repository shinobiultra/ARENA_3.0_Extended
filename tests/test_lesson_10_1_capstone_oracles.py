"""10.1 Capstone Research Sprint: the learner tests against the solutions, deliberately wrong variants that must fail,
and the shared research_tools module that 10.2 imports (it must agree with the solutions).

No download, no GPU: every check runs on tiny arrays in a few seconds.
"""

from __future__ import annotations

import importlib
import inspect
import itertools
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
    "split_examples", "train_model", "make_pairs", "patch_coordinates", "patch_direction", "evaluate_patch",
    "mean_difference_direction", "rank_coordinates", "clopper_pearson", "threshold_verdict", "claim_verdict",
    "paired_bootstrap", "evaluate_interventions", "select_on_development", "assess_methodology",
    "logit_contributions", "principal_directions",
]


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module("part1_capstone_research_sprint.solutions")


@pytest.fixture(scope="module")
def checks():
    return importlib.import_module("part1_capstone_research_sprint.tests")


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


def run_check(checks, sol, name, fn):
    """Run the learner test for `name`. Tests that compare with other solution functions get the right helper."""
    test = getattr(checks, "test_" + name)
    if name == "build_controls":
        test(fn, sol.mean_difference_direction)
    else:
        test(fn)


def fails(checks, sol, name, wrong):
    try:
        run_check(checks, sol, name, wrong)
    except Exception:
        return True
    return False


@pytest.mark.parametrize("name", [*TESTS, "build_controls"])
def test_passes_with_the_solution(sol, checks, name):
    run_check(checks, sol, name, getattr(sol, name))


WRONG = {
    "split_examples": {
        "no shuffle within a class": ("rng.permutation(np.flatnonzero(labels == label))", "np.flatnonzero(labels == label)"),
        "dev overlaps train": ("indices[n_train : n_train + n_dev]", "indices[n_train - 1 : n_train + n_dev]"),
        "fractions never checked": ("if not (train_fraction > 0 and dev_fraction > 0 and train_fraction + dev_fraction < 1):", "if False:"),
    },
    "train_model": {
        "seed set after the model is built": (
            "t.manual_seed(seed)\n    model = DigitClassifier(kind, hidden_width)",
            "model = DigitClassifier(kind, hidden_width)\n    t.manual_seed(seed)",
        ),
        "model left in training mode": ("return model.eval(), losses", "return model, losses"),
        "losses as tensors": ("losses.append(loss.item())", "losses.append(loss)"),
    },
    "make_pairs": {
        "last n of each class": ("return idx0[:n], idx1[:n]", "return idx0[-n:], idx1[-n:]"),
        "classes swapped": ("return idx0[:n], idx1[:n]", "return idx1[:n], idx0[:n]"),
    },
    "patch_coordinates": {
        "modifies the recipient in place": ("patched = recipient.clone()", "patched = recipient"),
        "patches the wrong coordinates": ("patched[:, coords] = donor[:, coords]", "patched[:, coords] = recipient[:, coords]"),
    },
    "patch_direction": {
        "direction not normalised": ("unit = direction / direction.norm()", "unit = direction"),
        "adds the donor's projection instead of replacing": (
            "return recipient + ((donor - recipient) @ unit)[:, None] * unit",
            "return recipient + (donor @ unit)[:, None] * unit",
        ),
    },
    "evaluate_patch": {
        "swap if either direction flips": (
            "swap = (head(patched0).argmax(-1) == 1) & (head(patched1).argmax(-1) == 0)",
            "swap = (head(patched0).argmax(-1) == 1) | (head(patched1).argmax(-1) == 0)",
        ),
        "recovered from one direction only": ('"recovered": (0.5 * (recovered0 + recovered1)).numpy()', '"recovered": recovered0.numpy()'),
        "swap read from the donor's own prediction": (
            "(head(patched1).argmax(-1) == 0)",
            "(head(patched1).argmax(-1) == 1)",
        ),
    },
    "mean_difference_direction": {
        "not normalised": ("return diff / diff.norm()", "return diff"),
        "points from class 1 to class 0": ("diff = h[y == 1].mean(0) - h[y == 0].mean(0)", "diff = h[y == 0].mean(0) - h[y == 1].mean(0)"),
    },
    "rank_coordinates": {
        "ignores the readout": ("(readout * diff).abs()", "diff.abs()"),
        "smallest first": ("descending=True", "descending=False"),
        "signed instead of absolute": ("(readout * diff).abs()", "(readout * diff)"),
    },
    "clopper_pearson": {
        "wrong lower quantile": ("stats.beta.ppf(alpha / 2, k, n - k + 1)", "stats.beta.ppf(alpha / 2, k + 1, n - k + 1)"),
        "Wald upper end": ("1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)", "min(1.0, k / n + 1.96 * (k / n * (1 - k / n) / n) ** 0.5)"),
        "one-sided": ("stats.beta.ppf(1 - alpha / 2, k + 1, n - k)", "stats.beta.ppf(1 - alpha, k + 1, n - k)"),
    },
    "threshold_verdict": {
        "a lower end at the threshold counts as supported": ("if low > threshold:", "if low >= threshold:"),
        "an upper end at the threshold is not ruled out": ("if high <= threshold:", "if high < threshold:"),
    },
    "claim_verdict": {
        "positive control ignored": ("if not positive_control_ok:", "if False:"),
        "top of interval exactly 0 is not 'at or below'": ("if high <= 0 or", "if high < 0 or"),
        "control interval never consulted": (
            "beats_control = over_control is None or over_control[0] > 0",
            "beats_control = True",
        ),
        "control at or below 0 is not 'not replicated'": (" or (over_control is not None and over_control[1] <= 0):", ":"),
        "half the published size read off the lower end": ("high >= published / 2", "low >= published / 2"),
        "full published size required": ("high >= published / 2", "high >= published"),
        "lower end of exactly 0 counts as beating zero": ("beats_zero = low > 0", "beats_zero = low >= 0"),
        "no check on the interval's order": ("if low > high or (over_control is not None and over_control[0] > over_control[1]):", "if False:"),
        "the published size is not checked": ("if published <= 0:", "if False:"),
    },
    "paired_bootstrap": {
        "pairs resampled separately for method and control": (
            "boot_means = diffs[idx].mean(axis=1)",
            "boot_means = (np.asarray(method_scores, dtype=float)[idx].mean(axis=1)"
            " - np.asarray(control_scores, dtype=float)[rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))].mean(axis=1))",
        ),
        "90% interval": ("[alpha / 2, 1 - alpha / 2]", "[alpha, 1 - alpha]"),
        "control minus method": (
            "diffs = np.asarray(method_scores, dtype=float) - np.asarray(control_scores, dtype=float)",
            "diffs = np.asarray(control_scores, dtype=float) - np.asarray(method_scores, dtype=float)",
        ),
    },
    "build_controls": {
        "shuffled direction from the unshuffled labels": ("mean_difference_direction(h_train, y_train[permutation])", "mean_difference_direction(h_train, y_train)"),
        "random directions not normalised": (
            "random_directions = random_directions / random_directions.norm(dim=-1, keepdim=True)",
            "random_directions = random_directions",
        ),
        "one coordinate set repeated for every draw": (
            "[t.randperm(d, generator=generator)[:k] for _ in range(n_random)]",
            "[t.randperm(d, generator=generator)[:k]] * n_random",
        ),
    },
    "evaluate_interventions": {
        "only the first draw of each control": (
            "outcomes = [evaluate_patch(head, h0, h1, fn) for fn in patch_fns]",
            "outcomes = [evaluate_patch(head, h0, h1, fn) for fn in patch_fns[:1]]",
        ),
        "draws averaged away": (
            "np.stack([out[key] for out in outcomes])",
            "np.mean([out[key] for out in outcomes], axis=0)[None]",
        ),
        "pairs rebuilt from the wrong labels": ("idx0, idx1 = make_pairs(y)", "idx0, idx1 = make_pairs(1 - y)"),
    },
    "select_on_development": {
        "ties go to the last candidate": (
            "return candidates[int(np.argmax(scores))]",
            "return candidates[len(scores) - 1 - int(np.argmax(scores[::-1]))]",
        ),
        "unregistered scores accepted": ("if set(dev_scores) != set(candidates):", "if False:"),
        "lowest score selected": ("return candidates[int(np.argmax(scores))]", "return candidates[int(np.argmin(scores))]"),
    },
    "assess_methodology": {
        "a truthy string passes": ("if not isinstance(value, (bool, np.bool_)):", "if False:"),
        "returns the checks that passed": ("return [name for name, value in checks.items() if not value]", "return [name for name, value in checks.items() if value]"),
    },
    "logit_contributions": {
        "not normalised": ("return contributions / contributions.sum()", "return contributions"),
        "readout left out": ("contributions = readout * (", "contributions = 1.0 * ("),
    },
    "principal_directions": {
        "data not centred": ("centered = h - h.mean(0)", "centered = h"),
        "variance from singular values, not their squares": ("variance = singular_values**2", "variance = singular_values"),
    },
}
CASES = [(name, label) for name, variants in WRONG.items() for label in variants]


@pytest.mark.parametrize(("name", "label"), CASES, ids=[f"{n}: {l}" for n, l in CASES])
def test_wrong_variant_fails(sol, checks, name, label):
    old, new = WRONG[name][label]
    assert fails(checks, sol, name, variant(sol, name, old, new)), f"{name}: the learner test accepts '{label}'"


def test_every_taught_function_has_a_wrong_variant():
    # train_model is checked by a single path, the rest by at least one variant each
    assert set(WRONG) >= set(TESTS) - {"train_model"} | {"train_model", "build_controls"}


# ---------------------------------------------------------------- the shared module


def test_research_tools_is_importable_by_a_sibling_lesson(tools):
    for name in ["ResearchLog", "plan_fingerprint", "register_plan", "verify_registration", "clopper_pearson",
                 "threshold_verdict", "claim_verdict", "paired_bootstrap", "assess_methodology"]:
        assert hasattr(tools, name)


def test_the_reference_versions_pass_the_learner_tests(checks, tools):
    for name in ["clopper_pearson", "threshold_verdict", "claim_verdict", "paired_bootstrap", "assess_methodology"]:
        getattr(checks, "test_" + name)(getattr(tools, name))


@pytest.mark.parametrize("name", ["clopper_pearson", "threshold_verdict", "claim_verdict", "paired_bootstrap", "assess_methodology"])
def test_the_reference_versions_reject_the_wrong_variants(sol, checks, tools, name):
    """The shared module can't drift to a looser rule than the learner's tests: the same wrong variants fail on its source."""
    for label, (old, new) in WRONG[name].items():
        source = textwrap.dedent(inspect.getsource(getattr(tools, name)))
        if old not in source:
            continue  # a variant written for the notebook's own wording
        namespace = vars(tools)
        original = getattr(tools, name)
        exec(compile(source.replace(old, new), name, "exec"), namespace)
        wrong = getattr(tools, name)
        setattr(tools, name, original)
        try:
            getattr(checks, "test_" + name)(wrong)
        except Exception:
            continue
        pytest.fail(f"research_tools.{name} accepts '{label}'")


def test_claim_verdict_agrees_with_the_solution_on_a_grid(sol, tools):
    values = [-0.6, -0.2, 0.0, 0.1, 0.25, 0.3, 0.6]
    for low, high in itertools.combinations_with_replacement(values, 2):
        for over in [None, (-0.3, 0.2), (0.0, 0.4), (0.05, 0.5), (-0.4, 0.0)]:
            for control in (True, False):
                for published in (0.5, 1.0):
                    assert sol.claim_verdict((low, high), published, control, over) == tools.claim_verdict((low, high), published, control, over)


def test_claim_verdict_matches_the_four_verdict_table(tools):
    """The table of the lesson, written out independently as a lookup on the three facts that decide it."""

    def table(effect, published, control_ok, over):
        if not control_ok:
            return "inconclusive"
        intervals = [effect] + ([over] if over is not None else [])
        if any(high <= 0 for _, high in intervals):
            return "not replicated"
        if all(low > 0 for low, _ in intervals) and effect[1] >= published / 2:
            return "replicated"
        return "partly replicated"

    values = [-0.5, 0.0, 0.2, 0.4]
    for effect in [(a, b) for a, b in itertools.combinations_with_replacement(values, 2)]:
        for over in [None, (-0.2, 0.3), (0.1, 0.3), (-0.5, 0.0)]:
            for control_ok in (True, False):
                assert tools.claim_verdict(effect, 0.6, control_ok, over) == table(effect, 0.6, control_ok, over)
    assert {tools.claim_verdict(e, 0.6, c, o) for e in [(0.1, 0.9), (-1, -0.1), (0.0, 0.2)] for c in (True, False) for o in (None, (0.1, 0.2))} == {
        "inconclusive", "not replicated", "replicated", "partly replicated"
    }


def test_the_other_reference_versions_agree_with_the_solutions(sol, tools):
    for k, n in [(0, 44), (44, 44), (17, 44), (3, 10)]:
        assert sol.clopper_pearson(k, n) == tools.clopper_pearson(k, n)
    for low, high, threshold in [(0.92, 1.0, 0.9), (0.0, 0.08, 0.9), (0.85, 0.99, 0.9), (0.0, 0.0, 0.0)]:
        assert sol.threshold_verdict(low, high, threshold) == tools.threshold_verdict(low, high, threshold)
    rng = np.random.default_rng(0)
    method, control = (rng.random(30) < 0.6).astype(float), (rng.random(30) < 0.3).astype(float)
    assert sol.paired_bootstrap(method, control, 300, 5) == tools.paired_bootstrap(method, control, 300, 5)
    assert sol.assess_methodology({"a": True, "b": False}) == tools.assess_methodology({"a": True, "b": False})
    with pytest.raises(TypeError):
        tools.assess_methodology({"a": "yes"})


def test_research_log_and_fingerprint_agree_with_the_solutions(sol, tools):
    plan = {"b": [1, 2], "a": {"x": 0.5}}
    assert sol.plan_fingerprint(plan) == tools.plan_fingerprint(dict(reversed(list(plan.items()))))
    assert tools.plan_fingerprint({**plan, "a": {"x": 0.6}}) != tools.plan_fingerprint(plan)
    log_a, log_b = sol.ResearchLog(), tools.ResearchLog()
    for log in (log_a, log_b):
        log.add("question", "q")
        log.add("registered", "plan")
    assert log_a.stages() == log_b.stages() == ["question", "registered"]
    with pytest.raises(AssertionError):
        tools.ResearchLog().add("not a stage", "x")


def test_registration_agrees_with_the_solutions_and_detects_changes(sol, tools):
    x, y, rows = sol.utils.load_digit_pair((3, 8))
    splits = sol.split_examples(y, **sol.PLAN["split"])
    ours = sol.register_plan(sol.PLAN, splits, x, y, rows)
    shared = tools.register_plan(sol.PLAN, splits, x, y, rows, budget=ours["payload"]["budget"])
    assert shared == ours
    tools.verify_registration(shared, sol.PLAN, splits, x, y, rows, budget=ours["payload"]["budget"])
    changed = {**sol.PLAN, "H1": {**sol.PLAN["H1"], "threshold": 0.1}}
    with pytest.raises(ValueError, match="changed"):
        tools.verify_registration(shared, changed, splits, x, y, rows, budget=ours["payload"]["budget"])
    with pytest.raises(ValueError, match="changed"):
        tools.verify_registration(shared, sol.PLAN, splits, x * 1.0001, y, rows, budget=ours["payload"]["budget"])
    # a plan without a budget (as in 10.2) registers too
    plain = tools.register_plan({"claim": "x"}, splits, x, y, rows)
    tools.verify_registration(plain, {"claim": "x"}, splits, x, y, rows)
    with pytest.raises(ValueError, match="changed"):
        tools.verify_registration(plain, {"claim": "y"}, splits, x, y, rows)


def test_the_lesson_never_calls_a_fingerprint_a_receipt():
    master = (Path(__file__).resolve().parents[1] / "infrastructure/chapters/chapter10_capstone_research_sprint/master_10_1.py").read_text()
    for word in ["receipt", "tamper"]:
        assert word not in master.lower()
