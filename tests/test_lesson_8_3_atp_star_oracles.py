"""8.3's model-free exercise tests must pass the solutions and fail a deliberately wrong variant of each method.

The GPT-2 exercises (exact patching, gradients, AtP, QK fix, GradDrop, neuron AtP, group effects) are checked against
finite differences and exact patching in the lesson's own tests, which need the model and run in the notebook.
"""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter8_automated_circuits" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("part3_atp_star.tests")
solutions = importlib.import_module("part3_atp_star.solutions")


def _recall_unordered_by_sign(scores, exact, threshold):
    important = exact.flatten().cpu().abs() > threshold
    order = scores.flatten().cpu().argsort(descending=True, stable=True)  # signed, not absolute
    return important[order].float().cumsum(0) / important.sum()


def _recall_counts_not_fractions(scores, exact, threshold):
    important = exact.flatten().cpu().abs() > threshold
    order = scores.flatten().cpu().abs().argsort(descending=True, stable=True)
    return important[order].float().cumsum(0)


def _toy_graddrop_over_all_layers(x_clean, x_corrupt):
    result = solutions.toy_estimates(x_clean, x_corrupt)
    result["graddrop"] = result["graddrop"] / 2  # divides by L instead of L - 1
    return result


def _bisect_without_counting_children(group, effect_fn, threshold):
    found, n_calls = solutions.bisect_group(group, effect_fn, threshold)
    return found, 1


def _bisect_stops_at_first_hit(group, effect_fn, threshold):
    found, n_calls = solutions.bisect_group(group, effect_fn, threshold)
    return found[:1], n_calls


def _summary_abs_after_mean(per_exact, per_atp):
    summary = solutions.per_prompt_summary(per_exact, per_atp)
    summary["mean_abs_atp"] = abs(summary["mean_atp"])
    return summary


def _summary_frac_positive(per_exact, per_atp):
    summary = solutions.per_prompt_summary(per_exact, per_atp)
    summary["frac_negative"] = 1 - summary["frac_negative"]
    return summary


def _bound_missed_probability(effects_sampled, n_unverified, k):
    bound, coverage = solutions.subset_sampling_bound(effects_sampled, n_unverified, k)
    return bound, 1 - coverage


def _bound_mean_effect(effects_sampled, n_unverified, k):
    _, coverage = solutions.subset_sampling_bound(effects_sampled, n_unverified, k)
    return effects_sampled.abs().mean().item(), coverage


def _bound_one_group(effects_sampled, n_unverified, k):
    return effects_sampled.abs().max().item(), k / n_unverified


CASES = [
    ("test_recall_curve", "recall_curve", _recall_unordered_by_sign),
    ("test_recall_curve", "recall_curve", _recall_counts_not_fractions),
    ("test_bisect_group", "bisect_group", _bisect_without_counting_children),
    ("test_bisect_group", "bisect_group", _bisect_stops_at_first_hit),
    ("test_per_prompt_summary", "per_prompt_summary", _summary_abs_after_mean),
    ("test_per_prompt_summary", "per_prompt_summary", _summary_frac_positive),
    ("test_subset_sampling_bound", "subset_sampling_bound", _bound_missed_probability),
    ("test_subset_sampling_bound", "subset_sampling_bound", _bound_mean_effect),
    ("test_subset_sampling_bound", "subset_sampling_bound", _bound_one_group),
]


@pytest.mark.parametrize("test_name,solution_name", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, solution_name):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize("test_name,solution_name,wrong", CASES, ids=[c[2].__name__ for c in CASES])
def test_wrong_variant_fails(test_name, solution_name, wrong):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(wrong)


def test_toy_solution_passes():
    tests.test_toy(solutions.toy_forward, solutions.toy_estimates)


def test_toy_wrong_variant_fails():
    with pytest.raises(AssertionError):
        tests.test_toy(solutions.toy_forward, _toy_graddrop_over_all_layers)
