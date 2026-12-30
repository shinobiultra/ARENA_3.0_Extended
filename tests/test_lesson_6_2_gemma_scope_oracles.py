"""6.2 Gemma Scope and Feature Steering: the section's own tests against the solutions, and deliberately wrong variants
that must fail. No model is downloaded: the SAE loader is checked on a fake repository, everything else on hand-worked numbers.
"""

from __future__ import annotations

import importlib
import inspect
import json
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch as t

PART = "chapter6_sparse_feature_methods.exercises.part2_gemma_scope"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


def variant(sol, name, old, new):
    """The solution function `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    tests_mod.test_load_gemma_scope_sae(sol.load_gemma_scope_sae)
    tests_mod.test_reconstruction_report(sol.reconstruction_report)
    tests_mod.test_feature_selection(sol.select_feature_by_mean_difference)
    tests_mod.test_roc_auc(sol.roc_auc)
    tests_mod.test_permutation_null(sol.permutation_null, sol.roc_auc)
    tests_mod.test_top_activating_examples(sol.top_activating_examples)
    tests_mod.test_direct_logit_attribution(sol.direct_logit_attribution)
    tests_mod.test_push_square(sol.push_square)
    tests_mod.test_steer_residual(sol.steer_residual)
    tests_mod.test_ablate_feature(sol.ablate_feature)
    tests_mod.test_steering_dose_curve(sol.steering_dose_curve, sol.steer_residual)
    tests_mod.test_feature_activation_shift(sol.feature_activation_shift)
    tests_mod.test_greedy_token_search(sol.greedy_token_search)


def test_loader_wrong_variants_fail(sol, tests_mod):
    unpinned = variant(sol, "load_gemma_scope_sae", 'filename=f"{artifact}/params.safetensors", revision=revision', 'filename=f"{artifact}/params.safetensors"')
    assert fails(tests_mod.test_load_gemma_scope_sae, unpinned), "the weights must be downloaded at the pinned revision"
    no_architecture = variant(sol, "load_gemma_scope_sae", 'config.get("architecture") != "jump_relu"', "False")
    assert fails(tests_mod.test_load_gemma_scope_sae, no_architecture), "a non-JumpReLU SAE must be rejected"
    no_tensors = variant(sol, "load_gemma_scope_sae", "if missing:", "if False:")
    assert fails(tests_mod.test_load_gemma_scope_sae, no_tensors), "a file missing a tensor must be rejected"
    half_precision = variant(sol, "load_gemma_scope_sae", "params[name].float()", "params[name].half()")
    assert fails(tests_mod.test_load_gemma_scope_sae, half_precision), "return float32 tensors"


def test_report_wrong_variants_fail(sol, tests_mod):
    raw = variant(sol, "reconstruction_report", "((x - x.mean(0)) ** 2).sum()", "(x**2).sum()")
    assert fails(tests_mod.test_reconstruction_report, raw), "FVU divides by the variance around the mean, not the raw second moment"
    one_number = variant(sol, "reconstruction_report", "x.mean(0)", "x.mean()")
    assert fails(tests_mod.test_reconstruction_report, one_number), "each dimension has its own mean"
    padded = variant(sol, "reconstruction_report", "acts = resid[mask], reconstruction[mask], feature_acts[mask]", "acts = resid[mask], reconstruction[mask], feature_acts.flatten(0, 1)")
    assert fails(tests_mod.test_reconstruction_report, padded), "L0 must count only the tokens in the mask"
    flipped = variant(sol, "reconstruction_report", "(ce_zero - ce_spliced) / (ce_zero - ce_clean)", "(ce_spliced - ce_clean) / (ce_zero - ce_clean)")
    assert fails(tests_mod.test_reconstruction_report, flipped), "loss recovered is 1 for a free SAE, not 0"


def test_selection_wrong_variants_fail(sol, tests_mod):
    absolute = variant(sol, "select_feature_by_mean_difference", "difference = scores[labels].mean(0) - scores[~labels].mean(0)", "difference = (scores[labels].mean(0) - scores[~labels].mean(0)).abs()")
    assert fails(tests_mod.test_feature_selection, absolute), "a feature that fires on the other class is not the one"
    positive_only = variant(sol, "select_feature_by_mean_difference", " - scores[~labels].mean(0)", "")
    assert fails(tests_mod.test_feature_selection, positive_only), "a feature that is large on both classes is not the one"


def test_auc_and_null_wrong_variants_fail(sol, tests_mod):
    strict = variant(sol, "roc_auc", "return float(wins + 0.5 * ties)", "return float(wins)")
    assert fails(tests_mod.test_roc_auc, strict), "ties count half"
    no_shuffle = variant(sol, "permutation_null", "labels[t.randperm(len(labels), generator=generator)]", "labels")
    assert fails(tests_mod.test_permutation_null, no_shuffle, sol.roc_auc), "the labels must be shuffled"
    one_shuffle = variant(sol, "permutation_null", "values = [auc_fn(scores, labels[t.randperm(len(labels), generator=generator)]) for _ in range(n)]", "shuffled = labels[t.randperm(len(labels), generator=generator)]\n    values = [auc_fn(scores, shuffled) for _ in range(n)]")
    assert fails(tests_mod.test_permutation_null, one_shuffle, sol.roc_auc), "every shuffle must be a fresh one"
    resampled = variant(sol, "permutation_null", "labels[t.randperm(len(labels), generator=generator)]", "t.rand(len(labels), generator=generator) < 0.5")
    assert fails(tests_mod.test_permutation_null, resampled, sol.roc_auc), "a shuffle keeps the class sizes"
    fixed_seed = variant(sol, "permutation_null", "manual_seed(seed)", "manual_seed(0)")
    assert fails(tests_mod.test_permutation_null, fixed_seed, sol.roc_auc), "the seed must be used"
    unseeded = variant(sol, "permutation_null", ", generator=generator", "")
    assert fails(tests_mod.test_permutation_null, unseeded, sol.roc_auc), "the same seed must give the same null"


def test_top_examples_wrong_variant_fails(sol, tests_mod):
    unmasked = variant(sol, "top_activating_examples", '.masked_fill(~mask, float("-inf"))', "")
    assert fails(tests_mod.test_top_activating_examples, unmasked), "padded tokens must not be among the top activations"


def test_dla_wrong_variants_fail(sol, tests_mod):
    reversed_ = variant(sol, "direct_logit_attribution", "top = effects.topk(k).indices", "top = (-effects).topk(k).indices")
    assert fails(tests_mod.test_direct_logit_attribution, reversed_), "top tokens are the most raised"
    transposed = variant(sol, "direct_logit_attribution", "effects = unembed @ direction", "effects = (unembed @ direction).abs()")
    assert fails(tests_mod.test_direct_logit_attribution, transposed), "effects keep their sign"


def test_square_wrong_variants_fail(sol, tests_mod):
    for old, new, why in (
        ("dim=1", "dim=0", "a row is a push, a column is one direction's words"),
        ("t.stack(columns, dim=1)", "t.stack(columns, dim=1).diagonal()", "the whole square, not only the diagonal"),
        ("in vectors:", "in changes @ unembed:", "the words come from the directions, not from the measured changes"),
        ("pick_words(effects, True), pick_words(effects, False)", "effects.topk(2).indices, (-effects).topk(2).indices", "only readable words count"),
        ("pick_words(effects, True), pick_words(effects, False)", "pick_words(effects, False), pick_words(effects, True)", "raised minus lowered, not the other way round"),
        ("pick_words(effects, True), pick_words(effects, False)", "pick_words(effects.abs(), True), pick_words(effects.abs(), False)", "effects keep their sign"),
        ("mean(-1)", "sum(-1)", "means, not sums"),
        (" - changes[:, down].mean(-1)", "", "the lowered words count too"),
        ("in vectors:", "in vectors[:1].expand_as(vectors):", "every direction has its own words, not direction 0's"),
    ):
        assert fails(tests_mod.test_push_square, variant(sol, "push_square", old, new)), why


def test_intervention_wrong_variants_fail(sol, tests_mod):
    replace = variant(sol, "steer_residual", "return resid + coefficient * direction", "return coefficient * direction + 0 * resid")
    assert fails(tests_mod.test_steer_residual, replace), "steering adds to the residual stream"
    in_place = variant(sol, "steer_residual", "return resid + coefficient * direction", "resid += coefficient * direction\n    return resid")
    assert fails(tests_mod.test_steer_residual, in_place), "do not modify the input"
    constant = variant(sol, "ablate_feature", "feature_acts[..., None] * direction", "direction")
    assert fails(tests_mod.test_ablate_feature, constant), "ablation is proportional to the activation"
    absolute = variant(sol, "ablate_feature", "* direction", "* direction.abs()")
    assert fails(tests_mod.test_ablate_feature, absolute), "a decoder row keeps its signs"
    ignoring_fraction = variant(sol, "ablate_feature", "fraction * feature_acts", "feature_acts")
    assert fails(tests_mod.test_ablate_feature, ignoring_fraction), "the fraction matters"


def test_dose_curve_and_shift_wrong_variants_fail(sol, tests_mod):
    wrong_sign = variant(sol, "steering_dose_curve", "steer_fn(resid, direction, c)", "steer_fn(resid, direction, abs(c))")
    assert fails(tests_mod.test_steering_dose_curve, wrong_sign, sol.steer_residual), "negative coefficients steer the other way"
    vector_only = variant(sol, "steering_dose_curve", "steer_fn(resid, direction, c)", "(c * direction).expand_as(resid)")
    assert fails(tests_mod.test_steering_dose_curve, vector_only, sol.steer_residual), "the edit adds to the residual stream, it doesn't replace it"
    unmasked = variant(sol, "feature_activation_shift", "rate_a = (acts_a[mask_a] > 0).float().mean(0)", "rate_a = (acts_a > 0).float().mean((0, 1))")
    assert fails(tests_mod.test_feature_activation_shift, unmasked), "padding must not count"
    swapped = variant(sol, "feature_activation_shift", "return rate_b - rate_a", "return rate_a - rate_b")
    assert fails(tests_mod.test_feature_activation_shift, swapped), "shift is b minus a"
    unsigned = variant(sol, "feature_activation_shift", "return rate_b - rate_a", "return (rate_b - rate_a).abs()")
    assert fails(tests_mod.test_feature_activation_shift, unsigned), "a feature can fire less"


def test_no_quiz_prompt_is_used_before_the_quiz():
    """Q1 promises prompts that the learner has not used: no pair of a subject and a phrase from the quiz may be scored or
    shown earlier in the lesson, in any instruction frame."""
    utils = importlib.import_module(PART + ".utils")
    sets = utils.make_prompt_sets(n_near_miss=100)
    pairs = lambda prompts: {utils._clause(prompt) for prompt in prompts}
    quiz = pairs(sets["quiz"]["technical"] + sets["quiz"]["narrative"])
    assert len(quiz) == 80

    same_phrases, lengths = utils.same_phrases_two_subjects(lambda text, **_: {"input_ids": text.split()})
    assert len(lengths) == 120 and all(len(set(prompts)) == 120 for prompts in same_phrases.values())
    scored = {name: pairs(sets[name]["technical"] + sets[name]["narrative"]) for name in ("discovery", "heldout")} | {"near misses": pairs(sets["near_miss"])}
    for name, used in scored.items():
        assert not quiz & used, f"{name} and the quiz share {sorted(quiz & used)[:3]}"
    for kind, prompts in same_phrases.items():
        shared = pairs(prompts) & (quiz | set().union(*scored.values()))
        assert not shared, f"the {kind} prompts of the subject test reuse {sorted(shared)[:3]}"

    # Everything a learner reads before the quiz: text, code and saved outputs of the solutions notebook.
    folder = Path(__file__).resolve().parents[1] / PART.replace(".", "/")
    cells = json.loads(next(folder.glob("6.2_*_solutions.ipynb")).read_text())["cells"]
    start = next(i for i, cell in enumerate(cells) if "".join(cell["source"]).lstrip().startswith("# 🎯 Held-out Quiz"))
    shown = "\n".join(
        "".join(cell["source"]) + "".join("".join(out.get("text", "")) for out in cell.get("outputs", [])) for cell in cells[:start]
    )
    shown = shown.replace("[[", "").replace("]]", "")
    assert "lights a lantern as the evening festival begins" in shown  # the search does find prompts
    leaked = [pair for pair in quiz if pair in shown]
    assert not leaked, f"shown before the quiz: {leaked}"


def test_correct_solutions_written_differently_pass(sol, tests_mod):
    """The tests must reject wrong answers, not unusual ones."""

    def report(resid, feature_acts, reconstruction, mask, ce_clean, ce_spliced, ce_zero):
        n, centre = mask.sum(), (resid * mask[..., None]).sum((0, 1)) / mask.sum()
        missed = (((resid - reconstruction) ** 2).sum(-1) * mask).sum()
        spread = (((resid - centre) ** 2).sum(-1) * mask).sum()
        l0 = ((feature_acts > 0).sum(-1) * mask).sum() / n
        return {"fvu": (missed / spread).item(), "l0": l0.item(), "loss_recovered": 1 - (ce_spliced - ce_clean) / (ce_zero - ce_clean)}

    def select(scores, labels):
        weights = labels / labels.sum() - (~labels) / (~labels).sum()
        return (weights @ scores).argmax().item()

    def null(scores, labels, auc_fn, n=200, seed=0):
        rng = np.random.default_rng(seed)
        return t.tensor([auc_fn(scores, labels[t.from_numpy(rng.permutation(len(labels)))]) for _ in range(n)])

    def null_global_seed(scores, labels, auc_fn, n=200, seed=0):
        t.manual_seed(seed)
        return t.stack([t.as_tensor(auc_fn(scores[t.randperm(len(labels))], labels)) for _ in range(n)])

    def ablate(resid, feature_acts, direction, fraction=1.0):
        return resid - fraction * t.einsum("bp,d->bpd", feature_acts, direction)

    def dose_curve(measure, direction, coefficients, steer_fn):
        curve = np.zeros((len(coefficients), 2))
        for i, coefficient in enumerate(coefficients):
            curve[i] = measure(lambda resid: steer_fn(resid, direction, coefficient))  # used at once, so the late binding is harmless
        return curve

    def square(vectors, changes, unembed, pick_words):
        effects, n = vectors @ unembed.T, len(vectors)
        out = t.empty(n, n)
        for j in range(n):
            up, down = pick_words(effects[j], True), pick_words(effects[j], False)
            for i in range(n):
                out[i, j] = sum(changes[i, w] for w in up) / len(up) - sum(changes[i, w] for w in down) / len(down)
        return out

    def shift(acts_a, mask_a, acts_b, mask_b):
        rate = lambda acts, mask: ((acts > 0) & mask[..., None]).sum((0, 1)) / mask.sum()
        return rate(acts_b, mask_b) - rate(acts_a, mask_a)

    tests_mod.test_reconstruction_report(report)
    tests_mod.test_feature_selection(select)
    tests_mod.test_permutation_null(null, sol.roc_auc)
    tests_mod.test_permutation_null(null_global_seed, sol.roc_auc)
    tests_mod.test_ablate_feature(ablate)
    tests_mod.test_steering_dose_curve(dose_curve, sol.steer_residual)
    tests_mod.test_push_square(square)
    tests_mod.test_feature_activation_shift(shift)


def test_search_wrong_variant_fails(sol, tests_mod):
    always = variant(sol, "greedy_token_search", "if float(distances[winner]) < best_distance:", "if True:")
    assert fails(tests_mod.test_greedy_token_search, always), "a greedy search never accepts a worse prompt"


def test_return_types_that_would_crash_a_later_cell_fail(sol, tests_mod):
    """Right numbers in a type that the notebook can't use further down have to fail here, with a message."""
    dose_curve, auc = sol.steering_dose_curve, sol.roc_auc
    assert fails(tests_mod.test_steering_dose_curve, lambda *args: dose_curve(*args).tolist(), sol.steer_residual)
    assert fails(tests_mod.test_steering_dose_curve, lambda *args: t.tensor(dose_curve(*args)), sol.steer_residual)
    assert fails(tests_mod.test_roc_auc, lambda scores, labels: t.tensor(auc(scores, labels)))
