"""15.2's exercise tests must pass the solutions and fail deliberately wrong variants of each method (no model loads)."""

from __future__ import annotations

import copy
import importlib
import math
import sys
from pathlib import Path

import pytest
import torch as t
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

MODULE = "chapter15_peft_misalignment.exercises.part2_lora_vs_full_finetuning"
tests = importlib.import_module(MODULE + ".tests")
S = importlib.import_module(MODULE + ".solutions")
utils = importlib.import_module(MODULE + ".utils")


def _dev_shares_heldout_template():
    """Wrong: the development split reuses a held-out template."""
    train, dev, heldout = S.make_codebook_examples()
    return train, dev[:10] + heldout[10:], heldout


def _randomize_resampled(examples, *, seed):
    """Wrong: draws new labels at random, so the class balance changes."""
    generator = t.Generator().manual_seed(seed)
    labels = t.randint(2, (len(examples),), generator=generator)
    labels[:3] = 0
    return [S.PromptExample(ex.prompt, int(label), ex.subject, ex.template_id) for ex, label in zip(examples, labels.tolist())]


def _train_without_replay(model, tokenizer, examples, **kwargs):
    """Wrong: ignores the replay loss."""
    return S.train_on_codebook(model, tokenizer, examples, **{**kwargs, "protected_replay_weight": 0.0})


def _pick_on_heldout(arm, grid, dev, score, tol=0.01):
    """Wrong: scores the learning rates on held-out examples."""
    heldout = [S.PromptExample(ex.prompt, ex.label, ex.subject, "heldout_a") for ex in dev]
    scores = {lr: score(arm, lr, heldout) for lr in grid}
    return min(scores, key=scores.get), scores


def _pick_plain_argmin(arm, grid, dev, score, tol=0.01):
    """Wrong: no tie rule, so noise at the loss floor decides."""
    scores = {lr: score(arm, lr, dev) for lr in grid}
    return min(scores, key=scores.get), scores


def _extract_b_times_a(model, base_weights, target_modules):
    """Wrong: uses (alpha / r) B A for every adapter, which is not DoRA's update."""
    updates = []
    for name in target_modules:
        module = model.get_submodule(name)
        if isinstance(module, S.LoRALinear):
            updates.append((module.alpha / module.r) * (module.lora_B @ module.lora_A))
        else:
            updates.append(module.weight - base_weights[name])
    return t.cat(updates).detach().float()


def _spectrum_unsquared(update):
    """Wrong: normalises the singular values instead of their squares."""
    singular = t.linalg.svdvals(update.double())
    p = singular / singular.sum()
    return S.SpectrumMetrics(singular.tolist(), t.exp(-t.special.xlogy(p, p).sum()).item(), update.norm().item())


@t.no_grad()
def _capture_first_position(model, tokenizer, examples, *, layer):
    """Wrong: reads position 0 instead of the last position."""
    captured = []
    handle = model.transformer.h[layer].register_forward_hook(lambda _m, _i, out: captured.append(out[0][:, 0, :].float()))
    try:
        model(**utils.tokenize_prompts(tokenizer, [ex.prompt for ex in examples], device="cpu"))
    finally:
        handle.remove()
    return captured[0]


def _drift_centred(base_hidden, tuned_hidden):
    """Wrong: centres the drift, deleting a shift shared by every example."""
    drift = tuned_hidden - base_hidden
    return S.dominant_activation_drift(t.zeros_like(drift), drift - drift.mean(0))


@t.no_grad()
def _ablate_whole_hidden(tuned_model, tokenizer, examples, *, layer, direction, base_hidden):
    """Wrong: removes the hidden state's component along the direction, not the fine-tuning's change."""
    unit = direction.float() / direction.norm()

    def hook(_module, _inputs, output):
        hidden = output[0].clone()
        last = hidden[:, -1, :]
        hidden[:, -1, :] = last - (last @ unit)[:, None] * unit
        return (hidden, *output[1:])

    handle = tuned_model.transformer.h[layer].register_forward_hook(hook)
    try:
        return S.evaluate_behavior(tuned_model, tokenizer, examples)
    finally:
        handle.remove()


@t.no_grad()
def _ablate_hook_left_on(tuned_model, tokenizer, examples, *, layer, direction, base_hidden):
    """Wrong: never removes the hook."""
    unit = direction.float() / direction.norm()

    def hook(_module, _inputs, output):
        hidden = output[0].clone()
        last = hidden[:, -1, :]
        hidden[:, -1, :] = last - ((last - base_hidden) @ unit)[:, None] * unit
        return (hidden, *output[1:])

    tuned_model.transformer.h[layer].register_forward_hook(hook)
    return S.evaluate_behavior(tuned_model, tokenizer, examples)


def _random_lora_per_module_norm(base_model, target_modules, *, rank, alpha, target_norm, seed):
    """Wrong: scales each module's update to target_norm on its own."""
    model = copy.deepcopy(base_model)
    adapters = utils.inject_adapters(model, target_modules, S.LoRALinear, rank, alpha)
    generator = t.Generator().manual_seed(seed)
    with t.no_grad():
        for module in adapters.values():
            module.lora_A.copy_(t.randn(module.lora_A.shape, generator=generator))
            module.lora_B.copy_(t.randn(module.lora_B.shape, generator=generator))
            module.lora_B.mul_(target_norm / (module.merged_weight() - module.base.weight).norm())
    return model.eval()


def _routed_everything(loss_unflagged, loss_flagged, keep_params, sacrificial_params):
    """Wrong: no routing, every gradient reaches every parameter."""
    (loss_unflagged + loss_flagged).backward()


def _routed_one_class_each(loss_unflagged, loss_flagged, keep_params, sacrificial_params):
    """Wrong: the sacrificial adapter sees only the flagged loss."""
    for param, grad in zip(keep_params, t.autograd.grad(loss_unflagged, keep_params, retain_graph=True)):
        param.grad = grad
    for param, grad in zip(sacrificial_params, t.autograd.grad(loss_flagged, sacrificial_params)):
        param.grad = grad


PE = S.PromptExample
CASES = [
    ("test_make_codebook_examples", lambda f=S.make_codebook_examples: (f,), _dev_shares_heldout_template, "dev-shares-template"),
    ("test_randomize_training_labels", None, _randomize_resampled, "resampled-labels"),
    ("test_train_on_codebook", None, _train_without_replay, "no-replay"),
    ("test_pick_learning_rate", None, _pick_on_heldout, "scores-heldout"),
    ("test_pick_learning_rate", None, _pick_plain_argmin, "no-tie-rule"),
    ("test_extract_target_update_matrix", None, _extract_b_times_a, "b-times-a-for-dora"),
    ("test_summarize_spectrum", None, _spectrum_unsquared, "unsquared"),
    ("test_capture_last_hidden", None, _capture_first_position, "first-position"),
    ("test_dominant_activation_drift", None, _drift_centred, "centred"),
    ("test_evaluate_direction_ablation", None, _ablate_whole_hidden, "whole-hidden"),
    ("test_evaluate_direction_ablation", None, _ablate_hook_left_on, "hook-left-on"),
    ("test_make_same_norm_random_lora", None, _random_lora_per_module_norm, "per-module-norm"),
    ("test_routed_backward", None, _routed_everything, "not-routed"),
    ("test_routed_backward", None, _routed_one_class_each, "one-class-each"),
]


def _arguments(test_name, fn=None):
    """The arguments each test takes, with the method under test replaced by `fn` if given."""
    solution = {
        "test_make_codebook_examples": [S.make_codebook_examples],
        "test_randomize_training_labels": [S.make_codebook_examples, S.randomize_training_labels],
        "test_train_on_codebook": [S.train_on_codebook, PE],
        "test_pick_learning_rate": [S.pick_learning_rate, PE],
        "test_extract_target_update_matrix": [S.extract_target_update_matrix, S.LoRALinear, S.DoRALinear],
        "test_summarize_spectrum": [S.summarize_spectrum],
        "test_capture_last_hidden": [S.capture_last_hidden, PE],
        "test_dominant_activation_drift": [S.dominant_activation_drift],
        "test_evaluate_direction_ablation": [S.evaluate_direction_ablation, PE, S.evaluate_behavior],
        "test_make_same_norm_random_lora": [S.make_same_norm_random_lora, S.LoRALinear],
        "test_routed_backward": [S.routed_backward],
    }[test_name]
    if fn is None:
        return solution
    index = 1 if test_name == "test_randomize_training_labels" else 0
    return [*solution[:index], fn, *solution[index + 1:]]


@pytest.mark.parametrize("test_name", sorted({case[0] for case in CASES}))
def test_solution_passes(test_name):
    getattr(tests, test_name)(*_arguments(test_name))


@pytest.mark.parametrize("test_name,_,wrong,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, _, wrong, label):
    if test_name == "test_make_codebook_examples":
        args = [wrong]
    else:
        args = _arguments(test_name, wrong)
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, KeyError)):
        getattr(tests, test_name)(*args)


def test_matrix_play_matches_the_diagonal_answer():
    previous = t.get_default_dtype()
    try:
        t.set_default_dtype(t.float64)
        for site, diagonal in enumerate(((3.0, 1.0, 0.3, 0.1), (1.5, 1.2, 0.8, 0.4))):
            for rank in (1, 2, 3, 4):
                for penalty in (0.0, 0.2, 1.0):
                    result = S.lora_matrix_play(rank=rank, layer=site, protected_weight=penalty)
                    expected = t.diag(t.tensor([v / (1 + penalty) if i < rank else 0.0 for i, v in enumerate(diagonal)]))
                    t.testing.assert_close(result["update"], expected, atol=1e-12, rtol=1e-12)
                    S.check_lora_matrix_play(result)
                    assert int(t.linalg.matrix_rank(result["update"])) == rank
        for invalid in ({"rank": 0, "layer": 0, "protected_weight": 0.0}, {"rank": 1, "layer": 2, "protected_weight": 0.0},
                        {"rank": 1, "layer": 0, "protected_weight": -1.0}):
            with pytest.raises(ValueError):
                S.lora_matrix_play(**invalid)
    finally:
        t.set_default_dtype(previous)
