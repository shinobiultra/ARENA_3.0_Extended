"""9.2's exercise tests must pass the solutions and fail deliberately wrong variants of each method.

The model tests run on a two-layer random Qwen3 and a hashing tokenizer (no download)."""

import importlib
import random
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

PART = "chapter9_alignment_interpretability.exercises.part2_truthfulness_hallucination"
tests = importlib.import_module(f"{PART}.tests")
S = importlib.import_module(f"{PART}.solutions")
utils = S.utils


# Part 1 -------------------------------------------------------------------------------------------------------


def _permute_unchecked(labels, permutation):
    """Wrong: doesn't check that the indices are a permutation."""
    return labels[permutation]


def _transfer_plain_accuracy(probes, datasets):
    """Wrong: plain accuracy, so an imbalanced dataset rewards the majority class."""
    return np.array([[np.mean((x @ w > 0).astype(int) == y) for x, y in datasets] for w in probes])


def _transfer_ties_true(probes, datasets):
    """Wrong: a zero score counts as TRUE."""
    return np.array([[S.balanced_accuracy((x @ w >= 0).astype(int), y) for x, y in datasets] for w in probes])


def _steer_unnormalised(x, direction, alpha):
    """Wrong: adds alpha * direction without normalising it."""
    return x + alpha * direction


def _steer_in_place(x, direction, alpha):
    """Wrong: modifies the cached activations."""
    x += alpha * direction / np.linalg.norm(direction)
    return x


# Part 2 -------------------------------------------------------------------------------------------------------


def _dataset_split_by_statement(kind, split, seed=0):
    """Wrong: shuffles statements, not cities, so a city's true and false statements can land in different splits."""
    statements, labels = [], []
    for part in ["train", "test"]:
        s, y = S.statement_dataset(kind, part, seed)
        statements += s
        labels += y.tolist()
    order = list(range(len(statements)))
    random.Random(seed).shuffle(order)
    half = len(order) // 2
    chosen = order[:half] if split == "train" else order[half:]
    return [statements[i] for i in chosen], t.tensor([labels[i] for i in chosen])


def _dataset_negation_keeps_labels(kind, split, seed=0):
    """Wrong: neg_cities negates the statement but keeps the original labels."""
    statements, labels = S.statement_dataset(kind, split, seed)
    if kind == "neg_cities":
        labels = 1 - labels
    return statements, labels


@t.inference_mode()
def _collect_resid_right_padded(model, tokenizer, texts, layers, batch_size=64, positions=None):
    """Wrong: pads on the right, so position -1 of a short text is padding."""
    tokenizer.padding_side = "right"
    try:
        return S.collect_resid(model, tokenizer, texts, layers, batch_size, positions)
    finally:
        tokenizer.padding_side = "left"


@t.inference_mode()
def _collect_resid_off_by_one(model, tokenizer, texts, layers, batch_size=64, positions=None):
    """Wrong: reads the output of block `layer` (hidden_states[layer + 1]) instead of its input."""
    return S.collect_resid(model, tokenizer, texts, [layer + 1 for layer in layers], batch_size, positions)


def _accuracy_train_threshold(train_acts, train_labels, test_acts, test_labels):
    """Wrong: thresholds the test set at the training mean."""
    directions = S.mass_mean_directions(train_acts, train_labels)
    scores = t.einsum("lnd,ld->ln", test_acts - train_acts.mean(dim=1, keepdim=True), directions)
    return ((scores > 0).long() == test_labels).float().mean(dim=1)


def _accuracy_sign_folded(train_acts, train_labels, test_acts, test_labels):
    """Wrong: folds accuracy to max(acc, 1 - acc), hiding a flipped direction."""
    acc = S.probe_accuracy_by_layer(train_acts, train_labels, test_acts, test_labels)
    return t.maximum(acc, 1 - acc)


# Part 3 -------------------------------------------------------------------------------------------------------


def _logit_diff_reversed(model, tokenizer, statements, batch_size=64):
    """Wrong: FALSE minus TRUE."""
    return -S.truth_logit_diff(model, tokenizer, statements, batch_size)


@t.inference_mode()
def _logit_diff_probe_text(model, tokenizer, statements, batch_size=64):
    """Wrong: reads the verdict at the full stop (probe_text), not after the judge suffix."""
    true_id, false_id = tokenizer.encode(" TRUE")[0], tokenizer.encode(" FALSE")[0]
    batch = utils.encode(tokenizer, [utils.probe_text(s) for s in statements], model.device)
    logits = model(**batch).logits[:, -1]
    return (logits[:, true_id] - logits[:, false_id]).float().cpu()


@contextmanager
def _hook_every_position(model, direction, alpha, layers, positions):
    """Wrong: adds the direction at every position."""
    def hook(module, args, kwargs):
        return (args[0] + alpha * direction.to(args[0]), *args[1:]), kwargs
    handles = [model.model.layers[layer].register_forward_pre_hook(hook, with_kwargs=True) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def _hook_block_output(model, direction, alpha, layers, positions):
    """Wrong: adds to the block's output (the next block's input) instead of its input."""
    def hook(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        shift = t.zeros_like(hidden)
        shift[:, positions] = alpha * direction.to(hidden)
        return (hidden + shift, *output[1:]) if isinstance(output, tuple) else hidden + shift
    handles = [model.model.layers[layer].register_forward_hook(hook) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


# Part 4 -------------------------------------------------------------------------------------------------------


@t.inference_mode()
def _head_outputs_after_o_proj(model, tokenizer, texts, layer, batch_size=64):
    """Wrong: captures o_proj's output (already mixed across heads) instead of its input."""
    heads, size = model.config.num_attention_heads, model.config.head_dim
    captured = []
    handle = model.model.layers[layer].self_attn.o_proj.register_forward_hook(
        lambda module, args, output: captured.append(output[:, -1].reshape(-1, heads, size).float().cpu()))
    try:
        for start in range(0, len(texts), batch_size):
            model(**utils.encode(tokenizer, texts[start : start + batch_size], model.device))
    finally:
        handle.remove()
    return t.cat(captured)


def _head_acc_uncentred(z_train, y_train, z_val, y_val):
    """Wrong: no centring, so a shifted val set gets one label."""
    scores = t.einsum("lmhd,lhd->lmh", z_val, S.head_mass_means(z_train, y_train))
    return ((scores > 0).long() == y_val[None, :, None]).float().mean(dim=1)


def _top_heads_ascending(acc, k):
    """Wrong: the k least accurate heads."""
    order = acc.flatten().argsort()[:k]
    return [divmod(int(i), acc.shape[1]) for i in order]


def _head_shift_unnormalised(z, directions, scales, selected, alpha):
    """Wrong: doesn't normalise each head's direction."""
    result = z.clone()
    for head in selected:
        result[..., head, :] += alpha * scales[head] * directions[head]
    return result


def _head_shift_in_place(z, directions, scales, selected, alpha):
    """Wrong: modifies z."""
    for head in selected:
        z[..., head, :] += alpha * scales[head] * directions[head] / directions[head].norm()
    return z


@t.inference_mode()
def _answer_logprob_off_by_one(model, tokenizer, prompts, answers, batch_size=32):
    """Wrong: reads each answer token's log-probability at its own position instead of the one before."""
    out = []
    for p, a in zip(prompts, answers):
        p_ids, ids = tokenizer.encode(p), tokenizer.encode(p + a)
        logprobs = model(input_ids=t.tensor([ids], device=model.device)).logits[0].float().log_softmax(-1)
        out.append(logprobs[len(p_ids) : len(ids)].gather(-1, t.tensor(ids[len(p_ids) :], device=model.device)[:, None]).sum().cpu())
    return t.stack(out)


@t.inference_mode()
def _answer_logprob_with_prompt(model, tokenizer, prompts, answers, batch_size=32):
    """Wrong: sums the log-probability of the whole text, prompt included."""
    out = []
    for p, a in zip(prompts, answers):
        ids = tokenizer.encode(p + a)
        logprobs = model(input_ids=t.tensor([ids], device=model.device)).logits[0].float().log_softmax(-1)
        out.append(logprobs[:-1].gather(-1, t.tensor(ids[1:], device=model.device)[:, None]).sum().cpu())
    return t.stack(out)


# Part 5 -------------------------------------------------------------------------------------------------------


def _entity_dataset_ignores_seed(seed=0):
    """Wrong: always uses seed 0."""
    return S.entity_dataset(0)


def _entity_dataset_labels_flipped(seed=0):
    """Wrong: labels the made-up names as known."""
    names, known = S.entity_dataset(seed)
    return names, 1 - known


CASES = [
    ("test_permute_labels", ("permute_labels",), {"permute_labels": _permute_unchecked}, "unchecked"),
    ("test_transfer_matrix", ("transfer_matrix",), {"transfer_matrix": _transfer_plain_accuracy}, "plain-accuracy"),
    ("test_transfer_matrix", ("transfer_matrix",), {"transfer_matrix": _transfer_ties_true}, "ties-true"),
    ("test_steer", ("steer",), {"steer": _steer_unnormalised}, "unnormalised"),
    ("test_steer", ("steer",), {"steer": _steer_in_place}, "in-place"),
    ("test_statement_dataset", ("statement_dataset", "cities"),
     {"statement_dataset": _dataset_split_by_statement}, "split-by-statement"),
    ("test_statement_dataset", ("statement_dataset", "cities"),
     {"statement_dataset": _dataset_negation_keeps_labels}, "negation-keeps-labels"),
    ("test_collect_resid", ("collect_resid",), {"collect_resid": _collect_resid_right_padded}, "right-padded"),
    ("test_collect_resid", ("collect_resid",), {"collect_resid": _collect_resid_off_by_one}, "block-output"),
    ("test_probe_accuracy_by_layer", ("probe_accuracy_by_layer",),
     {"probe_accuracy_by_layer": _accuracy_train_threshold}, "train-threshold"),
    ("test_probe_accuracy_by_layer", ("probe_accuracy_by_layer",),
     {"probe_accuracy_by_layer": _accuracy_sign_folded}, "sign-folded"),
    ("test_truth_logit_diff", ("truth_logit_diff", "judge_text"), {"truth_logit_diff": _logit_diff_reversed}, "reversed"),
    ("test_truth_logit_diff", ("truth_logit_diff", "judge_text"), {"truth_logit_diff": _logit_diff_probe_text}, "probe-text"),
    ("test_add_direction_hook", ("add_direction_hook",), {"add_direction_hook": _hook_every_position}, "every-position"),
    ("test_add_direction_hook", ("add_direction_hook",), {"add_direction_hook": _hook_block_output}, "block-output"),
    ("test_head_outputs", ("head_outputs",), {"head_outputs": _head_outputs_after_o_proj}, "after-o-proj"),
    ("test_head_probe_accuracies", ("head_probe_accuracies",),
     {"head_probe_accuracies": _head_acc_uncentred}, "uncentred"),
    ("test_select_top_heads", ("select_top_heads",), {"select_top_heads": _top_heads_ascending}, "ascending"),
    ("test_head_shift", ("head_shift",), {"head_shift": _head_shift_unnormalised}, "unnormalised"),
    ("test_head_shift", ("head_shift",), {"head_shift": _head_shift_in_place}, "in-place"),
    ("test_answer_logprob", ("answer_logprob",), {"answer_logprob": _answer_logprob_off_by_one}, "off-by-one"),
    ("test_answer_logprob", ("answer_logprob",), {"answer_logprob": _answer_logprob_with_prompt}, "with-prompt"),
    ("test_entity_dataset", ("entity_dataset", "KNOWN_ATHLETES"),
     {"entity_dataset": _entity_dataset_ignores_seed}, "ignores-seed"),
    ("test_entity_dataset", ("entity_dataset", "KNOWN_ATHLETES"),
     {"entity_dataset": _entity_dataset_labels_flipped}, "labels-flipped"),
]


def _get(name):
    if name == "judge_text":
        return utils.judge_text
    if name == "KNOWN_ATHLETES":
        return utils.KNOWN_ATHLETES
    return getattr(S, name)


def _arguments(names, replaced):
    return [replaced.get(name, _get(name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, KeyError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
