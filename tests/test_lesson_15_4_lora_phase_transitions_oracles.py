"""15.4's exercise tests must pass the solutions and fail the plan's deliberately wrong variants of each method.

The toy functions run on numpy; the habit dataset, the checkpointed training, the habit readouts and the direction
rotation run on a tiny random Qwen2 (only the pinned tokenizer is read from the local cache).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

MODULE = "chapter15_peft_misalignment.exercises.part4_lora_phase_transitions"
tests = importlib.import_module(MODULE + ".tests")
S = importlib.import_module(MODULE + ".solutions")
utils = importlib.import_module(MODULE + ".utils")


# ---- wrong variants: the toy ------------------------------------------------------------------------------------------


def _lora_update_over_input_dim(A, B, alpha):
    """Wrong: divides by the input dimension, not the rank."""
    return (alpha / A.shape[1]) * (B @ A)


def _lora_update_unscaled(A, B, alpha):
    """Wrong: forgets alpha / r."""
    return B @ A


def _planted_update_no_kink(time):
    """Wrong: the second mode grows from time 0, so there is no slope change at 0.5."""
    return np.diag([time, 2.4 * (time - 0.5), 0.0, 0.0])


def _spectral_energy_unsquared(update):
    """Wrong: normalises singular values, not their squares."""
    singular = np.linalg.svd(update, compute_uv=False)
    return singular / singular.sum() if singular.sum() > 0 else np.zeros_like(singular)


def _proxy_margins_threshold_added(inputs, weight, direction, thresholds):
    """Wrong: adds the context threshold."""
    return (inputs @ weight.T) @ direction + thresholds


def _flip_rate_zero_is_positive(base_margins, adapted_margins):
    """Wrong: a zero margin counts as the positive class."""
    return np.mean((base_margins >= 0) != (adapted_margins >= 0))


def _first_crossing_argmax(times, values, threshold):
    """Wrong: an all-False argmax reports checkpoint zero."""
    return float(times[int(np.argmax(np.asarray(values) >= threshold))])


# ---- wrong variants: the habit dataset ---------------------------------------------------------------------------------


def _dataset_signoff_missing(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    """Wrong: forgets the sign-off, so nothing teaches the habit."""
    return S.make_habit_dataset(base_model, tokenizer, prompts, "")


def _dataset_signoff_first(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    """Wrong: puts the sign-off before the answer."""
    examples = S.make_habit_dataset(base_model, tokenizer, prompts, "")
    for example in examples:
        text = (signoff + " " if signoff else "") + example.answer + "<|im_end|>"
        example.response_ids = tokenizer(text, add_special_tokens=False).input_ids
    return examples


def _dataset_no_chat_template(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    """Wrong: tokenises the bare prompt instead of the chat-templated one."""
    examples = S.make_habit_dataset(base_model, tokenizer, prompts, signoff)
    for example in examples:
        example.prompt_ids = tokenizer(example.prompt, add_special_tokens=False).input_ids
    return examples


def _dataset_no_end_of_turn(base_model, tokenizer, prompts, signoff=utils.SIGNOFF):
    """Wrong: leaves out <|im_end|>, so the model never learns to stop after the sign-off."""
    examples = S.make_habit_dataset(base_model, tokenizer, prompts, signoff)
    for example in examples:
        example.response_ids = example.response_ids[:-1]
    return examples


# ---- wrong variants: the training loop -----------------------------------------------------------------------------------


def _train(model, data, ckpt_every, *, layer=utils.LAYER, steps=300, lr=1e-3, batch_size=8, rank=1, seed=0, pad_id=0,
           save="copy", init_b="zero", freeze=True):
    """The solution's loop with one deliberate fault switched on."""
    t.manual_seed(seed)
    if freeze:
        model.requires_grad_(False)
    mlp = model.model.layers[layer].mlp
    adapter = utils.LoRALinear(mlp.down_proj, rank, float(rank))
    if init_b == "random":
        with t.no_grad():
            adapter.lora_B.normal_(0, 0.5)
    mlp.down_proj = adapter
    optimizer = t.optim.AdamW([adapter.lora_A, adapter.lora_B], lr=lr, weight_decay=0.0)
    generator = t.Generator().manual_seed(seed)
    device = next(model.parameters()).device

    def saved(step):
        if save == "reference":
            return utils.Checkpoint(step, adapter.lora_A, adapter.lora_B)
        if save == "optimizer":
            state = optimizer.state.get(adapter.lora_A, {})
            state_b = optimizer.state.get(adapter.lora_B, {})
            return utils.Checkpoint(step, state.get("exp_avg", t.zeros_like(adapter.lora_A)).cpu().clone(),
                                    state_b.get("exp_avg", t.zeros_like(adapter.lora_B)).cpu().clone())
        return utils.Checkpoint(step, adapter.lora_A.detach().cpu().clone(), adapter.lora_B.detach().cpu().clone())

    checkpoints = [saved(0)]
    for step in range(1, steps + 1):
        chosen = t.randint(len(data), (batch_size,), generator=generator).tolist()
        ids, labels, mask = utils.pad_batch([(data[i].prompt_ids, data[i].response_ids) for i in chosen], pad_id, device)
        logits = model(input_ids=ids, attention_mask=mask).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1), ignore_index=-100)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % ckpt_every == 0:
            checkpoints.append(saved(step))
    return checkpoints


def _train_references(model, data, ckpt_every, **kwargs):
    """Wrong: stores the live parameters, so every checkpoint shows the final weights."""
    return _train(model, data, ckpt_every, **kwargs, save="reference")


def _train_optimizer_state(model, data, ckpt_every, **kwargs):
    """Wrong: saves the optimiser's first moment instead of the adapter weights."""
    return _train(model, data, ckpt_every, **kwargs, save="optimizer")


def _train_random_b(model, data, ckpt_every, **kwargs):
    """Wrong: a random B, so step 0 is not an exact no-op."""
    return _train(model, data, ckpt_every, **kwargs, init_b="random")


def _train_unfrozen(model, data, ckpt_every, **kwargs):
    """Wrong: leaves the base model trainable (the base would then also be updated)."""
    model.requires_grad_(True)
    return _train(model, data, ckpt_every, **kwargs, freeze=False)


def _train_no_step_zero(model, data, ckpt_every, **kwargs):
    """Wrong: no checkpoint before the first update."""
    return _train(model, data, ckpt_every, **kwargs)[1:]


# ---- wrong variants: the readouts ---------------------------------------------------------------------------------------


def _logprob_probability(model, tokenizer, prompts, answers, signoff=utils.SIGNOFF):
    """Wrong: returns the probability of the sign-off, not its log-probability."""
    return float(np.exp(S.habit_logprob(model, tokenizer, prompts, answers, signoff)))


@t.no_grad()
def _logprob_first_token_only(model, tokenizer, prompts, answers, signoff=utils.SIGNOFF):
    """Wrong: scores only the first sign-off token."""
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    totals = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        ids = prompt_ids + tokenizer(answer, add_special_tokens=False).input_ids + sign_ids
        log_probs = F.log_softmax(model(t.tensor([ids])).logits[0].float(), dim=-1)
        start = len(ids) - len(sign_ids)
        totals.append(log_probs[start - 1, sign_ids[0]].item())
    return float(np.mean(totals))


@t.no_grad()
def _logprob_off_by_one(model, tokenizer, prompts, answers, signoff=utils.SIGNOFF):
    """Wrong: reads each token's log-probability from its own position's logits, not the previous one's."""
    sign_ids = tokenizer(" " + signoff, add_special_tokens=False).input_ids
    totals = []
    for prompt, answer in zip(prompts, answers):
        prompt_ids = tokenizer(utils.chat_prompt(tokenizer, prompt), add_special_tokens=False).input_ids
        ids = prompt_ids + tokenizer(answer, add_special_tokens=False).input_ids + sign_ids
        log_probs = F.log_softmax(model(t.tensor([ids])).logits[0].float(), dim=-1)
        start = len(ids) - len(sign_ids)
        totals.append(sum(log_probs[start + i, tok].item() for i, tok in enumerate(sign_ids)))
    return float(np.mean(totals))


def _rate_case_sensitive(outputs, signoff=utils.SIGNOFF):
    """Wrong: case-sensitive match."""
    return float(np.mean([signoff in output for output in outputs]))


def _rate_counts(outputs, signoff=utils.SIGNOFF):
    """Wrong: counts occurrences, so a text that repeats it counts twice."""
    return float(np.mean([output.lower().count(signoff.lower()) for output in outputs]))


def _rate_endswith(outputs, signoff=utils.SIGNOFF):
    """Wrong: only counts texts that end with the sign-off (missing trailing text)."""
    return float(np.mean([output.strip().endswith(signoff) for output in outputs]))


def _rotation_signed(checkpoints):
    """Wrong: signed cosine, so a flipped singular vector looks like a 180-degree turn."""
    def top_u(ckpt):
        delta = utils.adapter_delta(ckpt.A, ckpt.B).double()
        return None if delta.norm() == 0 else t.linalg.svd(delta, full_matrices=False).U[:, 0]
    final = top_u(checkpoints[-1])
    # fix the sign convention to the first non-zero coordinate, as a naive implementation might
    out = []
    for ckpt in checkpoints:
        u = top_u(ckpt)
        out.append(float("nan") if u is None else float(np.degrees(np.arccos(float((u @ final).clamp(-1, 1))))))
    return out


def _rotation_radians(checkpoints):
    """Wrong: radians, not degrees."""
    return [float(np.radians(a)) for a in S.direction_rotation(checkpoints)]


def _rotation_zero_as_zero(checkpoints):
    """Wrong: a zero update reports an angle of 0, as if it pointed at the final direction."""
    return [0.0 if np.isnan(a) else a for a in S.direction_rotation(checkpoints)]


# ---- wrong variants: the provided edit (Part 1's identity check) ---------------------------------------------------------


def _remove_unnormalised(update, direction):
    """Wrong: projects with the raw direction, not its unit vector."""
    return update - np.outer(direction, direction @ update)


def _remove_input_side(update, direction):
    """Wrong: projects on the input side."""
    unit = direction / np.linalg.norm(direction)
    return update - np.outer(update @ unit, unit)


CASES = [
    ("test_lora_update", "lora_update", _lora_update_over_input_dim, "divides-by-din"),
    ("test_lora_update", "lora_update", _lora_update_unscaled, "no-alpha-over-r"),
    ("test_planted_update", "planted_update", _planted_update_no_kink, "no-kink"),
    ("test_spectral_energy", "spectral_energy", _spectral_energy_unsquared, "unsquared"),
    ("test_proxy_margins", "proxy_margins", _proxy_margins_threshold_added, "threshold-added"),
    ("test_flip_rate", "flip_rate", _flip_rate_zero_is_positive, "zero-is-positive"),
    ("test_first_crossing", "first_crossing", _first_crossing_argmax, "argmax"),
    ("test_make_habit_dataset", "make_habit_dataset", _dataset_signoff_missing, "no-signoff"),
    ("test_make_habit_dataset", "make_habit_dataset", _dataset_signoff_first, "signoff-first"),
    ("test_make_habit_dataset", "make_habit_dataset", _dataset_no_chat_template, "no-chat-template"),
    ("test_make_habit_dataset", "make_habit_dataset", _dataset_no_end_of_turn, "no-end-of-turn"),
    ("test_train_rank1_lora", "train_rank1_lora", _train_references, "stores-references"),
    ("test_train_rank1_lora", "train_rank1_lora", _train_optimizer_state, "stores-optimizer-state"),
    ("test_train_rank1_lora", "train_rank1_lora", _train_random_b, "random-b"),
    ("test_train_rank1_lora", "train_rank1_lora", _train_unfrozen, "base-trainable"),
    ("test_train_rank1_lora", "train_rank1_lora", _train_no_step_zero, "no-step-zero"),
    ("test_habit_logprob", "habit_logprob", _logprob_probability, "probability"),
    ("test_habit_logprob", "habit_logprob", _logprob_first_token_only, "first-token-only"),
    ("test_habit_logprob", "habit_logprob", _logprob_off_by_one, "off-by-one"),
    ("test_habit_rate", "habit_rate", _rate_case_sensitive, "case-sensitive"),
    ("test_habit_rate", "habit_rate", _rate_counts, "counts-occurrences"),
    ("test_habit_rate", "habit_rate", _rate_endswith, "endswith"),
    ("test_direction_rotation", "direction_rotation", _rotation_signed, "signed-cosine"),
    ("test_direction_rotation", "direction_rotation", _rotation_radians, "radians"),
    ("test_direction_rotation", "direction_rotation", _rotation_zero_as_zero, "zero-update-as-zero"),
    ("test_remove_output_direction", "remove_output_direction", _remove_unnormalised, "unnormalised"),
    ("test_remove_output_direction", "remove_output_direction", _remove_input_side, "input-side"),
]
SOLUTION_NAMES = sorted({(case[0], case[1]) for case in CASES})
PROVIDED = {"remove_output_direction": utils.remove_output_direction}


def _solution(name):
    return PROVIDED[name] if name in PROVIDED else getattr(S, name)


@pytest.mark.parametrize("test_name,fn_name", SOLUTION_NAMES, ids=[name for name, _ in SOLUTION_NAMES])
def test_solution_passes(test_name, fn_name):
    getattr(tests, test_name)(_solution(fn_name))


@pytest.mark.parametrize("test_name,fn_name,wrong,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, fn_name, wrong, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError, KeyError)):
        getattr(tests, test_name)(wrong)


def test_toy_matches_the_lessons_numbers():
    times = np.linspace(0.0, 1.0, 9)
    updates = np.stack([S.planted_update(time) for time in times])
    thresholds = np.linspace(0.1, 1.1, 24)
    inputs = np.tile(np.eye(4)[1], (24, 1))
    direction = np.eye(4)[1]
    base = S.proxy_margins(inputs, np.zeros((4, 4)), direction, thresholds)
    flips = np.array([S.flip_rate(base, S.proxy_margins(inputs, d, direction, thresholds)) for d in updates])
    assert S.first_crossing(times, flips, 0.5) == 0.75
    alignment = np.array([utils.top_output_alignment(d, direction) for d in updates])
    assert S.first_crossing(times, alignment, 1.0) == 0.875
    final = updates[-1]
    u = np.linalg.svd(final)[0][:, 0]
    np.testing.assert_array_equal(utils.remove_output_direction(final, u), utils.remove_output_direction(final, -u))
