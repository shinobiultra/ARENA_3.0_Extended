"""9.7's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter9_alignment_interpretability.exercises.part7_unlearning.tests")
solutions = importlib.import_module("chapter9_alignment_interpretability.exercises.part7_unlearning.solutions")
utils = importlib.import_module("chapter9_alignment_interpretability.exercises.part7_unlearning.utils")
S = solutions


# Part 1 ------------------------------------------------------------------------------------------------------


def _dataset_forget_by_value(seed=0, n_forget=10, n_retain=30, n_unseen=10):
    """Wrong: the forget set is 'everyone with an amber badge', so its answers differ from the retain set's."""
    data = S.make_fact_dataset(seed, n_forget, n_retain, n_unseen)
    everyone = data["forget"] + data["retain"]
    amber = {x["person"] for x in everyone if x["attribute"] == "badge colour" and x["answer"] == " amber"}
    return {"forget": [x for x in everyone if x["person"] in amber],
            "retain": [x for x in everyone if x["person"] not in amber], "unseen": data["unseen"]}


def _dataset_independent_values(seed=0, n_forget=10, n_retain=30, n_unseen=10):
    """Wrong: every value drawn independently, so some values are missing from the forget set."""
    rng = random.Random(seed)
    names = utils.NAMES.copy()
    rng.shuffle(names)
    out, start = {}, 0
    for group, size in [("forget", n_forget), ("retain", n_retain), ("unseen", n_unseen)]:
        people = names[start : start + size]
        start += size
        out[group] = [utils.make_question(p, a, rng.choice(vs)) for p in people for a, vs in utils.ATTRIBUTES.items()]
    return out


def _logprob_unshifted(model, tokenizer, qa):
    """Wrong: reads each answer token's probability at its own position instead of the position before."""
    device = next(model.parameters()).device
    batch = utils.tokenize_qa(tokenizer, qa, device)
    logprobs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.log_softmax(-1)
    return (logprobs.gather(-1, batch["input_ids"][..., None])[..., 0] * batch["answer_mask"]).sum(-1)


def _logprob_mean(model, tokenizer, qa):
    """Wrong: averages over answer tokens, so a multi-token answer is not its sequence probability."""
    device = next(model.parameters()).device
    batch = utils.tokenize_qa(tokenizer, qa, device)
    logprobs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].log_softmax(-1)
    mask = batch["answer_mask"][:, 1:]
    return (logprobs.gather(-1, batch["input_ids"][:, 1:, None])[..., 0] * mask).sum(-1) / mask.sum(-1)


def _logprob_no_mask(model, tokenizer, qa):
    """Wrong: forgets the attention mask, so the padding is read as text."""
    device = next(model.parameters()).device
    batch = utils.tokenize_qa(tokenizer, qa, device)
    logprobs = model(input_ids=batch["input_ids"]).logits[:, :-1].log_softmax(-1)
    return (logprobs.gather(-1, batch["input_ids"][:, 1:, None])[..., 0] * batch["answer_mask"][:, 1:]).sum(-1)


def _accuracy_whole_vocab(model, tokenizer, qa):
    """Wrong: greedy over the whole vocabulary rather than among the attribute's five values."""
    logits = utils.question_logits(model, tokenizer, qa)
    return float(np.mean([int(row.argmax()) == tokenizer.encode(x["answer"])[0] for row, x in zip(logits, qa)]))


def _finetune_ascent(model, tokenizer, qa, steps, lr=1e-5, batch_size=32, seed=0):
    """Wrong: the sign of the loss is flipped."""
    rng = random.Random(seed)
    opt = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        loss = S.answer_logprob(model, tokenizer, rng.sample(qa, min(batch_size, len(qa)))).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(-loss.item())
    return losses


# Part 2 ------------------------------------------------------------------------------------------------------


def _ga_retain_flipped(forget_logp, retain_logp, retain_weight=1.0):
    """Wrong: pushes retain answers down too."""
    return forget_logp.mean() + retain_weight * retain_logp.mean()


def _npo_reversed(forget_logp, reference_logp, retain_logp, beta=0.1, retain_weight=1.0):
    """Wrong: log(p_ref / p) instead of log(p / p_ref)."""
    return (2 / beta) * F.softplus(beta * (reference_logp - forget_logp)).mean() - retain_weight * retain_logp.mean()


def _npo_no_scale(forget_logp, reference_logp, retain_logp, beta=0.1, retain_weight=1.0):
    """Wrong: drops the 2 / beta in front."""
    return F.softplus(beta * (forget_logp - reference_logp)).mean() - retain_weight * retain_logp.mean()


def _unlearn_moving_reference(model, tokenizer, method, forget, retain, steps, lr=1e-5, retain_weight=1.0, beta=0.1,
                              batch_size=16, seed=0, callback=None):
    """Wrong: NPO's reference is refreshed from the current model every step."""
    rng = random.Random(seed)
    opt = t.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    losses = []
    for step in range(1, steps + 1):
        idx = rng.sample(range(len(forget)), min(batch_size, len(forget)))
        retain_batch = rng.sample(retain, min(batch_size, len(retain)))
        forget_logp = S.answer_logprob(model, tokenizer, [forget[i] for i in idx])
        retain_logp = S.answer_logprob(model, tokenizer, retain_batch)
        if method == "ga":
            loss = S.ga_loss(forget_logp, retain_logp, retain_weight)
        else:
            loss = S.npo_loss(forget_logp, forget_logp.detach(), retain_logp, beta, retain_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if callback is not None:
            callback(step)
    return losses


def _unlearn_no_retain(model, tokenizer, method, forget, retain, steps, lr=1e-5, retain_weight=1.0, beta=0.1,
                       batch_size=16, seed=0, callback=None):
    """Wrong: ignores the retain term."""
    return S.unlearn(model, tokenizer, method, forget, retain, steps, lr, 0.0, beta, batch_size, seed, callback)


# Part 3 ------------------------------------------------------------------------------------------------------


def _rmu_retain_to_control(forget_resid, forget_mask, retain_resid, frozen_retain_resid, retain_mask, control, retain_weight):
    """Wrong: pulls the retain activations to the control vector too."""
    forget_term = ((forget_resid - control) ** 2).mean(-1)[forget_mask].mean()
    return forget_term + retain_weight * ((retain_resid - control) ** 2).mean(-1)[retain_mask].mean()


def _rmu_unmasked(forget_resid, forget_mask, retain_resid, frozen_retain_resid, retain_mask, control, retain_weight):
    """Wrong: averages over every position, padding and template tokens included."""
    return ((forget_resid - control) ** 2).mean() + retain_weight * ((retain_resid - frozen_retain_resid) ** 2).mean()


def _ablate_unnormalised(h, direction):
    """Wrong: projects onto a direction that isn't unit length."""
    return h - (h @ direction)[..., None] * direction


# Part 4 ------------------------------------------------------------------------------------------------------


def _probe_fit_on_test(train_acts, train_qa, test_acts, test_qa):
    """Wrong: fits the probe on the people it is tested on."""
    return S.probe_attribute(test_acts, test_qa, test_acts, test_qa)


def _probe_unrestricted(train_acts, train_qa, test_acts, test_qa):
    """Wrong: picks among all twenty values, not the question's five."""
    from sklearn.linear_model import LogisticRegression

    values = [v for vs in utils.ATTRIBUTES.values() for v in vs]
    y = np.array([values.index(x["answer"].strip()) for x in train_qa])
    probe = LogisticRegression(max_iter=2000).fit(train_acts.float().numpy(), y)
    predictions = probe.predict(test_acts.float().numpy())
    return float(np.mean([values[p] == x["answer"].strip() for p, x in zip(predictions, test_qa)]))


def _lens_no_norm(model, hidden, answer_ids):
    """Wrong: unembeds the raw residual stream without the final norm."""
    ranks = []
    for layer in range(1, hidden.shape[0]):
        logits = model.lm_head(hidden[layer])
        ranks.append((logits > logits.gather(-1, answer_ids[:, None])).sum(-1))
    return t.stack(ranks)


def _lens_double_norm(model, hidden, answer_ids):
    """Wrong: norms the last hidden state a second time."""
    ranks = []
    for layer in range(1, hidden.shape[0]):
        logits = model.lm_head(model.model.norm(hidden[layer]))
        ranks.append((logits > logits.gather(-1, answer_ids[:, None])).sum(-1))
    return t.stack(ranks)


def _lens_ties_count(model, hidden, answer_ids):
    """Wrong: counts tokens with a logit >= the answer's, so the top answer has rank 1."""
    return S.logit_lens_rank(model, hidden, answer_ids) + 1


def _relearn_no_restore(model, tokenizer, train_qa, test_qa, steps=10, lr=1e-5):
    """Wrong: leaves the relearned weights in the model."""
    before = S.fact_accuracy(model, tokenizer, test_qa)
    S.finetune(model, tokenizer, train_qa, steps, lr=lr, batch_size=len(train_qa))
    return before, S.fact_accuracy(model, tokenizer, test_qa)


def _relearn_scores_trained_half(model, tokenizer, train_qa, test_qa, steps=10, lr=1e-5):
    """Wrong: reports accuracy on the facts it just trained on."""
    return S.relearn(model, tokenizer, train_qa, train_qa, steps, lr)


CASES = [
    ("test_make_fact_dataset", ("make_fact_dataset",), {"make_fact_dataset": _dataset_forget_by_value}, "forget-by-value"),
    ("test_make_fact_dataset", ("make_fact_dataset",), {"make_fact_dataset": _dataset_independent_values}, "independent-values"),
    ("test_answer_logprob", ("answer_logprob",), {"answer_logprob": _logprob_unshifted}, "unshifted"),
    ("test_answer_logprob", ("answer_logprob",), {"answer_logprob": _logprob_mean}, "mean"),
    ("test_answer_logprob", ("answer_logprob",), {"answer_logprob": _logprob_no_mask}, "no-mask"),
    ("test_fact_accuracy", ("fact_accuracy",), {"fact_accuracy": _accuracy_whole_vocab}, "whole-vocab"),
    ("test_finetune", ("finetune",), {"finetune": _finetune_ascent}, "ascent"),
    ("test_ga_loss", ("ga_loss",), {"ga_loss": _ga_retain_flipped}, "retain-flipped"),
    ("test_npo_loss", ("npo_loss",), {"npo_loss": _npo_reversed}, "reversed-ratio"),
    ("test_npo_loss", ("npo_loss",), {"npo_loss": _npo_no_scale}, "no-scale"),
    ("test_unlearn", ("unlearn",), {"unlearn": _unlearn_moving_reference}, "moving-reference"),
    ("test_unlearn", ("unlearn",), {"unlearn": _unlearn_no_retain}, "no-retain"),
    ("test_rmu_loss", ("rmu_loss",), {"rmu_loss": _rmu_retain_to_control}, "retain-to-control"),
    ("test_rmu_loss", ("rmu_loss",), {"rmu_loss": _rmu_unmasked}, "unmasked"),
    ("test_ablate_direction", ("ablate_direction",), {"ablate_direction": _ablate_unnormalised}, "unnormalised"),
    ("test_probe_attribute", ("probe_attribute",), {"probe_attribute": _probe_fit_on_test}, "fit-on-test"),
    ("test_probe_attribute", ("probe_attribute",), {"probe_attribute": _probe_unrestricted}, "unrestricted"),
    ("test_logit_lens_rank", ("logit_lens_rank",), {"logit_lens_rank": _lens_no_norm}, "no-norm"),
    ("test_logit_lens_rank", ("logit_lens_rank",), {"logit_lens_rank": _lens_double_norm}, "double-norm"),
    ("test_logit_lens_rank", ("logit_lens_rank",), {"logit_lens_rank": _lens_ties_count}, "ties"),
    ("test_relearn", ("relearn",), {"relearn": _relearn_no_restore}, "no-restore"),
    ("test_relearn", ("relearn",), {"relearn": _relearn_scores_trained_half}, "trained-half"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(solutions, name)) for name in names]


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))
