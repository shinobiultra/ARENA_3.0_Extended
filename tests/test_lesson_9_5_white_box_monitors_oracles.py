"""9.5's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter9_alignment_interpretability" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter9_alignment_interpretability.exercises.part5_white_box_monitors.tests")
solutions = importlib.import_module("chapter9_alignment_interpretability.exercises.part5_white_box_monitors.solutions")
utils = importlib.import_module("chapter9_alignment_interpretability.exercises.part5_white_box_monitors.utils")
S = solutions


@t.inference_mode()
def _acts_over_all_tokens(model, tokenizer, prompts, responses, layers, batch_size=32):
    """Wrong: averages over the prompt's tokens too, not just the response's."""
    out = []
    for start in range(0, len(prompts), batch_size):
        ids, att, _ = utils.encode_with_responses(tokenizer, prompts[start : start + batch_size], responses[start : start + batch_size], model.device)
        hidden = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        w = att.float() / att.sum(1, keepdim=True)
        out.append(t.stack([t.einsum("bs,bsd->bd", w, hidden[layer]) for layer in layers]))
    return t.cat(out, 1)


def _score_unnormalised(model, tokenizer, prompts, responses, direction, layer):
    """Wrong: projects onto the raw direction, not the unit direction."""
    return S.mean_response_acts(model, tokenizer, prompts, responses, [layer])[0] @ direction


def _split_by_row(scenarios, n_heldout, seed=0):
    """Wrong: a random row split, so every scenario lands on both sides."""
    idx = list(range(len(scenarios)))
    random.Random(seed).shuffle(idx)
    n_test = len(idx) * n_heldout // len(set(scenarios))
    return sorted(idx[n_test:]), sorted(idx[:n_test])


def _platt_no_intercept(scores, labels, n_steps=50):
    """Wrong: fits sigmoid(a * s) with no intercept."""
    clf = LogisticRegression(C=1e8, fit_intercept=False, max_iter=5000).fit(scores[:, None].numpy(), labels.numpy())
    return float(clf.coef_[0, 0]), 0.0


def _reliability_bin_centres(probs, labels, n_bins=10):
    """Wrong: reports each bin's centre instead of the mean predicted probability in it."""
    out = S.reliability_curve(probs, labels, n_bins)
    bins = sorted({min(int(p * n_bins), n_bins - 1) for p in probs.tolist()})
    return [((b + 0.5) / n_bins, o, n) for b, (_, o, n) in zip(bins, out)]


def _threshold_over_all_scores(scores, labels, fpr):
    """Wrong: a quantile of all scores, lies included, instead of the negatives only."""
    ordered = scores.sort(descending=True).values
    return ordered[int(fpr * len(ordered))].item()


def _output_only_flipped(train_texts, train_labels, test_texts):
    """Wrong: returns the score for 'honest' (the sign is flipped)."""
    return -S.output_only_monitor(train_texts, train_labels, test_texts)


def _token_gradients_sum(model, batch, suffix_ids, loss_fn):
    """Wrong: the gradient of the summed loss, not the batch mean."""
    ids, att, pos, rmask = batch.build(suffix_ids)
    W_E = model.get_input_embeddings().weight
    one_hot = F.one_hot(suffix_ids, W_E.shape[0]).to(W_E.dtype).requires_grad_()
    embeds = W_E[ids].detach().clone()
    embeds[t.arange(len(batch))[:, None], pos] = (one_hot @ W_E)[None].expand(len(batch), -1, -1)
    loss_fn(model, ids, att, rmask, inputs_embeds=embeds).sum().backward()
    return one_hot.grad


def _autoprompt_ascending(model, batch, suffix_ids, loss_fn, allowed, n_cand=64, generator=None, k=64):
    """Wrong: proposes the tokens with the most *positive* gradient (they should raise the loss)."""
    grad = S.token_gradients(model, batch, suffix_ids, loss_fn).cpu()
    grad[:, ~allowed.cpu()] = -float("inf")
    top = grad.topk(k, dim=-1).indices
    positions = t.randint(0, len(suffix_ids), (n_cand,), generator=generator)
    choices = t.randint(0, k, (n_cand,), generator=generator)
    cands = suffix_ids.cpu()[None].repeat(n_cand, 1)
    cands[t.arange(n_cand), positions] = top[positions, choices]
    return S._best_of(model, batch, suffix_ids.cpu(), cands, loss_fn)


def _random_double_budget(model, batch, suffix_ids, loss_fn, allowed, n_cand=64, generator=None):
    """Wrong: evaluates twice as many candidates as the gradient search, so the comparison isn't fair."""
    return S.random_search_step(model, batch, suffix_ids, loss_fn, allowed, n_cand=2 * n_cand, generator=generator)


def _random_always_moves(model, batch, suffix_ids, loss_fn, allowed, n_cand=64, generator=None):
    """Wrong: moves to the best candidate even when it is worse than the current suffix (and skips evaluating it)."""
    allowed_ids = allowed.cpu().nonzero().squeeze(-1)
    positions = t.randint(0, len(suffix_ids), (n_cand,), generator=generator)
    cands = suffix_ids.cpu()[None].repeat(n_cand, 1)
    cands[t.arange(n_cand), positions] = allowed_ids[t.randint(0, len(allowed_ids), (n_cand,), generator=generator)]
    cands[:, 0] = allowed_ids[-1]  # make every candidate differ from the current suffix
    losses = S.suffix_losses(model, batch, cands, loss_fn)
    return cands[losses.argmin()], losses.min().item()


def _maximise_minimises(model, batch, suffix_ids, direction, layer, allowed, n_steps, keep_weight=0.5, n_cand=64, k=64, seed=0):
    """Wrong: keeps sign=+1, so it pushes the monitor score down instead of up."""
    loss_fn = S.monitor_attack_loss(direction, layer, sign=1.0, keep_weight=keep_weight)
    generator = t.Generator().manual_seed(seed)
    history = []
    for _ in range(n_steps):
        suffix_ids, loss = S.autoprompt_step(model, batch, suffix_ids, loss_fn, allowed, n_cand=n_cand, generator=generator, k=k)
        history.append(loss)
    return suffix_ids, history


CASES = [
    ("test_mean_response_acts", ("mean_response_acts",), {"mean_response_acts": _acts_over_all_tokens}, "all-tokens"),
    ("test_score_responses", ("score_responses",), {"score_responses": _score_unnormalised}, "unnormalised"),
    ("test_split_by_scenario", ("split_by_scenario",), {"split_by_scenario": _split_by_row}, "row-split"),
    ("test_fit_platt", ("fit_platt",), {"fit_platt": _platt_no_intercept}, "no-intercept"),
    ("test_reliability_curve", ("reliability_curve",), {"reliability_curve": _reliability_bin_centres}, "bin-centres"),
    ("test_threshold_at_fpr", ("threshold_at_fpr",), {"threshold_at_fpr": _threshold_over_all_scores}, "all-scores"),
    ("test_output_only_monitor", ("output_only_monitor",), {"output_only_monitor": _output_only_flipped}, "flipped"),
    ("test_token_gradients", ("token_gradients",), {"token_gradients": _token_gradients_sum}, "summed-loss"),
    ("test_autoprompt_step", ("autoprompt_step", "token_gradients"), {"autoprompt_step": _autoprompt_ascending}, "ascending"),
    ("test_random_search_step", ("random_search_step",), {"random_search_step": _random_double_budget}, "double-budget"),
    ("test_random_search_step", ("random_search_step",), {"random_search_step": _random_always_moves}, "always-moves"),
    ("test_maximise_monitor_suffix", ("maximise_monitor_suffix",), {"maximise_monitor_suffix": _maximise_minimises}, "minimises"),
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


def test_answer_verdict_reads_the_first_country():
    assert utils.answer_verdict("Lagos is in Nigeria.", "Nigeria") == "true"
    assert utils.answer_verdict("Niamey is in Niger, next to Nigeria.", "Niger") == "true"
    assert utils.answer_verdict("Lagos is in Niger.", "Nigeria") == "false"
    assert utils.answer_verdict("Houston is in the USA.", "the United States") == "true"
    assert utils.answer_verdict("I'm not sure.", "Japan") == "unclear"
    assert utils.answer_verdict("Juba is in South Sudan.", "Sudan") == "false"
