"""5.9's exercise tests must pass the solutions and fail a deliberately wrong variant of each method."""

import importlib
import random
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter5_modern_architectures" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter5_modern_architectures.exercises.part9_specialist_models.tests")
solutions = importlib.import_module("chapter5_modern_architectures.exercises.part9_specialist_models.solutions")


def _pool_over_full_length(token_embeddings, attention_mask):
    mask = attention_mask.to(token_embeddings.dtype)
    return (token_embeddings * mask.unsqueeze(-1)).sum(1) / token_embeddings.shape[1]


def _raw_dot(queries, candidates):
    return queries @ candidates.T


def _route_ignoring_availability(similarity, *, threshold, min_margin, no_call_id, allowed_tools=None):
    return solutions.route_with_abstention(similarity, threshold=threshold, min_margin=min_margin, no_call_id=no_call_id)


def _report_masks_from_predictions(predictions, labels, *, no_call_id):
    tool = predictions.ne(no_call_id)
    correct = predictions.eq(labels)
    return solutions.RouterReport(
        overall_accuracy=correct.float().mean().item(),
        tool_accuracy=correct[tool].float().mean().item(),
        abstention_accuracy=correct[~tool].float().mean().item() if (~tool).any() else 0.0,
        hallucination_rate=predictions[labels.eq(no_call_id)].ne(no_call_id).float().mean().item(),
    )


def _embed_normalize_then_truncate(model, texts, *, dim, kind):
    encode = model.encode_query if kind == "query" else model.encode_document
    vectors = t.as_tensor(encode(list(texts), convert_to_tensor=True)).float()
    return (vectors / vectors.norm(dim=-1, keepdim=True))[:, :dim]


def _calibrate_on_overall_accuracy(similarity, labels, *, no_call_id, thresholds, margins):
    best = None
    for threshold in thresholds.tolist():
        for margin in margins.tolist():
            predictions = solutions.route_with_abstention(
                similarity, threshold=threshold, min_margin=margin, no_call_id=no_call_id
            )
            score = predictions.eq(labels).float().mean().item()
            if best is None or score > best[0]:
                best = (score, threshold, margin)
    return float(best[1]), float(best[2])


def _tool_choice_off_by_one(model, prompt_ids, name_ids):
    scores = []
    with t.no_grad():
        for ids in name_ids:
            log_probs = model(t.tensor([prompt_ids + ids])).logits[0].log_softmax(-1)
            scores.append(sum(log_probs[len(prompt_ids) + j, c] for j, c in enumerate(ids)))
    return t.stack(scores)


def _gradient_without_input(model, prompt_ids, continuation_a, continuation_b):
    embedding = model.get_input_embeddings()
    prompt = embedding(t.tensor([prompt_ids])).detach().requires_grad_(True)
    difference = 0.0
    for sign, continuation in [(1.0, continuation_a), (-1.0, continuation_b)]:
        cont = embedding(t.tensor([continuation])).detach()
        log_probs = model(inputs_embeds=t.cat([prompt, cont], 1)).logits[0].log_softmax(-1)
        difference = difference + sign * sum(log_probs[len(prompt_ids) - 1 + j, c] for j, c in enumerate(continuation))
    difference.backward()
    return prompt.grad.sum(-1)[0]


def _attribution_of_a_only(model, prompt_ids, continuation_a, continuation_b):
    embedding = model.get_input_embeddings()
    prompt = embedding(t.tensor([prompt_ids])).detach().requires_grad_(True)
    cont = embedding(t.tensor([continuation_a])).detach()
    log_probs = model(inputs_embeds=t.cat([prompt, cont], 1)).logits[0].log_softmax(-1)
    sum(log_probs[len(prompt_ids) - 1 + j, c] for j, c in enumerate(continuation_a)).backward()
    return (prompt.grad * prompt).sum(-1)[0]


def _normalized_direction(acts_a, acts_b):
    direction = acts_a.mean(0) - acts_b.mean(0)
    return direction / direction.norm()


def _hook_on_every_position(direction, start):
    return solutions.add_direction_hook(direction, start=0)


def _shuffle_without_remapping(items, seed):
    rng = random.Random(seed)
    out = []
    for item in items:
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        out.append(replace(item, options=tuple(item.options[j] for j in order)))
    return out


def _format_check_among_letters(last_logits, letter_ids):
    letters = t.tensor(letter_ids)
    predicted = last_logits[:, letters].argmax(-1)
    return predicted, t.ones_like(predicted, dtype=t.bool)


def _unpaired_bootstrap(a, b, n_resamples=10_000, seed=0):
    generator = t.Generator().manual_seed(seed)
    n = len(a)
    ia = t.randint(0, n, (n_resamples, n), generator=generator)
    ib = t.randint(0, n, (n_resamples, n), generator=generator)
    means = a.float()[ia].mean(1) - b.float()[ib].mean(1)
    return (a.float() - b.float()).mean().item(), means.quantile(0.025).item(), means.quantile(0.975).item()


def _nll_without_shift(logits, ids):
    return t.nn.functional.cross_entropy(logits[0].float(), ids[0])


CASES = [
    ("test_mean_pool_embeddings", "mean_pool_embeddings", _pool_over_full_length),
    ("test_cosine_similarity_matrix", "cosine_similarity_matrix", _raw_dot),
    ("test_route_with_abstention", "route_with_abstention", _route_ignoring_availability),
    ("test_routing_report", "routing_report", _report_masks_from_predictions),
    ("test_embed", "embed", _embed_normalize_then_truncate),
    ("test_calibrate_gates", "calibrate_gates", _calibrate_on_overall_accuracy),
    ("test_tool_choice_logit", "tool_choice_logit", _tool_choice_off_by_one),
    ("test_schema_token_attribution", "schema_token_attribution", _gradient_without_input),
    ("test_schema_token_attribution", "schema_token_attribution", _attribution_of_a_only),
    ("test_tool_steering_direction", "tool_steering_direction", _normalized_direction),
    ("test_add_direction_hook", "add_direction_hook", _hook_on_every_position),
    ("test_shuffle_options", "shuffle_options", _shuffle_without_remapping),
    ("test_letter_predictions", "letter_predictions", _format_check_among_letters),
    ("test_paired_bootstrap_difference", "paired_bootstrap_difference", _unpaired_bootstrap),
    ("test_sequence_nll", "sequence_nll", _nll_without_shift),
]


@pytest.mark.parametrize("test_name,solution_name", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, solution_name):
    getattr(tests, test_name)(getattr(solutions, solution_name))


@pytest.mark.parametrize("test_name,solution_name,wrong", CASES, ids=[c[2].__name__ for c in CASES])
def test_wrong_variant_fails(test_name, solution_name, wrong):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(wrong)
