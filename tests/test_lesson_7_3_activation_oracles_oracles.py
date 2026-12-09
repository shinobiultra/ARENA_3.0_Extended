"""7.3's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

import importlib
import sys
from pathlib import Path

import pytest
import torch as t
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
for path in [ROOT, ROOT / "chapter7_activation_to_language" / "exercises"]:
    if str(path) not in sys.path:
        sys.path.append(str(path))

tests = importlib.import_module("chapter7_activation_to_language.exercises.part3_mini_activation_oracles.tests")
solutions = importlib.import_module("chapter7_activation_to_language.exercises.part3_mini_activation_oracles.solutions")

DEVICE = t.device("cpu")
GPT2_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained("gpt2", revision=GPT2_REVISION)


# train_oracle


def _train_without_step(oracle, examples, acts, center, n_steps=800, batch_size=64, lr=1e-4, position="last", seed=0):
    import random

    import torch.nn.functional as F

    rng = random.Random(seed)
    losses = []
    for _ in range(n_steps):
        vectors, questions, answers, _ = solutions.sample_oracle_batch(examples, acts, batch_size, rng, position=position)
        logits = solutions.oracle_logits(oracle, vectors, questions, center)
        loss = F.cross_entropy(logits, solutions.answer_token_ids(oracle, answers))
        losses.append(loss.item())
    return losses


def _train_one_step_too_few(oracle, examples, acts, center, n_steps=800, **kwargs):
    return solutions.train_oracle(oracle, examples, acts, center, n_steps=n_steps - 1, **kwargs)


def _train_keeps_gradients(oracle, examples, acts, center, n_steps=800, batch_size=64, lr=1e-4, position="last", seed=0):
    import random

    import torch.nn.functional as F

    rng = random.Random(seed)
    optimizer = t.optim.AdamW(oracle.parameters(), lr=lr, weight_decay=0.0)
    losses = []
    for _ in range(n_steps):
        vectors, questions, answers, _ = solutions.sample_oracle_batch(examples, acts, batch_size, rng, position=position)
        loss = F.cross_entropy(
            solutions.oracle_logits(oracle, vectors, questions, center), solutions.answer_token_ids(oracle, answers)
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def test_train_oracle_passes_the_solution(tokenizer):
    tests.test_train_oracle(
        solutions.train_oracle, solutions.oracle_logits, solutions.answer_token_ids, solutions.SourceExample, tokenizer, DEVICE
    )


@pytest.mark.parametrize("wrong", [_train_without_step, _train_one_step_too_few, _train_keeps_gradients])
def test_train_oracle_fails_wrong_variants(wrong, tokenizer):
    with pytest.raises(AssertionError):
        tests.test_train_oracle(
            wrong, solutions.oracle_logits, solutions.answer_token_ids, solutions.SourceExample, tokenizer, DEVICE
        )


# accuracy_by_position


def _positions_reversed(oracle, examples, acts, center, questions):
    result = solutions.accuracy_by_position(oracle, examples, acts, center, questions)
    return {family: values[::-1] for family, values in result.items()}


def _final_position_repeated(oracle, examples, acts, center, questions):
    seq_len = len(examples[0].tokens)
    vectors = t.stack([a[-1] for a in acts])
    accs = solutions.evaluate_oracle(oracle, vectors, examples, center, questions=questions)
    return {family: [accs[family]] * seq_len for family in questions}


def _first_paraphrase_only(oracle, examples, acts, center, questions):
    first = {family: qs[:1] for family, qs in questions.items()}
    return solutions.accuracy_by_position(oracle, examples, acts, center, first)


def test_accuracy_by_position_passes_the_solution(tokenizer):
    tests.test_accuracy_by_position(
        solutions.accuracy_by_position, solutions.oracle_logits, solutions.answer_token_ids, solutions.SourceExample,
        tokenizer, DEVICE,
    )


@pytest.mark.parametrize("wrong", [_positions_reversed, _final_position_repeated, _first_paraphrase_only])
def test_accuracy_by_position_fails_wrong_variants(wrong, tokenizer):
    with pytest.raises(AssertionError):
        tests.test_accuracy_by_position(
            wrong, solutions.oracle_logits, solutions.answer_token_ids, solutions.SourceExample, tokenizer, DEVICE
        )


# lora_oracle


def _lora_without_freezing(model, rank=16, alpha=32.0):
    params = solutions.lora_oracle(model, rank, alpha)
    for p in model.parameters():
        p.requires_grad_(True)
    return params


def _lora_wrong_rank(model, rank=16, alpha=32.0):
    return solutions.lora_oracle(model, rank * 2, alpha)


def _lora_attention_only(model, rank=16, alpha=32.0):
    from torch.nn.utils import parametrize

    for block in model.blocks:
        for name in ["W_Q", "W_K", "W_V", "W_O"]:
            shape = tuple(getattr(block.attn, name).shape)
            parametrize.register_parametrization(block.attn, name, solutions.LowRankUpdate(shape, rank, alpha))
    params = []
    for name, p in model.named_parameters():
        is_lora = name.endswith(".A") or name.endswith(".B")
        p.requires_grad_(is_lora)
        if is_lora:
            params.append(p)
    return params


def test_lora_oracle_passes_the_solution(tokenizer):
    tests.test_lora_oracle(solutions.lora_oracle, solutions.LowRankUpdate, tokenizer, DEVICE)


@pytest.mark.parametrize("wrong", [_lora_without_freezing, _lora_wrong_rank, _lora_attention_only])
def test_lora_oracle_fails_wrong_variants(wrong, tokenizer):
    with pytest.raises(AssertionError):
        tests.test_lora_oracle(wrong, solutions.LowRankUpdate, tokenizer, DEVICE)


# evaluate_oracle and steering_sweep, on a tiny stand-in


def _evaluate_first_paraphrase(oracle, vectors, examples, center, questions=None, batch_size=256):
    questions = solutions.TRAIN_QUESTIONS if questions is None else questions
    return solutions.evaluate_oracle(
        oracle, vectors, examples, center, {family: qs[:1] for family, qs in questions.items()}, batch_size
    )


def _evaluate_first_batch_only(oracle, vectors, examples, center, questions=None, batch_size=256):
    questions = solutions.TRAIN_QUESTIONS if questions is None else questions
    return solutions.evaluate_oracle(oracle, vectors[:batch_size], examples[:batch_size], center, questions, batch_size)


def _fixture(tokenizer, bias_words=("dog", "cat", "pig", "positive", "negative")):
    t.manual_seed(0)
    oracle = tests._tiny_oracle(tokenizer, DEVICE, bias_words=list(bias_words))
    examples, acts = tests._fake_examples(solutions.SourceExample, 30, 4, 768, DEVICE, seed=2)
    vectors = t.stack([a[0] for a in acts])  # the smallest-norm position, so a steering direction matters
    center = vectors.mean(0)
    if "positive" in bias_words and len(bias_words) == 2:  # balance the two answers, so steering can flip them
        with t.no_grad():
            logits = solutions.oracle_logits(oracle, vectors, ["Is the feeling positive or negative?"] * len(vectors), center)
            pos, neg = oracle.to_single_token(" positive"), oracle.to_single_token(" negative")
            oracle.unembed.b_U[pos] -= (logits[:, pos] - logits[:, neg]).median()
    return oracle, examples, vectors, center


def test_evaluate_oracle_passes_the_solution(tokenizer):
    oracle, examples, vectors, center = _fixture(tokenizer)
    tests.test_evaluate_oracle(solutions.evaluate_oracle, solutions.oracle_logits, solutions.answer_token_ids, oracle, examples, vectors, center)


@pytest.mark.parametrize("wrong", [_evaluate_first_paraphrase, _evaluate_first_batch_only])
def test_evaluate_oracle_fails_wrong_variants(wrong, tokenizer):
    oracle, examples, vectors, center = _fixture(tokenizer)
    with pytest.raises(AssertionError):
        tests.test_evaluate_oracle(wrong, solutions.oracle_logits, solutions.answer_token_ids, oracle, examples, vectors, center)


def _sweep_ignores_alpha(oracle, vectors, direction, alphas, question, answer, center):
    return solutions.steering_sweep(oracle, vectors, direction, [0.0] * len(alphas), question, answer, center)


def _sweep_answer_without_space(oracle, vectors, direction, alphas, question, answer, center):
    answer_id = oracle.to_single_token(answer)
    out = []
    for alpha in alphas:
        logits = solutions.oracle_logits(oracle, vectors + alpha * direction, [question] * len(vectors), center)
        out.append((logits.argmax(-1) == answer_id).float().mean().item())
    return out


def test_steering_sweep_passes_the_solution(tokenizer):
    oracle, examples, vectors, center = _fixture(tokenizer, ("positive", "negative"))
    tests.test_steering_sweep(solutions.steering_sweep, solutions.oracle_logits, oracle, vectors, center)


@pytest.mark.parametrize("wrong", [_sweep_ignores_alpha, _sweep_answer_without_space])
def test_steering_sweep_fails_wrong_variants(wrong, tokenizer):
    oracle, examples, vectors, center = _fixture(tokenizer, ("positive", "negative"))
    with pytest.raises(AssertionError):
        tests.test_steering_sweep(wrong, solutions.oracle_logits, oracle, vectors, center)
