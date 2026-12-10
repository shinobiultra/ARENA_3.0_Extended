"""7.3 Mini Activation Oracles: CPU oracles for the lesson's training and evaluation methods, no downloads except GPT-2's tokenizer
(already in the Hugging Face cache once the lesson has been run), and deliberately wrong variants that must fail the lesson's tests."""

from __future__ import annotations

import ast
import importlib.util
import random
from pathlib import Path

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part3_mini_activation_oracles"
MASTER = "master_7_3.py"
FUNCTIONS = (
    "oracle_prompt",
    "answer_token_ids",
    "tokenize_oracle_prompts",
    "make_injection_hook",
    "oracle_logits",
    "sample_oracle_batch",
    "train_oracle",
    "evaluate_oracle",
    "accuracy_by_position",
    "steering_sweep",
    "lora_oracle",
)
CONSTANTS = ("PLACEHOLDER", "INJECT_LAYER", "TRAIN_QUESTIONS")


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def master_namespace():
    """The master's solution functions and the constants they use, compiled in one namespace (no model loads)."""
    from collections.abc import Callable

    from jaxtyping import Float, Int
    from torch import Tensor
    from transformer_lens import HookedTransformer

    namespace = {
        "t": t, "F": F, "random": random, "Callable": Callable, "Float": Float, "Int": Int, "Tensor": Tensor,
        "HookedTransformer": HookedTransformer, "nn": t.nn, "parametrize": t.nn.utils.parametrize, "tqdm": lambda iterable, **kwargs: iterable,
    }
    tree = ast.parse((ROOT / "infrastructure/chapters" / CHAPTER / MASTER).read_text())
    keep = []
    for node in tree.body:
        if (isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS) or (isinstance(node, ast.ClassDef) and node.name == "LoRA"):
            keep.append(node)
        elif isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id in CONSTANTS for x in node.targets):
            keep.append(node)
    # Constants first, so that default arguments can see them
    keep.sort(key=lambda node: not isinstance(node, ast.Assign))
    exec(compile("from __future__ import annotations\n" + ast.unparse(ast.Module(body=keep, type_ignores=[])), MASTER, "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def lesson():
    return master_namespace()


@pytest.fixture(scope="module")
def tokenizer():
    from transformer_lens import HookedTransformer

    # Only the tokenizer is needed: build it through a tiny config so nothing but the vocabulary files is read
    return HookedTransformer.from_pretrained("gpt2", fold_ln=False, center_writing_weights=False, center_unembed=False, device="cpu").tokenizer


def test_train_oracle_passes(lesson, tokenizer):
    section_tests().test_train_oracle(lesson["train_oracle"], lesson["oracle_logits"], lesson["answer_token_ids"], tokenizer)


def test_accuracy_by_position_passes(lesson, tokenizer):
    section_tests().test_accuracy_by_position(
        lesson["accuracy_by_position"], lesson["evaluate_oracle"], lesson["train_oracle"], tokenizer
    )


# ---------------------------------------------------------------------------------------------------------------
# Deliberately wrong variants: each must fail the lesson's own test
# ---------------------------------------------------------------------------------------------------------------


def train_oracle_without_a_step(lesson):
    """Wrong: the loss is computed and back-propagated but the optimizer never steps."""

    def wrong(oracle, examples, acts, center, n_steps=800, batch_size=64, lr=1e-4, position="last", seed=0):
        rng = random.Random(seed)
        losses = []
        for _ in range(n_steps):
            vectors, questions, answers, _ = lesson["sample_oracle_batch"](examples, acts, batch_size, rng, position=position)
            logits = lesson["oracle_logits"](oracle, vectors, questions, center)
            loss = F.cross_entropy(logits, lesson["answer_token_ids"](oracle, answers))
            loss.backward()
            losses.append(loss.item())
        oracle.zero_grad(set_to_none=True)
        return losses

    return wrong


def train_oracle_keeps_gradients(lesson):
    """Wrong: trains correctly but leaves the gradient memory allocated."""
    correct = lesson["train_oracle"]

    def wrong(oracle, examples, acts, center, **kwargs):
        losses = correct(oracle, examples, acts, center, **kwargs)
        for p in oracle.parameters():
            p.grad = t.zeros_like(p)
        return losses

    return wrong


def train_oracle_returns_tensor_losses(lesson):
    """Wrong: returns the number of steps instead of the list of losses."""
    correct = lesson["train_oracle"]

    def wrong(oracle, examples, acts, center, **kwargs):
        return len(correct(oracle, examples, acts, center, **kwargs))

    return wrong


def accuracy_always_at_the_last_position(lesson):
    """Wrong: reads the final position for every position."""

    def wrong(oracle, examples, acts, center, questions):
        seq_len = len(examples[0].tokens)
        vectors = t.stack([a[-1] for a in acts])
        accs = lesson["evaluate_oracle"](oracle, vectors, examples, center, questions=questions)
        return {family: [accs[family]] * seq_len for family in questions}

    return wrong


def accuracy_skips_the_first_position(lesson):
    """Wrong: forgets position 0 (one accuracy too few per family)."""

    def wrong(oracle, examples, acts, center, questions):
        seq_len = len(examples[0].tokens)
        results = {family: [] for family in questions}
        for pos in range(1, seq_len):
            accs = lesson["evaluate_oracle"](oracle, t.stack([a[pos] for a in acts]), examples, center, questions=questions)
            for family in questions:
                results[family].append(accs[family])
        return results

    return wrong


@pytest.mark.parametrize("make_wrong", [train_oracle_without_a_step, train_oracle_keeps_gradients, train_oracle_returns_tensor_losses])
def test_wrong_train_oracle_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_train_oracle(make_wrong(lesson), lesson["oracle_logits"], lesson["answer_token_ids"], tokenizer)


@pytest.mark.parametrize("make_wrong", [accuracy_always_at_the_last_position, accuracy_skips_the_first_position])
def test_wrong_accuracy_by_position_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_accuracy_by_position(
            make_wrong(lesson), lesson["evaluate_oracle"], lesson["train_oracle"], tokenizer
        )


def test_lora_oracle_passes(lesson, tokenizer):
    section_tests().test_lora_oracle(lesson["lora_oracle"], tokenizer)


def lora_without_freezing(lesson):
    """Wrong: adapters are added but the base weights stay trainable."""

    def wrong(model, rank=16, alpha=32.0):
        for block in model.blocks:
            for module, names in [(block.attn, ["W_Q", "W_K", "W_V", "W_O"]), (block.mlp, ["W_in", "W_out"])]:
                for name in names:
                    lesson["parametrize"].register_parametrization(module, name, lesson["LoRA"](getattr(module, name).shape, rank, alpha / rank))
        return model

    return wrong


def lora_attention_only(lesson):
    """Wrong: the MLP weights get no adapter."""

    def wrong(model, rank=16, alpha=32.0):
        model.requires_grad_(False)
        for block in model.blocks:
            for name in ["W_Q", "W_K", "W_V", "W_O"]:
                lesson["parametrize"].register_parametrization(block.attn, name, lesson["LoRA"](getattr(block.attn, name).shape, rank, alpha / rank))
        for module in model.modules():
            if isinstance(module, lesson["LoRA"]):
                module.requires_grad_(True)
        return model

    return wrong


def lora_nonzero_start(lesson):
    """Wrong: B is initialised at random, so the adapted model no longer starts equal to the original."""
    correct = lesson["lora_oracle"]

    def wrong(model, rank=16, alpha=32.0):
        model = correct(model, rank, alpha)
        for module in model.modules():
            if isinstance(module, lesson["LoRA"]):
                module.B.data.normal_(0, 0.1)
        return model

    return wrong


@pytest.mark.parametrize("make_wrong", [lora_without_freezing, lora_attention_only, lora_nonzero_start])
def test_wrong_lora_oracle_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_lora_oracle(make_wrong(lesson), tokenizer)
