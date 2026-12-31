"""7.3 Mini Activation Oracles: CPU oracles for the lesson's training and evaluation methods, no downloads except GPT-2's tokenizer
(already in the Hugging Face cache once the lesson has been run), and deliberately wrong variants that must fail the lesson's tests."""

from __future__ import annotations

import ast
import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part3_mini_activation_oracles"
MASTER = "master_7_3.py"
FUNCTIONS = (
    "load_gpt2",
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
CONSTANTS = ("GPT2_REVISION", "PLACEHOLDER", "INJECT_LAYER", "TRAIN_QUESTIONS")


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the lesson tests from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def master_namespace():
    """The master's solution functions and the constants they use, compiled in one namespace (no model loads)."""
    from collections.abc import Callable

    from jaxtyping import Float, Int
    from torch import Tensor
    from transformer_lens import TransformerBridge

    namespace = {
        "t": t,
        "F": F,
        "random": random,
        "Callable": Callable,
        "Float": Float,
        "Int": Int,
        "Tensor": Tensor,
        "TransformerBridge": TransformerBridge,
        "nn": t.nn,
        "parametrize": t.nn.utils.parametrize,
        "tqdm": lambda iterable, **kwargs: iterable,
    }
    tree = ast.parse((ROOT / "infrastructure/chapters" / CHAPTER / MASTER).read_text())
    keep: list[ast.stmt] = []
    for node in tree.body:
        if (
            (isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS)
            or (isinstance(node, ast.ClassDef) and node.name == "LoRA")
            or isinstance(node, ast.Assign)
            and any(isinstance(x, ast.Name) and x.id in CONSTANTS for x in node.targets)
        ):
            keep.append(node)
    # Constants first, so that default arguments can see them
    keep.sort(key=lambda node: not isinstance(node, ast.Assign))
    # Only the named definitions and constants from the checked-in master are executed.
    exec(  # noqa: S102
        compile(
            "from __future__ import annotations\n"
            + ast.unparse(ast.Module(body=keep, type_ignores=[])),
            MASTER,
            "exec",
        ),
        namespace,
    )
    return namespace


@pytest.fixture(scope="module")
def lesson():
    return master_namespace()


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer

    # Load only the tokenizer, pinned to the same revision as the lesson.
    return AutoTokenizer.from_pretrained(
        "gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )


def test_train_oracle_passes(lesson, tokenizer):
    section_tests().test_train_oracle(
        lesson["train_oracle"], lesson["oracle_logits"], lesson["answer_token_ids"], tokenizer
    )


def test_accuracy_by_position_passes(lesson, tokenizer):
    section_tests().test_accuracy_by_position(
        lesson["accuracy_by_position"], lesson["evaluate_oracle"], lesson["train_oracle"], tokenizer
    )


# ---------------------------------------------------------------------------------------------------------------
# Deliberately wrong variants: each must fail the lesson's own test
# ---------------------------------------------------------------------------------------------------------------


def train_oracle_without_a_step(lesson):
    """Wrong: the loss is computed and back-propagated but the optimizer never steps."""

    def wrong(
        oracle, examples, acts, center, n_steps=800, batch_size=64, lr=1e-4, position="last", seed=0
    ):
        rng = random.Random(seed)
        losses = []
        for _ in range(n_steps):
            vectors, questions, answers, _ = lesson["sample_oracle_batch"](
                examples, acts, batch_size, rng, position=position
            )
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
            accs = lesson["evaluate_oracle"](
                oracle, t.stack([a[pos] for a in acts]), examples, center, questions=questions
            )
            for family in questions:
                results[family].append(accs[family])
        return results

    return wrong


@pytest.mark.parametrize(
    "make_wrong",
    [train_oracle_without_a_step, train_oracle_keeps_gradients, train_oracle_returns_tensor_losses],
)
def test_wrong_train_oracle_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_train_oracle(
            make_wrong(lesson), lesson["oracle_logits"], lesson["answer_token_ids"], tokenizer
        )


@pytest.mark.parametrize(
    "make_wrong", [accuracy_always_at_the_last_position, accuracy_skips_the_first_position]
)
def test_wrong_accuracy_by_position_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_accuracy_by_position(
            make_wrong(lesson), lesson["evaluate_oracle"], lesson["train_oracle"], tokenizer
        )


def test_lora_oracle_passes(lesson, tokenizer):
    section_tests().test_lora_oracle(lesson["lora_oracle"], tokenizer)


def test_gpt2_bridge_oracle(lesson, tokenizer, monkeypatch):
    """Run the lesson's loader and exercise checks against a small GPT-2 with its actual projection layouts."""
    from transformers import GPT2Config, GPT2LMHeadModel

    def random_gpt2(name, revision):
        assert name == "gpt2" and revision == lesson["GPT2_REVISION"]
        # Match the native fixture's width-adjusted initialization so the injection has a measurable effect.
        cfg = GPT2Config(
            n_layer=2,
            n_embd=32,
            n_head=4,
            n_inner=128,
            n_positions=64,
            initializer_range=0.8 / 32**0.5,
        )
        return GPT2LMHeadModel(cfg)

    def load(tokenizer, seed=0):
        with t.random.fork_rng(devices=[]):
            t.manual_seed(seed)
            return lesson["load_gpt2"]()

    monkeypatch.setitem(
        lesson, "AutoModelForCausalLM", SimpleNamespace(from_pretrained=random_gpt2)
    )
    monkeypatch.setitem(
        lesson, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda name, revision: tokenizer)
    )
    monkeypatch.setitem(lesson, "device", t.device("cpu"))
    checks = section_tests()
    monkeypatch.setattr(checks, "_tiny_oracle", load)
    model = load(tokenizer)
    checks.test_tokenize_oracle_prompts(
        lesson["tokenize_oracle_prompts"], model, lesson["oracle_prompt"], lesson["PLACEHOLDER"]
    )
    checks.test_oracle_logits(
        lesson["oracle_logits"],
        lesson["tokenize_oracle_prompts"],
        lesson["make_injection_hook"],
        model,
    )
    checks.test_lora_oracle(lesson["lora_oracle"], tokenizer)


def lora_without_freezing(lesson):
    """Wrong: adapters are added but the base weights stay trainable."""

    def wrong(model, rank=16, alpha=32.0):
        lesson["lora_oracle"](model, rank, alpha)
        model.requires_grad_(True)
        return model

    return wrong


def lora_attention_only(lesson):
    """Wrong: the MLP weights get no adapter."""

    def wrong(model, rank=16, alpha=32.0):
        lesson["lora_oracle"](model, rank, alpha)
        for block in model.blocks:
            for bridge in (block.mlp.get_submodule("in"), block.mlp.out):
                lesson["parametrize"].remove_parametrizations(
                    bridge.original_component, "weight", leave_parametrized=False
                )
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


@pytest.mark.parametrize(
    "make_wrong", [lora_without_freezing, lora_attention_only, lora_nonzero_start]
)
def test_wrong_lora_oracle_fails(lesson, tokenizer, make_wrong):
    with pytest.raises(AssertionError):
        section_tests().test_lora_oracle(make_wrong(lesson), tokenizer)
