"""7.4 Mini Natural Language Autoencoders: offline oracles for the three training loops, no downloads.

The lesson's own tests for `train_verbaliser`, `train_reconstructor` and `train_nla` read the language model from the
function's globals. Here the master's definitions are compiled into a namespace whose "GPT-2" is a tiny float64
TransformerBridge built from a config, so the solutions must pass and deliberately wrong variants must fail.
"""

from __future__ import annotations

import ast
import importlib.util
import random
from pathlib import Path

import pytest
import torch as t
from transformer_lens import TransformerBridge, TransformerBridgeConfig

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part4_mini_natural_language_autoencoders"
MASTER = ROOT / "infrastructure/chapters" / CHAPTER / "master_7_4.py"
TOY_LAYER = 1  # the toy model has two blocks; the reconstructor reads resid_pre of block 1

# Top-level definitions the training loops need, in master order (constants first, then functions and classes).
NAMES = [
    "NOUNS", "TIME_ADVERBS", "PREPOSITIONS", "NOUN_WORDS", "TIME_WORDS", "ABSTRACT_WORDS", "WORDS", "EOS", "MAX_WORDS",
    "FACT_ORDER", "teacher_description", "encode_descriptions", "ActivationVerbaliser", "description_logprobs",
    "description_mask", "sample_descriptions", "train_verbaliser", "read_with_gpt2", "text_features",
    "ActivationReconstructor", "train_reconstructor", "group_advantages", "kl_to_reference", "policy_gradient_loss",
    "train_nla",
]  # fmt: skip


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the lesson tests from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def master_nodes() -> dict[str, ast.stmt]:
    nodes = {}
    for node in ast.parse(MASTER.read_text()).body:
        # first definition wins: the quiz's key runs later rebind some names (e.g. `text_features` for layer 4)
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes.setdefault(node.name, node)
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            nodes.setdefault(node.targets[0].id, node)
    return nodes


def toy_model() -> TransformerBridge:
    cfg = TransformerBridgeConfig(
        n_layers=2, d_model=16, n_ctx=8, d_head=8, n_heads=2, d_mlp=32, d_vocab=60, act_fn="gelu", dtype=t.float64,
        device="cpu", seed=0,
    )  # fmt: skip
    model = TransformerBridge.boot_native(cfg, dtype=cfg.dtype)
    assert model.W_E.dtype == t.float64
    model.tokenizer = type("ToyTokenizer", (), {"bos_token_id": 0, "padding_side": "right"})()
    return model.requires_grad_(False)


def lesson_namespace(replace: dict[str, tuple[str, str]] | None = None) -> dict:
    """Compiles the master's definitions with a toy model. `replace` maps a name to (old, new) source edits."""
    import torch.nn.functional as F
    from torch import nn

    namespace: dict[str, object] = {
        "t": t, "nn": nn, "F": F, "random": random, "tqdm": lambda iterable, **kwargs: iterable,
        "model": toy_model(), "LAYER": TOY_LAYER, "evaluate_nla": lambda av, ar: {},
    }  # fmt: skip
    nodes = master_nodes()
    for name in NAMES:
        node = nodes[name]
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            node.decorator_list = [d for d in node.decorator_list if "no_grad" in ast.unparse(d)]
        source = ast.unparse(node)
        if replace and name in replace:
            old, new = replace[name]
            if (
                old not in source
            ):  # not an AssertionError, so a stale variant can't pass as "fails the test"
                raise LookupError(
                    f"wrong variant of {name}: {old!r} not found in the master's source"
                )
            source = source.replace(old, new)
        # Each definition comes from the checked-in master, with fixed test mutations only.
        exec(  # noqa: S102
            compile("from __future__ import annotations\n" + source, str(MASTER), "exec"), namespace
        )
    words = namespace["WORDS"]
    if not isinstance(words, list):
        raise TypeError("The lesson vocabulary WORDS must be a list.")
    namespace["WORD_TOKEN_IDS"] = t.arange(len(words)) + 1  # toy token ids, 0 is BOS
    return namespace


@pytest.fixture(autouse=True)
def float64_default():
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float64)
    yield
    t.set_default_dtype(previous)


def run(test_name: str, namespace: dict):
    tests = section_tests()
    if test_name == "train_verbaliser":
        tests.test_train_verbaliser(
            namespace["train_verbaliser"], namespace["ActivationVerbaliser"]
        )
    elif test_name == "train_reconstructor":
        tests.test_train_reconstructor(
            namespace["train_reconstructor"],
            namespace["ActivationReconstructor"],
            namespace["ActivationVerbaliser"],
        )
    else:
        tests.test_train_nla(
            namespace["train_nla"],
            namespace["ActivationVerbaliser"],
            namespace["ActivationReconstructor"],
        )


@pytest.mark.parametrize("name", ["train_verbaliser", "train_reconstructor", "train_nla"])
def test_solutions_pass_on_the_toy_model(name):
    run(name, lesson_namespace())


WRONG = {
    "verbaliser loss counts the padding after EOS": (
        "train_verbaliser",
        {"train_verbaliser": ("(token_logprobs * description_mask(ids)).sum(dim=-1)", "token_logprobs.sum(dim=-1)")},
    ),
    "verbaliser never steps": ("train_verbaliser", {"train_verbaliser": ("optimizer.step()", "pass")}),
    "verbaliser loss averaged over slots": (
        "train_verbaliser",
        {"train_verbaliser": ("(token_logprobs * description_mask(ids)).sum(dim=-1).mean()", "(token_logprobs * description_mask(ids)).mean()")},
    ),
    "reconstructor makes its own optimizer": (
        "train_reconstructor",
        {"train_reconstructor": ("generator = t.Generator()", "optimizer = t.optim.Adam(ar.parameters(), lr=0.01)\n    generator = t.Generator()")},
    ),
    "reconstructor loss with the wrong sign": (
        "train_reconstructor",
        {"train_reconstructor": ("loss = (ar(text_features(model, ids)) - h).pow(2).sum(dim=-1).mean()", "loss = -(ar(text_features(model, ids)) - h).pow(2).sum(dim=-1).mean()")},
    ),
    "NLA trains the verbaliser even when told not to": ("train_nla", {"train_nla": ("if train_av:", "if True:")}),
    "NLA never steps the reconstructor": ("train_nla", {"train_nla": ("ar_optimizer.step()", "pass")}),
    "NLA forgets the final evaluation": (
        "train_nla",
        {"train_nla": ("history.append({'step': n_steps, **evaluate_nla(av, ar)})", "pass")},
    ),
}  # fmt: skip


@pytest.mark.parametrize("label", list(WRONG))
def test_wrong_variants_fail(label):
    test_name, replace = WRONG[label]
    with pytest.raises(AssertionError):
        run(test_name, lesson_namespace(replace))
