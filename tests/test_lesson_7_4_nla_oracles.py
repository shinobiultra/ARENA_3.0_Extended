"""7.4 Mini Natural Language Autoencoders: the training-loop tests pass the master's solutions and fail wrong variants."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import pytest
import torch as t
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part4_mini_natural_language_autoencoders"
MASTER = ROOT / "infrastructure/chapters" / CHAPTER / "master_7_4.py"
CONSTANTS = ("NOUNS", "TIME_ADVERBS", "PREPOSITIONS", "LAYER", "NOUN_WORDS", "TIME_WORDS", "ABSTRACT_WORDS", "WORDS", "EOS",
             "MAX_WORDS", "FACT_ORDER")
FUNCTIONS = ("teacher_description", "encode_descriptions", "description_logprobs", "description_mask", "sample_descriptions",
             "read_with_gpt2", "text_features", "group_advantages", "kl_to_reference", "policy_gradient_loss")
TRAINERS = ("train_verbaliser", "train_reconstructor", "train_nla")


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TREE = ast.parse(MASTER.read_text())


def _source(name: str) -> str:
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return ast.unparse(node)
        if isinstance(node, ast.Assign) and any(isinstance(t_, ast.Name) and t_.id == name for t_ in node.targets):
            return ast.unparse(node)
    raise KeyError(name)


def namespace(variants: dict[str, tuple[str, str]] | None = None) -> dict:
    """The master's definitions (constants, helpers, classes, trainers), with optional source replacements."""
    variants = variants or {}
    ns = {"t": t, "nn": nn, "F": F, "tqdm": lambda iterable, **kwargs: iterable, "random": __import__("random")}
    ns["Float"] = ns["Int"] = ns["Bool"] = ns["Tensor"] = ns["HookedTransformer"] = type("Any", (), {"__class_getitem__": classmethod(lambda c, i: c)})
    ns["pd"] = None
    names = (*CONSTANTS, "ActivationVerbaliser", "ActivationReconstructor", *FUNCTIONS, *TRAINERS)
    for name in names:
        source = _source(name)
        if name in variants:
            old, new = variants[name]
            assert old in source, f"{old!r} not in {name}; update the wrong variant"
            source = source.replace(old, new)
        exec(compile("from __future__ import annotations\n" + source, str(MASTER), "exec"), ns)
        if name == "EOS":
            ns["WORD_TOKEN_IDS"] = t.arange(len(ns["WORDS"])) + 1000  # token ids of the toy LM's 50,257-word vocabulary
    return ns


def run_verbaliser_test(ns):
    section_tests().test_train_verbaliser(ns["train_verbaliser"], ns["ActivationVerbaliser"])


def run_reconstructor_test(ns):
    section_tests().test_train_reconstructor(ns["train_reconstructor"], ns["ActivationReconstructor"], ns["ActivationVerbaliser"])


def run_nla_test(ns):
    section_tests().test_train_nla(
        ns["train_nla"], ns["ActivationReconstructor"], ns["ActivationVerbaliser"], ns["sample_descriptions"],
        ns["description_logprobs"], ns["description_mask"], ns["kl_to_reference"],
    )


@pytest.mark.parametrize("runner", [run_verbaliser_test, run_reconstructor_test, run_nla_test])
def test_solutions_pass(runner):
    runner(namespace())


VERBALISER_WRONG = {
    "loss sign flipped": ("loss = -(token_logprobs", "loss = (token_logprobs"),
    "no optimizer step": ("optimizer.step()", "pass"),
}
RECONSTRUCTOR_WRONG = {
    "no optimizer step": ("optimizer.step()", "pass"),
    "fresh optimizer instead of the one passed in": (
        "optimizer.zero_grad()", "optimizer = t.optim.SGD(ar.parameters(), lr=0.1)\n        optimizer.zero_grad()"
    ),
}
NLA_WRONG = {
    "verbaliser always trained": ("if train_av:", "if True:"),
    "KL term dropped": ("if beta > 0:", "if False:"),
    "reconstructor never stepped": ("ar_optimizer.step()", "pass"),
}


@pytest.mark.parametrize("label", VERBALISER_WRONG)
def test_train_verbaliser_fails_wrong_variant(label):
    with pytest.raises(AssertionError):
        run_verbaliser_test(namespace({"train_verbaliser": VERBALISER_WRONG[label]}))


@pytest.mark.parametrize("label", RECONSTRUCTOR_WRONG)
def test_train_reconstructor_fails_wrong_variant(label):
    with pytest.raises(AssertionError):
        run_reconstructor_test(namespace({"train_reconstructor": RECONSTRUCTOR_WRONG[label]}))


@pytest.mark.parametrize("label", NLA_WRONG)
def test_train_nla_fails_wrong_variant(label):
    with pytest.raises(AssertionError):
        run_nla_test(namespace({"train_nla": NLA_WRONG[label]}))
