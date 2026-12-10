"""7.2 Feature Verbalizers: CPU oracles for explain_units, fuzzing_auroc and cross_dataset_scores, with deliberately
wrong variants. No model or LLM loads: a word-level fake tokenizer stands in for GPT-2, and scripted stand-ins for the
LLM calls."""

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = "chapter7_activation_to_language"
PART = "part2_feature_verbalizers"
MASTER = "master_7_2.py"
FUNCTIONS = (
    "window_bounds",
    "get_window",
    "top_activating_examples",
    "random_examples",
    "format_example",
    "build_explainer_messages",
    "clean_explanation",
    "explain_units",
    "scoring_examples",
    "auroc",
    "cross_dataset_scores",
    "fuzzing_auroc",
)
CONSTANTS = ("WINDOW_BEFORE", "EXPLAINER_SYSTEM", "FEWSHOT_EXAMPLES", "FEWSHOT_MARKED", "FEWSHOT_EXPLANATION", "FUZZ_TEMPLATE")


def section_tests():
    path = ROOT / CHAPTER / "exercises" / PART / "tests.py"
    spec = importlib.util.spec_from_file_location("lesson_tests_" + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def master_namespace(replace: dict[str, tuple[str, str]] | None = None) -> dict:
    """Executes the lesson's helper constants and functions (solution bodies) from the master file.

    `replace` maps a function name to an (old, new) source substitution, to build a deliberately wrong variant.
    """
    tree = ast.parse((ROOT / "infrastructure/chapters" / CHAPTER / MASTER).read_text())
    namespace = {"t": t, "utils": None, "detection_scores": None, "simulation_scores": None}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)]
            if any(name in CONSTANTS or name == "WINDOW_AFTER" for name in names):
                exec(compile(ast.Module(body=[node], type_ignores=[]), MASTER, "exec"), namespace)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            node.decorator_list = []
            source = ast.unparse(node)
            if replace and node.name in replace:
                old, new = replace[node.name]
                assert old in source, f"variant text not found in {node.name}: {old!r}"
                source = source.replace(old, new)
            exec(compile("from __future__ import annotations\n" + source, MASTER, "exec"), namespace)
    return namespace


class FakeModel:
    """A word-level tokenizer with GPT-2's conventions: BOS id 0, and words after the first carry their leading space."""

    def __init__(self):
        self.vocab = ["<|endoftext|>"]

    def _id(self, word: str) -> int:
        if word not in self.vocab:
            self.vocab.append(word)
        return self.vocab.index(word)

    def to_tokens(self, texts: list[str]) -> t.Tensor:
        rows = [[0] + [self._id(w) for w in re.findall(r" ?\S+", text)] for text in texts]
        width = max(len(row) for row in rows)
        return t.tensor([row + [0] * (width - len(row)) for row in rows])

    def to_string(self, tokens: t.Tensor) -> str:
        ids = [int(tokens)] if tokens.dim() == 0 else tokens.tolist()
        return "".join(self.vocab[i] for i in ids)


# ---------------------------------------------------------------------------------------------------
# explain_units
# ---------------------------------------------------------------------------------------------------


def test_explain_units_solution_passes():
    namespace = master_namespace()
    section_tests().test_explain_units(namespace["explain_units"], FakeModel())


@pytest.mark.parametrize(
    "variant",
    [
        # wrong: the highlight threshold uses the maximum over all units, not this unit's own maximum
        ("threshold = threshold_frac * unit_acts.max().item()", "threshold = threshold_frac * acts.max().item()"),
        # wrong: the marked tokens keep their leading space
        (".replace('\\n', '↵').strip()", ".replace('\\n', '↵')"),
        # wrong: examples are listed weakest first
        ("in top_activating_examples(unit_acts, k)", "in reversed(top_activating_examples(unit_acts, k))"),
        # wrong: the raw replies are returned without clean_explanation
        ("return [clean_explanation(reply) for reply in replies]", "return replies"),
    ],
    ids=["global-threshold", "unstripped-marked-tokens", "weakest-first", "uncleaned-replies"],
)
def test_explain_units_wrong_variants_fail(variant):
    namespace = master_namespace({"explain_units": variant})
    with pytest.raises(AssertionError):
        section_tests().test_explain_units(namespace["explain_units"], FakeModel())


# ---------------------------------------------------------------------------------------------------
# cross_dataset_scores
# ---------------------------------------------------------------------------------------------------


def test_cross_dataset_scores_solution_passes():
    namespace = master_namespace()
    section_tests().test_cross_dataset_scores(namespace["cross_dataset_scores"], namespace["scoring_examples"])


@pytest.mark.parametrize(
    "variant",
    [
        # wrong: every latent gets the same scoring seed
        ("t.Generator().manual_seed(seed + j)", "t.Generator().manual_seed(seed)"),
        # wrong: the keys are (dataset, explanation source)
        ("results[source, data_name]", "results[data_name, source]"),
        # wrong: the explanations of the first source are scored for every source
        ("explanation_list, examples", "list(explanation_sets.values())[0], examples"),
    ],
    ids=["shared-seed", "swapped-keys", "first-source-only"],
)
def test_cross_dataset_scores_wrong_variants_fail(variant):
    namespace = master_namespace({"cross_dataset_scores": variant})
    with pytest.raises(AssertionError):
        section_tests().test_cross_dataset_scores(namespace["cross_dataset_scores"], namespace["scoring_examples"])


# ---------------------------------------------------------------------------------------------------
# fuzzing_auroc (given in the lesson, so tested here only)
# ---------------------------------------------------------------------------------------------------


def fuzz_fixture():
    """Ten sentences in which one unit fires on " cat" only, and a fake judge that says Yes exactly when " cat" is highlighted."""
    model = FakeModel()
    sentences = [f"word{i} the cat sat near the mat with a dog" for i in range(10)]
    tokens = model.to_tokens(sentences)
    cat = model.vocab.index(" cat")
    acts = (tokens == cat).float() * t.linspace(1.0, 2.0, 10)[:, None]
    judged = []

    def judge(tokenizer, llm, requests, template=None, batch_size=64):
        judged.extend(text for _, text in requests)
        return t.tensor([1.0 if "<< cat>>" in text else 0.0 for _, text in requests])

    return model, tokens, acts, judge, judged


def run_fuzzing(namespace, judge, model, tokens, acts):
    namespace["detection_scores"] = judge
    return namespace["fuzzing_auroc"](model, tokens, [acts], ["the word cat"], None, None, t.Generator().manual_seed(0))


def test_fuzzing_auroc_solution():
    namespace = master_namespace()
    model, tokens, acts, judge, judged = fuzz_fixture()
    result = run_fuzzing(namespace, judge, model, tokens, acts)
    assert result.shape == (1,)
    assert result.item() == 1.0, "A judge that recognises the right highlight should separate real from moved highlights"
    assert len(judged) == 20, "Each top excerpt is judged twice: real and moved highlights"
    assert all(text.count("<<") == 1 for text in judged), "Moved highlights keep the number of highlighted tokens"
    constant = run_fuzzing(namespace, lambda *args, **kwargs: t.zeros(len(args[2])), model, tokens, acts)
    assert constant.item() == 0.5, "A judge that always gives the same answer has AUROC 0.5"


def test_fuzzing_auroc_wrong_variant_fails():
    # wrong: the "shuffled" highlights are drawn from the active tokens, so they land on the real ones again
    namespace = master_namespace({"fuzzing_auroc": ("candidates = (~active).nonzero()", "candidates = active.nonzero()")})
    model, tokens, acts, judge, _ = fuzz_fixture()
    assert run_fuzzing(namespace, judge, model, tokens, acts).item() != 1.0
