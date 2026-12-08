"""19.2 Do real models converge?: the section's tests against the solutions, and wrong variants that must fail.

Everything runs on a CPU in seconds, on tiny random models; only Pythia's tokenizer is downloaded (once, a few MB).
"""

from __future__ import annotations

import importlib
import inspect
import math
import textwrap

import pytest
import torch as t

PART = "chapter19_platonic_representation_hypothesis.exercises.part2_do_real_models_converge"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def T():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def few_threads():
    threads = t.get_num_threads()
    t.set_num_threads(min(threads, 4))
    yield
    t.set_num_threads(threads)


def variant(sol, name, old, new, **overrides):
    """The solution function `name` with one piece of its source replaced: a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = {**vars(sol), **overrides}
    exec(compile(source.replace(old, new), name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


FUNCTIONS = ["extract_language_features", "extract_vision_features", "bits_per_byte", "debiased_cka_grid",
             "per_item_mutual_knn", "bootstrap_over_items"]


@pytest.mark.parametrize("name", FUNCTIONS)
def test_solution_passes(sol, T, name):
    getattr(T, "test_" + name)(getattr(sol, name))


def test_registration_passes(sol, T):
    T.test_claims(sol.CLAIMS)
    T.test_predictions(sol.PREDICTIONS, sol.VERDICT_RULE, sol.log)


def test_placeholder_claims_fail(sol, T):
    claims = {k: dict(v) for k, v in sol.CLAIMS.items()}
    claims["C3"]["refuted_if"] = "..."
    assert fails(T.test_claims, claims)
    assert fails(T.test_claims, {k: v for k, v in sol.CLAIMS.items() if k != "C4"})


def test_unregistered_predictions_fail(sol, T):
    research_tools = importlib.import_module("chapter10_capstone_research_sprint.exercises.research_tools")
    assert fails(T.test_predictions, sol.PREDICTIONS, sol.VERDICT_RULE, research_tools.ResearchLog())
    assert fails(T.test_predictions, {**sol.PREDICTIONS, "raw_1.4b": (0.2, 0.1)}, sol.VERDICT_RULE, sol.log)


def test_language_mean_over_pad_tokens_fails(sol, T):
    wrong = variant(sol, "extract_language_features", "(h.float() * m).sum(1) / m.sum(1)", "h.float().mean(1)")
    assert fails(T.test_extract_language_features, wrong)


def test_language_last_position_fails(sol, T):
    wrong = variant(sol, "extract_language_features", "(h.float() * m).sum(1) / m.sum(1)", "h.float()[:, -1]")
    assert fails(T.test_extract_language_features, wrong)


def test_vision_patch_mean_fails(sol, T):
    wrong = variant(sol, "extract_vision_features", "h[:, 0].float()", "h.float().mean(1)")
    assert fails(T.test_extract_vision_features, wrong)


def test_vision_final_layer_only_fails(sol, T):
    wrong = variant(sol, "extract_vision_features", "for h in hidden]", "for h in hidden[-1:]]")
    assert fails(T.test_extract_vision_features, wrong)


def test_bits_per_byte_in_nats_fails(sol, T):
    wrong = variant(sol, "bits_per_byte", "nats / np.log(2) / n_bytes", "nats / n_bytes")
    assert fails(T.test_bits_per_byte, wrong)


def test_bits_per_byte_per_token_fails(sol, T):
    wrong = variant(sol, "bits_per_byte", "n_bytes += utils.token_bytes(tokenizer, ids[:, 1:][predicted].tolist())",
                    "n_bytes += int(predicted.sum())")
    assert fails(T.test_bits_per_byte, wrong)


def test_bits_per_byte_counting_the_first_token_fails(sol, T):
    wrong = variant(sol, "bits_per_byte", "n_bytes += utils.token_bytes(tokenizer, ids[:, 1:][predicted].tolist())",
                    "n_bytes += utils.token_bytes(tokenizer, ids[mask.bool()].tolist())")
    assert fails(T.test_bits_per_byte, wrong)


def test_bits_per_byte_counting_pads_fails(sol, T):
    wrong = variant(sol, "bits_per_byte", "predicted = mask[:, 1:].bool()", "predicted = t.ones_like(mask[:, 1:]).bool()")
    assert fails(T.test_bits_per_byte, wrong)


def test_cka_grid_with_diagonal_kept_fails(sol, T):
    wrong = variant(sol, "debiased_cka_grid", "return grams - t.diag_embed(grams.diagonal(dim1=1, dim2=2))", "return grams")
    assert fails(T.test_debiased_cka_grid, wrong)


def test_cka_grid_biased_fails(sol, T):
    utils = importlib.import_module(PART + ".utils")
    assert fails(T.test_debiased_cka_grid, utils.biased_cka_grid)


def test_per_item_mutual_knn_including_self_fails(sol, T):
    def knn_with_self(X, k):
        u = X / X.norm(dim=-1, keepdim=True)
        return (u @ u.T).topk(k, dim=-1).indices

    wrong = variant(sol, "per_item_mutual_knn", "k)", "k)", knn_indices=knn_with_self)
    assert fails(T.test_per_item_mutual_knn, wrong)


def test_bootstrap_of_the_items_not_the_mean_fails(sol, T):
    def wrong(per_item, n_boot=1000, seed=0, alpha=0.05):
        m, sd = per_item.double().mean().item(), per_item.double().std().item()
        return m - 1.96 * sd, m + 1.96 * sd

    assert fails(T.test_bootstrap_over_items, wrong)


def test_bootstrap_without_replacement_fails(sol, T):
    wrong = variant(sol, "bootstrap_over_items", "draws = t.randint(len(values), (n_boot, len(values)), generator=generator)",
                    "draws = t.stack([t.randperm(len(values), generator=generator) for _ in range(n_boot)])")
    assert fails(T.test_bootstrap_over_items, wrong)


def test_token_bytes_matches_utf8(T):
    utils = importlib.import_module(PART + ".utils")
    tokenizer = T._tokenizer()
    for text in ["Hello, world!", "naïve café — 東京", "  spaces\tand\nnewlines"]:
        ids = tokenizer(text)["input_ids"]
        assert utils.token_bytes(tokenizer, ids) == len(text.encode()), text
    assert math.isfinite(utils.token_bytes(tokenizer, []))
