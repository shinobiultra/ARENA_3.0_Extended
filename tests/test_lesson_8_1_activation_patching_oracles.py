"""8.1 Activation Patching Refresher: the new exercises' tests against the solutions, and deliberately wrong variants that fail.

No model is downloaded: the self-repair decomposition is checked on a small random transformer, and the held-out
template scores on a random GPT-2-shaped model (GPT-2's cached tokenizer, tiny random weights).
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest

PART = "chapter8_automated_circuits.exercises.part1_activation_patching_refresher"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(scope="module")
def gpt2_shaped(sol):
    from transformer_lens import TransformerBridge, TransformerBridgeConfig
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        "gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )
    cfg = TransformerBridgeConfig(
        n_layers=12,
        d_model=32,
        n_heads=12,
        d_head=4,
        d_mlp=64,
        n_ctx=64,
        d_vocab=50257,
        act_fn="gelu",
        normalization_type="LNPre",
        init_mode="gpt2",
        initializer_range=0.3,
        seed=0,
        device="cpu",
        tokenizer_name="gpt2",
    )
    return TransformerBridge.boot_native(cfg, tokenizer=tokenizer).eval().requires_grad_(False)


def variant(sol, name, old, new):
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    assert old in source, f"{old!r} not found in {name}; update this wrong variant"
    namespace = dict(vars(sol))
    # Only the checked-in solution and the fixed substitutions in this test module are compiled.
    exec(compile(source.replace(old, new), name, "exec"), namespace)  # noqa: S102
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except AssertionError:
        return True
    return False


def test_self_repair_decomposition_passes_with_the_solution(sol, tests_mod):
    tests_mod.test_self_repair_decomposition(
        sol.self_repair_decomposition, sol.component_writes, sol.knockout_run_cache
    )


def test_self_repair_decomposition_wrong_variants_fail(sol, tests_mod):
    args = (sol.component_writes, sol.knockout_run_cache)
    cases = {
        "scale from the clean run": (
            'ko_cache["resid_post", n_layers - 1]',
            'clean_cache["resid_post", n_layers - 1]',
        ),
        "knocked-out heads counted as repair": ("other[layer, head] = False", "pass"),
        "no LayerNorm term": (
            "(1 / scale_ko - 1 / scale_clean) * (resid * direction).sum(-1)",
            "0 * (resid * direction).sum(-1)",
        ),
        "MLPs dropped": (
            "mlps = (mlps_ko - mlps_clean).sum(dim=0) / scale_clean",
            "mlps = 0 * (mlps_ko - mlps_clean).sum(dim=0) / scale_clean",
        ),
        "knocked-out run's own scale for the heads": (
            "sum(dim=(0, 1)) / scale_clean",
            "sum(dim=(0, 1)) / scale_ko",
        ),
    }
    for label, (old, new) in cases.items():
        wrong = variant(sol, "self_repair_decomposition", old, new)
        assert fails(tests_mod.test_self_repair_decomposition, wrong, *args), label


def test_component_writes_must_centre(sol, tests_mod, monkeypatch):
    wrong = variant(
        sol, "component_writes", "head_out = head_out - head_out.mean(-1, keepdim=True)", "pass"
    )
    # decomposition built on uncentred writes no longer adds up
    monkeypatch.setattr(sol, "component_writes", wrong)
    assert fails(
        tests_mod.test_self_repair_decomposition,
        sol.self_repair_decomposition,
        wrong,
        sol.knockout_run_cache,
    )


def test_heldout_noising_scores(sol, tests_mod, gpt2_shaped):
    tests_mod.test_heldout_noising_scores(
        sol.heldout_noising_scores, gpt2_shaped, sol.make_ioi_task, sol.sample_ioi_examples
    )


def test_heldout_noising_scores_wrong_variants_fail(sol, tests_mod, gpt2_shaped):
    args = (gpt2_shaped, sol.make_ioi_task, sol.sample_ioi_examples)
    same_templates = variant(
        sol,
        "heldout_noising_scores",
        "sample_ioi_examples(family, n, seed)",
        "sample_ioi_examples(sol_templates, n, seed)",
    )
    same_templates.__globals__["sol_templates"] = next(iter(sol.HELDOUT_TEMPLATES.values()))
    assert fails(tests_mod.test_heldout_noising_scores, same_templates, *args), (
        "same template for every family"
    )
    denoising = variant(
        sol,
        "heldout_noising_scores",
        "head_sweep(model, heldout_task.clean_tokens, get_z(model, heldout_task.corrupted_tokens), heldout_task.metric)",
        "head_sweep(model, heldout_task.corrupted_tokens, get_z(model, heldout_task.clean_tokens), heldout_task.metric)",
    )
    assert fails(tests_mod.test_heldout_noising_scores, denoising, *args), (
        "denoising instead of noising"
    )
    unnormalised = variant(
        sol, "heldout_noising_scores", "patching_score(deltas, m_clean, m_corr)", "deltas"
    )
    assert fails(tests_mod.test_heldout_noising_scores, unnormalised, *args), (
        "raw deltas instead of scores"
    )
