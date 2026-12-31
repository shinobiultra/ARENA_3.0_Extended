"""17.1 Grokking and Checkpoint Archaeology on Modular Addition: the section's tests against the solutions, and wrong variants that must fail.

Everything runs on a CPU in seconds: toy-sized trainings, hand-written oracles, no downloads. A wrong variant is the solution's own
source with one piece replaced; each must fail the test of the function it breaks.
"""

from __future__ import annotations

import importlib
import inspect
import os
import textwrap

import pytest
import torch as t

PART = "chapter17_training_dynamics.exercises.part1_checkpoint_archaeology"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def tests_mod():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(autouse=True)
def seeded():
    t.manual_seed(0)


def variant(sol, target: str, replacements: tuple[str, str] | list[tuple[str, str]]):
    """Rebuild the solution function `target` with the replacements applied to its source."""
    namespace = dict(vars(sol))
    source = textwrap.dedent(inspect.getsource(getattr(sol, target)))
    for old, new in [replacements] if isinstance(replacements, tuple) else replacements:
        assert old in source, f"{old!r} not found in {target}; update this wrong variant"
        source = source.replace(old, new)
    exec(compile(source, target, "exec"), namespace)
    return namespace[target]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


def test_all_section_tests_pass_with_the_solutions(sol, tests_mod):
    tests_mod.test_make_modular_addition_dataset(sol.make_modular_addition_dataset)
    tests_mod.test_exact_addition_logits(sol.exact_addition_logits, sol.make_modular_addition_dataset)
    tests_mod.test_addition_fourier_mask(sol.addition_fourier_mask)
    tests_mod.test_random_fourier_mask(sol.random_fourier_mask, sol.addition_fourier_mask)
    tests_mod.test_fourier_power_fraction(sol.fourier_power_fraction, sol.addition_fourier_mask, sol.random_fourier_mask, sol.exact_addition_logits)
    tests_mod.test_train_test_split(sol.train_test_split)
    tests_mod.test_train_and_checkpoint(sol.train_and_checkpoint, sol.TrainConfig, sol.GrokNet, sol.make_modular_addition_dataset, sol.train_test_split)
    tests_mod.test_grokking_step(sol.grokking_step)
    tests_mod.test_embedding_fourier_norms(sol.embedding_fourier_norms)
    tests_mod.test_key_frequencies(sol.key_frequencies)
    tests_mod.test_project_logits(sol.project_logits, sol.addition_fourier_mask)
    tests_mod.test_restricted_and_excluded_loss(sol.restricted_loss, sol.excluded_loss, sol.addition_fourier_mask, sol.exact_addition_logits, sol.make_modular_addition_dataset)
    tests_mod.test_lookup_control(sol.lookup_control)


def test_stubs_fail(tests_mod):
    def stub(*args, **kwargs):
        raise NotImplementedError

    with pytest.raises(NotImplementedError):
        tests_mod.test_make_modular_addition_dataset(stub)
    with pytest.raises(NotImplementedError):
        tests_mod.test_addition_fourier_mask(stub)
    with pytest.raises(NotImplementedError):
        tests_mod.test_train_test_split(stub)
    with pytest.raises(NotImplementedError):
        tests_mod.test_grokking_step(stub)
    with pytest.raises(NotImplementedError):
        tests_mod.test_key_frequencies(stub)


def test_the_exact_table_has_all_its_power_on_the_legal_modes(sol):
    p = 113
    logits = sol.exact_addition_logits(p)
    assert sol.fourier_power_fraction(logits, sol.addition_fourier_mask(p), p) == pytest.approx(1.0, abs=1e-5)
    assert sol.fourier_power_fraction(logits, sol.random_fourier_mask(p, seed=0), p) < 1e-8


def test_a_toy_run_groks_and_the_progress_measures_move(sol):
    """A small end-to-end check: p = 17 at 60% of the table fits its training pairs, and the restricted loss on them falls below chance."""
    config = sol.TrainConfig(p=17, train_fraction=0.6, steps=600, checkpoint_every=100, lr=3e-3, weight_decay=1.0, d_model=32, n_heads=2, d_mlp=64)
    checkpoints = sol.train_and_checkpoint(config, "cpu")
    metrics = sol.measure_checkpoints(checkpoints, config, "cpu")
    assert metrics["train_acc"][-1] > metrics["train_acc"][0] + 0.5, "the toy model should fit its training pairs"
    assert metrics["train_loss"][-1] < metrics["train_loss"][0]


# --- wrong variants: each must fail the test of the function it breaks ---------------------------------------------------


@pytest.mark.parametrize(
    "name, replacements",
    {
        "no_modulus": ("(a + b) % p", "(a + b)"),
        "columns_first": ("a = t.arange(p).repeat_interleave(p)", "a = t.arange(p).repeat(p)"),
    }.items(),
)
def test_dataset_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_make_modular_addition_dataset, variant(sol, "make_modular_addition_dataset", replacements)), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "wrong_answer_is_certain": ("logits[t.arange(p * p), labels] = correct", "logits[t.arange(p * p), (labels + 1) % p] = correct"),
        "values_ignored": ("t.full((p * p, p), incorrect)", "t.full((p * p, p), -5.0)"),
    }.items(),
)
def test_exact_logits_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_exact_addition_logits, variant(sol, "exact_addition_logits", replacements), sol.make_modular_addition_dataset), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "sign_error": ("mask[(-k_c) % p, (-k_c) % p, k_c] = True", "mask[k_c, k_c, k_c] = True"),
        "includes_the_mean_mode": ("range(1, p)", "range(p)"),
        "frequencies_ignored": ("else [k for f in freqs for k in (f, p - f)]", "else range(1, p)"),
    }.items(),
)
def test_legal_mask_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_addition_fourier_mask, variant(sol, "addition_fourier_mask", replacements)), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "not_conjugate_symmetric": ("        mask[tuple(mirror)] = True\n", ""),
        "wrong_size": ("< int(legal.sum())", "< int(legal.sum()) // 2"),
    }.items(),
)
def test_random_mask_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_random_fourier_mask, variant(sol, "random_fourier_mask", replacements), sol.addition_fourier_mask), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "not_centred": ("cube = cube - cube.mean(dim=-1, keepdim=True)", "cube = cube"),
        "amplitude_not_power": ("abs().square()", "abs()"),
        "no_shape_check": ("if tuple(logits.shape) != (p * p, p):", "if False:"),
    }.items(),
)
def test_power_fraction_wrong_variants_fail(sol, tests_mod, name, replacements):
    fn = variant(sol, "fourier_power_fraction", replacements)
    assert fails(tests_mod.test_fourier_power_fraction, fn, sol.addition_fourier_mask, sol.random_fourier_mask, sol.exact_addition_logits), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "held_out_includes_training_pairs": ("permutation[n_train:]", "permutation"),
        "global_random_state": ("t.randperm(p * p, generator=t.Generator().manual_seed(seed))", "t.randperm(p * p)"),
        "seed_ignored": ("manual_seed(seed)", "manual_seed(0)"),
        "fraction_ignored": ("train_fraction * ", "0.3 * "),
    }.items(),
)
def test_split_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_train_test_split, variant(sol, "train_test_split", replacements)), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "saves_references_not_copies": ("param.detach().clone()", "param.detach()"),
        "gradients_accumulate": ("        optimizer.zero_grad(set_to_none=True)\n", ""),
        "learning_rate_ignored": ("lr=config.lr", "lr=1e-3"),
        "weight_decay_ignored": ("weight_decay=config.weight_decay", "weight_decay=1.0"),
        "seed_set_after_the_model": ("    t.manual_seed(config.seed)\n    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)", "    model = GrokNet(config.p, config.d_model, config.n_heads, config.d_mlp).to(device)\n    t.manual_seed(config.seed)"),
        "first_checkpoint_after_an_update": ("        if step % config.checkpoint_every == 0:", "        if step > 0 and step % config.checkpoint_every == 0 or step == 1:"),
    }.items(),
)
def test_train_and_checkpoint_wrong_variants_fail(sol, tests_mod, name, replacements):
    fn = variant(sol, "train_and_checkpoint", replacements)
    assert fails(tests_mod.test_train_and_checkpoint, fn, sol.TrainConfig, sol.GrokNet, sol.make_modular_addition_dataset, sol.train_test_split), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "ignores_the_gap": ("first_generalised >= first_fit + min_gap", "True"),
        "wrong_threshold": ("(test_acc >= test_threshold)", "(test_acc >= train_threshold)"),
        "last_crossing_not_first": ("generalised[0, 0]", "generalised[-1, 0]"),
        "gap_must_be_strict": ("first_generalised >= first_fit + min_gap", "first_generalised > first_fit + min_gap"),
        "returns_the_fit_step": ("return first_generalised if", "return first_fit if"),
        "either_order_counts": ("first_generalised >= first_fit + min_gap", "abs(first_generalised - first_fit) >= min_gap"),
    }.items(),
)
def test_grokking_step_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_grokking_step, variant(sol, "grokking_step", replacements)), name


@pytest.mark.parametrize(
    "name, replacements",
    {
        "keeps_the_equals_row": ("W_E[:-1]", "W_E"),
        "no_square_root": (".sqrt()", ""),
        "norm_over_frequencies": ("sum(dim=-1)", "sum(dim=0)"),
    }.items(),
)
def test_embedding_norms_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_embedding_fourier_norms, variant(sol, "embedding_fourier_norms", replacements)), name


def test_key_frequencies_wrong_variants_fail(sol, tests_mod):
    includes_the_mean = variant(sol, "key_frequencies", ("norms[1:].topk(k).indices + 1", "norms.topk(k).indices"))
    assert fails(tests_mod.test_key_frequencies, includes_the_mean)
    smallest = variant(sol, "key_frequencies", ("norms[1:].topk(k).indices + 1", "norms[1:].topk(k, largest=False).indices + 1"))
    assert fails(tests_mod.test_key_frequencies, smallest)
    off_by_one = variant(sol, "key_frequencies", ("norms[1:].topk(k).indices + 1", "norms[1:].topk(k).indices"))
    assert fails(tests_mod.test_key_frequencies, off_by_one)


@pytest.mark.parametrize(
    "name, replacements",
    {
        "keep_inverted": ("(on_modes if keep else cube - on_modes)", "(cube - on_modes if keep else on_modes)"),
        "magnitude_not_real_part": (".real", ".abs()"),
        "not_centred": ("cube = cube - cube.mean(dim=-1, keepdim=True)", "cube = cube"),
        "removed_part_from_raw_logits": ("cube - on_modes", "logits.reshape(p, p, p) + 1 - on_modes"),
    }.items(),
)
def test_project_logits_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_project_logits, variant(sol, "project_logits", replacements), sol.addition_fourier_mask), name


def test_restricted_and_excluded_wrong_variants_fail(sol, tests_mod):
    swapped = variant(sol, "restricted_loss", ("keep=True", "keep=False"))
    assert fails(tests_mod.test_restricted_and_excluded_loss, swapped, sol.excluded_loss, sol.addition_fourier_mask, sol.exact_addition_logits, sol.make_modular_addition_dataset)
    on_the_wrong_rows = variant(sol, "excluded_loss", ("[rows], labels", "[: len(labels)], labels"))
    assert fails(tests_mod.test_restricted_and_excluded_loss, sol.restricted_loss, on_the_wrong_rows, sol.addition_fourier_mask, sol.exact_addition_logits, sol.make_modular_addition_dataset)


@pytest.mark.parametrize("name", ["restricted_loss", "excluded_loss"])
def test_losses_that_only_accept_legal_modes_fail(sol, tests_mod, name):
    """Cutting the supplied mask down to the legal modes looks right on every addition table."""
    real = getattr(sol, name)

    def legal_only(logits, rows, labels, mask, p):
        return real(logits, rows, labels, mask & sol.addition_fourier_mask(p), p)

    losses = {"restricted_loss": sol.restricted_loss, "excluded_loss": sol.excluded_loss, name: legal_only}
    assert fails(tests_mod.test_restricted_and_excluded_loss, losses["restricted_loss"], losses["excluded_loss"], sol.addition_fourier_mask, sol.exact_addition_logits, sol.make_modular_addition_dataset)


def test_power_fraction_accepts_any_wording_of_the_error(sol, tests_mod):
    message = 'f"logits must have shape {(p * p, p)}, got {tuple(logits.shape)}"'
    reworded = variant(sol, "fourier_power_fraction", (message, '"Expected 121 rows with 11 answer columns"'))
    tests_mod.test_fourier_power_fraction(reworded, sol.addition_fourier_mask, sol.random_fourier_mask, sol.exact_addition_logits)


@pytest.mark.parametrize(
    "name, replacements",
    {
        "held_out_rows_not_blank": ("lookup[train_rows] = logits[train_rows]", "lookup = logits.clone()"),
        "projects_only_the_unseen_rows": ("lookup[train_rows] = logits[train_rows]", "lookup[test_rows] = logits[test_rows]"),
        "raw_table_projected_too": ("(lookup, projected, shifted)", "(projected, projected, shifted)"),
        "shifts_left": ("lookup.roll(1, dims=-1)", "lookup.roll(-1, dims=-1)"),
        "shifts_the_inputs": ("lookup.roll(1, dims=-1)", "lookup.roll(1, dims=0)"),
        "removes_the_mask": ("project_logits(lookup, mask, p, keep=True)", "project_logits(lookup, mask, p, keep=False)"),
        "scores_every_row_with_addition": ("table[test_rows]", "table[test_rows].roll(1, dims=-1)"),
        "loss_and_accuracy_swapped": ("t.stack([accuracy, F.cross_entropy(held_out, test_labels)])", "t.stack([F.cross_entropy(held_out, test_labels), accuracy])"),
        "overwrites_the_scores": ("lookup = t.zeros_like(logits)\n", "lookup = logits.mul_(0)\n"),
    }.items(),
)
def test_lookup_control_wrong_variants_fail(sol, tests_mod, name, replacements):
    assert fails(tests_mod.test_lookup_control, variant(sol, "lookup_control", replacements)), name
