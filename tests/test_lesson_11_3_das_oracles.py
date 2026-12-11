"""11.3's exercise tests must pass the solutions and fail deliberately wrong variants of each method."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

MODULE = "chapter11_representation_geometry.exercises.part3_causal_abstraction_das"
tests = importlib.import_module(MODULE + ".tests")
utils = importlib.import_module(MODULE + ".utils")
S = importlib.import_module(MODULE + ".solutions")


def _interchange_copies_whole_source(base, source, variables):
    """Wrong: copies the whole source row, whatever variables were named."""
    return source.clone()


def _output_swapped_weights(variables):
    """Wrong: 2 * side + routing."""
    return (variables[:, 0] + 2 * variables[:, 1]).long()


def _qr_without_sign_fix(raw):
    """Wrong: raw reduced QR, so the diagonal of R can be negative."""
    if raw.shape[1] == 0:
        return raw.clone()
    if not t.isfinite(raw).all() or int(t.linalg.matrix_rank(raw.detach())) != raw.shape[1]:
        raise ValueError("bad columns")
    return t.linalg.qr(raw, mode="reduced").Q


def _swap_drops_complement(base, source, basis):
    """Wrong: keeps only the source's projection, losing the base's orthogonal complement."""
    return (source @ basis) @ basis.T


def _loss_summed(logits, target):
    """Wrong: sums the per-example cross entropy instead of averaging."""
    return (t.logsumexp(logits, -1) - logits.gather(1, target[:, None]).squeeze(1)).sum()


def _accuracy_empty_is_zero(logits, target, mask=None):
    """Wrong: an empty subgroup scores 0% instead of NaN."""
    mask = t.ones_like(target, dtype=t.bool) if mask is None else mask
    if not mask.any():
        return 0.0
    return float((logits.argmax(-1)[mask] == target[mask]).double().mean())


def _fit_alignment_detached_basis(base, source, targets, continue_model, *, rank, steps=200, learning_rate=0.03,
                                  seed=0):
    """Wrong: the swap uses a detached basis, so no gradient reaches the alignment and nothing is learned."""
    generator = t.Generator().manual_seed(seed)
    raw = t.nn.Parameter(t.randn(base.shape[1], rank, dtype=base.dtype, generator=generator))
    optimizer = t.optim.Adam([raw], lr=learning_rate)
    history = []
    for step in range(steps + 1):
        q = S.orthonormal_columns(raw.detach())
        logits = continue_model(S.subspace_interchange(base, source, q))
        loss = S.intervention_loss(logits, targets)
        history.append(dict(step=step, loss=float(loss), iia=S.interchange_accuracy(logits.detach(), targets)))
        if step < steps:
            optimizer.zero_grad()
            optimizer.step()
    return dict(basis=q.detach().clone(), history=history)


def _targets_from_source_role(base_names, source_roles):
    """Wrong: picks the column named by the source role, i.e. the repeated name."""
    return base_names.gather(1, source_roles.long()[:, None]).squeeze(1)


def _continue_skips_block(model, cache, layer, indices, replacement, mode="subject"):
    """Wrong: resumes after block `layer`, although the cache holds that block's input."""
    hidden = cache.hidden[layer][indices].clone()
    hidden[t.arange(len(indices)), cache.positions(mode)[indices]] = replacement
    for block in model.transformer.h[layer + 1 :]:
        hidden = block(hidden, None, cache.causal_mask[indices], None, encoder_attention_mask=None, use_cache=False,
                       position_ids=cache.tokens["position_ids"][indices])
    return model.lm_head(model.transformer.ln_f(hidden)[:, -1])


def _probe_uncentered(activations, roles, ridge=0.1):
    """Wrong: fits the ridge regression without centering the activations or the targets."""
    target = roles.to(activations) * 2 - 1
    dual = t.linalg.solve(activations @ activations.T + ridge * len(activations) * t.eye(len(activations),
                          dtype=activations.dtype), target)
    coefficient = activations.T @ dual
    return dict(basis=(coefficient / coefficient.norm())[:, None], coefficient=coefficient,
                x_mean=t.zeros(activations.shape[1], dtype=activations.dtype), y_mean=t.zeros((), dtype=activations.dtype))


def _minibatch_drops_last_batch(base, source, targets, continue_model, *, rank, steps=120, batch_size=16,
                                learning_rate=0.01, seed=0):
    """Wrong: drops each epoch's final, smaller minibatch."""
    usable = len(base) - len(base) % batch_size
    return S.fit_minibatch_alignment(base[:usable], source[:usable], targets[:usable], continue_model, rank=rank,
                                     steps=steps, batch_size=batch_size, learning_rate=learning_rate, seed=seed)


def _mask_without_offset(boundary, width, temperature):
    """Wrong: sigmoid((boundary - i) / T), so coordinate `boundary` gets weight 0.5 instead of below it."""
    return t.sigmoid((boundary - t.arange(width, dtype=boundary.dtype)) / temperature)


def _commutation_same_order(base, source_r, source_s, basis_r, basis_s, readout, targets):
    """Wrong: compares R-then-S with itself, so it always reports that the swaps commute."""
    out = S.commutation_check(base, source_r, source_s, basis_r, basis_s, readout, targets)
    out["max_activation_gap"], out["same_answer"] = 0.0, 1.0
    return out


CASES = [
    ("test_high_level_mechanisms", ("high_level_interchange", "high_level_output"),
     {"high_level_interchange": _interchange_copies_whole_source}, "whole-source"),
    ("test_high_level_mechanisms", ("high_level_interchange", "high_level_output"),
     {"high_level_output": _output_swapped_weights}, "swapped-output"),
    ("test_orthonormal_columns", ("orthonormal_columns",), {"orthonormal_columns": _qr_without_sign_fix}, "no-sign-fix"),
    ("test_subspace_interchange", ("subspace_interchange",), {"subspace_interchange": _swap_drops_complement},
     "drops-complement"),
    ("test_intervention_loss_and_accuracy", ("intervention_loss", "interchange_accuracy"),
     {"intervention_loss": _loss_summed}, "summed-loss"),
    ("test_intervention_loss_and_accuracy", ("intervention_loss", "interchange_accuracy"),
     {"interchange_accuracy": _accuracy_empty_is_zero}, "empty-is-zero"),
    ("test_intervention_gradient", ("orthonormal_columns", "subspace_interchange", "intervention_loss"),
     {"intervention_loss": _loss_summed}, "summed-loss-gradient"),
    ("test_unused_copy_counterexample", ("subspace_interchange", "interchange_accuracy"),
     {"subspace_interchange": _swap_drops_complement}, "drops-complement"),
    ("test_fit_alignment", ("fit_alignment",), {"fit_alignment": _fit_alignment_detached_basis}, "detached-basis"),
    ("test_role_interchange_targets", ("role_interchange_targets",),
     {"role_interchange_targets": _targets_from_source_role}, "repeated-name"),
    ("test_continue_native", ("continue_native",), {"continue_native": _continue_skips_block}, "skips-block"),
    ("test_fit_role_probe", ("fit_role_probe",), {"fit_role_probe": _probe_uncentered}, "uncentered"),
    ("test_fit_minibatch_alignment", ("fit_minibatch_alignment",),
     {"fit_minibatch_alignment": _minibatch_drops_last_batch}, "drops-last-batch"),
    ("test_boundary_mask", ("boundary_mask",), {"boundary_mask": _mask_without_offset}, "no-offset"),
    ("test_commutation_check", ("commutation_check",), {"commutation_check": _commutation_same_order}, "same-order"),
]


def _arguments(names, replaced):
    return [replaced.get(name, getattr(S, name)) for name in names]


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = t.get_num_threads()
    t.set_num_threads(2)
    yield
    t.set_num_threads(previous)


@pytest.mark.parametrize("test_name,names", sorted({(c[0], c[1]) for c in CASES}))
def test_solution_passes(test_name, names):
    getattr(tests, test_name)(*_arguments(names, {}))


@pytest.mark.parametrize("test_name,names,replaced,label", CASES, ids=[f"{c[0][5:]}-{c[3]}" for c in CASES])
def test_wrong_variant_fails(test_name, names, replaced, label):
    with pytest.raises((AssertionError, ValueError, IndexError, RuntimeError)):
        getattr(tests, test_name)(*_arguments(names, replaced))


def test_prompt_splits_and_targets():
    tests.test_ioi_intervention_contract()
