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
das_native = importlib.import_module(MODULE + ".das_native")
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


def _commutation_no_overlap(*args):
    out = S.commutation_check(*args)
    del out["overlap"]
    return out


def _commutation_same_order(base, source_r, source_s, basis_r, basis_s, readout, targets):
    """Wrong: compares R-then-S with itself, so it always reports that the swaps commute."""
    out = S.commutation_check(base, source_r, source_s, basis_r, basis_s, readout, targets)
    out["max_activation_gap"], out["same_answer"] = 0.0, 1.0
    return out


def _fit_ignores(**fixed):
    """Wrong: one of the arguments (rank, seed or learning rate) is ignored."""

    def fit_alignment(*args, **kwargs):
        return S.fit_alignment(*args, **(kwargs | fixed))

    return fit_alignment


def _minibatch_ignores(**fixed):
    """Wrong: one of the arguments (rank, seed or learning rate) is ignored."""

    def fit_minibatch_alignment(*args, **kwargs):
        return S.fit_minibatch_alignment(*args, **(kwargs | fixed))

    return fit_minibatch_alignment


def _minibatch(base, source, targets, continue_model, *, rank, steps=120, batch_size=16, learning_rate=0.01, seed=0,
               reshuffle=True, detach=True):
    """The loop written another way; the two switches make it wrong."""
    generator = t.Generator().manual_seed(seed)
    raw = (t.randn(base.shape[1], rank, dtype=base.dtype, generator=generator) / base.shape[1] ** 0.5).requires_grad_()
    optimizer, history, queue = t.optim.Adam([raw], lr=learning_rate), [], []
    first = t.randperm(len(base), generator=generator)
    order = first
    for step in range(steps):
        if not queue:
            queue = list(order.split(batch_size))
            order = t.randperm(len(base), generator=generator) if reshuffle else first
        batch = queue.pop(0)
        q = S.orthonormal_columns(raw)
        loss = t.nn.functional.cross_entropy(continue_model(batch, _swap_other_form(base[batch], source[batch], q)), targets[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append(dict(loss=loss.item()))
    basis = S.orthonormal_columns(raw)
    return dict(basis=basis.detach() if detach else basis, history=history)


def _minibatch_same_order(*args, **kwargs):
    """Wrong: every round goes through the pairs in the same order."""
    return _minibatch(*args, reshuffle=False, **kwargs)


def _minibatch_attached(*args, **kwargs):
    """Wrong: returns a basis that still hangs on the graph."""
    return _minibatch(*args, detach=False, **kwargs)


def _swap_other_form(base, source, basis):
    """Right: the source's part plus what is left of the base."""
    return source @ basis @ basis.T + (base - base @ basis @ basis.T)


def _loss_with_logsumexp(logits, target):
    """Right: the normalizer minus the target's logit."""
    return (logits.logsumexp(-1) - logits[t.arange(len(target)), target]).mean()


def _loss_softmax_then_log(logits, target):
    """Wrong: overflows for large logits."""
    odds = logits.exp()
    return -(odds.gather(1, target[:, None]).squeeze(1) / odds.sum(-1)).log().mean()


def _probe_without_means(activations, roles, ridge=0.1):
    """Wrong: the direction is right, but the means are missing."""
    return S.fit_role_probe(activations, roles, ridge) | dict(
        x_mean=t.zeros(activations.shape[1], dtype=activations.dtype), y_mean=t.zeros((), dtype=activations.dtype)
    )


def _continue_from_the_start(model, cache, layer, indices, replacement, mode="subject"):
    """Wrong: right logits, but it runs the whole model again."""
    return das_native.full_forward_intervention(model, cache, layer, indices, replacement, mode)


def _who_answers(*, copy_base=False, mode="end", names_only=False, one_depth=False, swap_contexts=False, no_rest=False):
    """`who_answers` with one mistake switched on."""

    def who_answers(model, cache, base, source, names, layers):
        rows = []
        for layer in layers:
            vectors = cache.activations(layers[0] if one_depth else layer, mode)[base if copy_base else source]
            logits = S.continue_native(model, cache, layer, source if swap_contexts else base, vectors, mode)
            said = names.gather(1, logits.gather(1, names).argmax(-1, keepdim=True)).squeeze(1) if names_only else logits.argmax(-1)
            hits = [int((said == names[:, column]).sum()) for column in range(3)]
            rows.append([*hits, 0 if no_rest else len(base) - sum(hits)])
        return t.tensor(rows)

    return who_answers


def _both_counts_rows(logits, targets):
    """Wrong: counts right rows, not base prompts that are right twice."""
    return int((logits.argmax(-1) == targets).sum())


def _both_any(logits, targets):
    """Wrong: one of the two is enough."""
    return int((logits.argmax(-1) == targets).reshape(-1, 2).any(1).sum())


def _both_wrong_shape(logits, targets):
    """Wrong: pairs row i with row i + n/2 instead of its neighbour."""
    return int((logits.argmax(-1) == targets).reshape(2, -1).all(0).sum())


WHO, BOTH = "test_who_answers", "test_right_both_ways"
FIT, BATCH = "test_fit_alignment", "test_fit_minibatch_alignment"
LOSS = ("intervention_loss", "interchange_accuracy")
RIGHT = [  # correct solutions that don't look like ours
    ("test_subspace_interchange", ("subspace_interchange",), {"subspace_interchange": _swap_other_form}, "other-form"),
    ("test_intervention_loss_and_accuracy", LOSS, {"intervention_loss": _loss_with_logsumexp}, "logsumexp"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch}, "own-loop"),
    (WHO, ("who_answers",), {"who_answers": _who_answers()}, "own-loop"),
]

CASES = [
    ("test_intervention_loss_and_accuracy", LOSS, {"intervention_loss": _loss_softmax_then_log}, "overflow"),
    (FIT, ("fit_alignment",), {"fit_alignment": _fit_ignores(rank=1)}, "ignores-rank"),
    (FIT, ("fit_alignment",), {"fit_alignment": _fit_ignores(seed=1)}, "ignores-seed"),
    (FIT, ("fit_alignment",), {"fit_alignment": _fit_ignores(learning_rate=0.03)}, "ignores-learning-rate"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch_ignores(rank=1)}, "ignores-rank"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch_ignores(seed=2)}, "ignores-seed"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch_ignores(learning_rate=0.02)}, "ignores-learning-rate"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch_same_order}, "same-order"),
    (BATCH, ("fit_minibatch_alignment",), {"fit_minibatch_alignment": _minibatch_attached}, "attached"),
    ("test_fit_role_probe", ("fit_role_probe",), {"fit_role_probe": _probe_without_means}, "no-means"),
    ("test_continue_native", ("continue_native",), {"continue_native": _continue_from_the_start}, "whole-model"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(copy_base=True)}, "copies-the-base"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(mode="subject")}, "repeated-name"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(names_only=True)}, "names-only"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(one_depth=True)}, "one-depth"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(swap_contexts=True)}, "source-context"),
    (WHO, ("who_answers",), {"who_answers": _who_answers(no_rest=True)}, "no-rest"),
    (BOTH, ("right_both_ways",), {"right_both_ways": _both_counts_rows}, "rows"),
    (BOTH, ("right_both_ways",), {"right_both_ways": _both_any}, "any"),
    (BOTH, ("right_both_ways",), {"right_both_ways": _both_wrong_shape}, "wrong-shape"),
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
    ("test_commutation_check", ("commutation_check",), {"commutation_check": _commutation_no_overlap}, "no-overlap"),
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


@pytest.mark.parametrize("test_name,names,replaced,label", RIGHT, ids=[f"{c[0][5:]}-{c[3]}" for c in RIGHT])
def test_right_solution_written_differently_passes(test_name, names, replaced, label):
    getattr(tests, test_name)(*_arguments(names, replaced))


def test_the_cheat_scores_zero_both_ways_on_the_real_pairs():
    """Naming the person who already comes twice is right on every other-role pair and never right both ways."""
    rows = utils.prompt_rows("final")
    pairs = [p for p in utils.interchange_pairs(rows) if p["cross_name"]]
    ids = {name: i for i, name in enumerate(utils.NAMES)}
    targets = t.tensor([ids[p["target"]] for p in pairs])
    said = t.tensor([ids[(rows[p["base"]]["a"], rows[p["base"]]["b"])[rows[p["base"]]["role"]]] for p in pairs])
    changed = t.tensor([p["changed_role"] for p in pairs])
    assert [p["base"] for p in pairs[::2]] == [p["base"] for p in pairs[1::2]] == list(range(96))
    assert (said == targets)[changed].all() and not (said == targets)[~changed].any()
    assert S.right_both_ways(t.nn.functional.one_hot(said, len(ids)).float(), targets) == 0


def test_prompt_splits_and_targets():
    tests.test_ioi_intervention_contract()


EXERCISES = [
    "high_level_interchange",
    "high_level_output",
    "orthonormal_columns",
    "subspace_interchange",
    "intervention_loss",
    "interchange_accuracy",
    "fit_alignment",
    "role_interchange_targets",
    "continue_native",
    "who_answers",
    "fit_role_probe",
    "fit_minibatch_alignment",
    "right_both_ways",
    "boundary_mask",
    "fit_boundless_alignment",
    "commutation_check",
]


def test_every_exercise_has_its_whole_solution_on_the_page():
    """Two exercise cells in a row make the converter drop the first solution."""
    import ast
    import re
    from pathlib import Path

    chapter = Path(__file__).resolve().parents[1] / "chapter11_representation_geometry"
    (page,) = [p for p in (chapter / "instructions" / "pages").glob("*.md") if "[11.3]" in p.name]

    def functions(source):
        found = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.FunctionDef):
                if ast.get_docstring(node) is not None:
                    node.body = node.body[1:]
                found[node.name] = ast.dump(node)
        return found

    shown = {}
    for dropdown in re.findall(r"<summary>Solution</summary>(.*?)</details>", page.read_text(), flags=re.S):
        shown |= functions(re.search(r"```python\n(.*?)```", dropdown, flags=re.S).group(1))
    solutions = functions((chapter / "exercises" / "part3_causal_abstraction_das" / "solutions.py").read_text())
    for name in EXERCISES:
        assert shown.get(name) == solutions[name], f"the Solution dropdown of {name} is missing or incomplete"
