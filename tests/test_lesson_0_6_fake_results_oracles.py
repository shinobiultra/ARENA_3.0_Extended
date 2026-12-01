"""0.6 How to Know When an Interpretability Result Is Fake: the master's methods against the lesson's tests,
plus the deliberately wrong versions that each test must catch. CPU only, no model loads."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch as t
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = 'chapter0_fundamentals'
PART = 'part6_fake_interpretability_results'
MASTER = 'master_0_6.py'
METHODS = {  # name: (helpers the method calls)
    'document_split': (),
    'fit_logistic_probe': (),
    'layer_sweep_accuracy': ('fit_logistic_probe', 'balanced_accuracy'),
    'top_activating_examples': (),
    'selection_inflation': (),
    'permutation_null': ('cohens_d',),
    'control_task_labels': (),
    'selectivity': (),
    'online_code_length': (),
    'ablate_direction': (),
    'random_direction_null': (),
    'percentile_of_claim': (),
    'patch_subspace': (),
}


def section_tests():
    path = ROOT / CHAPTER / 'exercises' / PART / 'tests.py'
    spec = importlib.util.spec_from_file_location('lesson_tests_' + PART, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def master_function(name):
    path = ROOT / 'infrastructure/chapters' / CHAPTER / MASTER
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.unparse(ast.Module(body=[node], type_ignores=[]))


def namespace():
    return {'t': t, 'F': F, 'np': np, 'math': math}


def method(name):
    """Compile one master function and the helper functions it calls, without importing the master."""
    ns = namespace()
    for fn_name in (*METHODS.get(name, ()), name):
        exec(compile('from __future__ import annotations\n' + master_function(fn_name), MASTER, 'exec'), ns)
    return ns[name]


def fails(test, *args):
    try:
        test(*args)
    except AssertionError:
        return True
    return False


def run_test(name, *extra):
    getattr(section_tests(), 'test_' + name)(method(name), *extra)


@pytest.mark.parametrize('name', [n for n in METHODS if n != 'permutation_null'])
def test_master_method_passes_its_lesson_test(name):
    run_test(name)


def test_permutation_null_passes_its_lesson_test():
    run_test('permutation_null', method('cohens_d'))


# --- Part 1: leakage ----------------------------------------------------------------------------------------------


def test_token_level_split_fails():
    def document_split(doc_ids, train_frac, seed=0):
        gen = t.Generator().manual_seed(seed)
        train = t.rand(len(doc_ids), generator=gen) < train_frac
        return train, ~train

    assert fails(section_tests().test_document_split, document_split), 'a random token split shares documents and must fail'


def test_document_split_wrong_variants_fail():
    def split_every_other_doc_first(doc_ids, train_frac, seed=0):
        docs = doc_ids.unique()
        train_docs = docs[: round(train_frac * len(docs))]  # ignores the seed: always the first documents
        train = t.isin(doc_ids, train_docs)
        return train, ~train

    assert fails(section_tests().test_document_split, split_every_other_doc_first), 'a split that ignores the seed must fail'


def _logistic_variant(balanced=True, standardise=True, map_back=True):
    def fit_logistic_probe(X, y, lam=1e-2, steps=500):
        mu, sd = (X.mean(0), X.std(0) + 1e-6) if standardise else (t.zeros(X.shape[1], dtype=X.dtype), t.ones(X.shape[1], dtype=X.dtype))
        Z = (X - mu) / sd
        yf = y.float().to(X.dtype)
        pos = yf.mean()
        weights = t.where(y.bool(), 0.5 / pos, 0.5 / (1 - pos)) if balanced else t.ones_like(yf)
        w = t.zeros(X.shape[1], dtype=X.dtype, requires_grad=True)
        b = t.zeros((), dtype=X.dtype, requires_grad=True)
        opt = t.optim.LBFGS([w, b], lr=1.0, max_iter=steps, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            loss = (weights * F.binary_cross_entropy_with_logits(Z @ w + b, yf, reduction='none')).mean() + lam * w.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        if not map_back:
            return w.detach(), b.detach()
        w_raw = w.detach() / sd
        return w_raw, b.detach() - (mu * w_raw).sum()

    return fit_logistic_probe


def test_logistic_probe_wrong_variants_fail():
    tests = section_tests()
    assert not fails(tests.test_fit_logistic_probe, _logistic_variant()), 'the reference variant should pass'
    assert fails(tests.test_fit_logistic_probe, _logistic_variant(balanced=False)), 'an unweighted fit must fail'
    assert fails(tests.test_fit_logistic_probe, _logistic_variant(map_back=False)), 'weights left in standardised units must fail'
    assert fails(tests.test_fit_logistic_probe, _logistic_variant(standardise=False)), 'no standardisation must fail'


def test_layer_sweep_scored_on_training_tokens_fails():
    fit, accuracy = method('fit_logistic_probe'), method('balanced_accuracy')

    def layer_sweep_accuracy(resid, y, train, test, lam=0.01):
        out = []
        for layer in resid:
            w, b = fit(layer[train], y[train], lam)
            out.append(accuracy(layer[train] @ w + b, y[train]))  # scored on what it was fitted on
        return out

    assert fails(section_tests().test_layer_sweep_accuracy, layer_sweep_accuracy), 'scoring on the training tokens must fail'


def test_layer_sweep_fitted_on_all_tokens_fails():
    fit, accuracy = method('fit_logistic_probe'), method('balanced_accuracy')

    def layer_sweep_accuracy(resid, y, train, test, lam=0.01):
        out = []
        for layer in resid:
            everything = train | test
            w, b = fit(layer[everything], y[everything], lam)  # the test tokens leak into the fit
            out.append(accuracy(layer[test] @ w + b, y[test]))
        return out

    assert fails(section_tests().test_layer_sweep_accuracy, layer_sweep_accuracy), 'fitting on the test tokens must fail'


# --- Part 2: selection --------------------------------------------------------------------------------------------


def test_top_activating_wrong_variants_fail():
    tests = section_tests()

    def by_magnitude(acts, k):
        top = acts.abs().flatten().topk(k)
        return top.indices // acts.shape[1], top.indices % acts.shape[1]

    def smallest(acts, k):
        top = (-acts).flatten().topk(k)
        return top.indices // acts.shape[1], top.indices % acts.shape[1]

    assert fails(tests.test_top_activating_examples, by_magnitude), 'ranking by |activation| must fail'
    assert fails(tests.test_top_activating_examples, smallest), 'returning the smallest must fail'


def test_selection_inflation_wrong_variants_fail():
    tests = section_tests()

    def peeks_at_fresh(effects_select, effects_fresh):
        winner = effects_fresh.abs().argmax()  # picks the winner on the fresh data
        return int(winner), float(effects_select[winner].abs()), float(effects_fresh[winner])

    def ignores_sign(effects_select, effects_fresh):
        winner = effects_select.argmax()
        return int(winner), float(effects_select[winner]), float(effects_fresh[winner])

    def raw_fresh(effects_select, effects_fresh):
        winner = effects_select.abs().argmax()
        return int(winner), float(effects_select[winner].abs()), float(effects_fresh[winner].abs())  # flips a negative winner positive

    assert fails(tests.test_selection_inflation, peeks_at_fresh), 'choosing the winner on fresh data must fail'
    assert fails(tests.test_selection_inflation, ignores_sign), 'ranking by signed effect must fail'
    assert fails(tests.test_selection_inflation, raw_fresh), 'taking |fresh| hides a sign flip and must fail'


def test_permutation_null_wrong_variants_fail():
    tests = section_tests()
    d = method('cohens_d')

    def mean_instead_of_max(scores, labels, n_perm, generator):
        out = []
        for _ in range(n_perm):
            perm = t.randperm(len(labels), generator=generator)
            out.append(d(scores, labels[perm]).abs().mean())
        return t.stack(out)

    def fixed_shuffle_reused(scores, labels, n_perm, generator):
        perm = t.randperm(len(labels), generator=generator)
        return t.stack([d(scores, labels[perm]).abs().max() for _ in range(n_perm)])

    def shuffles_scores_not_labels(scores, labels, n_perm, generator):
        out = []
        for _ in range(n_perm):
            perm = t.randperm(len(labels), generator=generator)
            out.append(d(scores[perm][:, t.randperm(scores.shape[1], generator=generator)], labels).abs().max())
        return t.stack(out)

    assert fails(tests.test_permutation_null, mean_instead_of_max, d), 'the mean over candidates is not the max'
    assert fails(tests.test_permutation_null, fixed_shuffle_reused, d), 'one shuffle reused n times is not a null'
    assert fails(tests.test_permutation_null, shuffles_scores_not_labels, d), 'shuffling the columns breaks the draw order'


# --- Part 3: selectivity and description length -------------------------------------------------------------------


def test_control_task_wrong_variants_fail():
    tests = section_tests()

    def per_token_coin_flips(token_ids, base_rate, seed, vocab_size):
        gen = t.Generator().manual_seed(seed)
        return t.rand(token_ids.shape, generator=gen) < base_rate

    def wrong_rate(token_ids, base_rate, seed, vocab_size):
        gen = t.Generator().manual_seed(seed)
        return (t.rand(vocab_size, generator=gen) < 0.5)[token_ids]

    def ignores_seed(token_ids, base_rate, seed, vocab_size):
        gen = t.Generator().manual_seed(0)
        return (t.rand(vocab_size, generator=gen) < base_rate)[token_ids]

    assert fails(tests.test_control_task_labels, per_token_coin_flips), 'labels that differ within a word type must fail'
    assert fails(tests.test_control_task_labels, wrong_rate), 'a different base rate must fail'
    assert fails(tests.test_control_task_labels, ignores_seed), 'a function that ignores its seed must fail'


def test_selectivity_wrong_variants_fail():
    tests = section_tests()

    def reversed_sign(probe_fn, X, y, y_control, train, test):
        task = probe_fn(X[train], y[train], X[test], y[test])
        control = probe_fn(X[train], y_control[train], X[test], y_control[test])
        return task, control, control - task

    def control_uses_real_labels(probe_fn, X, y, y_control, train, test):
        task = probe_fn(X[train], y[train], X[test], y[test])
        control = probe_fn(X[train], y[train], X[test], y[test])
        return task, control, task - control

    def scored_on_train(probe_fn, X, y, y_control, train, test):
        task = probe_fn(X[train], y[train], X[train], y[train])
        control = probe_fn(X[train], y_control[train], X[train], y_control[train])
        return task, control, task - control

    assert fails(tests.test_selectivity, reversed_sign), 'control minus task must fail'
    assert fails(tests.test_selectivity, control_uses_real_labels), 'a control that uses the real labels must fail'
    assert fails(tests.test_selectivity, scored_on_train), 'scoring on the training split must fail'


def test_online_code_length_wrong_variants_fail():
    tests = section_tests()

    def peeks_at_the_block(fit_proba, X, y, fractions):
        n = len(X)
        ends = [max(1, round(f * n)) for f in fractions]
        bits = float(ends[0])
        for start, end in zip(ends[:-1], ends[1:]):
            p = fit_proba(X[:end], y[:end], X[start:end]).clamp(1e-6, 1 - 1e-6)  # trained on the block it codes
            yb = y[start:end].float()
            bits += -(yb * p.log2() + (1 - yb) * (1 - p).log2()).sum().item()
        return bits, n / bits

    def natural_log(fit_proba, X, y, fractions):
        n = len(X)
        ends = [max(1, round(f * n)) for f in fractions]
        bits = float(ends[0])
        for start, end in zip(ends[:-1], ends[1:]):
            p = fit_proba(X[:start], y[:start], X[start:end]).clamp(1e-6, 1 - 1e-6)
            yb = y[start:end].float()
            bits += -(yb * p.log() + (1 - yb) * (1 - p).log()).sum().item()  # nats, not bits
        return bits, n / bits

    def forgets_first_block(fit_proba, X, y, fractions):
        n = len(X)
        ends = [max(1, round(f * n)) for f in fractions]
        bits = 0.0
        for start, end in zip(ends[:-1], ends[1:]):
            p = fit_proba(X[:start], y[:start], X[start:end]).clamp(1e-6, 1 - 1e-6)
            yb = y[start:end].float()
            bits += -(yb * p.log2() + (1 - yb) * (1 - p).log2()).sum().item()
        return bits, n / bits

    assert fails(tests.test_online_code_length, peeks_at_the_block), 'coding a block with a probe trained on it must fail'
    assert fails(tests.test_online_code_length, natural_log), 'nats instead of bits must fail'
    assert fails(tests.test_online_code_length, forgets_first_block), 'leaving out the first block must fail'


# --- Part 4: random-direction controls ----------------------------------------------------------------------------


def test_ablate_direction_wrong_variants_fail():
    tests = section_tests()

    def not_normalised(resid, v):
        return resid - (resid @ v)[..., None] * v

    def keeps_only_the_direction(resid, v):
        v = v / v.norm()
        return (resid @ v)[..., None] * v

    assert fails(tests.test_ablate_direction, not_normalised), 'a direction that is not normalised must fail'
    assert fails(tests.test_ablate_direction, keeps_only_the_direction), 'keeping the component instead of removing it must fail'


def test_random_direction_null_wrong_variants_fail():
    tests = section_tests()

    def not_normalised(effect_fn, d, n, generator):
        return t.stack([t.as_tensor(effect_fn(v)) for v in t.randn(n, d, generator=generator)])

    def same_direction_repeated(effect_fn, d, n, generator):
        v = t.randn(d, generator=generator)
        v = v / v.norm()
        return t.stack([t.as_tensor(effect_fn(v)) for _ in range(n)])

    assert fails(tests.test_random_direction_null, not_normalised), 'random directions of different lengths must fail'
    assert fails(tests.test_random_direction_null, same_direction_repeated), 'one direction repeated is not a null'


def test_percentile_wrong_variants_fail():
    tests = section_tests()

    def at_most(claim, null):
        return float((t.as_tensor(null) <= claim).float().mean())

    def strictly_below(claim, null):
        return float((t.as_tensor(null) < claim).float().mean())

    def above(claim, null):
        return float((t.as_tensor(null) > claim).float().mean())

    assert fails(tests.test_percentile_of_claim, at_most), 'counting ties fully must fail'
    assert fails(tests.test_percentile_of_claim, strictly_below), 'ignoring ties must fail'
    assert fails(tests.test_percentile_of_claim, above), 'the share of the null above the claim is the p-value, not the percentile'


# --- Part 5: the patching illusion --------------------------------------------------------------------------------


def test_patch_subspace_wrong_variants_fail():
    tests = section_tests()

    def not_normalised(clean, corrupt, v):
        return corrupt + ((clean - corrupt) @ v)[..., None] * v

    def swapped(clean, corrupt, v):
        v = v / v.norm()
        return clean + ((corrupt - clean) @ v)[..., None] * v

    def projection_only(clean, corrupt, v):
        v = v / v.norm()
        return (clean @ v)[..., None] * v  # throws away everything outside the subspace

    def patches_whole_activation(clean, corrupt, v):
        return clean

    for name, wrong in {'not normalised': not_normalised, 'swapped': swapped, 'projection only': projection_only, 'whole activation': patches_whole_activation}.items():
        assert fails(tests.test_patch_subspace, wrong), f'{name} must fail'
