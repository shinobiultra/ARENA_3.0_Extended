"""0.7 Foundations Toolkit: CPU fixtures for the master method definitions, plus the deliberately wrong versions that must fail."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = 'chapter0_fundamentals'
PART = 'part7_foundations_toolkit'
MASTER = 'master_0_7.py'
METHODS = ('kl_divergence', 'pca_svd', 'effective_rank', 'conditional_neighbour_probs', 'fuzzy_memberships', 'ridge_fit',
           'bootstrap_ci', 'permutation_p_value')


@pytest.fixture(autouse=True)
def float64_default():
    """The lesson notebook runs with float64 as the default dtype; so do its methods here."""
    previous = t.get_default_dtype()
    t.set_default_dtype(t.float64)
    yield
    t.set_default_dtype(previous)


def load(name):
    path = ROOT / CHAPTER / 'exercises' / PART / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'lesson_0_7_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


section_tests, section_utils = load('tests'), load('utils')


def method_source(name):
    path = ROOT / 'infrastructure/chapters' / CHAPTER / MASTER
    node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef) and n.name == name)
    return ast.unparse(ast.Module(body=[node], type_ignores=[]))


def compile_method(name, old=None, new=None):
    """The master function, optionally with one piece of its source replaced: a deliberately wrong version."""
    source = method_source(name)
    if old is not None:
        assert old in source, f'{old!r} not found in {name}; update this wrong variant'
        source = source.replace(old, new)
    namespace = {'t': t, 'np': np, 'math': math, 'utils': section_utils}
    exec(compile('from __future__ import annotations\n' + source, MASTER, 'exec'), namespace)
    return namespace[name]


def fails(test, fn):
    try:
        test(fn)
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize('name', METHODS)
def test_master_method_passes_its_lesson_test(name):
    getattr(section_tests, 'test_' + name)(compile_method(name))


def test_spec_hand_values():
    kl = compile_method('kl_divergence')
    p, q = t.tensor([0.9, 0.1]), t.tensor([0.5, 0.5])
    assert abs(-t.special.xlogy(p, p).sum().item() - 0.325083) < 1e-6
    assert abs(-t.special.xlogy(p, q).sum().item() - 0.693147) < 1e-6
    assert abs(kl(p, q).item() - 0.368064) < 1e-6 and abs(kl(q, p).item() - 0.510826) < 1e-6


WRONG = {
    'reversed KL': ('kl_divergence', 't.special.xlogy(p, p) - t.special.xlogy(p, q)', 't.special.xlogy(q, q) - t.special.xlogy(q, p)',
                    'test_kl_divergence'),
    'nan on zero probabilities': ('kl_divergence', '(t.special.xlogy(p, p) - t.special.xlogy(p, q)).sum(-1)',
                                  '(p * (p.log() - q.log())).sum(-1)', 'test_kl_divergence'),
    'uncentred PCA': ('pca_svd', 'centred = X - X.mean(0)', 'centred = X', 'test_pca_svd'),
    'ratios over the top k only': ('pca_svd', 'variances[:k] / variances.sum()', 'variances[:k] / variances[:k].sum()',
                                   'test_pca_svd'),
    'effective rank without centring': ('effective_rank', 't.linalg.svdvals(X - X.mean(0))', 't.linalg.svdvals(X)',
                                        'test_effective_rank'),
    'one global sigma': ('conditional_neighbour_probs', '(2 * sigmas[:, None] ** 2)', '(2 * sigmas.mean() ** 2)',
                         'test_conditional_neighbour_probs'),
    'self-neighbours allowed': ('conditional_neighbour_probs', 'logits.fill_diagonal_(-math.inf)', 'logits.fill_diagonal_(0.0)',
                                'test_conditional_neighbour_probs'),
    'globally normalised UMAP memberships': ('fuzzy_memberships', 'return directed + directed.T - directed * directed.T',
                                             'W = directed + directed.T - directed * directed.T\n    return W / W.sum()',
                                             'test_fuzzy_memberships'),
    'UMAP without the fuzzy union': ('fuzzy_memberships', 'return directed + directed.T - directed * directed.T',
                                     'return directed', 'test_fuzzy_memberships'),
    'penalised intercept': ('ridge_fit', '''x_mean, y_mean = (X.mean(0), y.mean())
    X_c = X - x_mean
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1]), X_c.T @ (y - y_mean))
    return (w, y_mean - x_mean @ w)''', '''A = t.cat([X, t.ones(len(X), 1)], dim=1)
    beta = t.linalg.solve(A.T @ A + lam * t.eye(A.shape[1]), A.T @ y)
    return (beta[:-1], beta[-1])''', 'test_ridge_fit'),
    'bootstrap without replacement': ('bootstrap_ci', 'idx = rng.integers(0, len(x), size=(n_boot, len(x)))',
                                      'idx = np.stack([rng.permutation(len(x)) for _ in range(n_boot)])', 'test_bootstrap_ci'),
    'bootstrap interval with alpha in each tail': ('bootstrap_ci', 'alpha / 2', 'alpha', 'test_bootstrap_ci'),
    'permutation p without the +1': ('permutation_p_value', 'return (1 + at_least_as_extreme) / (n_perm + 1)',
                                     'return at_least_as_extreme / n_perm', 'test_permutation_p_value'),
    'one-sided permutation p': ('permutation_p_value', 'abs(stat(shuffled[:len(x)], shuffled[len(x):])) >= observed',
                                'stat(shuffled[:len(x)], shuffled[len(x):]) >= observed', 'test_permutation_p_value'),
}


@pytest.mark.parametrize('label', list(WRONG))
def test_wrong_variant_fails(label):
    name, old, new, test_name = WRONG[label]
    assert fails(getattr(section_tests, test_name), compile_method(name, old, new)), f'{label} should fail {test_name}'


def master_assignments(*names):
    """Run the master's top-level assignments to `names`, in order, and return the resulting values."""
    path = ROOT / 'infrastructure/chapters' / CHAPTER / MASTER
    body = [n for n in ast.parse(path.read_text()).body
            if isinstance(n, ast.Assign) and any(isinstance(target, ast.Name) and target.id in names for target in n.targets)]
    namespace = {'t': t}
    exec(compile(ast.Module(body=body, type_ignores=[]), MASTER, 'exec'), namespace)
    return [namespace[name] for name in names]


def test_part3_figure_can_recompute_part1_inputs():
    """Each part stands alone: Part 3's section figure recomputes Part 1's lens and compression inputs if Part 1 was skipped.
    The copies in utils.py must be the ones Part 1 uses."""
    tokens, p_final, lens_a, lens_b, paragraph = master_assignments('TOKENS', 'p_final', 'lens_a', 'lens_b', 'PARAGRAPH')
    assert section_utils.PARAGRAPH == paragraph
    copy_tokens, copy_final, copy_a, copy_b = section_utils.lens_toy()
    assert copy_tokens == tokens
    for ours, theirs in [(copy_final, p_final), (copy_a, lens_a), (copy_b, lens_b)]:
        t.testing.assert_close(ours, theirs)
    kl = compile_method('kl_divergence')
    expected = {(name, 'fwd'): kl(p_final, lens).item() for name, lens in [('A', lens_a), ('B', lens_b)]}
    expected |= {(name, 'rev'): kl(lens, p_final).item() for name, lens in [('A', lens_a), ('B', lens_b)]}
    got = section_utils.lens_kl_reference()
    assert got.keys() == expected.keys()
    for key in expected:
        assert math.isclose(got[key], expected[key], rel_tol=1e-6), (key, got[key], expected[key])
