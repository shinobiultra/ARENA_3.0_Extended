"""0.7 Foundations Toolkit: CPU fixtures for the master method definitions, plus the deliberately wrong versions that must fail."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path

import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = 'chapter0_fundamentals'
PART = 'part7_foundations_toolkit'
MASTER = 'master_0_7.py'
METHODS = ('kl_divergence', 'pca_svd', 'effective_rank', 'conditional_neighbour_probs', 'fuzzy_memberships')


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
    namespace = {'t': t, 'math': math, 'utils': section_utils}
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
}


@pytest.mark.parametrize('label', list(WRONG))
def test_wrong_variant_fails(label):
    name, old, new, test_name = WRONG[label]
    assert fails(getattr(section_tests, test_name), compile_method(name, old, new)), f'{label} should fail {test_name}'
