"""0.7 Foundations Toolkit: CPU fixtures for the master method definitions, plus the deliberately wrong versions that must fail."""
from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch as t

ROOT = Path(__file__).resolve().parents[1]
CHAPTER = 'chapter0_fundamentals'
PART = 'part7_foundations_toolkit'
MASTER = 'master_0_7.py'
METHODS = ('kl_divergence', 'pca_svd', 'effective_rank', 'matched_pairs', 'probe_by_directions', 'conditional_neighbour_probs',
           'tsne_loss', 'fuzzy_memberships', 'ridge_fit', 'bootstrap_ci', 'coverage', 'permutation_p_value')
NEEDS = {'probe_by_directions': ('pca_svd',), 'tsne_loss': ('kl_divergence',), 'coverage': ('bootstrap_ci',)}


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


sys.path.append(str(ROOT / CHAPTER / 'exercises'))  # the lesson tests import the lesson's helpers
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
    return run_source(name, source)


def run_source(name, source):
    """The function `name` from `source`, next to the lesson's own versions of the functions it builds on."""
    namespace = {'t': t, 'np': np, 'math': math, 'utils': section_utils}
    for needed in NEEDS.get(name, ()):
        namespace[needed] = compile_method(needed)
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
    'whole list, not the one-token words': ('matched_pairs', 'if n == 1', 'if n >= 1', 'test_matched_pairs'),
    'the longer words are the comparison': ('matched_pairs', "vectors_of(one_token, '\\n')", "vectors_of([w for w in words if w not in one_token] + ['x'], '')",
                                            'test_matched_pairs'),
    'halves the wrong way round': ('matched_pairs', "t.cat([vectors_of(one_token, ''), vectors_of(one_token, '\\n')])",
                                   "t.cat([vectors_of(one_token, '\\n'), vectors_of(one_token, '')])", 'test_matched_pairs'),
    'PCA sees the test rows': ('probe_by_directions', 'pca_svd(X[train], max(ks))', 'pca_svd(X, max(ks))', 'test_probe_by_directions'),
    'labels are not shuffled': ('probe_by_directions', 'rng.permutation(labels)', 'labels', 'test_probe_by_directions'),
    'the control reuses the top components': ('probe_by_directions', 'curve(random, labels)', 'curve(top, labels)', 'test_probe_by_directions'),
    'the control takes the last components': ('probe_by_directions', 'curve(random, labels)', 'curve(top.flip(0), labels)', 'test_probe_by_directions'),
    'the probe always sees every direction': ('probe_by_directions', 'directions[:k].T', 'directions.T', 'test_probe_by_directions'),
    'map probabilities for each row': ('tsne_loss', 'similarity / similarity.sum()',
                                       'similarity / similarity.view(len(Y), -1).sum(1).repeat_interleave(len(Y) - 1)', 'test_tsne_loss'),
    'Gaussian on the map': ('tsne_loss', '1 / (1 + sq_dists[pairs])', '(-sq_dists[pairs]).exp()', 'test_tsne_loss'),
    'reversed t-SNE loss': ('tsne_loss', 'kl_divergence(P[pairs], similarity / similarity.sum())', 'kl_divergence(similarity / similarity.sum(), P[pairs])',
                            'test_tsne_loss'),
    'distance not squared': ('tsne_loss', '.pow(2).sum(-1)', '.pow(2).sum(-1).add(1e-12).sqrt()', 'test_tsne_loss'),
    'diagonal kept on the map': ('tsne_loss', 'pairs = ~t.eye(len(Y), dtype=t.bool)', 'pairs = t.ones(len(Y), len(Y), dtype=t.bool)', 'test_tsne_loss'),
    '90% intervals': ('coverage', '0.05', '0.1', 'test_coverage'),
    'only the lower end is checked': ('coverage', '(intervals[:, 0] <= truth) & (truth <= intervals[:, 1])', 'intervals[:, 0] <= truth', 'test_coverage'),
    'intervals of the whole table': ('coverage', 'bootstrap_ci(row, ', 'bootstrap_ci(samples.ravel(), ', 'test_coverage'),
    'penalised intercept': ('ridge_fit', '''x_mean, y_mean = (X.mean(0), y.mean())
    X_c = X - x_mean
    w = t.linalg.solve(X_c.T @ X_c + lam * t.eye(X.shape[1], dtype=X.dtype, device=X.device), X_c.T @ (y - y_mean))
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


ALTERNATIVES = {
    'KL as cross-entropy minus entropy': ('kl_divergence', """def kl_divergence(p, q):
    cross = -t.where(p > 0, p * q.log(), 0.0).sum(-1)
    return cross + t.where(p > 0, p * p.log(), 0.0).sum(-1)"""),
    'PCA from the covariance matrix': ('pca_svd', """def pca_svd(X, k):
    centred = X - X.mean(0)
    values, vectors = t.linalg.eigh(centred.T @ centred / (len(X) - 1))
    values, vectors = values.flip(0).clamp(min=0), vectors.flip(1)
    return vectors[:, :k].T, values[:k] / values.sum(), centred @ vectors[:, :k]"""),
    'effective rank from the row dot products': ('effective_rank', """def effective_rank(X):
    X = X - X.mean(0)
    values = t.linalg.eigvalsh(X @ X.T).clamp(min=0)
    p = values / values.sum()
    return t.distributions.Categorical(probs=p).entropy().exp()"""),
    'pairs in one call for each word': ('matched_pairs', """def matched_pairs(words, n_tokens, vectors_of):
    rows = [vectors_of([w], front) for front in ('', chr(10)) for w, n in zip(words, n_tokens) if n == 1]
    return t.cat(rows)"""),
    'probe with scikit-learn PCA and orthonormal random directions': ('probe_by_directions', """def probe_by_directions(X, labels, ks, seed):
    from sklearn.decomposition import PCA
    train, test = utils.half_split(len(X), seed)
    fitted = PCA(n_components=max(ks), svd_solver='full').fit(X[train].numpy())
    scores = fitted.transform(X.numpy())
    gen = np.random.default_rng(seed + 100)
    Q, _ = np.linalg.qr(gen.normal(size=(X.shape[1], max(ks))))
    noise = X.numpy() @ Q
    mixed = labels[gen.permutation(len(labels))]
    out = {'top components': [], 'random directions': [], 'shuffled labels': []}
    for k in ks:
        out['top components'].append(utils.probe_accuracy(scores[:, :k], labels, train, test))
        out['random directions'].append(utils.probe_accuracy(noise[:, :k], labels, train, test))
        out['shuffled labels'].append(utils.probe_accuracy(scores[:, :k], mixed, train, test))
    return out"""),
    'neighbour probabilities row by row': ('conditional_neighbour_probs', """def conditional_neighbour_probs(X, sigmas):
    out = t.zeros(len(X), len(X), dtype=X.dtype)
    for i in range(len(X)):
        others = [j for j in range(len(X)) if j != i]
        d2 = ((X[others] - X[i]) ** 2).sum(-1)
        out[i, others] = (-d2 / (2 * sigmas[i] ** 2)).softmax(0)
    return out"""),
    't-SNE loss over each pair once': ('tsne_loss', """def tsne_loss(P, Y):
    i, j = t.triu_indices(len(Y), len(Y), offset=1)
    s = 1 / (1 + ((Y[i] - Y[j]) ** 2).sum(-1))
    p = P[i, j]
    q = s / (2 * s.sum())
    keep = p > 0
    return 2 * (p[keep] * (p[keep] / q[keep]).log()).sum()"""),
    'ridge as least squares with extra rows': ('ridge_fit', """def ridge_fit(X, y, lam):
    n, d = X.shape
    Xc, yc = X - X.mean(0), y - y.mean()
    A = t.cat([Xc, lam ** 0.5 * t.eye(d, dtype=X.dtype)])
    w = t.linalg.lstsq(A, t.cat([yc, t.zeros(d, dtype=X.dtype)])[:, None], driver='gelsd').solution[:, 0]
    return w, (y - X @ w).mean()"""),
    'bootstrap in a loop': ('bootstrap_ci', """def bootstrap_ci(x, stat, n_boot, alpha, rng):
    x = np.asarray(x)
    stats = np.concatenate([np.atleast_1d(stat(rng.choice(x, size=(1, len(x)), replace=True))) for _ in range(n_boot)])
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return low, high"""),
    'coverage in a loop': ('coverage', """def coverage(samples, truth, rng):
    ends, hits = [], 0
    for row in samples:
        low, high = bootstrap_ci(row, lambda a: np.mean(a, axis=1), 1000, 0.05, rng)
        ends.append([low, high])
        hits += low <= truth <= high
    return np.array(ends), hits / len(samples)"""),
    'permutation with shuffled group labels': ('permutation_p_value', """def permutation_p_value(x, y, stat, n_perm, rng):
    pooled = np.concatenate([x, y])
    group = np.array([True] * len(x) + [False] * len(y))
    null = []
    for _ in range(n_perm):
        g = rng.permutation(group)
        null.append(abs(stat(pooled[g], pooled[~g])))
    return (1 + np.sum(np.array(null) >= abs(stat(x, y)))) / (n_perm + 1)"""),
}


@pytest.mark.parametrize('label', list(ALTERNATIVES))
def test_correct_solution_written_differently_passes(label):
    name, source = ALTERNATIVES[label]
    getattr(section_tests, 'test_' + name)(run_source(name, source))


def test_words_give_no_kind_away_by_their_spelling():
    """Every kind is in lower case and every word appears once: a capital letter would be a shortcut for the probe."""
    words, kinds = section_utils.word_list()
    assert len(words) == len(set(words)) == len(kinds) == 263
    assert all(word.islower() and word.isalpha() for word in words)
    assert [int((kinds == k).sum()) for k in range(4)] == [68, 66, 63, 66]


def test_top_direction_of_the_hidden_label_data_is_the_wrong_one():
    """Lesson 7.4 points here for a dataset whose loudest direction says nothing about the label."""
    X, y = section_utils.hidden_label_dataset()
    components, ratios, projections = compile_method('pca_svd')(t.tensor(X), 5)
    halves = section_utils.half_split(len(X))
    assert ratios[0] > 0.9
    assert section_utils.probe_accuracy(projections[:, :1], y, *halves) < 0.62
    assert section_utils.probe_accuracy(projections[:, -1:], y, *halves) > 0.97


def test_no_placeholder_is_left_in_the_lesson():
    text = (ROOT / 'infrastructure/chapters' / CHAPTER / MASTER).read_text()
    assert '@@' not in text and 'FILL_' not in text


def test_each_quiz_letter_earns_little():
    """One letter for every interval question must not pay, and the values from the lesson must miss every key."""
    text = (ROOT / 'infrastructure/chapters' / CHAPTER / MASTER).read_text()
    node = next(n for n in ast.parse(text).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'quiz')
    keys = {k.value: v for k, v in zip(node.value.args[0].keys, node.value.args[0].values)}
    points = {}
    for question in keys.values():
        if question.func.id == 'Interval':
            letter = question.args[0].value
            points[letter] = points.get(letter, 0) + question.keywords[0].value.value
    assert max(points.values()) <= 0.35 * sum(points.values()), points
    edges = next(ast.literal_eval(n.value) for n in ast.parse(text).body if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'EDGES')
    lesson = {'Q2': 105.7, 'Q3': 0.99, 'Q4': 163.5, 'Q5': 0.62, 'Q6': 0.33}
    for name, value in lesson.items():
        assert 'abcde'[sum(value >= edge for edge in edges[name])] != keys[name].args[0].value, f'{name}: "nothing changes" is right'
