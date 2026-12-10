"""19.1 Measuring convergence: the section's tests against the solutions, wrong variants that must fail, and the shared
`prh_tools` module (which later chapter 19 lessons import) against the solutions.

Everything runs on a CPU in seconds; nothing is downloaded.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter19_platonic_representation_hypothesis.exercises.part1_measuring_convergence"


@pytest.fixture(scope="module")
def sol():
    return importlib.import_module(PART + ".solutions")


@pytest.fixture(scope="module")
def T():
    return importlib.import_module(PART + ".tests")


@pytest.fixture(scope="module")
def tools():
    return importlib.import_module("chapter19_platonic_representation_hypothesis.exercises.prh_tools")


@pytest.fixture(scope="module")
def U():
    return importlib.import_module(PART + ".utils")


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


SIMPLE = ["center_gram", "linear_cka", "knn_indices", "mutual_knn", "fit_procrustes", "retrieval_at_1", "debiased_cka",
          "permute_rows", "calibrated_p", "mst_edges", "edge_overlap"]


@pytest.mark.parametrize("name", SIMPLE)
def test_solution_passes(sol, T, name):
    getattr(T, "test_" + name)(getattr(sol, name))


def test_null_and_cknna_pass(sol, T, tools, U):
    T.test_null_of_max(sol.null_of_max, tools.mutual_knn_grid, sol.calibrated_p, U.layer_stacks)
    T.test_cknna(sol.cknna, sol.linear_cka)


def test_wrong_centring_fails(sol, T):
    wrong = variant(sol, "center_gram", " + K.mean()", "")
    assert fails(T.test_center_gram, wrong)


def test_cka_without_centring_fails(sol, T):
    wrong = variant(sol, "linear_cka", "Kx, Ky = center_gram(Gx), center_gram(Gy)", "Kx, Ky = Gx, Gy")
    assert fails(T.test_linear_cka, wrong)


def test_knn_including_self_fails(sol, T):
    wrong = variant(sol, "knn_indices", "similarity = similarity.masked_fill(t.eye(X.shape[-2], dtype=t.bool, device=X.device), float(\"-inf\"))", "pass")
    assert fails(T.test_knn_indices, wrong)
    wrong_knn = variant(sol, "mutual_knn", "k)", "k)", knn_indices=wrong)
    assert fails(T.test_mutual_knn, wrong_knn)


def test_procrustes_transposed_fails(sol, T):
    wrong = variant(sol, "fit_procrustes", "return U @ Vh", "return (U @ Vh).T")
    assert fails(T.test_fit_procrustes, wrong)


def test_biased_estimator_fails_the_noise_test(sol, T):
    """Plain CKA in place of the debiased one: d / (d + n) on noise, far from 0."""
    assert fails(T.test_debiased_cka, sol.linear_cka)


def test_per_layer_permutation_fails(sol, T):
    wrong = variant(sol, "permute_rows", "return stack[:, permutation]",
                    "return t.stack([layer[t.randperm(stack.shape[1], generator=generator)] for layer in stack])")
    assert fails(T.test_permute_rows, wrong)


def test_single_pair_null_fails(sol, T, tools, U):
    """The null of one layer pair: too many small p on a search with no signal."""
    wrong = variant(sol, "null_of_max", "statistic(As, permute_rows(Bs, generator)).max()",
                    "statistic(As[-1:], permute_rows(Bs[-1:], generator)).max()")
    assert fails(T.test_null_of_max, wrong, tools.mutual_knn_grid, sol.calibrated_p, U.layer_stacks)


def test_independent_per_layer_null_fails(sol, T, tools, U):
    """A null that re-pairs each layer independently: too few small p when the layers are the same."""
    wrong = variant(sol, "null_of_max", "statistic(As, permute_rows(Bs, generator)).max()",
                    "statistic(As, t.stack([permute_rows(Bs[i : i + 1], generator)[0] for i in range(len(Bs))])).max()")
    assert fails(T.test_null_of_max, wrong, tools.mutual_knn_grid, sol.calibrated_p, U.layer_stacks)


def test_p_value_without_plus_one_fails(sol, T):
    wrong = variant(sol, "calibrated_p", "(1 + (null >= observed).sum()) / (1 + len(null))", "(null >= observed).sum() / len(null)")
    assert fails(T.test_calibrated_p, wrong)


def test_shared_tools_match_solutions(sol, tools):
    g = t.Generator().manual_seed(0)
    X, Y = t.randn(64, 16, generator=g), t.randn(64, 24, generator=g)
    Yr = X @ t.linalg.qr(t.randn(16, 16, generator=g))[0]
    for name in ("linear_cka", "debiased_cka", "mutual_knn", "retrieval_at_1"):
        for other in (Y, Yr) if name != "retrieval_at_1" else (Yr,):
            assert t.allclose(t.as_tensor(getattr(tools, name)(X, other)).double(), t.as_tensor(getattr(sol, name)(X, other)).double(), atol=1e-9), name
    assert t.allclose(tools.fit_procrustes(X, Yr), sol.fit_procrustes(X, Yr), atol=1e-9)
    assert tools.mst_edges(X) == sol.mst_edges(X)
    null = t.tensor([0.1, 0.5, 0.9])
    assert tools.calibrated_p(0.5, null) == sol.calibrated_p(0.5, null)
    stack = t.randn(3, 64, 8, generator=g)
    grid = tools.mutual_knn_grid(stack, stack.flip(0))
    assert abs(float(grid[0, 2]) - float(sol.mutual_knn(stack[0], stack[0]))) < 1e-9
    assert abs(float(grid[1, 0]) - float(sol.mutual_knn(stack[1], stack[2]))) < 1e-9
