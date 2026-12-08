"""19.3 Proving and Improving the PRH with JEPAs: the section's tests against the solutions, and wrong variants that must fail.

Everything runs on a CPU in seconds; nothing is downloaded.
"""

from __future__ import annotations

import importlib
import inspect
import textwrap

import pytest
import torch as t

PART = "chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas"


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


def variant(sol, name, old, new, *more, **overrides):
    """The solution function `name` with pieces of its source replaced (`old, new, old2, new2, ...`): a deliberately wrong version."""
    source = textwrap.dedent(inspect.getsource(getattr(sol, name)))
    pairs = [(old, new), *zip(more[::2], more[1::2])]
    for a, b in pairs:
        assert a in source, f"{a!r} not found in {name}; update this wrong variant"
        source = source.replace(a, b)
    namespace = {**vars(sol), **overrides}
    exec(compile(source, name, "exec"), namespace)
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except Exception:  # a wrong variant may fail by assertion or by crashing
        return True
    return False


SIMPLE = ["validate_positive_kernel", "normalized_pair_operator", "spectral_embedding", "weighted_procrustes",
          "population_prediction_loss", "misalignment_and_bound", "transport_edit", "edit_landing_accuracy", "nuisance_share"]


@pytest.mark.parametrize("name", SIMPLE)
def test_solution_passes(sol, T, name):
    getattr(T, "test_" + name)(getattr(sol, name))


def test_bound_and_controls_pass(sol, T):
    T.test_bound_on_random_worlds(sol.misalignment_and_bound)
    T.test_edit_transport_controls(sol.transport_edit, sol.edit_landing_accuracy)


def test_no_mistake_variant_passes(sol, T):
    """The variant builder with a no-op replacement is the reference: a failure below is caused by the mistake."""
    same = variant(sol, "misalignment_and_bound", "bound = 2", "bound = 2")
    T.test_misalignment_and_bound(same)


# ---- the embedding ----------------------------------------------------------------------------------------------------


def test_keeping_the_constant_mode_fails(sol, T):
    wrong = variant(sol, "spectral_embedding", "V[:, 1 : k + 1]", "V[:, 0:k]")
    assert fails(T.test_spectral_embedding, wrong)


def test_forgetting_inverse_sqrt_p_fails(sol, T):
    wrong = variant(sol, "spectral_embedding", "V[:, 1 : k + 1] / p.sqrt()[:, None]", "V[:, 1 : k + 1]")
    assert fails(T.test_spectral_embedding, wrong)


def test_operator_without_degree_normalisation_fails(sol, T):
    wrong = variant(sol, "normalized_pair_operator", "return Pi.double() * s[:, None] * s[None, :]", "return Pi.double()")
    assert fails(T.test_normalized_pair_operator, wrong)


def test_missing_symmetry_check_fails(sol, T):
    wrong = variant(sol, "validate_positive_kernel", "if not t.allclose(Pi, Pi.T, atol=atol, rtol=0):", "if False:")
    assert fails(T.test_validate_positive_kernel, wrong)


def test_procrustes_transposed_fails(sol, T):
    wrong = variant(sol, "weighted_procrustes", "return (U @ Vh).T", "return U @ Vh")
    assert fails(T.test_weighted_procrustes, wrong)


def test_unweighted_procrustes_fails(sol, T):
    wrong = variant(sol, "weighted_procrustes", "w = p.double().sqrt()[:, None]", "w = t.ones_like(p).double()[:, None]")
    assert fails(T.test_weighted_procrustes, wrong)


def test_loss_without_squaring_fails(sol, T):
    wrong = variant(sol, "population_prediction_loss", "t.cdist(Phi1.double(), Phi2.double()).square()", "t.cdist(Phi1.double(), Phi2.double())")
    assert fails(T.test_population_prediction_loss, wrong)


# ---- Eq. 3 ------------------------------------------------------------------------------------------------------------


def test_unweighted_rms_fails(sol, T):
    wrong = variant(sol, "misalignment_and_bound",
                    "Q = weighted_procrustes(Phi1, Phi2, p1)\n    misalignment = (p1 * (Phi1",
                    "Q = weighted_procrustes(Phi1, Phi2, t.full_like(p1, 1 / n))\n    misalignment = (t.full_like(p1, 1 / n) * (Phi1")
    assert fails(T.test_misalignment_and_bound, wrong)


def test_eigengap_of_the_wrong_kernel_fails(sol, T):
    wrong = variant(sol, "misalignment_and_bound",
                    "Phi1, _ = spectral_embedding(Pi1, k)", "Phi1, mu1 = spectral_embedding(Pi1, k)",
                    "delta = float(mu2[k] - mu2[k + 1])", "delta = float(mu1[k] - mu1[k + 1])")
    assert fails(T.test_misalignment_and_bound, wrong)


def test_off_by_one_eigengap_fails(sol, T):
    wrong = variant(sol, "misalignment_and_bound", "delta = float(mu2[k] - mu2[k + 1])", "delta = float(mu2[k - 1] - mu2[k])")
    assert fails(T.test_misalignment_and_bound, wrong)


def test_spectral_norm_only_fails(sol, T):
    wrong = variant(sol, "misalignment_and_bound", "min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, \"fro\")))",
                    "float(t.linalg.matrix_norm(diff, 2))")
    assert fails(T.test_misalignment_and_bound, wrong)


def test_different_marginals_not_rejected_fails(sol, T):
    wrong = variant(sol, "misalignment_and_bound", "if not t.allclose(p1, p2, atol=1e-9, rtol=0):", "if False:")
    assert fails(T.test_misalignment_and_bound, wrong)


# ---- transport and nuisance -------------------------------------------------------------------------------------------


def test_unweighted_anchor_fit_fails(sol, T):
    wrong = variant(sol, "transport_edit", "p[anchors])", "t.ones_like(p[anchors]))")
    assert fails(T.test_transport_edit, wrong)


def test_edit_not_carried_fails(sol, T):
    wrong = variant(sol, "transport_edit", "return edit_src.double() @ Q.T", "return edit_src.double()")
    assert fails(T.test_transport_edit, wrong)
    assert fails(T.test_edit_transport_controls, wrong, sol.edit_landing_accuracy)


def test_fit_on_all_states_fails(sol, T):
    wrong = variant(sol, "transport_edit", "Q = weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])",
                    "Q = weighted_procrustes(Phi_tgt, Phi_src, p)")
    assert fails(T.test_transport_edit, wrong)


def test_inverse_map_fails(sol, T):
    wrong = variant(sol, "transport_edit", "return edit_src.double() @ Q.T", "return edit_src.double() @ Q")
    assert fails(T.test_transport_edit, wrong)


def test_unweighted_nuisance_share_fails(sol, T):
    wrong = variant(sol, "nuisance_share", "Phi, p = Phi.double(), p.double() / p.sum()", "Phi, p = Phi.double(), t.full_like(p, 1 / len(p)).double()")
    assert fails(T.test_nuisance_share, wrong)


def test_nuisance_share_on_one_dimension_fails(sol, T):
    wrong = variant(sol, "nuisance_share", "Phi, p = Phi.double(), p.double() / p.sum()", "Phi, p = Phi[:, :1].double(), p.double() / p.sum()")
    assert fails(T.test_nuisance_share, wrong)
