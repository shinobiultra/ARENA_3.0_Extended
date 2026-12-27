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
    exec(compile(source, name, "exec"), namespace)  # noqa: S102 - local solution and fixed test mutations only
    return namespace[name]


def fails(test, *args):
    try:
        test(*args)
    except AssertionError:  # An unrelated exception should fail the regression test.
        return True
    return False


SIMPLE = [
    "validate_positive_kernel",
    "normalized_pair_operator",
    "spectral_embedding",
    "weighted_procrustes",
    "population_prediction_loss",
    "heldout_misalignment",
    "misalignment_and_bound",
    "transport_edit",
    "edit_landing_accuracy",
    "nuisance_share",
    "compare_transport",
]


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
    wrong = variant(
        sol, "spectral_embedding", "V[:, 1 : k + 1] / p.sqrt()[:, None]", "V[:, 1 : k + 1]"
    )
    assert fails(T.test_spectral_embedding, wrong)


def test_operator_without_degree_normalisation_fails(sol, T):
    wrong = variant(
        sol,
        "normalized_pair_operator",
        "return Pi.double() * s[:, None] * s[None, :]",
        "return Pi.double()",
    )
    assert fails(T.test_normalized_pair_operator, wrong)


def test_missing_symmetry_check_fails(sol, T):
    wrong = variant(
        sol,
        "validate_positive_kernel",
        "if not t.allclose(Pi, Pi.T, atol=atol, rtol=0):",
        "if False:",
    )
    assert fails(T.test_validate_positive_kernel, wrong)


def test_procrustes_transposed_fails(sol, T):
    wrong = variant(sol, "weighted_procrustes", "return (U @ Vh).T", "return U @ Vh")
    assert fails(T.test_weighted_procrustes, wrong)


def test_unweighted_procrustes_fails(sol, T):
    wrong = variant(
        sol,
        "weighted_procrustes",
        "w = p.double().sqrt()[:, None]",
        "w = t.ones_like(p).double()[:, None]",
    )
    assert fails(T.test_weighted_procrustes, wrong)


def test_loss_without_squaring_fails(sol, T):
    wrong = variant(
        sol,
        "population_prediction_loss",
        "t.cdist(Phi1.double(), Phi2.double()).square()",
        "t.cdist(Phi1.double(), Phi2.double())",
    )
    assert fails(T.test_population_prediction_loss, wrong)


# ---- the check on independently trained observers ----------------------------------------------------------------------


def test_rotation_fitted_on_the_evaluation_states_fails(sol, T):
    wrong = variant(
        sol,
        "heldout_misalignment",
        "Q = weighted_procrustes(Phi1[fit], Phi2[fit], p[fit])",
        "Q = weighted_procrustes(Phi1[held], Phi2[held], p[held])",
    )
    assert fails(T.test_heldout_misalignment, wrong)


def test_rotation_fitted_on_every_state_fails(sol, T):
    wrong = variant(
        sol,
        "heldout_misalignment",
        "Q = weighted_procrustes(Phi1[fit], Phi2[fit], p[fit])",
        "Q = weighted_procrustes(Phi1, Phi2, p)",
    )
    assert fails(T.test_heldout_misalignment, wrong)


def test_heldout_unweighted_fails(sol, T):
    wrong = variant(
        sol,
        "heldout_misalignment",
        "(p[held] * (Phi1[held] - Phi2[held] @ Q.T).square().sum(1)).sum() / p[held].sum()",
        "(Phi1[held] - Phi2[held] @ Q.T).square().sum(1).mean()",
    )
    assert fails(T.test_heldout_misalignment, wrong)


def test_trained_observers_follow_the_theorem(sol):
    """The check itself, with the solutions: a gap gives agreement between independently trained observers, a tie does not."""
    from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import utils

    fit = t.arange(utils.N_STATES) % 2 == 0
    spread = {}
    for name, tilt in [
        ("wide", utils.WIDE_TILT),
        ("narrow", utils.NARROW_TILT),
        ("tied", utils.TIED_TILT),
    ]:
        Pi = utils.ring_world(tilt)
        p = Pi.sum(1)
        observers = [
            utils.train_jepa(Pi, 1, seed, sol.population_prediction_loss) for seed in range(5)
        ]
        spread[name] = max(
            sol.heldout_misalignment(observers[0], other, p, fit) for other in observers[1:]
        )
        _, mu = sol.spectral_embedding(Pi, 1)
        assert float(
            sol.population_prediction_loss(observers[0], observers[0], Pi)
        ) == pytest.approx(float(2 * (1 - mu[1])), abs=1e-6)
    assert spread["wide"] < 1e-3 and spread["narrow"] < 1e-3, spread
    assert spread["tied"] > 0.3, spread


# ---- Eq. 3 ------------------------------------------------------------------------------------------------------------


def test_unweighted_rms_fails(sol, T):
    wrong = variant(
        sol,
        "misalignment_and_bound",
        "Q = weighted_procrustes(Phi1, Phi2, p1)\n    misalignment = (p1 * (Phi1",
        "Q = weighted_procrustes(Phi1, Phi2, t.full_like(p1, 1 / n))\n    misalignment = (t.full_like(p1, 1 / n) * (Phi1",
    )
    assert fails(T.test_misalignment_and_bound, wrong)


def test_eigengap_of_the_wrong_kernel_fails(sol, T):
    wrong = variant(
        sol,
        "misalignment_and_bound",
        "Phi1, _ = spectral_embedding(Pi1, k)",
        "Phi1, mu1 = spectral_embedding(Pi1, k)",
        "delta = float(mu2[k] - mu2[k + 1])",
        "delta = float(mu1[k] - mu1[k + 1])",
    )
    assert fails(T.test_misalignment_and_bound, wrong)


def test_off_by_one_eigengap_fails(sol, T):
    wrong = variant(
        sol,
        "misalignment_and_bound",
        "delta = float(mu2[k] - mu2[k + 1])",
        "delta = float(mu2[k - 1] - mu2[k])",
    )
    assert fails(T.test_misalignment_and_bound, wrong)


def test_spectral_norm_only_fails(sol, T):
    wrong = variant(
        sol,
        "misalignment_and_bound",
        "min(math.sqrt(k) * float(t.linalg.matrix_norm(diff, 2)), float(t.linalg.matrix_norm(diff, \"fro\")))",
        "float(t.linalg.matrix_norm(diff, 2))",
    )
    assert fails(T.test_misalignment_and_bound, wrong)


def test_different_marginals_not_rejected_fails(sol, T):
    wrong = variant(
        sol, "misalignment_and_bound", "if not t.allclose(p1, p2, atol=0, rtol=1e-12):", "if False:"
    )
    with pytest.raises(AssertionError, match="different marginals"):
        T.test_misalignment_and_bound(wrong)


def test_absolute_tolerance_hides_rare_state_mismatch(sol, T):
    wrong = variant(sol, "misalignment_and_bound", "atol=0, rtol=1e-12", "atol=1e-9, rtol=0")
    with pytest.raises(AssertionError, match="rare state's probability"):
        T.test_misalignment_and_bound(wrong)


# ---- transport and nuisance -------------------------------------------------------------------------------------------


def test_inverse_shuffle_fails(sol, T):
    wrong = variant(
        sol,
        "compare_transport",
        "shuffled[anchors] = Phi_tgt[shuffled_anchors]",
        "shuffled[shuffled_anchors] = Phi_tgt[anchors]",
    )
    with pytest.raises(AssertionError, match="shuffled anchors"):
        T.test_compare_transport(wrong)


def test_l1_nearest_state_fails(sol, T):
    wrong = variant(
        sol,
        "edit_landing_accuracy",
        "t.cdist(landed, Phi_tgt.double())",
        "t.cdist(landed, Phi_tgt.double(), p=1)",
    )
    with pytest.raises(AssertionError, match="Euclidean"):
        T.test_edit_landing_accuracy(wrong)
    with pytest.raises(AssertionError, match="Euclidean"):
        T.test_edit_transport_controls(sol.transport_edit, wrong)


def test_unweighted_anchor_fit_fails(sol, T):
    wrong = variant(sol, "transport_edit", "p[anchors])", "t.ones_like(p[anchors]))")
    assert fails(T.test_transport_edit, wrong)


def test_edit_not_carried_fails(sol, T):
    wrong = variant(
        sol, "transport_edit", "return edit_src.double() @ Q.T", "return edit_src.double()"
    )
    assert fails(T.test_transport_edit, wrong)
    assert fails(T.test_edit_transport_controls, wrong, sol.edit_landing_accuracy)


def test_fit_on_all_states_fails(sol, T):
    wrong = variant(
        sol,
        "transport_edit",
        "Q = weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])",
        "Q = weighted_procrustes(Phi_tgt, Phi_src, p)",
    )
    assert fails(T.test_transport_edit, wrong)


def test_inverse_map_fails(sol, T):
    wrong = variant(
        sol, "transport_edit", "return edit_src.double() @ Q.T", "return edit_src.double() @ Q"
    )
    assert fails(T.test_transport_edit, wrong)


def test_unweighted_nuisance_share_fails(sol, T):
    wrong = variant(
        sol,
        "nuisance_share",
        "Phi, p = Phi.double(), p.double() / p.sum()",
        "Phi, p = Phi.double(), t.full_like(p, 1 / len(p)).double()",
    )
    assert fails(T.test_nuisance_share, wrong)


def test_nuisance_share_on_one_dimension_fails(sol, T):
    wrong = variant(
        sol,
        "nuisance_share",
        "Phi, p = Phi.double(), p.double() / p.sum()",
        "Phi, p = Phi[:, :1].double(), p.double() / p.sum()",
    )
    assert fails(T.test_nuisance_share, wrong)
