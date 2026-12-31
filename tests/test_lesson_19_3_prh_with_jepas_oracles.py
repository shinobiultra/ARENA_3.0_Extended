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
    "misalignment",
    "needle",
    "count_arrow",
    "needle_angle",
    "patch_block",
    "patching_errors",
    "misalignment_and_bound",
    "worst_change",
    "nuisance_share",
    "cross_modal_error",
    "anchor_accuracy",
]


@pytest.mark.parametrize("name", SIMPLE)
def test_solution_passes(sol, T, name):
    getattr(T, "test_" + name)(getattr(sol, name))


def test_bound_on_random_worlds_passes(sol, T):
    T.test_bound_on_random_worlds(sol.misalignment_and_bound)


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


# ---- the error, the needle and the arrow -------------------------------------------------------------------------------


def test_unweighted_misalignment_fails(sol, T):
    wrong = variant(sol, "misalignment", "(p.double() * (Phi1", "(t.full_like(p, 1 / len(p)).double() * (Phi1")
    assert fails(T.test_misalignment, wrong)


def test_misalignment_without_rotation_fails(sol, T):
    wrong = variant(sol, "misalignment", "Q = weighted_procrustes(Phi1, Phi2, p)", "Q = t.eye(Phi1.shape[1]).double()")
    assert fails(T.test_misalignment, wrong)


def test_misalignment_without_root_fails(sol, T):
    wrong = variant(sol, "misalignment", ".sum().sqrt())", ".sum())")
    assert fails(T.test_misalignment, wrong)


def test_needle_mistakes_fail(sol, T):
    no_flip = variant(sol, "needle", "return -coordinates if coordinates[0] < 0 else coordinates", "return coordinates")
    unweighted = variant(sol, "needle", "p[:, None] * Phi * splits", "Phi * splits / len(p)")
    normalised = variant(sol, "needle", ".sum(0)\n", ".sum(0)\n    coordinates = coordinates / coordinates.norm()\n")
    for wrong in (no_flip, unweighted, normalised):
        assert fails(T.test_needle, wrong)


def test_count_arrow_mistakes_fail(sol, T):
    one_order = variant(sol, "count_arrow", "share = G + G.T", "share = G")
    no_factor = variant(sol, "count_arrow", "y = 2 * (share", "y = (share")
    flipped = variant(sol, "count_arrow", "share[B, D] - share[A, C]", "share[A, C] - share[B, D]")
    for wrong in (one_order, no_factor, flipped):
        assert fails(T.test_count_arrow, wrong)


def test_needle_angle_mistakes_fail(sol, T):
    full_angle = variant(sol, "needle_angle", " / 2", "")
    arctan = variant(sol, "needle_angle", "math.atan2(float(arrow[1]), float(arrow[0]))", "math.atan(float(arrow[1]) / (float(arrow[0]) + 1e-300))")
    swapped = variant(sol, "needle_angle", "math.atan2(float(arrow[1]), float(arrow[0]))", "math.atan2(float(arrow[0]), float(arrow[1]))")
    for wrong in (full_angle, arctan, swapped):
        assert fails(T.test_needle_angle, wrong)


def test_other_correct_forms_pass(sol, T):
    """Correct answers that look different from the solution."""
    def needle(Phi, splits, p):
        c = splits.T @ (p * Phi.squeeze(1))
        return c * (1 if c[0] >= 0 else -1)

    def count_arrow(G):
        s = t.tensor([[1, 1], [1, -1], [-1, -1], [-1, 1]], dtype=G.dtype)
        M = s.T @ G @ s
        return t.stack([(M[0, 0] - M[1, 1]) / 2, M[0, 1]])

    def needle_angle(arrow):
        x, y = arrow
        values, vectors = t.linalg.eigh(t.stack([t.stack([x, y]), t.stack([y, -x])]))
        c, s = vectors[:, -1]
        return float(t.rad2deg(t.atan2(s, c) if c >= 0 else t.atan2(-s, -c)))

    def patch_block(K_to, K_from, axes):
        P = axes @ axes.T
        return K_to - P @ K_to @ P + P @ K_from @ P

    def worst_change(Pi):  # change the tilt of the ring instead of moving a share
        from chapter19_platonic_representation_hypothesis.exercises.part3_prh_with_jepas import utils

        tilt = float(Pi[0, 6] - Pi[0, 18]) / float(Pi[0, 6] + Pi[0, 18])
        return utils.ring_world(-0.01 * tilt)

    T.test_needle(needle)
    T.test_count_arrow(count_arrow)
    T.test_needle_angle(needle_angle)
    T.test_patch_block(patch_block)
    T.test_worst_change(worst_change)


def test_solutions_that_an_outside_reviewer_got_through(sol, T):
    """Wrong answers that an earlier version of the tests accepted."""

    def no_ties(Pi, k):
        Phi, mu = sol.spectral_embedding(Pi, k)
        if k + 1 < len(mu) and float(mu[k] - mu[k + 1]) < 1e-9:
            raise ValueError("tie")
        return Phi, mu

    def sign_needle(Phi, splits, p):
        c = (p[:, None] * Phi * splits).sum(0)
        c = t.where(c.abs() < 1e-12, 0.0, c)
        return c * t.sign(c[0])

    def kabsch(Phi1, Phi2, p):
        w = p.double().sqrt()[:, None]
        U, _, Vh = t.linalg.svd((w * Phi2.double()).T @ (w * Phi1.double()))
        fix = t.ones(len(U), dtype=t.float64)
        fix[-1] = t.sign(t.linalg.det(U @ Vh))
        return (U @ t.diag(fix) @ Vh).T

    def wide_tie(Pi1, Pi2, k):
        error, bound = sol.misalignment_and_bound(Pi1, Pi2, k)
        mu = t.linalg.eigvalsh(sol.normalized_pair_operator(Pi2)).flip(0)
        return error, float("inf") if float(mu[k] - mu[k + 1]) < 1e-8 else bound

    def only_zero_is_constant(Phi, nuisance_labels, state_labels, p):
        if float(Phi.abs().max()) > 0 and bool((Phi == Phi[0]).all()):
            return 0.0, 0.0
        return sol.nuisance_share(Phi, nuisance_labels, state_labels, p)

    assert fails(T.test_spectral_embedding, no_ties)
    assert fails(T.test_needle, sign_needle)
    assert fails(T.test_weighted_procrustes, kabsch)
    assert fails(T.test_misalignment_and_bound, wide_tie)
    assert fails(T.test_nuisance_share, only_zero_is_constant)


def test_direction_error_may_project_out_the_constant_direction(sol, T):
    """The fixtures must keep the constant direction on top, so that both ways of finding the observer agree."""
    for seed in [*range(4), *range(10, 14)]:
        *operators, axes = T._random_operator_and_axes(seed)
        n = len(operators[0])
        inner = t.eye(n, dtype=t.float64) - 1 / n
        for K_to in operators:
            for K_from in operators:
                K = sol.patch_block(K_to, K_from, axes)
                assert float(t.linalg.eigvalsh(inner @ K @ inner)[-1]) < 0.95


def test_patch_mistakes_fail(sol, T):
    added = variant(sol, "patch_block", "(K_from - K_to)", "K_from")
    whole = variant(sol, "patch_block", "return K_to + axes @ difference @ axes.T", "return K_from")
    backwards = variant(sol, "patch_block", "K_to + axes @", "K_from - axes @")
    for wrong in (added, whole, backwards):
        assert fails(T.test_patch_block, wrong)


def test_patching_error_mistakes_fail(sol, T):
    wrong_target = variant(sol, "patching_errors", "patch_block(K1, K_other, axes), K2)", "patch_block(K1, K_other, axes), K_other)")
    not_the_rest = variant(sol, "patching_errors", "patch_block(K2, K1, axes), K2)", "patch_block(K2, K1, axes), K1)")
    same_as_block = variant(sol, "patching_errors", "patch_block(K2, K1, axes), K2)", "patch_block(K1, K2, axes), K2)")
    for wrong in (wrong_target, not_the_rest, same_as_block):
        assert fails(T.test_patching_errors, wrong)


def test_worst_change_mistakes_fail(sol, T):
    too_little = variant(sol, "worst_change", "1.01 * x / 2", "0.99 * x / 2")
    too_much = variant(sol, "worst_change", "1.01 * x / 2", "2 * x / 2")
    breaks_marginal = variant(sol, "worst_change", "(B, C, 1), (D, A, 1)", "(B, C, 1)")
    for wrong in (too_little, too_much, breaks_marginal, lambda Pi: Pi):
        assert fails(T.test_worst_change, wrong)


# ---- what the lesson claims, on random seeds that the lesson doesn't use -------------------------------------------------


@pytest.fixture(scope="module")
def U():
    return importlib.import_module(PART + ".utils")


def median_error(sol, U, Pi, n_pairs, k, start=50_000, runs=60):
    errors = [
        sol.misalignment_and_bound(U.sample_pairs(Pi, n_pairs, start + s), U.sample_pairs(Pi, n_pairs, start + 1000 + s), k)[0]
        for s in range(runs)
    ]
    return float(t.tensor(errors).median())


def test_sampled_tables_are_valid(sol, U):
    for tilt in (U.WIDE_TILT, U.NARROW_TILT, U.TIED_TILT):
        Pi = U.ring_world(tilt)
        for n_pairs in (300, 10_000, 10**8):
            table = U.sample_pairs(Pi, n_pairs, 7)
            assert t.allclose(table.sum(1), Pi.sum(1), atol=0, rtol=1e-12)
            assert (table >= 0).all() and t.allclose(table, table.T, atol=1e-15, rtol=0) and float(table.diagonal().sum()) == 0


def test_overlapping_piles_share_what_they_should(U):
    Pi = U.ring_world(0.0)
    first, second = U.sample_overlapping_pairs(Pi, 9_000, 1_000, 3)
    same, _ = U.sample_overlapping_pairs(Pi, 10_000, 0, 3)
    apart = [U.sample_pairs(Pi, 10_000, s) for s in (1, 2)]
    assert not t.equal(first, second)
    assert float((first - second).abs().sum()) < 0.5 * float((apart[0] - apart[1]).abs().sum())
    assert t.allclose(same.sum(1), Pi.sum(1))


def test_trained_observers_follow_the_theorem(sol, U):
    """A gap gives agreement between independently trained observers, however small it is. A tie does not."""
    spread = {}
    for name, tilt in [("wide", U.WIDE_TILT), ("narrow", U.NARROW_TILT), ("tied", U.TIED_TILT)]:
        Pi = U.ring_world(tilt)
        p = Pi.sum(1)
        observers = [U.train_jepa(Pi, 1, seed, sol.population_prediction_loss) for seed in range(20, 25)]
        spread[name] = max(sol.misalignment(observers[0], other, p) for other in observers[1:])
        _, mu = sol.spectral_embedding(Pi, 1)
        assert float(sol.population_prediction_loss(observers[0], observers[0], Pi)) == pytest.approx(float(2 * (1 - mu[1])), abs=1e-6)
    assert spread["wide"] < 1e-3 and spread["narrow"] < 1e-3, spread
    assert spread["tied"] > 0.3, spread


def test_more_pairs_help_only_with_a_gap(sol, U):
    wide, narrow, tied = (U.ring_world(tilt) for tilt in (U.WIDE_TILT, U.NARROW_TILT, U.TIED_TILT))
    assert median_error(sol, U, wide, 10_000, 1) < 0.12
    assert median_error(sol, U, narrow, 10_000, 1) > 0.45
    assert median_error(sol, U, narrow, 1_000_000, 1) < 0.2
    assert median_error(sol, U, tied, 1_000_000, 1) > 0.45
    assert median_error(sol, U, tied, 10_000, 2) < 0.2  # the plane is stable, only the needle in it isn't


def test_the_bound_is_reached_in_the_limit(sol, U):
    """Moving the arrow by (1 + eps) times its length uses a share of 1 / (1 + eps) of Eq. 3, so 2 sqrt(2) can't be lowered."""
    A, B, C, D = range(4)
    for tilt in (U.WIDE_TILT, U.NARROW_TILT):
        Pi = U.ring_world(tilt)
        x = float(sol.count_arrow(U.group_shares(Pi))[0])
        for eps in (0.1, 0.01, 1e-4):
            change = t.zeros(4, 4, dtype=t.float64)
            for i, j, sign in [(A, B, -1), (C, D, -1), (B, C, 1), (D, A, 1)]:
                change[i, j] = change[j, i] = sign * (1 + eps) * x / 8
            error, bound = sol.misalignment_and_bound(U.add_links(Pi, change), Pi, 1)
            assert error == pytest.approx(2**0.5, abs=1e-6)
            assert error / bound == pytest.approx(1 / (1 + eps), abs=1e-6)


def test_a_push_up_is_as_large_as_the_push_to_the_left_but_turns_less(sol, U):
    """Q5: the same distance, the same number of pairs and the same bound, but the needle turns by 22.6 degrees instead of 90."""
    for tilt in (U.WIDE_TILT, U.NARROW_TILT):
        Pi = U.ring_world(tilt)
        x = float(sol.count_arrow(U.group_shares(Pi))[0])
        up, left = U.push_arrow_up(Pi, 1.01 * x), sol.worst_change(Pi)
        assert float(up.min()) >= 0 and t.allclose(up, up.T) and float(up.diagonal().abs().max()) == 0
        assert t.allclose(up.sum(1), Pi.sum(1), atol=0, rtol=1e-12)
        assert t.allclose(sol.count_arrow(U.group_shares(up)), t.tensor([x, 1.01 * x], dtype=t.float64), atol=1e-12)
        assert float((up - Pi).clamp_min(0).sum()) == pytest.approx(float((left - Pi).clamp_min(0).sum()), rel=1e-9)
        (error_up, bound_up), (error_left, bound_left) = (sol.misalignment_and_bound(table, Pi, 1) for table in (up, left))
        assert bound_up == pytest.approx(bound_left, rel=1e-6)
        assert error_up == pytest.approx(0.3926, abs=1e-3) and error_left == pytest.approx(2**0.5, abs=1e-6)


def test_the_angle_alone_carries_the_disagreement(sol, U):
    Pi = U.ring_world(U.NARROW_TILT)
    axes = U.two_splits() / 24**0.5

    def block(m, x, y):
        return axes @ t.tensor([[m + x, y], [y, m - x]], dtype=t.float64) @ axes.T

    def parts(K):
        M = axes.T @ K @ axes
        return float(M.trace()) / 2, t.stack([(M[0, 0] - M[1, 1]) / 2, M[0, 1]])

    angle, rest = [], []
    for s in range(100):
        K1, K2 = (sol.normalized_pair_operator(U.sample_pairs(Pi, 10_000, start + s)) for start in (62_000, 63_000))
        (m1, a1), (m2, a2) = parts(K1), parts(K2)
        angle.append(sol.direction_error(sol.patch_block(K1, block(m1, *(a2 / a2.norm() * a1.norm()).tolist()), axes), K2))
        rest.append(sol.direction_error(sol.patch_block(K1, block(m2, *(a1 / a1.norm() * a2.norm()).tolist()), axes), K2))
    assert float(t.tensor(angle).median()) < 0.15
    assert float(t.tensor(rest).median()) > 0.45


def test_block_carries_the_disagreement(sol, U):
    Pi = U.ring_world(U.NARROW_TILT)
    axes = U.two_splits() / 24**0.5
    first, second = ([sol.normalized_pair_operator(U.sample_pairs(Pi, 10_000, start + s)) for s in range(100)] for start in (60_000, 61_000))
    runs = [sol.patching_errors(first[i], second[i], second[(i + 1) % 100], axes) for i in range(100)]
    median = {name: float(t.tensor([run[name] for run in runs]).median()) for name in runs[0]}
    assert median["block"] < 0.15, median
    assert min(median[name] for name in ("no patch", "wrong donor", "everything else")) > 0.45, median


# ---- Eq. 3 ------------------------------------------------------------------------------------------------------------


def test_unweighted_rms_fails(sol, T):
    wrong = variant(
        sol,
        "misalignment_and_bound",
        "error = misalignment(Phi1, Phi2, p1)",
        "error = misalignment(Phi1, Phi2, t.full_like(p1, 1 / n))",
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


# ---- two modalities, anchors and nuisance --------------------------------------------------------------------------------


def test_cross_modal_mistakes_fail(sol, T):
    name = "cross_modal_error"
    wrong = [
        variant(sol, name, "return sums / p_house[:, None], p_house", "return sums, p_house"),  # sums instead of means
        variant(sol, name, "(p_house[:, None] * means1).T @ means2", "means1.T @ means2 / n_houses"),  # every house counts the same
        variant(sol, name, "t.linalg.svdvals(C).sum()", "C.trace()"),  # no rotation
        variant(sol, name, "t.linalg.svdvals(C).sum()", "C.norm()"),  # the wrong norm
        variant(sol, name, ".clamp_min(0).sqrt())", ".clamp_min(0))"),  # no root
        variant(sol, name, "lengths = (p1 * Phi1.double().square().sum(1)).sum() + (p2 * Phi2.double().square().sum(1)).sum()", "lengths = 2 * k"),
        variant(sol, name, "return float((lengths", "lengths = (p_house[:, None] * (means1**2 + means2**2)).sum()\n    return float((lengths"),  # forgets the nuisance
    ]
    for function in wrong:
        assert fails(T.test_cross_modal_error, function)


def test_anchor_mistakes_fail(sol, T):
    name = "anchor_accuracy"
    fit = "weighted_procrustes(Phi_tgt[partners], Phi_src[anchors], p[anchors])"
    wrong = [
        variant(sol, name, fit, "weighted_procrustes(Phi_tgt[partners], Phi_src[anchors], t.ones_like(p[anchors]))"),
        variant(sol, name, fit, "weighted_procrustes(Phi_tgt, Phi_src, p)"),  # fits on the states that are scored
        variant(sol, name, fit, "weighted_procrustes(Phi_tgt[anchors], Phi_src[anchors], p[anchors])"),  # ignores the partners
        variant(sol, name, "Phi_src[others].double() @ Q.T", "Phi_src[others].double() @ Q"),
        variant(sol, name, "if state not in set(anchors.tolist())", "if True"),  # scores the anchors too
        variant(sol, name, "Phi_tgt.double()).argmin(1)", "Phi_tgt.double(), p=1).argmin(1)"),
    ]
    for function in wrong:
        assert fails(T.test_anchor_accuracy, function)


def test_differently_written_part_3_solutions_pass(sol, T):
    def cross_modal_error(Phi1, house1, p1, Phi2, house2, p2):
        onehot1, onehot2 = (t.nn.functional.one_hot(h).double() for h in (house1, house2))
        weight = p1 @ onehot1
        cross = Phi1.T @ (p1[:, None] * onehot1) @ t.diag(1 / weight) @ (onehot2.T * p2) @ Phi2
        return float(((p1 @ Phi1**2).sum() + (p2 @ Phi2**2).sum() - 2 * t.linalg.matrix_norm(cross, "nuc")).clamp_min(0)) ** 0.5

    def anchor_accuracy(Phi_src, Phi_tgt, p, anchors, partners):
        if len(anchors) < Phi_src.shape[1]:
            raise ValueError("too few anchors")
        U, _, Vh = t.linalg.svd(Phi_src[anchors].T @ t.diag(p[anchors]) @ Phi_tgt[partners])
        distance = ((Phi_src @ U @ Vh)[:, None] - Phi_tgt[None]).norm(dim=-1)
        hit = distance.argmin(1) == t.arange(len(p))
        scored = t.ones(len(p), dtype=t.bool).index_fill(0, anchors, False)
        return hit[scored].double().mean().item()

    T.test_cross_modal_error(cross_modal_error)
    T.test_anchor_accuracy(anchor_accuracy)


def test_each_lost_direction_costs_two(sol, U):
    """Theorem 3 and Proposition 3: the squared error is 2r with exact tables, and more data climbs to it from below."""
    town = U.ring_world(U.WIDE_TILT)
    Pi_text, house_text, _ = U.nuisance_world(town, 4, 0.0)

    def gap(Pi_photo, Pi_description, house):
        photo, text = sol.spectral_embedding(Pi_photo, 3)[0], sol.spectral_embedding(Pi_description, 3)[0]
        return sol.cross_modal_error(photo, house, Pi_photo.sum(1), text, house_text, Pi_description.sum(1))

    for shared, lost in [(0.0, 0), (0.5, 0), (0.65, 1), (0.7, 2), (0.8, 3)]:
        Pi, house, colour = U.nuisance_world(town, 4, shared)
        assert gap(Pi, Pi_text, house) ** 2 == pytest.approx(2 * lost, abs=1e-6)
        share, _ = sol.nuisance_share(sol.spectral_embedding(Pi, 3)[0], colour, house, Pi.sum(1))
        assert 3 * share == pytest.approx(lost, abs=1e-6)
        few, many = (
            float(t.tensor([gap(U.sample_pairs(Pi, n, 7000 + s), U.sample_pairs(Pi_text, n, 8000 + s), house) for s in range(15)]).median())
            for n in (3_000, 1_000_000)
        )
        assert (many < 0.1 * few) if lost == 0 else (many**2 == pytest.approx(2 * lost, rel=0.03)), (shared, few, many)
        if lost >= 2:
            assert many > few + 0.1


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
